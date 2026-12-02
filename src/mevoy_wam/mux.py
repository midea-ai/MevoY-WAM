"""Joint video, DINO and action inference for MevoY-WAM-Mux-0."""
import torch
from torch import nn
from torch.nn import functional as F

from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
from openwam.model.video_backbone.wan import encode
from openwam.model.video_backbone.wan.models.dit import sinusoidal_embedding_1d


class DinoViews(nn.Module):
    def __init__(self):
        super().__init__()
        import timm
        self.model = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0)
        for name, values in (("mean", [.485, .456, .406]), ("std", [.229, .224, .225])):
            self.register_buffer(name, torch.tensor(values).reshape(1, 3, 1, 1), persistent=False)

    def forward(self, frames):
        head = frames[:, :, 0, :256]
        left = frames[:, :, 0, 256:, :160]
        right = frames[:, :, 0, 256:, 160:]
        patches = []
        for image in (head, left, right):
            resized = F.interpolate(image, (224, 224), mode="bilinear", align_corners=False, antialias=True)
            features = self.model.forward_features(((resized + 1) * .5 - self.mean) / self.std)
            grid = features[:, self.model.num_prefix_tokens:].reshape(1, 14, 14, 768).permute(0, 3, 1, 2)
            patches.append(F.pixel_unshuffle(grid, 2).flatten(2))
        return torch.cat(patches, dim=2)[:, :, None, :, None]


def _flatten(dino):
    return dino.squeeze(-1).permute(0, 2, 3, 1).reshape(1, -1, 3072)


def _frequencies(freqs, frames, device):
    # Head, left wrist, right wrist on the folded 14x14 composite grid.
    ids = torch.arange(7, device=freqs[0].device)
    row, col = torch.meshgrid(ids, ids, indexing="ij")
    rows = torch.cat([row.flatten(), row.flatten() + 7, row.flatten() + 7])
    cols = torch.cat([col.flatten(), col.flatten(), col.flatten() + 7])
    times = torch.arange(frames, device=ids.device).repeat_interleave(len(rows))
    return torch.cat((freqs[0][times], freqs[1][rows.repeat(frames)],
                      freqs[2][cols.repeat(frames)]), dim=-1)[:, None].to(device)


def _attention(q, k, v, mask, heads):
    def split(x):
        return x.reshape(x.shape[0], x.shape[1], heads, -1).transpose(1, 2)
    return F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask
                                          ).transpose(1, 2).reshape_as(q)


def _bridge_masks(backbone, lengths, first_video, first_dino, device):
    sv, sd, sa = lengths
    video = backbone.build_video_to_video_mask(sv, first_video, device)
    dino = torch.ones(sd, sd, dtype=torch.bool, device=device)
    dino[:first_dino, first_dino:] = False
    action = torch.ones(sa, sa, dtype=torch.bool, device=device)
    joint = torch.ones(sum(lengths), sum(lengths), dtype=torch.bool, device=device)
    joint[:sv, :sv] = video
    joint[sv:sv + sd, sv:sv + sd] = dino
    joint[:sv + sd, sv + sd:] = False
    joint[:first_video, sv + first_dino:sv + sd] = False
    joint[sv:sv + first_dino, first_video:sv] = False
    return joint[None, None], (video, dino, action)


class MuxArchitecture(DualSystemSelfAttnArchitecture):
    def __init__(self, cfg):
        super().__init__(cfg)
        width = self.video_backbone.dim
        self.dino_encoder = DinoViews()
        self.dino_feature_norm = nn.LayerNorm(3072)
        self.dino_embedder = nn.Linear(3072, width)
        self.dino_proj_out = nn.Linear(width, 3072)

    def set_dtype_device(self, dtype, device):
        super().set_dtype_device(dtype, device)
        for module in (self.dino_encoder, self.dino_feature_norm, self.dino_embedder, self.dino_proj_out):
            module.to(device=device, dtype=dtype)

    def _step(self, video, dino, actions, visual_time, action_time, conditioning):
        vb, ab = self.video_backbone, self.action_backbone
        vs = vb.prepare(latents=video, timestep=visual_time, **conditioning,
                        fuse_vae_embedding_in_latents=True, force_per_token_t_mod=True)
        ac = ab.prepare_state(actions, action_time, **conditioning)
        dino_tokens = self.dino_embedder(self.dino_feature_norm(_flatten(dino)))
        sv, sd = vs.hidden_states.shape[1], dino_tokens.shape[1]
        td = dino.shape[3]
        times = visual_time[:, None].expand(-1, sd).clone()
        times[:, :td] = 0
        dit = vb.dit
        embedding = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, times.flatten())).reshape(1, sd, dit.dim)
        vs.hidden_states = torch.cat((vs.hidden_states, dino_tokens), 1)
        vs.time_mod = torch.cat((vs.time_mod, dit.time_projection(embedding).unflatten(2, (6, dit.dim))), 1)
        vs.rope_freqs = torch.cat((vs.rope_freqs, _frequencies(dit.freqs, dino.shape[2], dino.device)), 0)
        lengths = (sv, sd, actions.shape[1])
        mask, outer_masks = _bridge_masks(vb, lengths, vs.grid_height * vs.grid_width, td, video.device)
        outer_layers = vb.num_layers // 4
        for layer in range(vb.num_layers):
            qv, kv, vv, vp = vb.pre_attn_at_layer(layer, vs)
            qa, ka, va, ap = ab.pre_attn_at_layer(layer, ac)
            q, k, v = (torch.cat(pair, dim=1) for pair in ((qv, qa), (kv, ka), (vv, va)))
            if layer < outer_layers or layer >= vb.num_layers - outer_layers:
                groups = zip(q.split(lengths, dim=1), k.split(lengths, dim=1), v.split(lengths, dim=1), outer_masks)
                out = torch.cat([_attention(qi, ki, vi, mi, vb.num_heads) for qi, ki, vi, mi in groups], dim=1)
            else:
                out = _attention(q, k, v, mask, vb.num_heads)
            vs = vb.post_attn_at_layer(layer, vs, out[:, :sv + sd].contiguous(), vp)
            ac = ab.post_attn_at_layer(layer, ac, out[:, sv + sd:].contiguous(), ap)
        merged = vs.hidden_states
        vs.hidden_states = merged[:, :sv]
        return vb.finalize(vs), self.dino_proj_out(merged[:, sv:]), ab.extract_prediction(ac)

    def predict(self, prompt, image, proprio, *, num_steps=10):
        vb = self.video_backbone
        pixels = encode.preprocess_video([image], encoder=None, dtype=self.dtype, device=self.device)
        va = encode.encode_video(pixels, vae=vb.vae, encoder=None).to(pixels)
        da = self.dino_encoder(pixels)
        ids, mask = vb._tokenizer([prompt], return_mask=True, add_special_tokens=True,
                                  max_length=128, padding="max_length", truncation=True)
        ids, mask = ids.to(self.device), mask.to(self.device)
        text = vb.text_encoder(ids, mask).to(self.dtype).masked_fill(~mask.bool()[..., None], 0)
        conditioning = self._append_proprio_context_token(
            dict(context=text, context_mask=torch.ones_like(mask, dtype=torch.bool)),
            proprio.to(device=self.device, dtype=self.dtype).reshape(1, 80))
        rng = torch.Generator(device=self.device).manual_seed(42)
        def noise(shape):
            return torch.randn(shape, generator=rng, device=self.device, dtype=self.dtype)
        video = noise((1, 48, 3, 24, 20))
        dino = noise((1, 3072, 3, 147, 1))
        actions = noise((1, 32, 80))
        video[:, :, :1], dino[:, :, :1] = va, da
        u = torch.linspace(1., 0., num_steps + 1, device=self.device, dtype=torch.float32)
        visual = 6 * u / (1 + 5 * u)
        tv, ta = (visual[:-1] * 1000).to(self.dtype), (u[:-1] * 1000).to(self.dtype)
        dv, daction = visual.diff().to(self.dtype), u.diff().to(self.dtype)
        for i in range(num_steps):
            vout, dout, aout = self._step(video, dino, actions, tv[i:i+1], ta[i:i+1], conditioning)
            velocity = (_flatten(dino).float() - dout.float()) / (tv[i].float() / 1000).clamp(min=.05)
            velocity = velocity.reshape(1, 3, 147, 3072).permute(0, 3, 1, 2)[..., None]
            video = (video + vout * dv[i]).to(self.dtype)
            dino = (dino + velocity * dv[i]).to(self.dtype)
            actions = (actions + aout * daction[i]).to(self.dtype)
            video[:, :, :1], dino[:, :, :1] = va, da
        return self.normalizer.unnormalize(actions[0].float().cpu().numpy())
