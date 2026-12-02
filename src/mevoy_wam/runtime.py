"""Load a benchmark finetune and its pinned public inference dependencies."""
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file

from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture

from .assets import MODELS, TEXT, VAE, public_bundle, read_checkpoint, read_dino, read_wan


def _public_asset(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc):
            raise
        return torch.load(path, map_location="cpu", weights_only=True)


def load_model(variant, config, manifest, normalizer, device, *, benchmark="robotwin"):
    if variant not in MODELS or manifest["name"] != MODELS[variant]:
        raise ValueError("Wrong model profile")
    weights = read_checkpoint(variant, config, manifest["weights"]["sha256"], load_file, benchmark=benchmark)
    wan_dir = public_bundle("wan")
    text = read_wan(wan_dir, TEXT, _public_asset)
    vae = read_wan(wan_dir, VAE, _public_asset)
    vae = vae.get("model_state", vae)
    for prefix, tensors in (("video_backbone.text_encoder.", text), ("video_backbone.vae.model.", vae)):
        weights.update({prefix + k: v.to(torch.bfloat16) for k, v in tensors.items()})
    del text, vae, tensors

    wan = json.loads(Path(__file__).with_name("wan.json").read_text())
    wan["tokenizer"]["subdir"] = "google/umt5-xxl"
    wan["shift_video"] = 5.0 if variant == "Mutual" else 6.0
    params = dict(action_dim=80, state_dim=80, use_proprioception=True, dim=1024, ffn_dim=4096,
                  bridge_interval=1, shift_action=5.0 if variant == "Mutual" else 1.0,
                  video_attention_mask_mode="first_frame_causal",
                  attention_mask_mode="mutual" if variant == "Mutual" else "action_sees_video",
                  mot_checkpoint_mixed_attn=variant == "Mutual" and benchmark != "robodojo-real",
                  video_backbone=dict(name=wan["name"], _source=wan, _ckpt_dir=str(wan_dir)))
    cls = DualSystemSelfAttnArchitecture
    if variant == "Mux":
        from .mux import MuxArchitecture
        cls = MuxArchitecture
        weights.update({"dino_encoder.model." + k: v.to(torch.bfloat16)
                        for k, v in read_dino(load_file).items()})
    with init_empty_weights(include_buffers=False):
        model = cls(params)
    model.load_state_dict(weights, strict=True, assign=True)
    model.set_dtype_device(torch.bfloat16, torch.device(device))
    model.eval()
    model.attach_normalizer(normalizer)
    return model
