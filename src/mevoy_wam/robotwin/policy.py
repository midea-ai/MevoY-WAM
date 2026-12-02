"""Single-environment XPolicyLab entry point for RoboTwin Aloha-AgileX."""
import json
from importlib.resources import files

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .geometry import commands, observation
from .normalization import Normalizer


PREFIX = "A video recorded from a robot's point of view executing the following instruction: "


class RoboTwinPolicy(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        from mevoy_wam.runtime import load_model
        if model_cfg["env_cfg_type"] != "aloha_agilex":
            raise ValueError("Unsupported embodiment")
        info = get_robot_action_dim_info("aloha_agilex")
        if model_cfg["action_type"] != "ee" or list(info["arm_dim"]) != [6, 6] or list(info["ee_dim"]) != [1, 1]:
            raise ValueError("This policy requires RoboTwin Aloha-AgileX and native ee actions")
        manifest = json.loads(files("mevoy_wam.profiles").joinpath({"Mutual": "mutual-0.json", "Mux": "mux-0.json"}[self.variant]).read_text())
        normalizer = Normalizer(self.variant)
        self.model = load_model(self.variant, model_cfg, manifest, normalizer, "cuda")
        self.reset()

    def reset(self):
        self._latest = None
        self._batch = {}

    def update_obs(self, obs):
        self._latest = obs

    def update_obs_batch(self, obs_list):
        self._batch = {obs.get("env_idx", i): obs for i, obs in enumerate(obs_list)}

    def get_action_batch(self, env_idx_list=None):
        indices = self._batch if env_idx_list is None else env_idx_list
        return [self._actions(self._batch[i]) for i in indices]

    def get_action(self):
        if self._latest is None:
            raise RuntimeError("A fresh observation is required after reset")
        return self._actions(self._latest)

    def _actions(self, obs):
        image, state, camera, instruction = observation(obs, self.variant)
        raw = self.predict(image, state, instruction)
        return commands(raw, state, camera, self.variant)

    def predict(self, image, state, instruction):
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from openwam.deploy.denoise_schedule import make_schedule
        model = self.model
        proprio = model.normalize_deploy_proprio(state)
        backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        with torch.inference_mode(), sdpa_kernel(backends):
            if self.variant == "Mux":
                prompt = instruction if instruction.startswith(PREFIX) else PREFIX + instruction.split("@", 1)[-1]
                return model.predict(prompt, image, proprio)
            schedule = make_schedule("sync", video_scheduler=model.video_scheduler,
                                     action_scheduler=model.action_scheduler, num_steps=10,
                                     shift=model.action_backbone.shift_action,
                                     shift_video=model.video_backbone.shift_video)
            return model.generate(schedule, prompt=PREFIX + instruction, first_frame_image=image, proprio=proprio,
                                  num_frames=9, action_num_frames=33, num_inference_steps=10, seed=42,
                                  decode_video=False, cfg_scale=1., tiled=False)["actions"]
