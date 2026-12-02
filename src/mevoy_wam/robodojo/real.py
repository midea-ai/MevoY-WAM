"""RoboDojo real-world inference in each arm’s native base frame."""
import json
from collections.abc import Mapping
from importlib.resources import files

import numpy as np
import torch
from XPolicyLab.model_template import ModelTemplate
from openwam.dataloader.robodojo_contract import ROBODOJO_REAL_GRIPPER_SENSOR_ATOL
from openwam.dataloader.transforms.multiview import format_prompt_for_inference
from openwam.dataloader.transforms.normalize import Normalizer, NormMode
from openwam.dataloader.utils.poses import arms_to_eef20, eef20_to_arms
from openwam.deploy.denoise_schedule import make_schedule
from openwam.deploy.model_loader import _UnifyAwareNormalizer
from openwam.deploy.obs_preprocess import ObsPreprocessor

from mevoy_wam.runtime import load_model
from .policy import _CAMERA_TO_PAYLOAD, _decode_instruction, _to_pil, _validated_pose


def _real_gripper(value, key):
    gripper = np.asarray(value, dtype=np.float64).reshape(-1)
    atol = ROBODOJO_REAL_GRIPPER_SENSOR_ATOL
    if (
        gripper.shape != (1,)
        or not np.isfinite(gripper).all()
        or not -atol <= gripper[0] <= 1.0 + atol
    ):
        raise ValueError(f"{key} must contain one finite gripper value in [0, 1] within {atol:g} tolerance")
    return np.clip(gripper, 0.0, 1.0)


def _encode_observation(obs):
    vision = obs["vision"]
    images = {
        payload_key: _to_pil(vision[camera]["color"], f"vision/{camera}/color")
        for camera, payload_key in _CAMERA_TO_PAYLOAD.items()
    }
    state = obs["state"]
    eef20 = arms_to_eef20(
        _validated_pose(state["left_ee_pose"], "left_ee_pose"),
        _real_gripper(state["left_ee_joint_state"], "left_ee_joint_state"),
        _validated_pose(state["right_ee_pose"], "right_ee_pose"),
        _real_gripper(state["right_ee_joint_state"], "right_ee_joint_state"),
    )
    instruction = _decode_instruction(
        obs.get("instruction", obs.get("instructions", obs.get("task_instruction"))),
        "follow the instruction",
    )
    return {
        "images": images,
        "state": eef20.astype(np.float32),
        "prompt": format_prompt_for_inference(instruction),
    }


def _native_actions(chunk):
    actions = np.asarray(chunk, dtype=np.float32)
    if actions.shape != (32, 20) or not np.isfinite(actions).all():
        raise ValueError(f"Expected a finite (32, 20) EEF20 action chunk, got {actions.shape}")
    left_pose, left_grip, right_pose, right_grip = eef20_to_arms(actions)
    return [
        {
            "left_ee_pose": l_pose,
            "left_ee_joint_state": l_grip,
            "right_ee_pose": r_pose,
            "right_ee_joint_state": r_grip,
        }
        for l_pose, l_grip, r_pose, r_grip in zip(
            left_pose, np.clip(left_grip, 0.0, 1.0),
            right_pose, np.clip(right_grip, 0.0, 1.0),
        )
    ]


class RoboDojoRealPolicy(ModelTemplate):
    """Bridge XPolicyLab observations and native arm-base actions."""

    variant = "Mutual"

    def __init__(self, model_cfg):
        super().__init__()
        embodiment = model_cfg.get("env_cfg_type")
        bounds = json.loads(files("mevoy_wam.robodojo").joinpath("real_bounds.json").read_text())
        if (model_cfg.get("bench_name") != "RoboDojo_real" or model_cfg.get("action_type") != "ee"
                or embodiment not in bounds):
            raise ValueError("Select RoboDojo_real, ee, and one of arx_x5, piper, piper_x")
        profile = {"Mutual": "real-mutual-0.json", "Mux": "real-mux-0.json"}[self.variant]
        self.profile = json.loads(files("mevoy_wam.robodojo_profiles").joinpath(profile).read_text())
        normalizer = _UnifyAwareNormalizer(Normalizer(NormMode.MIN_MAX, bounds[embodiment]), np.r_[0:10, 34:44], 80)
        device = model_cfg.get("device") or "cuda"
        self.model = load_model(self.variant, model_cfg, self.profile, normalizer, device, benchmark="robodojo-real")
        self.preprocessor = ObsPreprocessor(multiview=True, camera_layout=list(_CAMERA_TO_PAYLOAD),
                                            img_height=384, img_width=320, requires_proprio=True)
        self.reset()

    def reset(self):
        self._observations = {}

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._observations = {}
        if isinstance(obs_list, Mapping):
            obs_list = [obs_list]
        observations = {}
        for index, obs in enumerate(obs_list):
            env_idx = int(obs.get("env_idx", index))
            if env_idx in observations:
                raise ValueError(f"Duplicate environment index {env_idx}")
            observations[env_idx] = self.preprocessor.preprocess(_encode_observation(obs))
        if not observations:
            raise ValueError("Expected at least one observation")
        self._observations = observations

    def get_action(self):
        return self.get_action_batch(list(self._observations)[:1])[0]

    def get_action_batch(self, env_idx_list=None):
        if not self._observations:
            raise ValueError("A fresh observation is required after reset")
        indices = list(self._observations) if env_idx_list is None else np.asarray(env_idx_list).reshape(-1)
        if len(indices) == 0:
            raise ValueError("Expected at least one environment index")
        payloads = [self._observations[int(index)] for index in indices]
        return [self._predict(payload) for payload in payloads]

    @torch.inference_mode()
    def _predict(self, obs):
        model = self.model
        recipe = self.profile["inference"]
        steps = recipe["denoising_steps"]
        proprio = model.normalize_deploy_proprio(obs["state"])
        if self.variant == "Mux":
            return _native_actions(model.predict(obs["prompt"], obs["image"], proprio, num_steps=steps))
        schedule = make_schedule("sync", video_scheduler=model.video_scheduler,
                                 action_scheduler=model.action_scheduler, num_steps=steps,
                                 shift=model.action_backbone.shift_action, shift_video=model.video_backbone.shift_video)
        result = model.generate(schedule, prompt=obs["prompt"], first_frame_image=[obs["image"]],
                                proprio=proprio, num_frames=9,
                                action_num_frames=33, num_inference_steps=steps, seed=recipe["model_seed"],
                                height=384, width=320, shift=model.action_backbone.shift_action,
                                tiled=True, cfg_scale=1.0, decode_video=False)
        return _native_actions(result["actions"])
