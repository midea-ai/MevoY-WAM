"""XPolicyLab adapter for RoboDojo ARX X5 end-effector actions."""
import json
from collections.abc import Mapping
from importlib.resources import files
from typing import Any

import numpy as np
import torch
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info
from openwam.dataloader.robodojo_contract import arx_x5_calibration
from openwam.dataloader.transforms.multiview import format_prompt_for_inference
from openwam.dataloader.transforms.normalize import Normalizer, NormMode
from openwam.dataloader.utils import poses
from openwam.deploy.model_loader import _UnifyAwareNormalizer
from openwam.deploy.obs_preprocess import ObsPreprocessor
from openwam.deploy.denoise_schedule import make_schedule

from mevoy_wam.runtime import load_model

_EEF20_DIM = 20
_GRIPPER_ATOL = 1e-8
_CAMERA_TO_PAYLOAD = {
    "cam_head": "head_camera",
    "cam_left_wrist": "left_wrist_camera",
    "cam_right_wrist": "right_wrist_camera",
}


def _decode_instruction(value: Any, fallback: str) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, np.ndarray):
        value = value.item() if value.shape == () else (value.reshape(-1)[0] if value.size else None)
    if isinstance(value, (bytes, np.bytes_)):
        value = bytes(value).decode("utf-8")
    if value is None:
        return fallback
    text = str(value).strip()
    return text if text else fallback


def _validated_pose(value: Any, name: str) -> np.ndarray:
    pose = np.asarray(value, dtype=np.float64).reshape(-1)
    if pose.shape != (7,):
        raise ValueError(f"{name} must have shape (7,) [xyz, quat wxyz], got {pose.shape}")
    if not np.all(np.isfinite(pose)):
        raise ValueError(f"{name} must contain only finite values")
    norm = float(np.linalg.norm(pose[3:7]))
    if norm < 1e-8:
        raise ValueError(f"{name} quaternion must be non-zero")
    pose = pose.copy()
    pose[3:7] /= norm
    return pose


def _validated_gripper(value: Any, name: str) -> np.ndarray:
    gripper = np.asarray(value, dtype=np.float64).reshape(-1)
    if gripper.shape != (1,):
        raise ValueError(f"{name} must have shape (1,), got {gripper.shape}")
    if not np.all(np.isfinite(gripper)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any((gripper < -_GRIPPER_ATOL) | (gripper > 1.0 + _GRIPPER_ATOL)):
        raise ValueError(f"{name} gripper value must be within [0, 1], got {gripper}")
    return np.clip(gripper, 0.0, 1.0)


def _to_pil(value: Any, ctx: str):
    """Standardize a decoded obs camera frame into an RGB PIL image."""
    from PIL import Image

    if isinstance(value, Image.Image):
        return value if value.mode == "RGB" else value.convert("RGB")
    arr = np.asarray(value)
    if arr.ndim != 3 or arr.shape[2] < 3 or 0 in arr.shape:
        raise ValueError(f"{ctx}: expected decoded (H, W, >=3) image array, got shape {arr.shape}")
    arr = arr[:, :, :3]
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(arr)) <= 1.5 else 1.0
        arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(np.ascontiguousarray(arr), mode="RGB")


def _mutual_actions(model, observations, steps):
    """Denoise the active RoboDojo environments together on the sync schedule."""
    video = model.video_backbone
    shift = model.action_backbone.shift_action
    conditions = [
        video.preprocess_input_for_inference(
            prompt=obs["prompt"], first_frame_image=[obs["image"]], vace_video=None,
            num_frames=9, height=384, width=320, seed=42, num_inference_steps=steps,
            shift=shift, tiled=True, cfg_scale=1.0,
        )
        for obs in observations
    ]
    inputs = dict(conditions[0])
    for key, value in conditions[0].items():
        if torch.is_tensor(value):
            inputs[key] = torch.cat([item[key] for item in conditions], dim=0)
    states = np.stack([obs["state"] for obs in observations])
    inputs["proprio"] = model.normalize_deploy_proprio(states).to(model.device, model.dtype)
    first_frame = inputs["first_frame_latents"]
    inputs["latents"][:, :, :first_frame.shape[2]] = first_frame

    batch_size = len(observations)
    generator = torch.Generator(device=model.device).manual_seed(42)
    noise = torch.randn(1, 32, model.action_dim, generator=generator, device=model.device, dtype=model.dtype)
    actions = noise.repeat(batch_size, 1, 1)
    schedule = make_schedule(
        "sync", video_scheduler=model.video_scheduler, action_scheduler=model.action_scheduler,
        num_steps=steps, shift=shift, shift_video=video.shift_video,
    )
    video_scale = float(model.video_scheduler.num_train_timesteps)
    action_scale = float(model.action_scheduler.num_train_timesteps)
    # Only the EEF20 slots carry commands. Keep the unused slots on their
    # original noise trajectory because they also condition subsequent steps.
    inactive = model._resolve_inactive_action_dims(None, model.device)
    if inactive is None:
        raise ValueError("The RoboDojo EEF20 action mapping is required")
    inactive_noise = actions[..., inactive] / (schedule[0][1] / action_scale)
    for (tv, ta), (next_tv, next_ta) in zip(schedule, schedule[1:]):
        video_time = torch.full((batch_size,), float(tv), device=model.device, dtype=model.dtype)
        action_time = torch.full((batch_size,), float(ta), device=model.device, dtype=model.dtype)
        video_flow, action_flow = model(actions, action_time, **inputs, timestep=video_time)
        latents = inputs["latents"] + video_flow * (next_tv / video_scale - tv / video_scale)
        latents[:, :, :first_frame.shape[2]] = first_frame
        inputs["latents"] = latents
        actions = model.action_scheduler.flow_step(action_flow, ta / action_scale, next_ta / action_scale, actions)
        actions[..., inactive] = inactive_noise * (next_ta / action_scale)
    return model.normalizer.unnormalize(actions.float().cpu().numpy())


class RoboDojoPolicy(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        if model_cfg.get("env_cfg_type") != "arx_x5" or model_cfg.get("action_type") != "ee":
            raise ValueError("This policy requires RoboDojo arx_x5 and ee actions")
        dims = get_robot_action_dim_info("arx_x5")
        if list(dims["arm_dim"]) != [6, 6] or list(dims["ee_dim"]) != [1, 1]:
            raise ValueError("Expected the dual-arm ARX X5 embodiment")
        profile = {"Mutual": "mutual-0.json", "Mux": "mux-0.json"}[self.variant]
        manifest = json.loads(files("mevoy_wam.robodojo_profiles").joinpath(profile).read_text())
        stats = json.loads(files("mevoy_wam.robodojo").joinpath("bounds.json").read_text())
        normalizer = _UnifyAwareNormalizer(Normalizer(NormMode.MIN_MAX, stats), np.r_[0:10, 34:44], 80)
        self.model = load_model(self.variant, model_cfg, manifest, normalizer, "cuda", benchmark="robodojo")
        self.steps = manifest["inference"]["denoising_steps"]
        self._calibration = arx_x5_calibration()
        self._preprocessor = ObsPreprocessor(multiview=True, camera_layout=list(_CAMERA_TO_PAYLOAD),
                                             img_height=384, img_width=320, requires_proprio=True)
        self.reset()

    def _state_to_eef20(self, state: Mapping) -> np.ndarray:
        missing = [k for k in ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state") if k not in state]
        if missing:
            raise KeyError(f"obs['state'] is missing required field(s): {', '.join(missing)}")
        left = self._calibration["arms"]["left"]
        right = self._calibration["arms"]["right"]
        left_base = poses.env_relative_world_to_robot_base(
            _validated_pose(state["left_ee_pose"], "left_ee_pose"),
            left["base_pos_relative_to_env_origin"],
            left["base_quat_wxyz"],
        )
        right_base = poses.env_relative_world_to_robot_base(
            _validated_pose(state["right_ee_pose"], "right_ee_pose"),
            right["base_pos_relative_to_env_origin"],
            right["base_quat_wxyz"],
        )
        eef20 = poses.arms_to_eef20(
            left_base,
            _validated_gripper(state["left_ee_joint_state"], "left_ee_joint_state"),
            right_base,
            _validated_gripper(state["right_ee_joint_state"], "right_ee_joint_state"),
        )
        if eef20.shape != (_EEF20_DIM,):
            raise RuntimeError(f"state conversion produced {eef20.shape}, expected ({_EEF20_DIM},)")
        return eef20

    def _encode_obs(self, obs: Mapping) -> dict:
        vision = obs.get("vision")
        if not isinstance(vision, Mapping):
            raise ValueError("obs['vision'] must be a mapping of camera name -> {'color': image}")
        images = {}
        for camera_name, payload_name in _CAMERA_TO_PAYLOAD.items():
            camera = vision.get(camera_name)
            if not isinstance(camera, Mapping) or "color" not in camera:
                raise KeyError(f"missing required camera vision/{camera_name}/color")
            images[payload_name] = _to_pil(camera["color"], ctx=f"vision/{camera_name}/color")

        state = obs.get("state")
        if not isinstance(state, Mapping):
            raise ValueError("obs['state'] must be a mapping")
        eef20 = self._state_to_eef20(state)

        instruction = _decode_instruction(
            obs.get("instruction", obs.get("task_instruction")), "follow the instruction"
        )
        return {
            "images": images,
            "prompt": format_prompt_for_inference(instruction),
            "state": eef20.astype(np.float32).tolist(),
        }

    def _eef20_chunk_to_native(self, chunk: np.ndarray) -> list[dict]:
        left_pose, left_grip, right_pose, right_grip = poses.eef20_to_arms(np.asarray(chunk, dtype=np.float64))
        left = self._calibration["arms"]["left"]
        right = self._calibration["arms"]["right"]
        left_world = poses.robot_base_to_env_relative_world(
            left_pose, left["base_pos_relative_to_env_origin"], left["base_quat_wxyz"]
        )
        right_world = poses.robot_base_to_env_relative_world(
            right_pose, right["base_pos_relative_to_env_origin"], right["base_quat_wxyz"]
        )
        left_grip = np.clip(left_grip, 0.0, 1.0)
        right_grip = np.clip(right_grip, 0.0, 1.0)
        return [
            {
                "left_ee_pose": left_world[t].astype(np.float32),
                "left_ee_joint_state": left_grip[t].astype(np.float32),
                "right_ee_pose": right_world[t].astype(np.float32),
                "right_ee_joint_state": right_grip[t].astype(np.float32),
            }
            for t in range(left_world.shape[0])
        ]

    def reset(self):
        self._batch = {}

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        if isinstance(obs_list, Mapping):
            obs_list = [obs_list]
        batch = {}
        for index, obs in enumerate(obs_list):
            env = int(obs.get("env_idx", index))
            if env in batch:
                raise ValueError(f"Duplicate environment index {env}")
            batch[env] = self._encode_obs(obs)
        if not batch:
            raise ValueError("Expected at least one observation")
        self._batch = batch

    def get_action(self):
        if not self._batch:
            raise ValueError("A fresh observation is required after reset")
        return self.get_action_batch([next(iter(self._batch))])[0]

    @torch.inference_mode()
    def get_action_batch(self, env_idx_list=None):
        if not self._batch:
            raise ValueError("A fresh observation is required after reset")
        indices = self._batch if env_idx_list is None else np.asarray(env_idx_list).reshape(-1)
        observations = [self._preprocessor.preprocess(dict(self._batch[int(i)])) for i in indices]
        if not observations:
            raise ValueError("Expected at least one environment index")
        if self.variant == "Mutual":
            actions = _mutual_actions(self.model, observations, self.steps)
        else:
            chunks = []
            for obs in observations:
                proprio = self.model.normalize_deploy_proprio(obs["state"])
                chunk = self.model.predict(obs["prompt"], obs["image"], proprio, num_steps=self.steps)
                if torch.is_tensor(chunk):
                    chunk = chunk.float().cpu().numpy()
                chunks.append(chunk)
            actions = np.stack(chunks)
        if actions.shape != (len(observations), 32, _EEF20_DIM):
            raise ValueError(f"Unexpected batched EEF20 action shape {actions.shape}")
        return [self._eef20_chunk_to_native(chunk) for chunk in actions]
