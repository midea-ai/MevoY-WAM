"""RoboTwin Aloha-AgileX observation and native end-effector command conversion."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def _arm_chains():
    chains = json.loads(Path(__file__).with_name("aloha.json").read_text())
    result = []
    for chain in chains:
        steps = []
        for joint in chain:
            origin = np.eye(4)
            origin[:3, :3] = Rotation.from_euler("xyz", joint["rpy"]).as_matrix()
            origin[:3, 3] = joint["xyz"]
            axis = joint["axis"]
            steps.append((origin, None if axis is None else axis / np.linalg.norm(axis)))
        result.append(steps)
    return result


_CHAINS = _arm_chains()
_WORLD_FROM_ROOT = np.array([[0., -1., 0., 0.], [1., 0., 0., -.65],
                             [0., 0., 1., 0.], [0., 0., 0., 1.]])


def _fk(chain, drive_targets):
    pose = _WORLD_FROM_ROOT.copy()
    angles = iter(drive_targets)
    for origin, axis in chain:
        pose = pose @ origin
        if axis is not None:
            rotation = Rotation.from_rotvec(axis * next(angles)).as_matrix()
            pose[:3, :3] = pose[:3, :3] @ rotation
    return pose


def observation(obs, variant):
    views = obs["vision"]
    camera = np.asarray(views["cam_head"]["extrinsics_matrix"], np.float64)
    if camera.shape == (3, 4):
        camera = np.vstack((camera, [0., 0., 0., 1.]))
    if camera.shape != (4, 4) or not np.isfinite(camera).all():
        raise ValueError("Expected a finite head-camera world-to-camera matrix")
    state = np.zeros(34, np.float32)
    for side, offset, chain in zip(("left", "right"), (0, 17), _CHAINS):
        arm = np.asarray(obs["state"][side + "_arm_joint_state"], np.float32)
        grip = np.asarray(obs["state"][side + "_ee_joint_state"], np.float32).reshape(-1)
        if arm.shape != (6,) or grip.shape != (1,):
            raise ValueError("Expected six drive targets and one gripper per arm")
        tcp = camera @ _fk(chain, arm)
        state[offset:offset + 3] = tcp[:3, 3]
        state[offset + 3:offset + 9] = tcp[:3, :2].reshape(-1)
        state[offset + 9] = grip[0]
        state[offset + 10:offset + 16] = arm
    if not np.isfinite(state).all():
        raise ValueError("Nonfinite arm state")
    image = Image.new("RGB", (320, 384))
    resample = Image.Resampling.BILINEAR if variant == "Mutual" else Image.Resampling.LANCZOS
    for name, size, xy in (("cam_head", (320, 256), (0, 0)),
                           ("cam_left_wrist", (160, 128), (0, 256)),
                           ("cam_right_wrist", (160, 128), (160, 256))):
        rgb = np.asarray(views[name]["color"])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"Expected decoded uint8 RGB for {name}")
        image.paste(Image.fromarray(rgb).resize(size, resample), xy)
    instruction = obs.get("instruction") or next(iter(obs.get("instructions") or []), "")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Missing RoboTwin instruction")
    return image, state, camera, instruction


def _rotation(values):
    columns = values.reshape(*values.shape[:-1], 3, 2)
    x, y = columns[..., 0], columns[..., 1]
    def unit(vector):
        norm = np.linalg.norm(vector, axis=-1, keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError("Degenerate 6D rotation")
        return vector / norm
    x = unit(x)
    y = unit(y - (x * y).sum(-1, keepdims=True) * x)
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def commands(raw, anchor, camera, variant):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (32, 34) or not np.isfinite(raw).all():
        raise ValueError("Expected a finite 32-step physical action chunk")
    raw = raw[:20]
    world = np.linalg.inv(camera)
    output = [{} for _ in raw]
    for side, offset in (("left", 0), ("right", 17)):
        p = raw[:, offset:offset + 3] + anchor[offset:offset + 3]
        r = _rotation(raw[:, offset + 3:offset + 9]) @ _rotation(anchor[offset + 3:offset + 9].astype(float))
        if variant == "Mux":
            # Preserve float32 precision for the Mux camera-frame pose.
            p = p.astype(np.float32).astype(float)
            r = _rotation(r[:, :, :2].reshape(-1, 6).astype(np.float32).astype(float))
        r = world[:3, :3] @ r
        # tcp_vlink is 155 mm along the native command point's local X axis.
        xyz = p @ world[:3, :3].T + world[:3, 3] - 0.155 * r[:, :, 0]
        quat = Rotation.from_matrix(r).as_quat()[:, [3, 0, 1, 2]]
        poses = np.concatenate((xyz, quat), axis=1).astype(np.float32)
        for i, action in enumerate(output):
            action[side + "_ee_pose"] = poses[i]
            action[side + "_ee_joint_state"] = raw[i, offset + 9:offset + 10].astype(np.float32)
    return output
