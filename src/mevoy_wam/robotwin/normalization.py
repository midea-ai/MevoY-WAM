import json
from pathlib import Path
import numpy as np


class Normalizer:
    slots = np.r_[0:17, 34:51]

    def __init__(self, variant):
        self.variant = variant
        stats = json.loads(Path(__file__).with_name(variant.lower() + "_stats.json").read_text())
        self.state_min, self.state_range = self._bounds(stats["eef_joint_state"])
        self.action_min, self.action_range = self._bounds(stats["eef_joint"])
        self._dst_index = np.r_[0:16, 34:50]

    @staticmethod
    def _bounds(stats):
        low = np.asarray(stats["q01"], np.float32)
        high = np.asarray(stats["q99"], np.float32)
        return low, np.maximum(high - low, 1e-6)

    def normalize(self, state):
        state = np.asarray(state, np.float32)
        raw = np.clip(((state - self.state_min) / self.state_range) * 2 - 1, -1, 1)
        for offset in (0, 17):
            raw[..., offset:offset + 9] *= (state[..., offset + 2] > 0)[..., None]
        raw[..., [16, 33]] = 0
        result = np.zeros((*raw.shape[:-1], 80), np.float32)
        result[..., self.slots] = raw
        return result

    def unnormalize(self, actions):
        values = np.asarray(actions, np.float32)[..., self.slots]
        if self.variant == "Mutual":
            result = (values + 1) * .5 * self.action_range + self.action_min
        else:
            result = values / (2 / self.action_range) + (self.action_min + self.action_range / 2)
        result[..., [16, 33]] = 0
        return result
