#!/usr/bin/env python3
"""Pack LeRobot-compatible observation from DualArmSim + cameras."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from isaaclab.sensors.camera import Camera

from sim_common import rgb_to_hwc_uint8
from sim_robot import DualArmSim

STATE_NAMES: tuple[str, ...] = (
    *(f"left_j{i}.pos" for i in range(1, 7)),
    *(f"right_j{i}.pos" for i in range(1, 7)),
    "left_ui50",
    "left_ui57",
    "left_ui58",
    "right_ui50",
    "right_ui57",
    "right_ui58",
)

IMAGE_KEYS: tuple[str, ...] = (
    "observation.images.top",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)

CAM_TO_OBS: dict[str, str] = {
    "top": "observation.images.top",
    "left_wrist": "observation.images.left_wrist",
    "right_wrist": "observation.images.right_wrist",
}


class GripperSoftState:
    """Track commanded ui50 (obs state); physical open/close is driven on hand_narrow1.

    ui57/58 remain stubbed at 0 (not used by current ACT policies).
    """

    def __init__(self, left_ui50: float = 255.0, right_ui50: float = 255.0) -> None:
        self.left_ui50 = float(left_ui50)
        self.right_ui50 = float(right_ui50)

    def from_state18(self, state18: np.ndarray) -> None:
        s = np.asarray(state18, dtype=np.float64).reshape(-1)
        if s.shape[0] >= 18:
            self.left_ui50 = float(s[12])
            self.right_ui50 = float(s[15])

    def as_dict(self) -> dict[str, float]:
        return {
            "left_ui50": self.left_ui50,
            "left_ui57": 0.0,
            "left_ui58": 0.0,
            "right_ui50": self.right_ui50,
            "right_ui57": 0.0,
            "right_ui58": 0.0,
        }


def build_state18(arms: DualArmSim, gripper: GripperSoftState) -> np.ndarray:
    joints = arms.read_dual_joints_deg()
    g = gripper.as_dict()
    vec = np.zeros(18, dtype=np.float32)
    for i, name in enumerate(STATE_NAMES):
        if name.endswith(".pos"):
            vec[i] = float(joints[name])
        else:
            vec[i] = float(g[name])
    return vec


def read_camera_rgbs(cameras: dict[str, Camera]) -> tuple[dict[str, np.ndarray], str | None]:
    """Return HWC uint8 RGB keyed by camera name, or error string."""
    frames: dict[str, np.ndarray] = {}
    for name, cam in cameras.items():
        if not getattr(cam, "_is_initialized", False):
            return {}, f"{name}: camera not initialized"
        out = cam.data.output
        rgb = out.get("rgb") if out is not None else None
        if rgb is None:
            keys = list(out.keys()) if out is not None else []
            return {}, f"{name}: no rgb (keys={keys})"
        if rgb.numel() == 0:
            return {}, f"{name}: empty rgb shape={tuple(rgb.shape)}"
        frames[name] = rgb_to_hwc_uint8(rgb[0])
    return frames, None


def build_observation(
    arms: DualArmSim,
    cameras: dict[str, Camera],
    gripper: GripperSoftState,
) -> tuple[dict[str, np.ndarray], str | None]:
    """LeRobot deploy-style obs: ``observation.state`` + three image keys (HWC uint8)."""
    frames, err = read_camera_rgbs(cameras)
    if err is not None:
        return {}, err

    obs: dict[str, Any] = {"observation.state": build_state18(arms, gripper)}
    for cam_name, obs_key in CAM_TO_OBS.items():
        if cam_name not in frames:
            return {}, f"missing camera frame '{cam_name}'"
        obs[obs_key] = frames[cam_name]
    return obs, None


def summarize_obs(obs: dict[str, np.ndarray]) -> str:
    lines = []
    st = obs["observation.state"]
    lines.append(
        f"state18[:6]={np.array2string(st[:6], precision=2, suppress_small=True)} "
        f"ui50=({st[12]:.1f},{st[15]:.1f})"
    )
    for key in IMAGE_KEYS:
        img = obs[key]
        lines.append(f"{key}: shape={img.shape} dtype={img.dtype} mean={img.mean():.1f}")
    return "\n".join(lines)
