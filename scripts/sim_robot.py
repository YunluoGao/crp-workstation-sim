#!/usr/bin/env python3
"""Dual CRP arm articulations: spawn, read/write J1–J6 in degrees + ui50 gripper."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation
from isaaclab.assets.articulation import ArticulationCfg

from sim_common import ARM_JOINT_NAMES, resolve_path

ArmSide = Literal["left", "right"]

# Master finger DOF; other hand_* joints follow via PhysX Mimic (URDF <mimic>).
GRIPPER_JOINT_NAME = "hand_narrow1_joint"
# URDF limits: closed at lower, open at upper. ui50 0=closed, 255=open.
GRIPPER_CLOSED_RAD = -0.80
GRIPPER_OPEN_RAD = 0.00

# CRP/dataset home (upright). After J2 origin Ry(+90°) bake, upright = J2=90° not 0°.
HOME_J2_DEG = 90.0
HOME_J2_RAD = math.radians(HOME_J2_DEG)
# Isaac Lab requires one-to-one regex matches — do not combine with ".*".
DEFAULT_JOINT_POS: dict[str, float] = {
    "J1_Joint": 0.0,
    "J2_Joint": HOME_J2_RAD,
    "J3_joint": 0.0,
    "J4_Joint": 0.0,
    "J5_Joint": 0.0,
    "J6_Joint": 0.0,
    "hand_.*": GRIPPER_OPEN_RAD,
}


def ui50_to_narrow1_rad(ui50: float) -> float:
    """Map CRP ui50 (0 closed .. 255 open) → hand_narrow1 angle (rad)."""
    t = float(np.clip(ui50, 0.0, 255.0)) / 255.0
    return GRIPPER_CLOSED_RAD + t * (GRIPPER_OPEN_RAD - GRIPPER_CLOSED_RAD)


def narrow1_rad_to_ui50(rad: float) -> float:
    """Inverse of ``ui50_to_narrow1_rad`` (for soft-state / logging)."""
    span = GRIPPER_OPEN_RAD - GRIPPER_CLOSED_RAD
    if abs(span) < 1e-9:
        return 0.0
    t = (float(rad) - GRIPPER_CLOSED_RAD) / span
    return float(np.clip(t * 255.0, 0.0, 255.0))


def make_arm_articulation_cfg(
    *,
    usd_path: str,
    prim_path: str,
    translation: tuple[float, float, float] | list[float],
    orientation: tuple[float, float, float, float] | list[float] = (1.0, 0.0, 0.0, 0.0),
) -> ArticulationCfg:
    """Fixed-base arm with stiff PD; drive only J1–J6 + hand_narrow1 (mimics follow)."""
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(float(x) for x in translation),
            rot=tuple(float(x) for x in orientation),
            # Preview/home: J2=90° (CRP upright). Do not use ".*" here — conflicts with J2 key.
            joint_pos=dict(DEFAULT_JOINT_POS),
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(ARM_JOINT_NAMES),
                effort_limit_sim=200.0,
                stiffness=800.0,
                damping=80.0,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=[GRIPPER_JOINT_NAME],
                effort_limit_sim=20.0,
                stiffness=200.0,
                damping=20.0,
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )


# Logical (LeRobot/dataset) ↔ PhysX joint degrees (identity).
# J2 CRP/URDF zero aligned in URDF via J2_Joint origin rpy Ry(+90°); do not re-add −90° here.
_ARM_JOINT_OFFSET_DEG = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


class DualArmSim:
    """Left/right articulated arms with LeRobot-style J1–J6 + ui50 gripper."""

    def __init__(self, scene_robots: dict) -> None:
        self.arms: dict[ArmSide, Articulation] = {}
        self.arm_joint_ids: dict[ArmSide, list[int]] = {}
        self.arm_joint_names: dict[ArmSide, list[str]] = {}
        self.gripper_joint_ids: dict[ArmSide, int] = {}
        self.body_ids: dict[ArmSide, dict[str, int]] = {}

        for side in ("left", "right"):
            rcfg = scene_robots[side]
            usd = resolve_path(rcfg["usd"])
            prim_path = f"/World/Robots/{side}_arm"
            cfg = make_arm_articulation_cfg(
                usd_path=usd,
                prim_path=prim_path,
                translation=rcfg["translation"],
                orientation=rcfg.get("orientation", [1.0, 0.0, 0.0, 0.0]),
            )
            self.arms[side] = Articulation(cfg=cfg)  # type: ignore[index]
            print(f"[arm] {side}: {usd} @ {rcfg['translation']} -> {prim_path}", flush=True)
            print(
                f"[arm] init J2={HOME_J2_DEG:.0f}° (CRP home/upright); "
                f"offset_deg={_ARM_JOINT_OFFSET_DEG.tolist()}",
                flush=True,
            )

    def resolve_arm_joints(self) -> None:
        """Call after ``sim.reset()`` when PhysX handles exist."""
        for side, arm in self.arms.items():
            ids, names = arm.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)
            if len(ids) != 6:
                raise RuntimeError(
                    f"{side} arm: expected 6 arm joints {ARM_JOINT_NAMES}, "
                    f"found {len(ids)}: {names}. All joints={arm.joint_names}"
                )
            self.arm_joint_ids[side] = list(ids)
            self.arm_joint_names[side] = list(names)
            print(f"[arm] {side} mapped {names} -> ids {ids}", flush=True)

            g_ids, g_names = arm.find_joints([GRIPPER_JOINT_NAME], preserve_order=True)
            if len(g_ids) != 1:
                raise RuntimeError(
                    f"{side} gripper: expected {GRIPPER_JOINT_NAME}, "
                    f"found {g_names}. All joints={arm.joint_names}"
                )
            self.gripper_joint_ids[side] = int(g_ids[0])
            print(f"[gripper] {side} {GRIPPER_JOINT_NAME} -> id {g_ids[0]}", flush=True)

            # Cache body indices for wrist-cam / frame sync (PhysX, not USD rest).
            self.body_ids[side] = {}
            for link in ("J1_Link", "J2_Link", "lowerarm_Link", "J6_Link", "base_link"):
                try:
                    bids, bnames = arm.find_bodies([link], preserve_order=True)
                except Exception:
                    continue
                if bids:
                    self.body_ids[side][link] = int(bids[0])
                    print(f"[arm] {side} body {link} -> id {bids[0]}", flush=True)

    def body_pose_w(self, side: ArmSide, link_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """PhysX link pose in world: ``(pos[3], quat_wxyz[4])`` after ``update()``."""
        arm = self.arms[side]
        body_map = self.body_ids.setdefault(side, {})
        if link_name not in body_map:
            bids, _ = arm.find_bodies([link_name], preserve_order=True)
            if not bids:
                raise RuntimeError(f"{side}: body '{link_name}' not found in {arm.body_names}")
            body_map[link_name] = int(bids[0])
        bid = body_map[link_name]
        pose = arm.data.body_link_pose_w[0, bid]
        return pose[:3].clone(), pose[3:7].clone()

    def tcp_pose_w(self, side: ArmSide) -> tuple[torch.Tensor, torch.Tensor]:
        """CRP TCP = J6 face center: ``T_world_J6 @ Transl(0,0,-0.0614)`` (same orientation)."""
        from isaaclab.utils.math import combine_frame_transforms

        from sim_common import J6_TO_TCP_M

        j6_pos, j6_quat = self.body_pose_w(side, "J6_Link")
        device = j6_pos.device
        t_j6_tcp = torch.tensor([J6_TO_TCP_M], dtype=torch.float32, device=device)
        q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
        t_w, q_w = combine_frame_transforms(
            j6_pos.unsqueeze(0),
            j6_quat.unsqueeze(0),
            t_j6_tcp,
            q_id,
        )
        return t_w[0], q_w[0]

    def crp_origin_pose_w(self, side: ArmSide) -> tuple[torch.Tensor, torch.Tensor]:
        """CRP 零点 = J1∩J2：``T_world_base_link @ Transl(0,0,0.1401)``（与 base 同向）。"""
        from isaaclab.utils.math import combine_frame_transforms

        from sim_common import BASE_LINK_TO_CRP_M

        base_pos, base_quat = self.body_pose_w(side, "base_link")
        device = base_pos.device
        t_off = torch.tensor([BASE_LINK_TO_CRP_M], dtype=torch.float32, device=device)
        q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
        t_w, q_w = combine_frame_transforms(
            base_pos.unsqueeze(0),
            base_quat.unsqueeze(0),
            t_off,
            q_id,
        )
        return t_w[0], q_w[0]

    def read_arm_joints_deg(self, side: ArmSide) -> np.ndarray:
        """Logical (LeRobot) joint degrees."""
        arm = self.arms[side]
        ids = self.arm_joint_ids[side]
        pos_rad = arm.data.joint_pos[0, ids].detach().cpu().numpy()
        sim_deg = np.rad2deg(pos_rad).astype(np.float64)
        return (sim_deg - _ARM_JOINT_OFFSET_DEG).astype(np.float32)

    def read_dual_joints_deg(self) -> dict[str, float]:
        """Keys ``left_j1.pos`` … ``right_j6.pos`` (degrees)."""
        out: dict[str, float] = {}
        for side in ("left", "right"):
            deg = self.read_arm_joints_deg(side)  # type: ignore[arg-type]
            for i, v in enumerate(deg, start=1):
                out[f"{side}_j{i}.pos"] = float(v)
        return out

    def _command_buffer(self, side: ArmSide) -> torch.Tensor:
        """Last commanded joint positions (falls back to measured state)."""
        arm = self.arms[side]
        tgt = getattr(arm.data, "joint_pos_target", None)
        if tgt is not None and tgt.numel() == arm.data.joint_pos.numel():
            return tgt.clone()
        return arm.data.joint_pos.clone()

    def set_arm_joints_deg(self, side: ArmSide, joints_deg: np.ndarray | list[float], *, write_state: bool = True) -> None:
        """Set J1–J6 from logical degrees (1:1 with PhysX; offset is identity)."""
        arm = self.arms[side]
        ids = self.arm_joint_ids[side]
        logical = np.asarray(joints_deg, dtype=np.float64).reshape(6)
        deg = logical + _ARM_JOINT_OFFSET_DEG
        pos = torch.tensor(np.deg2rad(deg), dtype=torch.float32, device=arm.data.joint_pos.device).unsqueeze(0)
        full = self._command_buffer(side)
        for k, jid in enumerate(ids):
            full[0, jid] = pos[0, k]
        arm.set_joint_position_target(full)
        if write_state:
            vel = torch.zeros_like(full)
            arm.write_joint_state_to_sim(full, vel)
        arm.write_data_to_sim()

    def set_gripper_ui50(self, side: ArmSide, ui50: float, *, write_state: bool = False) -> float:
        """Drive ``hand_narrow1_joint`` from ui50; other fingers follow mimic.

        Returns the applied ui50 (clamped to 0–255).
        """
        arm = self.arms[side]
        jid = self.gripper_joint_ids[side]
        ui = float(np.clip(ui50, 0.0, 255.0))
        rad = ui50_to_narrow1_rad(ui)
        full = self._command_buffer(side)
        full[0, jid] = rad
        arm.set_joint_position_target(full)
        if write_state:
            vel = torch.zeros_like(full)
            arm.write_joint_state_to_sim(full, vel)
        arm.write_data_to_sim()
        return ui

    def set_dual_grippers_ui50(
        self,
        left_ui50: float,
        right_ui50: float,
        *,
        write_state: bool = False,
    ) -> tuple[float, float]:
        left = self.set_gripper_ui50("left", left_ui50, write_state=write_state)
        right = self.set_gripper_ui50("right", right_ui50, write_state=write_state)
        return left, right

    def read_gripper_ui50(self, side: ArmSide) -> float:
        arm = self.arms[side]
        jid = self.gripper_joint_ids[side]
        rad = float(arm.data.joint_pos[0, jid].detach().cpu().item())
        return narrow1_rad_to_ui50(rad)

    def set_dual_joints_from_state18(self, state18: np.ndarray, *, write_state: bool = True) -> None:
        """state[0:6]=left°, state[6:12]=right°, state[12]=left_ui50, state[15]=right_ui50."""
        s = np.asarray(state18, dtype=np.float64).reshape(-1)
        self.set_arm_joints_deg("left", s[0:6], write_state=write_state)
        self.set_arm_joints_deg("right", s[6:12], write_state=write_state)
        if s.shape[0] >= 16:
            self.set_dual_grippers_ui50(float(s[12]), float(s[15]), write_state=write_state)

    @staticmethod
    def _clamp_delta(current: np.ndarray, target: np.ndarray, max_delta_deg: float | None) -> np.ndarray:
        tgt = np.asarray(target, dtype=np.float64).reshape(6)
        cur = np.asarray(current, dtype=np.float64).reshape(6)
        if max_delta_deg is None:
            return tgt
        delta = np.clip(tgt - cur, -float(max_delta_deg), float(max_delta_deg))
        return cur + delta

    def apply_action14(
        self,
        action14: np.ndarray | list[float],
        *,
        max_joint_delta_deg: float | None = 10.0,
        write_state: bool = False,
    ) -> dict[str, float]:
        """Apply 14-dim LeRobot action (12 joints° + left/right ui50).

        Returns applied joint targets + gripper commands for logging.
        """
        a = np.asarray(action14, dtype=np.float64).reshape(-1)
        if a.shape[0] < 14:
            raise ValueError(f"action dim {a.shape[0]} < 14")
        left_t = self._clamp_delta(self.read_arm_joints_deg("left"), a[0:6], max_joint_delta_deg)
        right_t = self._clamp_delta(self.read_arm_joints_deg("right"), a[6:12], max_joint_delta_deg)
        self.set_arm_joints_deg("left", left_t, write_state=write_state)
        self.set_arm_joints_deg("right", right_t, write_state=write_state)
        left_ui, right_ui = self.set_dual_grippers_ui50(float(a[12]), float(a[13]), write_state=write_state)
        return {
            **{f"left_j{i}.pos": float(left_t[i - 1]) for i in range(1, 7)},
            **{f"right_j{i}.pos": float(right_t[i - 1]) for i in range(1, 7)},
            "left_ui50": left_ui,
            "right_ui50": right_ui,
        }

    def hold_current_targets(self) -> None:
        """Re-apply current positions as PD targets (prevent drift)."""
        for side, arm in self.arms.items():
            arm.set_joint_position_target(arm.data.joint_pos.clone())
            arm.write_data_to_sim()

    def update(self, dt: float) -> None:
        for arm in self.arms.values():
            arm.update(dt)


def load_state18_from_dataset(
    dataset_root: Path,
    episode: int = 0,
    frame_index: int = 0,
) -> np.ndarray:
    """Read observation.state row from parquet (no video decode)."""
    import pyarrow.parquet as pq

    root = dataset_root.expanduser()
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["observation.state", "episode_index", "frame_index"])
        ep = table.column("episode_index").to_numpy()
        fi = table.column("frame_index").to_numpy()
        mask = (ep == episode) & (fi == frame_index)
        if mask.any():
            idx = int(np.flatnonzero(mask)[0])
            val = table.column("observation.state")[idx].as_py()
            return np.asarray(val, dtype=np.float32).reshape(-1)
    raise IndexError(f"No state for episode={episode} frame={frame_index} under {root}/data")
