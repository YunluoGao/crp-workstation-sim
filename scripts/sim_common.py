#!/usr/bin/env python3
"""CRP sim helpers shared by phase1+ scripts (scene, cameras, math)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import yaml

import isaaclab.sim as sim_utils
import isaacsim.core.utils.prims as prim_utils
from isaaclab.sensors.camera import Camera, CameraCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils.math import combine_frame_transforms, matrix_from_euler, quat_from_matrix
from pxr import Usd, UsdPhysics

if TYPE_CHECKING:
    from sim_robot import DualArmSim

ROOT = Path(__file__).resolve().parents[1]

# Wrist cam local offsets (parent link frame) kept so we can re-apply after PhysX steps.
# Fabric keeps USD link Xforms at asset rest (J2=0); mesh follows PhysX. Cameras parented
# under links therefore stay at rest unless we set world poses from articulation buffers.
_WRIST_CAM_OFFSETS: dict[str, dict] = {}

# CRP TCP = J6 末端面圆心，与 J6_Link 轴向同向；相对 J6 原点沿其 Z 平移。
J6_TO_TCP_M = (0.0, 0.0, -0.0614)
# CRP 运动学原点 / 零点：J1∩J2，相对 URDF base_link。
BASE_LINK_TO_CRP_M = (0.0, 0.0, 0.1401)

# URDF naming quirk: J3 uses lowercase ``joint``
ARM_JOINT_NAMES: tuple[str, ...] = (
    "J1_Joint",
    "J2_Joint",
    "J3_joint",
    "J4_Joint",
    "J5_Joint",
    "J6_Joint",
)


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path_str: str) -> str:
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    return str(p.resolve())


def rpy_deg_to_quat_wxyz(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """Property Orient XYZ (intrinsic XYZ) → quaternion wxyz."""
    angles = torch.tensor(
        [[math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)]],
        dtype=torch.float32,
    )
    q = quat_from_matrix(matrix_from_euler(angles, "XYZ"))[0]
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def make_simulation_cfg(
    *,
    dt: float = 1.0 / 60.0,
    device: str = "cuda:0",
    use_fabric: bool = False,
) -> sim_utils.SimulationCfg:
    """Build SimulationCfg.

    Default ``use_fabric=False`` so PhysX writes link poses back to USD. With Fabric
    on, mesh can look correct while Stage 坐标轴 / child cams stay at asset rest (J2=0).
    Pass ``use_fabric=True`` only if you need max GPU throughput and do not care about
    USD gizmos (wrist cams are still synced via ``sync_wrist_cameras_from_arms``).
    """
    print(
        f"[sim] SimulationCfg dt={dt} device={device} use_fabric={use_fabric} "
        f"({'USD sync ON — axes follow arm' if not use_fabric else 'Fabric ON — USD axes may stick at rest'})",
        flush=True,
    )
    return sim_utils.SimulationCfg(dt=dt, device=device, use_fabric=use_fabric)


def enable_physx_usd_writeback() -> None:
    """Extra carb flags so PhysX pushes transforms to USD when possible."""
    try:
        import carb

        settings = carb.settings.get_settings()
        for key, val in (
            ("/physics/updateToUsd", True),
            ("/physics/updateParticlesToUsd", True),
            ("/physics/updateVelocitiesToUsd", True),
            ("/physics/updateForceSensorsToUsd", True),
            ("/persistent/physics/updateToUsd", True),
        ):
            try:
                settings.set(key, val)
            except Exception:
                try:
                    settings.set_bool(key, bool(val))
                except Exception:
                    pass
        print("[sim] physics updateToUsd flags requested", flush=True)
    except Exception as exc:
        print(f"[warn] enable_physx_usd_writeback: {exc}", flush=True)


def find_child_prim_path(root_path: str, link_name: str) -> str | None:
    """Prefer the rigid-body link prim over visual-only duplicates of the same name."""
    stage = prim_utils.get_current_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        return None
    fallback: str | None = None
    for prim in Usd.PrimRange(root):
        if prim.GetName() != link_name:
            continue
        path = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return path
        if fallback is None:
            fallback = path
    return fallback


def spawn_usd(
    prim_path: str,
    usd_path: str,
    translation: list[float],
    orientation: list[float],
    *,
    rigid_props: sim_utils.RigidBodyPropertiesCfg | None = None,
) -> None:
    cfg = sim_utils.UsdFileCfg(usd_path=usd_path, rigid_props=rigid_props)
    cfg.func(prim_path, cfg, translation=tuple(translation), orientation=tuple(orientation))


def design_static_scene(cfg: dict) -> None:
    """Floor, light, table, table_center, kinematic props (no arms)."""
    table = cfg["table"]
    tcx, tcy, _ = table["center"]

    floor_cfg = sim_utils.CuboidCfg(
        size=(4.0, 4.0, 0.02),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.35, 0.38)),
    )
    floor_cfg.func("/World/Floor", floor_cfg, translation=(tcx, tcy, -0.01))

    light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.85, 0.85, 0.85))
    light_cfg.func("/World/Light", light_cfg)

    tx, ty, tz = table["center"]
    sx, sy, sz = table["size"]
    table_cfg = sim_utils.CuboidCfg(
        size=(sx, sy, sz),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.07, 0.07, 0.072)),
    )
    table_cfg.func("/World/Workstation/Table", table_cfg, translation=(tx, ty, tz))

    prim_utils.create_prim(
        "/World/Workstation/table_center",
        "Xform",
        translation=(float(tx), float(ty), float(tz)),
    )

    prop_rigid = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)
    for name, pcfg in cfg.get("props", {}).items():
        usd = resolve_path(pcfg["usd"])
        spawn_usd(
            f"/World/Props/{name}",
            usd,
            pcfg["translation"],
            pcfg.get("orientation", [1.0, 0.0, 0.0, 0.0]),
            rigid_props=prop_rigid,
        )
        print(f"[scene] prop {name}: {usd} @ {pcfg['translation']}", flush=True)


def _cam_entry_pose(entry: dict) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    pos = (float(entry["x"]), float(entry["y"]), float(entry["z"]))
    quat = rpy_deg_to_quat_wxyz(
        float(entry.get("roll", 0.0)),
        float(entry.get("pitch", 0.0)),
        float(entry.get("yaw", 0.0)),
    )
    return pos, quat


def _spawn_cfg_from_entry(
    entry: dict, *, default_focal: float, default_clip: tuple[float, float]
) -> sim_utils.PinholeCameraCfg:
    width = int(entry.get("width", 640))
    height = int(entry.get("height", 480))
    clip = entry.get("clipping_range", list(default_clip))
    clipping_range = (float(clip[0]), float(clip[1]))
    mat = entry.get("intrinsic_matrix")
    if mat is not None:
        if len(mat) != 9:
            raise ValueError(f"intrinsic_matrix must have 9 elements, got {len(mat)}")
        return sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=[float(v) for v in mat],
            width=width,
            height=height,
            clipping_range=clipping_range,
            focus_distance=400.0,
        )
    return sim_utils.PinholeCameraCfg(
        focal_length=float(entry.get("focal_length", default_focal)),
        focus_distance=400.0,
        horizontal_aperture=20.955,
        clipping_range=clipping_range,
    )


def _j6_cam_offset_to_tcp(
    pos: tuple[float, float, float],
    quat_wxyz: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """YAML stores ``T_cam_to_J6 = T_J6_to_TCP @ T_cam_to_TCP`` → recover ``T_cam_to_TCP``.

    ``inv(Transl(0,0,-0.0614)) @ T_J6_cam`` → same R, t' = t + (0,0,+0.0614).
    """
    dx, dy, dz = J6_TO_TCP_M
    # inv translation
    return (pos[0] - dx, pos[1] - dy, pos[2] - dz), quat_wxyz


def create_cameras(extrinsics: dict) -> dict[str, Camera]:
    """Spawn top (world) + wrist cams under ``/World/Cameras``.

    Wrist cams are driven each step from **TCP** PhysX pose
    (``T_world_TCP @ T_cam_to_TCP``). YAML ``parent: J6_Link`` offsets are converted
    to TCP-relative using ``T_J6_to_TCP = Transl(0,0,-0.0614)``.
    """
    global _WRIST_CAM_OFFSETS
    _WRIST_CAM_OFFSETS = {}
    cameras: dict[str, Camera] = {}

    top = extrinsics["top"]
    top_parent = str(top.get("parent") or "world")
    if top_parent in ("world", "right_base"):
        top_prim_path = "/World/top_cam"
    elif top_parent == "table_center":
        top_prim_path = "/World/Workstation/table_center/top_cam"
    else:
        top_prim_path = "/World/top_cam"
    top_pos, top_quat = _cam_entry_pose(top)
    top_w = int(top.get("width", 640))
    top_h = int(top.get("height", 480))
    top_spawn = _spawn_cfg_from_entry(top, default_focal=0.6286, default_clip=(0.1, 10.0))
    top_convention = str(top.get("convention", "opengl"))
    top_cfg = CameraCfg(
        prim_path=top_prim_path,
        update_period=0.0,
        height=top_h,
        width=top_w,
        data_types=["rgb"],
        spawn=top_spawn,
        offset=CameraCfg.OffsetCfg(pos=top_pos, rot=top_quat, convention=top_convention),
        update_latest_camera_pose=True,
    )
    cameras["top"] = Camera(cfg=top_cfg)
    print(f"[cam] top -> {top_cfg.prim_path} parent={top_parent}", flush=True)

    prim_utils.create_prim("/World/Cameras", "Xform")
    for side, key in (("left", "left_wrist"), ("right", "right_wrist")):
        entry = extrinsics[key]
        parent = str(entry.get("parent", "J6_Link"))
        pos, quat = _cam_entry_pose(entry)
        convention = str(entry.get("convention", "opengl"))
        # Convert J6-relative YAML → TCP-relative mount.
        if parent in ("J6_Link", "J6", "j6"):
            pos_tcp, quat_tcp = _j6_cam_offset_to_tcp(pos, quat)
            src = "J6_Link→TCP"
        elif parent.upper() == "TCP":
            pos_tcp, quat_tcp = pos, quat
            src = "TCP"
        else:
            print(f"[warn] {key} parent={parent!r}; treating offset as TCP-relative", flush=True)
            pos_tcp, quat_tcp = pos, quat
            src = parent

        prim_path = f"/World/Cameras/{key}_cam"
        w = int(entry.get("width", 848))
        h = int(entry.get("height", 480))
        spawn = _spawn_cfg_from_entry(entry, default_focal=18.0, default_clip=(0.02, 5.0))
        cfg = CameraCfg(
            prim_path=prim_path,
            update_period=0.0,
            height=h,
            width=w,
            data_types=["rgb"],
            spawn=spawn,
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="opengl"),
            update_latest_camera_pose=True,
        )
        cameras[key] = Camera(cfg=cfg)
        _WRIST_CAM_OFFSETS[key] = {
            "side": side,
            "frame": "TCP",
            "pos": pos_tcp,
            "quat": quat_tcp,
            "convention": convention,
        }
        print(
            f"[cam] {key} -> {prim_path} (sync from {side} TCP; yaml {src}; "
            f"T_cam_to_TCP xyz={pos_tcp})",
            flush=True,
        )

    return cameras


def sync_wrist_cameras_from_arms(dual: DualArmSim, cameras: dict[str, Camera]) -> None:
    """Place wrist cameras at ``T_world_TCP @ T_cam_to_TCP``."""
    if not _WRIST_CAM_OFFSETS:
        return
    for key, meta in _WRIST_CAM_OFFSETS.items():
        cam = cameras.get(key)
        if cam is None:
            continue
        side = meta["side"]
        try:
            tcp_pos, tcp_quat = dual.tcp_pose_w(side)  # type: ignore[arg-type]
        except Exception as exc:
            print(f"[warn] tcp_pose_w {side}: {exc}", flush=True)
            continue
        device = tcp_pos.device
        off_pos = torch.tensor([meta["pos"]], dtype=torch.float32, device=device)
        off_quat = torch.tensor([meta["quat"]], dtype=torch.float32, device=device)
        t_w, q_w = combine_frame_transforms(
            tcp_pos.unsqueeze(0),
            tcp_quat.unsqueeze(0),
            off_pos,
            off_quat,
        )
        cam.set_world_poses(
            positions=t_w,
            orientations=q_w,
            convention=str(meta["convention"]),
        )


def create_link_frame_markers(*, scale: float = 0.1):
    """RGB triads: left/right TCP + left/right CRP zero (J1∩J2)."""
    from isaaclab.markers import VisualizationMarkers
    from isaaclab.markers.config import FRAME_MARKER_CFG

    frame_usd = FRAME_MARKER_CFG.markers["frame"].usd_path
    cfg = VisualizationMarkersCfg(
        prim_path="/World/Debug/ArmFrames",
        markers={
            "frame": sim_utils.UsdFileCfg(
                usd_path=frame_usd,
                scale=(scale, scale, scale),
            )
        },
    )
    markers = VisualizationMarkers(cfg)
    print(
        f"[sim] arm frame markers @ {cfg.prim_path} "
        f"(TCP=J6+{J6_TO_TCP_M}; CRP零点=base_link+{BASE_LINK_TO_CRP_M}) scale={scale}",
        flush=True,
    )
    return markers


def update_link_frame_markers(dual: DualArmSim, markers) -> None:
    """Update triads: [L_TCP, R_TCP, L_CRP零点, R_CRP零点]."""
    translations: list[torch.Tensor] = []
    orientations: list[torch.Tensor] = []
    for side in ("left", "right"):
        try:
            pos, quat = dual.tcp_pose_w(side)  # type: ignore[arg-type]
            translations.append(pos)
            orientations.append(quat)
        except Exception as exc:
            print(f"[warn] tcp_pose_w {side}: {exc}", flush=True)
    for side in ("left", "right"):
        try:
            pos, quat = dual.crp_origin_pose_w(side)  # type: ignore[arg-type]
            translations.append(pos)
            orientations.append(quat)
        except Exception as exc:
            print(f"[warn] crp_origin_pose_w {side}: {exc}", flush=True)
    if not translations:
        return
    markers.visualize(
        translations=torch.stack(translations, dim=0),
        orientations=torch.stack(orientations, dim=0),
    )


def debug_compare_j6_usd_vs_physx(dual: DualArmSim) -> None:
    """One-shot log: J6 / TCP / CRP零点 PhysX vs USD J6."""
    from pxr import UsdGeom

    stage = prim_utils.get_current_stage()
    for side in ("left", "right"):
        try:
            pos_j6, _ = dual.body_pose_w(side, "J6_Link")  # type: ignore[arg-type]
            pos_tcp, _ = dual.tcp_pose_w(side)  # type: ignore[arg-type]
            pos_crp, _ = dual.crp_origin_pose_w(side)  # type: ignore[arg-type]
        except Exception as exc:
            print(f"[debug] {side}: {exc}", flush=True)
            continue
        usd_path = find_child_prim_path(f"/World/Robots/{side}_arm", "J6_Link")
        usd_t = None
        if usd_path:
            prim = stage.GetPrimAtPath(usd_path)
            xf = UsdGeom.Xformable(prim)
            m = xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            usd_t = (float(m[3][0]), float(m[3][1]), float(m[3][2]))
        pj = pos_j6.detach().cpu().numpy()
        pt = pos_tcp.detach().cpu().numpy()
        pc = pos_crp.detach().cpu().numpy()
        print(
            f"[debug] {side} J6=({pj[0]:.3f},{pj[1]:.3f},{pj[2]:.3f}) "
            f"TCP=({pt[0]:.3f},{pt[1]:.3f},{pt[2]:.3f}) "
            f"CRP零点(J1∩J2)=({pc[0]:.3f},{pc[1]:.3f},{pc[2]:.3f}) "
            f"USD J6={usd_t}",
            flush=True,
        )


def rgb_to_hwc_uint8(rgb: torch.Tensor) -> np.ndarray:
    """Camera rgb tensor (H,W,3|4) → HWC uint8 RGB."""
    img = rgb.detach().cpu().numpy()
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255.0).clip(0, 255)
        img = img.astype(np.uint8)
    if img.shape[-1] == 4:
        img = img[..., :3]
    return img


def rgb_to_bgr_uint8(rgb: torch.Tensor) -> np.ndarray:
    return rgb_to_hwc_uint8(rgb)[..., ::-1].copy()
