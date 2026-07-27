#!/usr/bin/env python3
"""CRP 工位三路相机预览：场景 + top / left_wrist / right_wrist，保存 PNG（可选 OpenCV）。

注意：Isaac 下 OpenCV ``imshow`` 经常不弹窗/卡死。推荐 headless 存 PNG。

推荐用法::

    conda activate lerobot-arena
    export ACCEPT_EULA=Y PRIVACY_CONSENT=Y
    cd ~/IsaacLab
    ./isaaclab.sh -p ~/crp-workstation-sim/scripts/preview_cameras.py \\
        --headless --enable_cameras \\
        --save-dir ~/crp-workstation-sim/outputs/cam_preview

会写出 mosaic_*.png，并尝试用 xdg-open 打开。

外参：measurements/camera_extrinsics.yaml
场景：configs/scene_preview.yaml
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = ROOT / "configs" / "scene_preview.yaml"
DEFAULT_EXTRINSICS = ROOT / "measurements" / "camera_extrinsics.yaml"
DEFAULT_SAVE = ROOT / "outputs" / "cam_preview"

parser = argparse.ArgumentParser(description="Preview CRP top + wrist camera RGB feeds.")
parser.add_argument("--config", type=str, default=str(DEFAULT_SCENE), help="Scene layout YAML.")
parser.add_argument(
    "--extrinsics",
    type=str,
    default=str(DEFAULT_EXTRINSICS),
    help="Camera extrinsics YAML.",
)
parser.add_argument("--steps", type=int, default=0, help="Exit after N sim steps (0 = until closed / one-shot).")
parser.add_argument(
    "--save-dir",
    type=str,
    default=str(DEFAULT_SAVE),
    help="Directory to save RGB / mosaic PNGs (default: outputs/cam_preview). Empty string disables.",
)
parser.add_argument(
    "--save-every",
    type=int,
    default=0,
    help="Save every N steps (0 = only first valid frame).",
)
parser.add_argument("--display-height", type=int, default=360, help="Mosaic row height in px.")
parser.add_argument(
    "--opencv",
    action="store_true",
    help="Try OpenCV imshow (often fails under Isaac even in --headless; PNG + --open-png is preferred).",
)
parser.add_argument(
    "--open-png",
    action="store_true",
    default=True,
    help="After first save, open mosaic PNG with xdg-open/eog (default: True).",
)
parser.add_argument(
    "--no-open-png",
    action="store_true",
    help="Do not auto-open the saved mosaic.",
)
parser.add_argument("--warmup", type=int, default=30, help="Warm-up sim steps before reading RGB.")
parser.add_argument(
    "--ready-timeout",
    type=int,
    default=120,
    help="Abort if no RGB after this many post-warmup steps.",
)
parser.add_argument(
    "--fabric",
    action="store_true",
    help="Enable Fabric (Stage axes often stuck at rest). Default: off so USD follows PhysX.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# RGB sensors require RTX cameras
args_cli.enable_cameras = True
if args_cli.no_open_png:
    args_cli.open_png = False
# Headless without OpenCV: default to a finite capture so the process exits
if args_cli.headless and not args_cli.opencv and args_cli.steps <= 0:
    args_cli.steps = 30
    print(f"[INFO] headless capture: defaulting --steps to {args_cli.steps}", flush=True)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch
import yaml

import isaaclab.sim as sim_utils
import isaacsim.core.utils.prims as prim_utils
from isaaclab.sensors.camera import Camera, CameraCfg
from isaaclab.utils.math import matrix_from_euler, quat_from_matrix
from pxr import Usd

from sim_robot import DualArmSim
from sim_common import (
    create_cameras as create_cameras_shared,
    create_link_frame_markers,
    debug_compare_j6_usd_vs_physx,
    enable_physx_usd_writeback,
    make_simulation_cfg,
    sync_wrist_cameras_from_arms,
    update_link_frame_markers,
)


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve(path_str: str) -> str:
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    return str(p.resolve())


def _spawn_usd(
    prim_path: str,
    usd_path: str,
    translation: list[float],
    orientation: list[float],
    *,
    rigid_props: sim_utils.RigidBodyPropertiesCfg | None = None,
) -> None:
    cfg = sim_utils.UsdFileCfg(usd_path=usd_path, rigid_props=rigid_props)
    cfg.func(
        prim_path,
        cfg,
        translation=tuple(translation),
        orientation=tuple(orientation),
    )


def _rpy_deg_to_quat_wxyz(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """Convert Property Orient XYZ (degrees) to quaternion (w, x, y, z).

    Matches Isaac / Omniverse Property → Transform → Orient, which uses **intrinsic
    XYZ** (``R = Rx · Ry · Rz``). YAML ``roll/pitch/yaw`` are thus 1:1 with
    Property X/Y/Z when ``convention: opengl``.

    Note: Isaac Lab's ``quat_from_euler_xyz`` is *extrinsic* XYZ and must not be
    used here — it would desync Property numbers from the spawned prim.
    """
    angles = torch.tensor(
        [[math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)]],
        dtype=torch.float32,
    )
    q = quat_from_matrix(matrix_from_euler(angles, "XYZ"))[0]
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def _find_child_prim_path(root_path: str, link_name: str) -> str | None:
    """Return full path of the first prim named ``link_name`` under ``root_path``."""
    stage = prim_utils.get_current_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        return None
    for prim in Usd.PrimRange(root):
        if prim.GetName() == link_name:
            return str(prim.GetPath())
    return None


def design_scene(cfg: dict) -> None:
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

    # table_center frame for top camera parent
    prim_utils.create_prim(
        "/World/Workstation/table_center",
        "Xform",
        translation=(float(tx), float(ty), float(tz)),
    )

    # Arms are spawned by DualArmSim (Articulation) so init J2=90° home applies.
    # props: kinematic so they stay put while adjusting cameras
    prop_rigid = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)
    for name, pcfg in cfg["props"].items():
        usd = _resolve(pcfg["usd"])
        _spawn_usd(
            f"/World/Props/{name}",
            usd,
            pcfg["translation"],
            pcfg.get("orientation", [1.0, 0.0, 0.0, 0.0]),
            rigid_props=prop_rigid,
        )
        print(f"[scene] prop {name}: {usd} @ {pcfg['translation']}", flush=True)


def _cam_entry_pose(entry: dict) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    pos = (float(entry["x"]), float(entry["y"]), float(entry["z"]))
    quat = _rpy_deg_to_quat_wxyz(float(entry.get("roll", 0.0)), float(entry.get("pitch", 0.0)), float(entry.get("yaw", 0.0)))
    return pos, quat


def _spawn_cfg_from_entry(entry: dict, *, default_focal: float, default_clip: tuple[float, float]) -> sim_utils.PinholeCameraCfg:
    """Build pinhole spawn cfg from YAML (intrinsic_matrix preferred)."""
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


def create_cameras(extrinsics: dict) -> dict[str, Camera]:
    cameras: dict[str, Camera] = {}

    # --- top (parent: world = right_base, or table_center) ---
    top = extrinsics["top"]
    top_parent = str(top.get("parent") or "world")
    if top_parent in ("world", "right_base"):
        top_prim_path = "/World/top_cam"
    elif top_parent == "table_center":
        top_prim_path = "/World/Workstation/table_center/top_cam"
    else:
        print(
            f"[warn] top.parent={top_parent!r}; attaching under /World/top_cam (right_base)",
            flush=True,
        )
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
    )
    cameras["top"] = Camera(cfg=top_cfg)
    print(
        f"[cam] top -> {top_cfg.prim_path} parent={top_parent} pos={top_pos} "
        f"rpy=({top.get('roll')},{top.get('pitch')},{top.get('yaw')}) "
        f"convention={top_convention} {top_w}x{top_h} "
        f"intrinsic={'yes' if top.get('intrinsic_matrix') else 'no'}",
        flush=True,
    )

    # --- wrists (parent: J6_Link; YAML = T_J6_to_TCP @ T_cam_gl_to_TCP) ---
    for side, key in (("left", "left_wrist"), ("right", "right_wrist")):
        entry = extrinsics[key]
        link_name = entry.get("parent", "J6_Link")
        flange_path = _find_child_prim_path(f"/World/Robots/{side}_arm", link_name)
        if flange_path is None:
            raise RuntimeError(
                f"Could not find prim named '{link_name}' under /World/Robots/{side}_arm. "
                "Check USD/URDF contains J6_Link (wrist cams parent there)."
            )
        pos, quat = _cam_entry_pose(entry)
        prim_path = f"{flange_path}/{key}_cam"
        w = int(entry.get("width", 848))
        h = int(entry.get("height", 480))
        spawn = _spawn_cfg_from_entry(entry, default_focal=18.0, default_clip=(0.02, 5.0))
        wrist_convention = str(entry.get("convention", "opengl"))
        cfg = CameraCfg(
            prim_path=prim_path,
            update_period=0.0,
            height=h,
            width=w,
            data_types=["rgb"],
            spawn=spawn,
            offset=CameraCfg.OffsetCfg(pos=pos, rot=quat, convention=wrist_convention),
        )
        cameras[key] = Camera(cfg=cfg)
        print(
            f"[cam] {key} -> {prim_path} pos={pos} "
            f"rpy=({entry.get('roll')},{entry.get('pitch')},{entry.get('yaw')}) "
            f"convention={wrist_convention} intrinsic={'yes' if entry.get('intrinsic_matrix') else 'no'}",
            flush=True,
        )

    return cameras


def _rgb_to_bgr_uint8(rgb: torch.Tensor) -> np.ndarray:
    """Convert Camera RGB tensor (H,W,3|4) to OpenCV BGR uint8."""
    img = rgb.detach().cpu().numpy()
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255.0).clip(0, 255)
        img = img.astype(np.uint8)
    if img.shape[-1] == 4:
        img = img[..., :3]
    # RGB -> BGR
    return img[..., ::-1].copy()


def _resize_h(img_bgr: np.ndarray, height: int) -> np.ndarray:
    import cv2

    h, w = img_bgr.shape[:2]
    if h == height:
        return img_bgr
    new_w = max(1, int(round(w * (height / h))))
    return cv2.resize(img_bgr, (new_w, height), interpolation=cv2.INTER_AREA)


def _label(img_bgr: np.ndarray, text: str) -> np.ndarray:
    import cv2

    out = img_bgr.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 12 * len(text) + 16), 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _make_mosaic(frames: dict[str, np.ndarray], display_height: int) -> np.ndarray:
    import cv2

    order = ["top", "left_wrist", "right_wrist"]
    panels = []
    for name in order:
        if name not in frames:
            continue
        panel = _label(_resize_h(frames[name], display_height), name)
        panels.append(panel)
    if not panels:
        return np.zeros((display_height, display_height, 3), dtype=np.uint8)
    return np.hstack(panels)


def _maybe_save(save_dir: Path, step: int, frames: dict[str, np.ndarray], mosaic: np.ndarray) -> Path:
    import cv2

    save_dir.mkdir(parents=True, exist_ok=True)
    for name, img in frames.items():
        cv2.imwrite(str(save_dir / f"{name}_{step:06d}.png"), img)
    mosaic_path = save_dir / f"mosaic_{step:06d}.png"
    cv2.imwrite(str(mosaic_path), mosaic)
    print(f"[cam] saved frames -> {save_dir} (step={step})", flush=True)
    return mosaic_path


def _try_open_png(path: Path) -> None:
    import shutil
    import subprocess

    for cmd in (
        ["xdg-open", str(path)],
        ["eog", str(path)],
        ["gimp", str(path)],
    ):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[INFO] Opened {path} via {cmd[0]}", flush=True)
            return
        except OSError as exc:
            print(f"[warn] failed to open with {cmd[0]}: {exc}", flush=True)
    print(f"[INFO] Please open manually: {path}", flush=True)


def _read_frames(cameras: dict[str, Camera]) -> tuple[dict[str, np.ndarray], str | None]:
    """Return frames dict and error reason if not ready."""
    frames: dict[str, np.ndarray] = {}
    for name, cam_sensor in cameras.items():
        if not getattr(cam_sensor, "_is_initialized", False):
            return {}, f"{name}: camera not initialized (check --enable_cameras)"
        out = cam_sensor.data.output
        rgb = out.get("rgb") if out is not None else None
        if rgb is None:
            keys = list(out.keys()) if out is not None else []
            return {}, f"{name}: no 'rgb' in output keys={keys}"
        if rgb.numel() == 0:
            return {}, f"{name}: rgb empty tensor shape={tuple(rgb.shape)}"
        frames[name] = _rgb_to_bgr_uint8(rgb[0])
    return frames, None


def main() -> None:
    scene_cfg = _load_yaml(Path(args_cli.config))
    extrinsics = _load_yaml(Path(args_cli.extrinsics))

    enable_physx_usd_writeback()
    sim = sim_utils.SimulationContext(
        make_simulation_cfg(dt=1.0 / 60.0, device=args_cli.device, use_fabric=bool(args_cli.fabric))
    )
    print(
        f"[INFO] render_mode={sim.render_mode.name} has_gui={sim.has_gui()} "
        f"has_rtx_sensors={sim.has_rtx_sensors()}",
        flush=True,
    )
    cam = scene_cfg.get("camera", {})
    sim.set_camera_view(cam.get("eye", [1.3, 0.9, 0.95]), cam.get("target", [0.45, 0.0, 0.42]))

    design_scene(scene_cfg)
    dual = DualArmSim(scene_cfg["robots"])
    cameras = create_cameras_shared(extrinsics)
    link_frames = create_link_frame_markers(scale=0.12)
    sim.reset()
    dual.resolve_arm_joints()
    print("[INFO] Arms at Articulation init (J2=90° CRP home).", flush=True)

    # Ensure sensors initialize after play
    for cam_sensor in cameras.values():
        try:
            cam_sensor.reset()
        except RuntimeError as exc:
            print(f"[warn] camera.reset skipped: {exc}", flush=True)

    warmup = max(1, int(args_cli.warmup))
    print(f"[INFO] Warming up {warmup} steps for camera RGB...", flush=True)
    dt = sim.get_physics_dt()
    for i in range(warmup):
        dual.hold_current_targets()
        sim.step()
        dual.update(dt)
        sync_wrist_cameras_from_arms(dual, cameras)
        update_link_frame_markers(dual, link_frames)
        for cam_sensor in cameras.values():
            cam_sensor.update(dt=dt, force_recompute=True)
        if (i + 1) % 10 == 0:
            frames, err = _read_frames(cameras)
            print(f"[warm] step={i+1} ready={err is None}" + (f" ({err})" if err else ""), flush=True)

    debug_compare_j6_usd_vs_physx(dual)

    isaac_gui = bool(sim.has_gui())
    use_cv = bool(args_cli.opencv) and (not isaac_gui)
    if args_cli.opencv and isaac_gui:
        print("[warn] --opencv ignored with Isaac GUI (causes hang).", flush=True)
    if use_cv:
        try:
            import cv2

            # Prefer X11 backend; GLFW/QT under Isaac often won't show a window.
            cv2.namedWindow("CRP cameras (top | left_wrist | right_wrist)", cv2.WINDOW_NORMAL)
            print(f"[INFO] OpenCV display requested (DISPLAY={os.environ.get('DISPLAY')!r}).", flush=True)
        except Exception as exc:
            print(f"[warn] OpenCV window init failed ({exc}); falling back to PNG only.", flush=True)
            use_cv = False

    save_dir: Path | None = None
    if args_cli.save_dir:
        save_dir = Path(args_cli.save_dir).expanduser()
        if not save_dir.is_absolute():
            save_dir = ROOT / save_dir

    if save_dir is None and not use_cv:
        save_dir = DEFAULT_SAVE
        print(f"[INFO] No display requested; defaulting --save-dir to {save_dir}", flush=True)

    print("[INFO] Edit measurements/camera_extrinsics.yaml then re-run to retune poses.", flush=True)
    if save_dir is not None:
        print(f"[INFO] Saving mosaics under {save_dir}", flush=True)
    if use_cv:
        print("[INFO] OpenCV: if no window appears, rely on saved PNG (--open-png).", flush=True)

    steps = 0
    max_steps = args_cli.steps if args_cli.steps > 0 else None
    saved_once = False
    opened_png = False
    ready_timeout = max(1, int(args_cli.ready_timeout))

    while simulation_app.is_running():
        dual.hold_current_targets()
        sim.step()
        dual.update(sim.get_physics_dt())
        sync_wrist_cameras_from_arms(dual, cameras)
        update_link_frame_markers(dual, link_frames)
        for cam_sensor in cameras.values():
            cam_sensor.update(dt=sim.get_physics_dt(), force_recompute=True)

        frames, err = _read_frames(cameras)
        if err is not None:
            if steps % 30 == 0:
                print(f"[wait] RGB not ready (step={steps}): {err}", flush=True)
            if steps >= ready_timeout:
                raise RuntimeError(f"No camera RGB after {ready_timeout} steps. Last: {err}")
        else:
            mosaic = _make_mosaic(frames, args_cli.display_height)
            if use_cv:
                import cv2

                cv2.imshow("CRP cameras (top | left_wrist | right_wrist)", mosaic)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("[INFO] Quit requested.", flush=True)
                    break

            if save_dir is not None:
                should_save = False
                if args_cli.save_every > 0 and steps % args_cli.save_every == 0:
                    should_save = True
                elif args_cli.save_every <= 0 and not saved_once:
                    should_save = True
                if should_save:
                    mosaic_path = _maybe_save(save_dir, steps, frames, mosaic)
                    saved_once = True
                    if args_cli.open_png and not opened_png:
                        _try_open_png(mosaic_path)
                        opened_png = True
                    if args_cli.headless and not use_cv and args_cli.save_every <= 0:
                        print("[INFO] Saved first frame; exiting.", flush=True)
                        break

        steps += 1
        if max_steps is not None and steps >= max_steps:
            if not saved_once:
                raise RuntimeError(
                    f"Finished {max_steps} steps without a valid RGB frame. "
                    "Check --enable_cameras and camera prim paths."
                )
            print(f"[INFO] Reached --steps {max_steps}, exiting.", flush=True)
            break

    if use_cv:
        import cv2

        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()

