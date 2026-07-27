#!/usr/bin/env python3
"""Phase 1：Articulation 双臂 + 三路相机 → 拼 LeRobot observation（不跑 ACT）。

验证：
  - 双臂以 Articulation 加载，可读写 J1–J6
  - 相机出 RGB
  - ``observation.state`` (18) + 三图分辨率与训练一致

用法::

    conda activate lerobot-arena
    export ACCEPT_EULA=Y PRIVACY_CONSENT=Y
    cd ~/IsaacLab
    ./isaaclab.sh -p ~/crp-workstation-sim/scripts/run_phase1_obs.py \\
        --headless --enable_cameras \\
        --from-dataset --episode 0 \\
        --save-dir ~/crp-workstation-sim/outputs/phase1_obs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

DEFAULT_SCENE = ROOT / "configs" / "scene_preview.yaml"
DEFAULT_EXTRINSICS = ROOT / "measurements" / "camera_extrinsics.yaml"
DEFAULT_SAVE = ROOT / "outputs" / "phase1_obs"
DEFAULT_DATASET = Path("~/.cache/huggingface/lerobot/user/20260707_left_fixed_gyl").expanduser()

parser = argparse.ArgumentParser(description="Phase 1: dual-arm Articulation + cameras → LeRobot obs.")
parser.add_argument("--config", type=str, default=str(DEFAULT_SCENE))
parser.add_argument("--extrinsics", type=str, default=str(DEFAULT_EXTRINSICS))
parser.add_argument("--save-dir", type=str, default=str(DEFAULT_SAVE))
parser.add_argument("--warmup", type=int, default=40)
parser.add_argument("--hold-steps", type=int, default=30, help="Steps after warmup holding pose / reading obs.")
parser.add_argument(
    "--view-hold-steps",
    type=int,
    default=-1,
    help="After saving obs, keep holding dataset/home pose this many steps for GUI inspection. "
    "-1 = auto (100000 with GUI, 0 headless). 0 = exit right after save. Close window or Ctrl+C to stop early.",
)
parser.add_argument("--from-dataset", action="store_true", help="Init joints from dataset observation.state.")
parser.add_argument("--dataset-root", type=str, default=str(DEFAULT_DATASET))
parser.add_argument("--episode", type=int, default=0)
parser.add_argument("--frame-index", type=int, default=0)
parser.add_argument(
    "--fabric",
    action="store_true",
    help="Enable Fabric (faster GPU, but Stage 坐标轴 often stuck at USD rest / J2=0). Default: off.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np

import isaaclab.sim as sim_utils
from sim_common import (
    create_cameras,
    create_link_frame_markers,
    debug_compare_j6_usd_vs_physx,
    design_static_scene,
    enable_physx_usd_writeback,
    load_yaml,
    make_simulation_cfg,
    rgb_to_bgr_uint8,
    sync_wrist_cameras_from_arms,
    update_link_frame_markers,
)
from sim_obs import GripperSoftState, build_observation, summarize_obs
from sim_robot import DualArmSim, load_state18_from_dataset


def _save_obs(save_dir: Path, step: int, obs: dict[str, np.ndarray]) -> Path:
    import cv2

    save_dir.mkdir(parents=True, exist_ok=True)
    np.save(save_dir / f"state_{step:06d}.npy", obs["observation.state"])
    meta = {
        "step": step,
        "state": obs["observation.state"].tolist(),
        "images": {
            k: list(obs[k].shape)
            for k in (
                "observation.images.top",
                "observation.images.left_wrist",
                "observation.images.right_wrist",
            )
        },
    }
    (save_dir / f"obs_{step:06d}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    panels = []
    for name, key in (
        ("top", "observation.images.top"),
        ("left_wrist", "observation.images.left_wrist"),
        ("right_wrist", "observation.images.right_wrist"),
    ):
        bgr = obs[key][..., ::-1].copy()
        cv2.putText(bgr, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        # resize to common height
        h = 360
        scale = h / bgr.shape[0]
        bgr = cv2.resize(bgr, (int(bgr.shape[1] * scale), h))
        panels.append(bgr)
        cv2.imwrite(str(save_dir / f"{name}_{step:06d}.png"), obs[key][..., ::-1])
    mosaic = np.hstack(panels)
    mosaic_path = save_dir / f"mosaic_{step:06d}.png"
    cv2.imwrite(str(mosaic_path), mosaic)
    print(f"[phase1] saved obs → {save_dir} (mosaic={mosaic_path.name})", flush=True)
    return mosaic_path


def main() -> None:
    scene_cfg = load_yaml(Path(args_cli.config))
    extrinsics = load_yaml(Path(args_cli.extrinsics))
    save_dir = Path(args_cli.save_dir).expanduser()
    if not save_dir.is_absolute():
        save_dir = ROOT / save_dir

    enable_physx_usd_writeback()
    sim = sim_utils.SimulationContext(
        make_simulation_cfg(dt=1.0 / 60.0, device=args_cli.device, use_fabric=bool(args_cli.fabric))
    )
    cam = scene_cfg.get("camera", {})
    sim.set_camera_view(cam.get("eye", [1.3, 0.9, 0.95]), cam.get("target", [0.45, 0.0, 0.42]))

    design_static_scene(scene_cfg)
    dual = DualArmSim(scene_cfg["robots"])
    cameras = create_cameras(extrinsics)
    link_frames = create_link_frame_markers(scale=0.12)

    print("[phase1] sim.reset()...", flush=True)
    sim.reset()
    print("[phase1] sim.reset() done", flush=True)
    dual.resolve_arm_joints()
    print("[phase1] arm joints resolved", flush=True)
    print(f"[phase1] left bodies sample: {dual.arms['left'].body_names[:12]}", flush=True)

    for cam_sensor in cameras.values():
        try:
            cam_sensor.reset()
        except RuntimeError as exc:
            print(f"[warn] camera.reset: {exc}", flush=True)

    gripper = GripperSoftState()
    init_state: np.ndarray | None = None
    if args_cli.from_dataset:
        init_state = load_state18_from_dataset(
            Path(args_cli.dataset_root),
            episode=args_cli.episode,
            frame_index=args_cli.frame_index,
        )
        if init_state.shape[0] < 18:
            raise RuntimeError(f"state dim {init_state.shape[0]} < 18")
        dual.set_dual_joints_from_state18(init_state, write_state=True)
        gripper.from_state18(init_state)
        print(
            f"[phase1] init from dataset ep={args_cli.episode} frame={args_cli.frame_index} "
            f"left_j1={init_state[0]:.2f} right_j1={init_state[6]:.2f}",
            flush=True,
        )
    else:
        dual.set_dual_grippers_ui50(255.0, 255.0, write_state=True)
        print("[phase1] init joints = home (J2=90°) + gripper open (ui50=255)", flush=True)

    dt = sim.get_physics_dt()
    warmup = max(1, int(args_cli.warmup))
    print(f"[phase1] warmup {warmup} steps...", flush=True)
    for i in range(warmup):
        dual.hold_current_targets()
        sim.step()
        dual.update(dt)
        sync_wrist_cameras_from_arms(dual, cameras)
        update_link_frame_markers(dual, link_frames)
        for cam_sensor in cameras.values():
            cam_sensor.update(dt=dt, force_recompute=True)

    # Re-apply dataset pose after warm-up (physics settle)
    if init_state is not None:
        dual.set_dual_joints_from_state18(init_state, write_state=True)

    saved = False
    hold = max(1, int(args_cli.hold_steps))
    for step in range(hold):
        dual.hold_current_targets()
        sim.step()
        dual.update(dt)
        sync_wrist_cameras_from_arms(dual, cameras)
        update_link_frame_markers(dual, link_frames)
        for cam_sensor in cameras.values():
            cam_sensor.update(dt=dt, force_recompute=True)

        if step == 0:
            debug_compare_j6_usd_vs_physx(dual)

        obs, err = build_observation(dual, cameras, gripper)
        if err is not None:
            if step % 10 == 0:
                print(f"[wait] obs not ready step={step}: {err}", flush=True)
            continue

        print(f"[phase1] step={step}\n{summarize_obs(obs)}", flush=True)

        # Shape checks vs training
        assert obs["observation.state"].shape == (18,), obs["observation.state"].shape
        assert obs["observation.images.top"].shape == (480, 640, 3)
        assert obs["observation.images.left_wrist"].shape == (480, 848, 3)
        assert obs["observation.images.right_wrist"].shape == (480, 848, 3)

        joints = dual.read_dual_joints_deg()
        if init_state is not None:
            err_l = float(np.max(np.abs(np.array([joints[f"left_j{i}.pos"] for i in range(1, 7)]) - init_state[0:6])))
            err_r = float(np.max(np.abs(np.array([joints[f"right_j{i}.pos"] for i in range(1, 7)]) - init_state[6:12])))
            print(f"[phase1] hold error max |Δ|° left={err_l:.3f} right={err_r:.3f}", flush=True)

        if not saved:
            _save_obs(save_dir, step, obs)
            saved = True
            print("[phase1] OK — Phase 1 observation pack succeeded.", flush=True)
            joints = dual.read_dual_joints_deg()
            print("[phase1] sim joints now (deg):", flush=True)
            for side in ("left", "right"):
                vals = [joints[f"{side}_j{i}.pos"] for i in range(1, 7)]
                print(f"  {side}: {vals}", flush=True)
            if init_state is not None:
                print(f"[phase1] dataset target left : {init_state[0:6].tolist()}", flush=True)
                print(f"[phase1] dataset target right: {init_state[6:12].tolist()}", flush=True)
            break
    else:
        raise RuntimeError(f"No valid observation after {hold} hold steps.")

    # Keep dataset/home pose for GUI inspection (do not reset to Articulation init_state).
    view_hold = int(args_cli.view_hold_steps)
    if view_hold < 0:
        view_hold = 0 if getattr(args_cli, "headless", False) else 100_000
    if view_hold <= 0:
        print("[phase1] view-hold skipped → exit after save.", flush=True)
        return
    print(
        f"[phase1] Holding current pose for up to {view_hold} steps — "
        "switch to top_cam to inspect; close window or Ctrl+C to exit.",
        flush=True,
    )
    for step in range(view_hold):
        if not simulation_app.is_running():
            print(f"[phase1] app closed at view-hold step={step}", flush=True)
            break
        dual.hold_current_targets()
        sim.step()
        dual.update(dt)
        sync_wrist_cameras_from_arms(dual, cameras)
        update_link_frame_markers(dual, link_frames)
        for cam_sensor in cameras.values():
            cam_sensor.update(dt=dt, force_recompute=True)
        if step > 0 and step % 600 == 0:
            print(f"[phase1] still holding dataset/home pose (step={step}/{view_hold})", flush=True)
    else:
        print(f"[phase1] view-hold finished ({view_hold} steps).", flush=True)


if __name__ == "__main__":
    import os
    import traceback

    exit_code = 0
    try:
        main()
    except Exception:
        exit_code = 1
        traceback.print_exc()
        Path("/tmp/phase1_obs_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        print("[phase1] closing app...", flush=True)
        try:
            simulation_app.close()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] simulation_app.close: {exc}", flush=True)
        # Isaac headless close() can hang indefinitely after success.
        os._exit(exit_code)
