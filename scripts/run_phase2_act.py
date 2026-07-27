#!/usr/bin/env python3
"""Phase 2：闭环 ACT — 读关节/相机 → predict_action → 关节位置目标。

用法::

    conda activate lerobot-arena
    export ACCEPT_EULA=Y PRIVACY_CONSENT=Y
    cd ~/IsaacLab
    ./isaaclab.sh -p ~/crp-workstation-sim/scripts/run_phase2_act.py \\
        --headless --enable_cameras --from-dataset --episode 0 \\
        --policy ~/lerobot/outputs/train/act_20260707_left_fixed_gyl/checkpoints/last/pretrained_model \\
        --control-steps 160 --n-action-steps 30 \\
        --save-dir ~/crp-workstation-sim/outputs/phase2_act

默认每个 control tick 写入 ``rollout.mp4``（与 ``--fps`` 同帧率）；``--no-video`` 可关闭。
``--n-action-steps`` 覆盖 checkpoint 里一次推理消耗的动作步数（≤ chunk_size）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

DEFAULT_SCENE = ROOT / "configs" / "scene_preview.yaml"
DEFAULT_EXTRINSICS = ROOT / "measurements" / "camera_extrinsics.yaml"
DEFAULT_SAVE = ROOT / "outputs" / "phase2_act"
DEFAULT_DATASET = Path("~/.cache/huggingface/lerobot/user/20260707_left_fixed_gyl").expanduser()
DEFAULT_POLICY = Path(
    "~/lerobot/outputs/train/act_20260707_left_fixed_gyl/checkpoints/last/pretrained_model"
).expanduser()

parser = argparse.ArgumentParser(description="Phase 2: ACT closed-loop in CRP sim.")
parser.add_argument("--config", type=str, default=str(DEFAULT_SCENE))
parser.add_argument("--extrinsics", type=str, default=str(DEFAULT_EXTRINSICS))
parser.add_argument("--policy", type=str, default=str(DEFAULT_POLICY))
parser.add_argument("--dataset-root", type=str, default=str(DEFAULT_DATASET))
parser.add_argument("--save-dir", type=str, default=str(DEFAULT_SAVE))
parser.add_argument("--from-dataset", action="store_true", help="Init pose from dataset frame.")
parser.add_argument("--episode", type=int, default=0)
parser.add_argument("--frame-index", type=int, default=0)
parser.add_argument("--warmup", type=int, default=40)
parser.add_argument("--fps", type=float, default=16.0, help="Policy control rate (Hz).")
parser.add_argument("--physics-dt", type=float, default=1.0 / 60.0)
parser.add_argument("--control-steps", type=int, default=160, help="Number of ACT control ticks.")
parser.add_argument("--max-joint-delta-deg", type=float, default=10.0)
parser.add_argument(
    "--save-every",
    type=int,
    default=0,
    help="Save mosaic PNG every N ticks (0=off, default). Prefer rollout.mp4; use e.g. 16 for sparse PNGs.",
)
parser.add_argument(
    "--video",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Write rollout.mp4 every control tick (default: on). Use --no-video to disable.",
)
parser.add_argument(
    "--video-name",
    type=str,
    default="rollout.mp4",
    help="Video filename under --save-dir (default: rollout.mp4).",
)
parser.add_argument("--policy-device", type=str, default="cuda", help="cuda|cpu for the policy.")
parser.add_argument(
    "--n-action-steps",
    type=int,
    default=None,
    help="Override ACT n_action_steps (steps consumed per inference). "
    "Default: use checkpoint config. Must be ≤ chunk_size.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from lerobot.utils.control_utils import predict_action

from sim_common import (
    create_cameras,
    create_link_frame_markers,
    design_static_scene,
    enable_physx_usd_writeback,
    load_yaml,
    make_simulation_cfg,
    sync_wrist_cameras_from_arms,
    update_link_frame_markers,
)
from sim_obs import GripperSoftState, build_observation
from sim_policy import load_policy_bundle
from sim_robot import DualArmSim, load_state18_from_dataset


def _mosaic_bgr(obs: dict[str, np.ndarray], *, panel_height: int = 360) -> np.ndarray:
    """RGB cameras stacked horizontally as BGR uint8 for OpenCV."""
    import cv2

    panels = []
    for name, key in (
        ("top", "observation.images.top"),
        ("left_wrist", "observation.images.left_wrist"),
        ("right_wrist", "observation.images.right_wrist"),
    ):
        bgr = obs[key][..., ::-1].copy()
        cv2.putText(bgr, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        scale = panel_height / bgr.shape[0]
        bgr = cv2.resize(bgr, (int(bgr.shape[1] * scale), panel_height))
        panels.append(bgr)
    return np.hstack(panels)


def _save_mosaic(
    save_dir: Path,
    tick: int,
    obs: dict[str, np.ndarray],
    action: np.ndarray,
    mosaic: np.ndarray | None = None,
) -> Path:
    import cv2

    save_dir.mkdir(parents=True, exist_ok=True)
    if mosaic is None:
        mosaic = _mosaic_bgr(obs)
    path = save_dir / f"mosaic_{tick:06d}.png"
    cv2.imwrite(str(path), mosaic)
    meta = {
        "tick": tick,
        "state": obs["observation.state"].tolist(),
        "action": action.tolist(),
    }
    (save_dir / f"step_{tick:06d}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def _open_video_writer(path: Path, fps: float, frame_bgr: np.ndarray):
    """Open cv2.VideoWriter; try a few fourcc codes for headless compatibility."""
    import cv2

    h, w = frame_bgr.shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc_name in ("mp4v", "avc1", "XVID"):
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*fourcc_name),
            float(fps),
            (w, h),
        )
        if writer.isOpened():
            print(f"[phase2] video → {path} ({w}x{h} @ {fps:.1f} Hz, fourcc={fourcc_name})", flush=True)
            return writer
        writer.release()
    raise RuntimeError(f"Could not open VideoWriter for {path} (tried mp4v/avc1/XVID)")


def main() -> None:
    scene_cfg = load_yaml(Path(args_cli.config))
    extrinsics = load_yaml(Path(args_cli.extrinsics))
    save_dir = Path(args_cli.save_dir).expanduser()
    if not save_dir.is_absolute():
        save_dir = ROOT / save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_policy_bundle(
        Path(args_cli.policy),
        device=args_cli.policy_device,
        dataset_root=Path(args_cli.dataset_root),
        n_action_steps=args_cli.n_action_steps,
    )
    policy = bundle["policy"]
    preprocessor = bundle["preprocessor"]
    postprocessor = bundle["postprocessor"]
    cfg = bundle["cfg"]
    device = bundle["device"]

    physics_dt = float(args_cli.physics_dt)
    fps = float(args_cli.fps)
    substeps = max(1, int(round((1.0 / fps) / physics_dt)))
    print(f"[phase2] control={fps} Hz physics_dt={physics_dt} substeps/tick={substeps}", flush=True)

    enable_physx_usd_writeback()
    sim = sim_utils.SimulationContext(
        make_simulation_cfg(dt=physics_dt, device=args_cli.device, use_fabric=False)
    )
    cam = scene_cfg.get("camera", {})
    sim.set_camera_view(cam.get("eye", [1.3, 0.9, 0.95]), cam.get("target", [0.45, 0.0, 0.42]))

    design_static_scene(scene_cfg)
    dual = DualArmSim(scene_cfg["robots"])
    cameras = create_cameras(extrinsics)
    link_frames = create_link_frame_markers(scale=0.12)

    print("[phase2] sim.reset()...", flush=True)
    sim.reset()
    dual.resolve_arm_joints()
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
        dual.set_dual_joints_from_state18(init_state, write_state=True)
        gripper.from_state18(init_state)
        print(
            f"[phase2] init dataset ep={args_cli.episode} "
            f"left_j1={init_state[0]:.2f} right_j1={init_state[6]:.2f}",
            flush=True,
        )

    dt = sim.get_physics_dt()
    for i in range(max(1, int(args_cli.warmup))):
        dual.hold_current_targets()
        sim.step()
        dual.update(dt)
        sync_wrist_cameras_from_arms(dual, cameras)
        update_link_frame_markers(dual, link_frames)
        for cam_sensor in cameras.values():
            cam_sensor.update(dt=dt, force_recompute=True)
    if init_state is not None:
        dual.set_dual_joints_from_state18(init_state, write_state=True)

    start_joints = dual.read_dual_joints_deg()
    start_left = np.array([start_joints[f"left_j{i}.pos"] for i in range(1, 7)])
    start_right = np.array([start_joints[f"right_j{i}.pos"] for i in range(1, 7)])

    max_delta = float(args_cli.max_joint_delta_deg)
    n_ticks = int(args_cli.control_steps)
    moved = False
    video_writer = None
    video_path: Path | None = None
    video_frames = 0
    print(f"[phase2] running {n_ticks} control ticks...", flush=True)

    try:
        for tick in range(n_ticks):
            # Refresh sensors, then obs → ACT → joint targets → physics
            sync_wrist_cameras_from_arms(dual, cameras)
            update_link_frame_markers(dual, link_frames)
            for cam_sensor in cameras.values():
                cam_sensor.update(dt=dt, force_recompute=True)

            obs, err = build_observation(dual, cameras, gripper)
            if err is not None:
                print(f"[wait] tick={tick} obs not ready: {err}", flush=True)
                dual.hold_current_targets()
                for _ in range(substeps):
                    for arm in dual.arms.values():
                        arm.write_data_to_sim()
                    sim.step()
                    dual.update(dt)
                    sync_wrist_cameras_from_arms(dual, cameras)
                continue

            t0 = time.perf_counter()
            action_t = predict_action(
                observation=obs,
                policy=policy,
                device=device,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=bool(getattr(cfg, "use_amp", False)),
                task=None,
                robot_type="crp_arm_dual",
            )
            if isinstance(action_t, torch.Tensor):
                action = action_t.detach().cpu().numpy().reshape(-1)
            else:
                action = np.asarray(action_t, dtype=np.float32).reshape(-1)
            infer_ms = (time.perf_counter() - t0) * 1000.0

            applied = dual.apply_action14(action, max_joint_delta_deg=max_delta, write_state=False)
            gripper.left_ui50 = float(applied["left_ui50"])
            gripper.right_ui50 = float(applied["right_ui50"])

            for _ in range(substeps):
                for arm in dual.arms.values():
                    arm.write_data_to_sim()
                sim.step()
                dual.update(dt)
            sync_wrist_cameras_from_arms(dual, cameras)

            cur_left = dual.read_arm_joints_deg("left")
            cur_right = dual.read_arm_joints_deg("right")
            dL = float(np.max(np.abs(cur_left - start_left)))
            dR = float(np.max(np.abs(cur_right - start_right)))
            if dL > 1.0 or dR > 1.0:
                moved = True

            if tick % 8 == 0 or tick == n_ticks - 1:
                print(
                    f"[phase2] tick={tick} infer={infer_ms:.1f}ms "
                    f"act_lj1={action[0]:.2f} ui50=({action[12]:.1f},{action[13]:.1f}) "
                    f"|Δfrom_start|° L={dL:.2f} R={dR:.2f}",
                    flush=True,
                )

            mosaic = None
            need_png = args_cli.save_every > 0 and (
                tick % int(args_cli.save_every) == 0 or tick == n_ticks - 1
            )
            if args_cli.video or need_png:
                mosaic = _mosaic_bgr(obs)
            if args_cli.video:
                assert mosaic is not None
                if video_writer is None:
                    video_path = save_dir / str(args_cli.video_name)
                    video_writer = _open_video_writer(video_path, fps, mosaic)
                video_writer.write(mosaic)
                video_frames += 1

            if need_png:
                assert mosaic is not None
                path = _save_mosaic(save_dir, tick, obs, action, mosaic=mosaic)
                print(f"[phase2] saved {path.name}", flush=True)
    finally:
        if video_writer is not None:
            video_writer.release()
            print(f"[phase2] video closed: {video_path} ({video_frames} frames)", flush=True)

    summary = {
        "control_steps": n_ticks,
        "fps": fps,
        "n_action_steps": getattr(cfg, "n_action_steps", None),
        "chunk_size": getattr(cfg, "chunk_size", None),
        "moved": moved,
        "max_delta_from_start_deg": {
            "left": float(np.max(np.abs(dual.read_arm_joints_deg("left") - start_left))),
            "right": float(np.max(np.abs(dual.read_arm_joints_deg("right") - start_right))),
        },
        "final_state": dual.read_dual_joints_deg(),
        "video": str(video_path) if video_path is not None else None,
        "video_frames": video_frames,
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[phase2] summary={summary}", flush=True)
    if video_path is not None and video_frames > 0:
        print(f"[phase2] rollout video: {video_path}", flush=True)
    if not moved:
        print(
            "[phase2] WARN: arms barely moved (|Δ|<1°). Check policy / cameras / init pose.",
            flush=True,
        )
    else:
        print("[phase2] OK — Phase 2 closed-loop produced joint motion.", flush=True)


if __name__ == "__main__":
    import os
    import traceback

    exit_code = 0
    try:
        main()
    except Exception:
        exit_code = 1
        traceback.print_exc()
        Path("/tmp/phase2_act_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        print("[phase2] closing app...", flush=True)
        try:
            simulation_app.close()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] close: {exc}", flush=True)
        os._exit(exit_code)
