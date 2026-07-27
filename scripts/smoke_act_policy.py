#!/usr/bin/env python3
"""Phase 0：离线加载 ACT 并推理一帧（不启动 Isaac）。

确认 ``lerobot-arena`` 里能加载 checkpoint、拼观测、跑 ``predict_action``，
输出 14 维 action。不依赖 Isaac / Articulation。

用法::

    conda activate lerobot-arena
    python ~/crp-workstation-sim/scripts/smoke_act_policy.py

    # 指定 checkpoint / 设备 / 数据集一帧
    python ~/crp-workstation-sim/scripts/smoke_act_policy.py \\
        --policy ~/lerobot/outputs/train/act_20260707_left_fixed_gyl/checkpoints/last/pretrained_model \\
        --device cuda \\
        --from-dataset \\
        --episode 0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

DEFAULT_POLICY = Path(
    "~/lerobot/outputs/train/act_20260707_left_fixed_gyl/checkpoints/last/pretrained_model"
).expanduser()
DEFAULT_DATASET_ROOT = Path("~/.cache/huggingface/lerobot/user/20260707_left_fixed_gyl").expanduser()

# Matches training features for this ACT run
STATE_DIM = 18
ACTION_DIM = 14
IMAGE_SHAPES = {
    "observation.images.top": (480, 640, 3),
    "observation.images.left_wrist": (480, 848, 3),
    "observation.images.right_wrist": (480, 848, 3),
}


def _resolve_policy_dir(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "config.json").is_file():
        return path
    sub = path / "pretrained_model"
    if (sub / "config.json").is_file():
        return sub
    raise FileNotFoundError(f"No config.json under {path} or {sub}")


def _synthetic_obs() -> dict[str, np.ndarray]:
    obs: dict[str, np.ndarray] = {
        "observation.state": np.zeros(STATE_DIM, dtype=np.float32),
    }
    for key, shape in IMAGE_SHAPES.items():
        obs[key] = np.zeros(shape, dtype=np.uint8)
    return obs


def _state_from_parquet(root: Path, episode: int, frame_index: int) -> np.ndarray:
    """Read observation.state without decoding videos (avoids torchcodec issues)."""
    import pyarrow.parquet as pq

    rows: list = []
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["observation.state", "episode_index", "frame_index"])
        ep = table.column("episode_index").to_numpy()
        fi = table.column("frame_index").to_numpy()
        mask = (ep == episode) & (fi == frame_index)
        if mask.any():
            # observation.state may be list/fixed-size list
            states = table.column("observation.state")
            idxs = np.flatnonzero(mask)
            val = states[int(idxs[0])].as_py()
            return np.asarray(val, dtype=np.float32).reshape(-1)
        rows.append(path.name)
    raise IndexError(
        f"No row with episode_index={episode} frame_index={frame_index} under {root}/data "
        f"(scanned {len(rows)} files)"
    )


def _obs_from_dataset(root: Path, episode: int, frame_index: int) -> dict[str, np.ndarray]:
    """Build obs from dataset: real state always; images if video decode works."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Dataset meta missing: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    repo_id = info.get("repo_id") or root.name
    if "/" not in str(repo_id) and root.parent.name:
        repo_id = f"{root.parent.name}/{root.name}"

    state = _state_from_parquet(root, episode, frame_index)
    if state.shape[0] != STATE_DIM:
        raise RuntimeError(f"Expected state dim {STATE_DIM}, got {state.shape}")

    obs: dict[str, np.ndarray] = {"observation.state": state}

    # Prefer pyav — torchcodec often breaks in lerobot-arena / FFmpeg mixes
    sample = None
    last_err: Exception | None = None
    for backend in ("pyav", "torchvision_av", None):
        try:
            kwargs = {"repo_id": repo_id, "root": str(root), "episodes": [episode]}
            if backend is not None:
                kwargs["video_backend"] = backend
            ds = LeRobotDataset(**kwargs)
            # With episodes=[ep], ds[frame_index] is that frame inside the episode subset
            sample = ds[int(frame_index)]
            break
        except Exception as exc:  # noqa: BLE001 — try next backend
            last_err = exc
            sample = None

    if sample is None:
        print(
            f"[smoke] WARN: video decode failed ({type(last_err).__name__}: {last_err}); "
            "using black images + real state.",
            flush=True,
        )
        for key, shape in IMAGE_SHAPES.items():
            obs[key] = np.zeros(shape, dtype=np.uint8)
        return obs

    for key in IMAGE_SHAPES:
        img = sample[key]
        if isinstance(img, torch.Tensor):
            img = img.detach().cpu().numpy()
        img = np.asarray(img)
        if img.ndim == 3 and img.shape[0] in (1, 3):
            img = np.transpose(img, (1, 2, 0))
        if img.dtype != np.uint8:
            if float(np.nanmax(img)) <= 1.0 + 1e-3:
                img = (img * 255.0).clip(0, 255)
            img = img.astype(np.uint8)
        obs[key] = img
    return obs


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0: offline ACT offline smoke test.")
    parser.add_argument("--policy", type=str, default=str(DEFAULT_POLICY), help="Path to pretrained_model dir.")
    parser.add_argument("--device", type=str, default="cuda", help="cuda | cpu (falls back to cpu if no GPU).")
    parser.add_argument("--from-dataset", action="store_true", help="Use one real dataset frame instead of zeros.")
    parser.add_argument("--dataset-root", type=str, default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0, help="Frame within the episode.")
    parser.add_argument("--n-steps", type=int, default=3, help="How many select_action calls (chunk queue).")
    args = parser.parse_args()

    policy_dir = _resolve_policy_dir(Path(args.policy))
    print(f"[smoke] policy_dir={policy_dir}", flush=True)

    device_str = args.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("[smoke] CUDA unavailable → falling back to cpu", flush=True)
        device_str = "cpu"
    device = torch.device(device_str)

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.utils.control_utils import predict_action

    cfg = PreTrainedConfig.from_pretrained(str(policy_dir))
    cfg.pretrained_path = str(policy_dir)
    cfg.device = device_str
    print(f"[smoke] policy.type={cfg.type} device={cfg.device}", flush=True)

    # Dataset meta for features + stats (root from train_config or CLI)
    train_cfg_path = policy_dir / "train_config.json"
    repo_id = "user/20260707_left_fixed_gyl"
    ds_root: Path | None = Path(args.dataset_root).expanduser()
    if train_cfg_path.is_file():
        train_cfg = json.loads(train_cfg_path.read_text(encoding="utf-8"))
        repo_id = train_cfg.get("dataset", {}).get("repo_id", repo_id)
        root_cfg = train_cfg.get("dataset", {}).get("root")
        if root_cfg:
            ds_root = Path(root_cfg).expanduser()

    if ds_root is not None and not (ds_root / "meta" / "info.json").is_file():
        # Common HF cache layout
        alt = Path.home() / ".cache/huggingface/lerobot" / repo_id
        if (alt / "meta" / "info.json").is_file():
            ds_root = alt
        else:
            ds_root = None

    if ds_root is None:
        raise FileNotFoundError(
            f"Cannot find dataset root for {repo_id}. Pass --dataset-root."
        )

    print(f"[smoke] dataset repo_id={repo_id} root={ds_root}", flush=True)
    ds_meta = LeRobotDatasetMetadata(repo_id, root=str(ds_root))
    action_names = list(ds_meta.features["action"]["names"])
    print(f"[smoke] action_dim={len(action_names)} names[:4]={action_names[:4]}...", flush=True)

    t0 = time.perf_counter()
    policy = make_policy(cfg, ds_meta=ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(policy_dir),
        dataset_stats=ds_meta.stats,
        preprocessor_overrides={"device_processor": {"device": device_str}},
    )
    policy.eval()
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
    print(f"[smoke] loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.from_dataset:
        obs = _obs_from_dataset(ds_root, args.episode, args.frame_index)
        print(
            f"[smoke] obs from dataset ep={args.episode} frame={args.frame_index} "
            f"state[:6]={obs['observation.state'][:6]}",
            flush=True,
        )
    else:
        obs = _synthetic_obs()
        print("[smoke] obs = synthetic zeros", flush=True)

    for k, v in obs.items():
        print(f"  {k}: shape={v.shape} dtype={v.dtype}", flush=True)

    actions = []
    for step in range(args.n_steps):
        t1 = time.perf_counter()
        action = predict_action(
            observation=obs,
            policy=policy,
            device=device,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            use_amp=bool(getattr(cfg, "use_amp", False)),
            task=None,
            robot_type="crp_arm_dual",
        )
        if isinstance(action, torch.Tensor):
            action_np = action.detach().cpu().numpy().reshape(-1)
        else:
            action_np = np.asarray(action).reshape(-1)
        dt_ms = (time.perf_counter() - t1) * 1000.0
        actions.append(action_np)
        print(
            f"[smoke] step={step} action_dim={action_np.shape[0]} "
            f"dt={dt_ms:.1f}ms left_j1={action_np[0]:.2f} right_j1={action_np[6]:.2f} "
            f"ui50=({action_np[12]:.1f},{action_np[13]:.1f})",
            flush=True,
        )
        if action_np.shape[0] != ACTION_DIM:
            raise RuntimeError(f"Expected action dim {ACTION_DIM}, got {action_np.shape[0]}")

    print("[smoke] OK — Phase 0 passed.", flush=True)


if __name__ == "__main__":
    main()
