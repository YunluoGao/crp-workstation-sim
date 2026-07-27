#!/usr/bin/env python3
"""Load ACT (or other) LeRobot policy + processors for sim closed-loop."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch


def resolve_policy_dir(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "config.json").is_file():
        return path
    sub = path / "pretrained_model"
    if (sub / "config.json").is_file():
        return sub
    raise FileNotFoundError(f"No config.json under {path} or {sub}")


def resolve_dataset_root(policy_dir: Path, dataset_root: Path | None, default_repo_id: str) -> tuple[str, Path]:
    repo_id = default_repo_id
    ds_root = dataset_root.expanduser() if dataset_root is not None else None
    train_cfg_path = policy_dir / "train_config.json"
    if train_cfg_path.is_file():
        train_cfg = json.loads(train_cfg_path.read_text(encoding="utf-8"))
        repo_id = train_cfg.get("dataset", {}).get("repo_id", repo_id)
        root_cfg = train_cfg.get("dataset", {}).get("root")
        if root_cfg:
            ds_root = Path(root_cfg).expanduser()

    if ds_root is None or not (ds_root / "meta" / "info.json").is_file():
        alt = Path.home() / ".cache/huggingface/lerobot" / repo_id
        if (alt / "meta" / "info.json").is_file():
            ds_root = alt
        else:
            raise FileNotFoundError(f"Cannot find dataset root for {repo_id}. Pass --dataset-root.")
    return repo_id, ds_root


def load_policy_bundle(
    policy_path: Path,
    *,
    device: str = "cuda",
    dataset_root: Path | None = None,
    default_repo_id: str = "user/20260707_left_fixed_gyl",
    n_action_steps: int | None = None,
) -> dict[str, Any]:
    """Return policy, preprocessor, postprocessor, ds_meta, device, cfg.

    ``n_action_steps`` overrides the checkpoint config when set (must be ≥1 and
    ≤ ``chunk_size`` when the policy has that field).
    """
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    policy_dir = resolve_policy_dir(policy_path)
    device_str = device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("[policy] CUDA unavailable → cpu", flush=True)
        device_str = "cpu"

    cfg = PreTrainedConfig.from_pretrained(str(policy_dir))
    cfg.pretrained_path = str(policy_dir)
    cfg.device = device_str

    if n_action_steps is not None:
        n = int(n_action_steps)
        if n < 1:
            raise ValueError(f"--n-action-steps must be ≥ 1, got {n}")
        chunk = getattr(cfg, "chunk_size", None)
        if chunk is not None and n > int(chunk):
            raise ValueError(
                f"--n-action-steps={n} > chunk_size={chunk}. "
                "Lower n_action_steps or use a checkpoint trained with a larger chunk."
            )
        old = getattr(cfg, "n_action_steps", None)
        cfg.n_action_steps = n
        print(f"[policy] n_action_steps override: {old} → {n}", flush=True)

    repo_id, ds_root = resolve_dataset_root(policy_dir, dataset_root, default_repo_id)
    print(f"[policy] dir={policy_dir} type={cfg.type} device={device_str}", flush=True)
    print(
        f"[policy] dataset={repo_id} root={ds_root} "
        f"n_action_steps={getattr(cfg, 'n_action_steps', None)} "
        f"chunk_size={getattr(cfg, 'chunk_size', None)}",
        flush=True,
    )

    ds_meta = LeRobotDatasetMetadata(repo_id, root=str(ds_root))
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
    print(f"[policy] loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    return {
        "policy": policy,
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
        "ds_meta": ds_meta,
        "cfg": cfg,
        "device": torch.device(device_str),
        "policy_dir": policy_dir,
        "dataset_root": ds_root,
        "repo_id": repo_id,
    }
