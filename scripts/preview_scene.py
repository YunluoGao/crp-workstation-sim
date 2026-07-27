#!/usr/bin/env python3
"""CRP 双臂工位预览：一次性摆好机械臂 + 4 零件 + 桌面。

用法::

    conda activate lerobot-arena
    export ACCEPT_EULA=Y PRIVACY_CONSENT=Y
    cd ~/IsaacLab
    ./isaaclab.sh -p ~/crp-workstation-sim/scripts/preview_scene.py

无 GUI 冒烟（N 步后退出）::

    ./isaaclab.sh -p ~/crp-workstation-sim/scripts/preview_scene.py --headless --steps 60

保存 stage::

    ./isaaclab.sh -p ~/crp-workstation-sim/scripts/preview_scene.py \\
        --save-stage assets/usd/scenes/crp_preview.usd

位姿在 configs/scene_preview.yaml 里改。

另见 scripts/inspect_and_preview_scene.py — 生成静态 preview_scene.usd 供 File->Open。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / "configs" / "scene_preview.yaml"

parser = argparse.ArgumentParser(description="Preview CRP dual-arm workstation scene.")
parser.add_argument("--config", type=str, default=str(DEFAULT_CFG), help="Scene layout YAML.")
parser.add_argument("--steps", type=int, default=0, help="Headless: exit after N sim steps (0 = until closed).")
parser.add_argument(
    "--save-stage",
    type=str,
    default="",
    help="Save composed stage to USD path under crp-workstation-sim.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import yaml

import isaaclab.sim as sim_utils

from sim_robot import DualArmSim


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve(path_str: str) -> str:
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    return str(p.resolve())


#def _spawn_usd(prim_path: str, usd_path: str, translation: list[float], orientation: list[float]) -> None:
#    cfg = sim_utils.UsdFileCfg(usd_path=usd_path)
#    cfg.func(
#        prim_path,
#        cfg,
#        translation=tuple(translation),
#        orientation=tuple(orientation),
#    )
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

def design_scene(cfg: dict) -> None:
    table = cfg["table"]
    tcx, tcy, _ = table["center"]

    # 地面
    floor_cfg = sim_utils.CuboidCfg(
        size=(4.0, 4.0, 0.02),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.35, 0.38)),
    )
    floor_cfg.func("/World/Floor", floor_cfg, translation=(tcx, tcy, -0.01))

    light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.85, 0.85, 0.85))
    light_cfg.func("/World/Light", light_cfg)

    # 桌面
    tx, ty, tz = table["center"]
    sx, sy, sz = table["size"]
    table_cfg = sim_utils.CuboidCfg(
        size=(sx, sy, sz),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.07, 0.07, 0.072)),
    )
    table_cfg.func("/World/Workstation/Table", table_cfg, translation=(tx, ty, tz))

    # 双臂由 DualArmSim（Articulation）加载，init J2=90° = CRP 立起 home
    # 零件
    for name, pcfg in cfg["props"].items():
        usd = _resolve(pcfg["usd"])
        _spawn_usd(
            f"/World/Props/{name}",
            usd,
            pcfg["translation"],
            pcfg.get("orientation", [1.0, 0.0, 0.0, 0.0]),
        )
        note = pcfg.get("note", "")
        print(f"[scene] prop {name}: {usd} @ {pcfg['translation']}  {note}", flush=True)


def main() -> None:
    scene_cfg = _load_yaml(Path(args_cli.config))
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 60.0, device=args_cli.device))

    cam = scene_cfg.get("camera", {})
    sim.set_camera_view(cam.get("eye", [1.3, 0.9, 0.95]), cam.get("target", [0.45, 0.0, 0.42]))

    design_scene(scene_cfg)
    dual = DualArmSim(scene_cfg["robots"])
    sim.reset()
    dual.resolve_arm_joints()
    print("[INFO] Arms at Articulation init (J2=90° CRP home).", flush=True)

    if args_cli.save_stage:
        import omni.usd

        out = Path(args_cli.save_stage)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        omni.usd.get_context().save_as_stage(str(out))
        print(f"[scene] saved stage -> {out}", flush=True)

    print("[INFO] CRP workstation preview ready.", flush=True)
    print("[INFO] Edit configs/scene_preview.yaml to adjust poses, then re-run.", flush=True)

    steps = 0
    max_steps = args_cli.steps if args_cli.steps > 0 else None
    dt = sim.get_physics_dt()

    while simulation_app.is_running():
        dual.hold_current_targets()
        sim.step()
        dual.update(dt)
        steps += 1
        if max_steps is not None and steps >= max_steps:
            print(f"[INFO] Reached --steps {max_steps}, exiting.", flush=True)
            break


if __name__ == "__main__":
    main()
    simulation_app.close()
