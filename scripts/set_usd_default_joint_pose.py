#!/usr/bin/env python3
"""Set CRP arm USD default joint pose to home (J2=90°, others 0).

Writes overs onto ``configuration/{stem}_physics.usd``:
``state:angular:physics:position`` and ``drive:angular:physics:targetPosition``
(in **degrees**), matching DualArmSim / dataset home.

Usage::

    cd ~/IsaacLab
    ./isaaclab.sh -p ~/crp-workstation-sim/scripts/set_usd_default_joint_pose.py \\
        ~/crp-workstation-sim/assets/usd/robot/RC09-05_left/RC09-05_left.usd \\
        --headless
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from isaaclab.app import AppLauncher

HOME_JOINT_DEG: dict[str, float] = {
    "J1_Joint": 0.0,
    "J2_Joint": 90.0,
    "J3_joint": 0.0,
    "J4_Joint": 0.0,
    "J5_Joint": 0.0,
    "J6_Joint": 0.0,
    "hand_narrow1_joint": 0.0,
}

parser = argparse.ArgumentParser(description="Bake CRP home joint angles into arm USD defaults.")
parser.add_argument("usd", type=str, help="Robot USD path (e.g. RC09-05_left.usd).")
parser.add_argument("--j2-deg", type=float, default=90.0, help="J2 home angle in degrees.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import Sdf, Usd, UsdPhysics  # noqa: E402


def _physics_layer_path(usd_path: Path) -> Path:
    path = usd_path.parent / "configuration" / f"{usd_path.stem}_physics.usd"
    if not path.is_file():
        raise FileNotFoundError(f"Expected physics layer: {path}")
    return path


def _set_angular_deg(prim: Usd.Prim, deg: float) -> list[str]:
    done: list[str] = []
    for name, val in (
        ("state:angular:physics:position", float(deg)),
        ("state:angular:physics:velocity", 0.0),
        ("drive:angular:physics:targetPosition", float(deg)),
        ("drive:angular:physics:targetVelocity", 0.0),
    ):
        attr = prim.GetAttribute(name)
        if not attr or not attr.IsValid():
            attr = prim.CreateAttribute(name, Sdf.ValueTypeNames.Float)
        attr.Set(val)
        done.append(name)
    # Prefer DriveAPI when present (same attrs).
    drive = UsdPhysics.DriveAPI.Get(prim, "angular")
    if drive:
        if drive.GetTargetPositionAttr():
            drive.GetTargetPositionAttr().Set(float(deg))
        if drive.GetTargetVelocityAttr():
            drive.GetTargetVelocityAttr().Set(0.0)
    return done


def main() -> None:
    usd_path = Path(args_cli.usd).expanduser().resolve()
    if not usd_path.is_file():
        raise FileNotFoundError(usd_path)

    home = dict(HOME_JOINT_DEG)
    home["J2_Joint"] = float(args_cli.j2_deg)
    physics_path = _physics_layer_path(usd_path)

    print(f"[home-pose] composed={usd_path}", flush=True)
    print(f"[home-pose] physics={physics_path}", flush=True)

    composed = Usd.Stage.Open(str(usd_path))
    if composed is None:
        raise RuntimeError(f"Failed to open {usd_path}")

    joint_paths: dict[str, str] = {}
    for prim in composed.Traverse():
        name = prim.GetName()
        if name in home:
            joint_paths[name] = str(prim.GetPath())

    missing = [n for n in home if n not in joint_paths]
    if missing:
        raise RuntimeError(f"Missing joints in USD: {missing}")

    physics_layer = Sdf.Layer.FindOrOpen(str(physics_path))
    if physics_layer is None:
        raise RuntimeError(f"Failed to open physics layer {physics_path}")

    # Stage whose root IS the physics layer so Save() persists overs there.
    edit_stage = Usd.Stage.Open(physics_layer)
    if edit_stage is None:
        raise RuntimeError("Failed to open edit stage on physics layer")

    for name, deg in home.items():
        path = joint_paths[name]
        # Ensure prim exists as over on physics layer.
        edit_stage.OverridePrim(path)
        prim = edit_stage.GetPrimAtPath(path)
        done = _set_angular_deg(prim, deg)
        print(f"[home-pose] {name}={deg}° @ {path} → {done}", flush=True)

    if not physics_layer.Save():
        raise RuntimeError(f"Failed to save {physics_path}")
    print(f"[home-pose] saved {physics_path}", flush=True)

    verify = Usd.Stage.Open(str(usd_path))
    j2 = verify.GetPrimAtPath(joint_paths["J2_Joint"])
    sp = j2.GetAttribute("state:angular:physics:position").Get()
    tp = j2.GetAttribute("drive:angular:physics:targetPosition").Get()
    print(f"[home-pose] verify J2 state={sp} target={tp} (want {home['J2_Joint']})", flush=True)
    if sp is None or abs(float(sp) - home["J2_Joint"]) > 1e-3:
        raise RuntimeError(f"J2 state not updated: got {sp}")
    if tp is None or abs(float(tp) - home["J2_Joint"]) > 1e-3:
        raise RuntimeError(f"J2 drive target not updated: got {tp}")

    print(
        f"[home-pose] done. Lab init_state still uses radians "
        f"(J2={math.radians(home['J2_Joint']):.6f}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
    simulation_app.close()
