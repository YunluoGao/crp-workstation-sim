#!/usr/bin/env python3
"""检查 props USD 的世界包围盒，并生成可目视的预览场景。"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--out",
    type=str,
    default=str(Path(__file__).resolve().parents[1] / "assets" / "usd" / "preview_scene.usd"),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

ROOT = Path(__file__).resolve().parents[1]
PROPS_ROOT = ROOT / "assets" / "usd" / "props"
# 每个零件在独立子目录：props/TOP/TOP.usd
PROPS_USD = sorted(p / f"{p.name}.usd" for p in PROPS_ROOT.iterdir() if p.is_dir() and (p / f"{p.name}.usd").is_file())
ROBOT_USD = {
    "left_arm": ROOT / "assets" / "usd" / "robot" / "left_arm.usd",
    "right_arm": ROOT / "assets" / "usd" / "robot" / "right_arm.usd",
}
OUT = Path(args_cli.out).resolve()

# 与 configs/scene_preview.yaml 一致：base_link 在桌面 z=0.1；CRP(J1∩J2)=z+0.1401
ROBOT_LAYOUT = {
    "left_arm": (0.0405, 0.6138, 0.1),
    "right_arm": (0.0, 0.0, 0.1),
}
LAYOUT = {
    "TOP_BASE": (0.451, 0.214, 0.1),
    "MID": (0.451, 0.372, 0.1),
    "TOP": (0.451, 0.214, 0.105),
    "BOTTOM": (0.451, 0.581, 0.1),
}
PROP_ORIENT = (1.0, 0.0, 0.0, 0.0)


def world_bounds(stage: Usd.Stage, prim_path: str) -> tuple[Gf.Vec3d, Gf.Vec3d] | None:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        return None
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    if box.IsEmpty():
        return None
    return box.GetMin(), box.GetMax()


def main() -> None:
    stage = Usd.Stage.CreateNew(str(OUT))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(world)

    # 地面参考
    ground = UsdGeom.Cube.Define(stage, "/World/ground")
    ground.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(ground)
    xf.AddScaleOp().Set(Gf.Vec3d(2.0, 2.0, 0.01))
    xf.AddTranslateOp().Set(Gf.Vec3d(0.4, 0.12, -0.005))

    # 灯光
    light = UsdLux.DomeLight.Define(stage, "/World/dome_light")
    light.GetIntensityAttr().Set(800.0)

    # 双臂
    for name, pos in ROBOT_LAYOUT.items():
        usd = ROBOT_USD.get(name)
        if usd is None or not usd.is_file():
            print(f"[robot] skip {name}: missing {usd}")
            continue
        robot = stage.DefinePrim(f"/World/robots/{name}", "Xform")
        robot.GetReferences().AddReference(str(usd))
        xf = UsdGeom.Xformable(robot)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        print(f"[robot] {name} @ {pos}")

    print("\n=== Props USD 检查 ===")
    for usd in PROPS_USD:
        name = usd.stem
        pos = LAYOUT.get(name, (0.0, 0.0, 0.05))
        prim_path = f"/World/props/{name}"
        prop = stage.OverridePrim(prim_path)
        if not prop:
            prop = stage.DefinePrim(prim_path, "Xform")
        else:
            prop = stage.GetPrimAtPath(prim_path)
        prop.GetReferences().AddReference(str(usd))
        xf = UsdGeom.Xformable(prop)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddOrientOp().Set(Gf.Quatd(*PROP_ORIENT))

        # 单独打开检查 defaultPrim / mesh
        sub = Usd.Stage.Open(str(usd))
        dp = sub.GetDefaultPrim()
        print(f"\n{name}.usd")
        print(f"  defaultPrim: {dp.GetPath() if dp else None}")
        if dp:
            b = world_bounds(sub, dp.GetPath().pathString)
            print(f"  local bounds (defaultPrim): {b}")
        b2 = world_bounds(stage, prim_path)
        print(f"  placed at {pos} -> world bounds: {b2}")

    stage.GetRootLayer().Save()
    print(f"\n[OK] preview scene -> {OUT}")
    print("Isaac Sim: File -> Open -> preview_scene.usd")


if __name__ == "__main__":
    main()
    simulation_app.close()
