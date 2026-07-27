#!/usr/bin/env python3
"""将 URDF <visual><material><color rgba=.../> 写入 Isaac URDF 转换后的 USD。

Isaac Sim 的 URDF 导入器不会把 URDF 颜色写进 USD（各 link 默认 OmniPBR 白材质）。
本脚本在 convert_urdf 之后 patch ``configuration/{stem}_base.usd`` 里各 link 的
``inputs:diffuse_color_constant``。

用法::

    cd ~/IsaacLab
    ./isaaclab.sh -p ~/crp-workstation-sim/scripts/apply_urdf_colors_to_usd.py \\
        ~/crp-workstation-sim/assets/robot/.../RC09-05_left.urdf \\
        ~/crp-workstation-sim/assets/usd/robot/left_arm.usd \\
        --headless
"""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Apply URDF visual colors to converted robot USD.")
parser.add_argument("urdf", type=str, help="Source URDF path.")
parser.add_argument("usd", type=str, help="Output robot USD path (e.g. left_arm.usd).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import Gf, Usd


def parse_urdf_colors(urdf_path: Path) -> dict[str, tuple[float, float, float]]:
    """Return link name -> RGB (0-1) from first visual material in each link."""
    root = ET.parse(urdf_path).getroot()
    colors: dict[str, tuple[float, float, float]] = {}
    for link in root.findall("link"):
        name = link.get("name")
        if not name:
            continue
        for visual in link.findall("visual"):
            material = visual.find("material")
            if material is None:
                continue
            color = material.find("color")
            if color is None:
                continue
            parts = color.get("rgba", "1 1 1 1").split()
            if len(parts) < 3:
                continue
            colors[name] = (float(parts[0]), float(parts[1]), float(parts[2]))
            break
    return colors


def resolve_base_usd(usd_path: Path) -> Path:
    base = usd_path.parent / "configuration" / f"{usd_path.stem}_base.usd"
    if not base.is_file():
        raise FileNotFoundError(f"Expected converted base USD: {base}")
    return base


def apply_colors(base_usd: Path, colors: dict[str, tuple[float, float, float]]) -> dict[str, int]:
    stage = Usd.Stage.Open(str(base_usd))
    link_re = re.compile(r"/visuals/([^/]+)/")
    counts: dict[str, int] = {}

    for prim in stage.Traverse():
        if prim.GetTypeName() != "Shader":
            continue
        match = link_re.search(str(prim.GetPath()))
        if not match:
            continue
        link = match.group(1)
        rgb = colors.get(link)
        if rgb is None:
            continue
        attr = prim.GetAttribute("inputs:diffuse_color_constant")
        if not attr:
            continue
        attr.Set(Gf.Vec3f(*rgb))
        counts[link] = counts.get(link, 0) + 1

    if not counts:
        raise RuntimeError(f"No visual shaders updated in {base_usd}. Check link names vs URDF.")

    stage.GetRootLayer().Save()
    return counts


def main() -> None:
    urdf_path = Path(args_cli.urdf).resolve()
    usd_path = Path(args_cli.usd).resolve()
    if not urdf_path.is_file():
        raise FileNotFoundError(urdf_path)
    if not usd_path.is_file():
        raise FileNotFoundError(usd_path)

    colors = parse_urdf_colors(urdf_path)
    if not colors:
        raise RuntimeError(f"No visual colors found in {urdf_path}")

    base_usd = resolve_base_usd(usd_path)
    counts = apply_colors(base_usd, colors)

    print(f"[colors] URDF: {urdf_path}", flush=True)
    print(f"[colors] patched: {base_usd}", flush=True)
    for link in sorted(counts):
        rgb = colors[link]
        print(f"  {link}: rgb={rgb} ({counts[link]} shader(s))", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
