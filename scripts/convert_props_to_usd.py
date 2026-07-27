#!/usr/bin/env python3
"""将 props STL（毫米）转为 Isaac USD（米）。

默认：仅 mm→m 缩放，不旋转；保留 STL 导出坐标系（参考点已在 CAD 中设好）。
预览 spawn 时 props 的 orientation 用 [1, 0, 0, 0]，translation 即该参考点世界坐标。

--align-bottom-center：忽略 STL 原点，将 mesh 最低 Z 面（底面）中心对齐 USD 原点。
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
from pathlib import Path

import numpy as np

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(description="Convert prop STLs (mm) to USD (m)")
parser.add_argument(
    "--props-dir",
    type=str,
    default=str(ROOT / "assets" / "props"),
)
parser.add_argument(
    "--out-dir",
    type=str,
    default=str(ROOT / "assets" / "usd" / "props"),
)
parser.add_argument("--scale", type=float, default=0.001, help="mm → m 默认 0.001")
parser.add_argument(
    "--align-bottom-center",
    action="store_true",
    help="将 mesh 底面中心对齐 USD 原点（忽略 STL 内参考点）",
)
parser.add_argument(
    "--density",
    type=float,
    default=112.0,
    help="估算质量用密度 kg/m³（默认 112）。仅写入 USD，不影响显示。",
)
parser.add_argument("--no-mass", action="store_true", help="不写入质量属性")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
from isaaclab.sim.schemas import schemas_cfg

# 固定基座/带凹槽件：mesh 碰撞 + kinematic（PhysX 不允许 dynamic + triangle mesh）
MESH_COLLISION_KINEMATIC_PROPS = frozenset({"TOP_BASE", "BOTTOM"})


def _prop_physics(stem: str, mass: float, no_mass: bool):
    """Return (mass_props, rigid_props, mesh_collision_props, physics note)."""
    if stem in MESH_COLLISION_KINEMATIC_PROPS:
        mesh_collision = schemas_cfg.TriangleMeshSimplificationPropertiesCfg()
        rigid = schemas_cfg.RigidBodyPropertiesCfg(kinematic_enabled=True)
        note = "collision=triangleMeshSimplification kinematic=True"
        if no_mass:
            return None, rigid, mesh_collision, note
        return schemas_cfg.MassPropertiesCfg(mass=mass), rigid, mesh_collision, note

    mesh_collision = schemas_cfg.ConvexDecompositionPropertiesCfg()
    rigid = schemas_cfg.RigidBodyPropertiesCfg()
    note = "collision=convexDecomposition kinematic=False"
    if no_mass:
        return None, rigid, mesh_collision, note
    return schemas_cfg.MassPropertiesCfg(mass=mass), rigid, mesh_collision, note


def _parse_stl_vertices(data: bytes) -> np.ndarray:
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if len(data) >= 84 + n * 50:
            verts: list[tuple[float, float, float]] = []
            off = 84
            for _ in range(n):
                off += 12
                for __ in range(3):
                    verts.append(struct.unpack("<fff", data[off : off + 12]))
                    off += 12
                off += 2
            return np.asarray(verts, dtype=np.float64)

    text = data.decode("utf-8", errors="ignore")
    verts = [
        tuple(map(float, m.groups()))
        for m in re.finditer(
            r"vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)", text
        )
    ]
    if not verts:
        raise ValueError("Cannot parse STL vertices")
    return np.asarray(verts, dtype=np.float64)


def stl_vertices_mm(path: Path) -> np.ndarray:
    return _parse_stl_vertices(path.read_bytes())


def stl_bbox_mm(path: Path) -> tuple[float, float, float, float, float, float]:
    verts = stl_vertices_mm(path)
    return (
        float(verts[:, 0].min()),
        float(verts[:, 0].max()),
        float(verts[:, 1].min()),
        float(verts[:, 1].max()),
        float(verts[:, 2].min()),
        float(verts[:, 2].max()),
    )


def bottom_center_m(verts_m: np.ndarray) -> np.ndarray:
    zmin = verts_m[:, 2].min()
    face = verts_m[np.abs(verts_m[:, 2] - zmin) < 1e-4]
    return face.mean(axis=0)


def compute_bottom_center_transform(
    verts_mm: np.ndarray,
    scale: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float]]:
    """Return (translation, rotation, size_m) with bottom-face center at origin, no rotation."""
    verts_m = verts_mm * scale
    b0 = bottom_center_m(verts_m)
    mn = verts_m.min(axis=0)
    mx = verts_m.max(axis=0)
    size_m = tuple(float(v) for v in (mx - mn))
    translation = tuple(float(v) for v in -b0)
    return translation, (1.0, 0.0, 0.0, 0.0), size_m


def main() -> int:
    props_dir = Path(args_cli.props_dir).resolve()
    out_dir = Path(args_cli.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = args_cli.scale

    stls = sorted(props_dir.glob("*.STL")) + sorted(props_dir.glob("*.stl"))
    if not stls:
        print(f"No STL in {props_dir}", file=sys.stderr)
        return 1

    mode = (
        "bottom-center (min-Z face center, no rotation)"
        if args_cli.align_bottom_center
        else "file-origin (STL export frame, scale only)"
    )

    print(f"Props dir: {props_dir}")
    print(f"Output:    {out_dir}")
    print(f"Scale:     {scale} (mm → m)")
    print(f"Mode:      {mode}\n")

    for stl in stls:
        verts_mm = stl_vertices_mm(stl)
        xmin, xmax, ymin, ymax, zmin, zmax = stl_bbox_mm(stl)
        sx = (xmax - xmin) * scale
        sy = (ymax - ymin) * scale
        sz = (zmax - zmin) * scale

        if args_cli.align_bottom_center:
            translation, rotation, size_m = compute_bottom_center_transform(verts_mm, scale)
            sx, sy, sz = size_m
        else:
            translation = (0.0, 0.0, 0.0)
            rotation = (1.0, 0.0, 0.0, 0.0)

        usd_path = out_dir / stl.stem / f"{stl.stem}.usd"
        usd_path.parent.mkdir(parents=True, exist_ok=True)

        vol_m3 = sx * sy * sz
        mass = vol_m3 * args_cli.density
        mass_props, rigid_props, mesh_collision_props, physics_note = _prop_physics(
            stl.stem, mass, args_cli.no_mass
        )

        cfg = MeshConverterCfg(
            asset_path=str(stl),
            usd_dir=str(usd_path.parent),
            usd_file_name=usd_path.name,
            force_usd_conversion=True,
            make_instanceable=False,
            scale=(scale, scale, scale),
            translation=translation,
            rotation=rotation,
            mass_props=mass_props,
            rigid_props=rigid_props,
            collision_props=schemas_cfg.CollisionPropertiesCfg(collision_enabled=True),
            mesh_collision_props=mesh_collision_props,
        )
        print(f"[convert] {stl.name}")
        print(f"          bbox_mm=({xmin:.1f},{xmax:.1f})×({ymin:.1f},{ymax:.1f})×({zmin:.1f},{zmax:.1f})")
        print(f"          size_m≈({sx:.3f},{sy:.3f},{sz:.3f})")
        print(f"          translation={translation}  rotation={rotation}")
        print(f"          {physics_note}")
        if mass_props:
            print(f"          mass≈{mass:.3f} kg (density={args_cli.density} kg/m³, bbox 体积)")

        converter = MeshConverter(cfg)
        print(f"          -> {converter.usd_path}\n")

    print("Done.")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
