#!/usr/bin/env python3
"""为 STL 转换后的 props USD 写入显示颜色。

用法::

    cd ~/IsaacLab
    ./isaaclab.sh -p ~/crp-workstation-sim/scripts/apply_prop_colors_to_usd.py --headless

TOP 按 mesh 高度中位面拆成上半（灰）/ 下半（黑）两个子 mesh。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROPS_USD = ROOT / "assets" / "usd" / "props"

parser = argparse.ArgumentParser(description="Apply display colors to prop USD files.")
parser.add_argument(
    "--props-dir",
    type=str,
    default=str(DEFAULT_PROPS_USD),
    help="Directory containing prop USD subfolders.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

# RGB 0–1
TOP_UPPER_GRAY = (0.33333, 0.34510, 0.36863)  # RGB(85, 88, 94)
PURE_BLACK = (0.0, 0.0, 0.0)
BRIGHT_YELLOW = (1.0, 0.92, 0.0)
WHITE = (1.0, 1.0, 1.0)

SOLID_PROP_COLORS: dict[str, tuple[float, float, float]] = {
    "MID": BRIGHT_YELLOW,
    "BOTTOM": WHITE,
    "TOP_BASE": WHITE,
}


def _set_omni_pbr_diffuse(shader_prim, rgb: tuple[float, float, float]) -> None:
    attr = shader_prim.GetAttribute("inputs:diffuse_color_constant")
    if attr:
        attr.Set(Gf.Vec3f(*rgb))


def _find_mesh_shader(stage: Usd.Stage) -> Usd.Prim | None:
    for prim in stage.Traverse():
        if prim.GetTypeName() == "Shader":
            attr = prim.GetAttribute("inputs:diffuse_color_constant")
            if attr:
                return prim
    return None


def apply_solid_color(usd_path: Path, rgb: tuple[float, float, float]) -> None:
    stage = Usd.Stage.Open(str(usd_path))
    shader = _find_mesh_shader(stage)
    if shader is None:
        raise RuntimeError(f"No OmniPBR shader in {usd_path}")
    _set_omni_pbr_diffuse(shader, rgb)
    stage.GetRootLayer().Save()


def _bind_material(mesh_prim: Usd.Prim, material: UsdShade.Material) -> None:
    UsdShade.MaterialBindingAPI(mesh_prim).Bind(material)


def _duplicate_material(stage: Usd.Stage, src_mat_path: str, dest_mat_path: str) -> UsdShade.Material:
    layer = stage.GetRootLayer()
    if stage.GetPrimAtPath(dest_mat_path):
        stage.RemovePrim(dest_mat_path)
    Sdf.CopySpec(layer, Sdf.Path(src_mat_path), layer, Sdf.Path(dest_mat_path))
    return UsdShade.Material(stage.GetPrimAtPath(dest_mat_path))


def patch_top_bicolor(usd_path: Path, upper_rgb: tuple[float, float, float], lower_rgb: tuple[float, float, float]) -> bool:
    """If TOP was already split, update upper/lower shader colors."""
    stage = Usd.Stage.Open(str(usd_path))
    patched = False
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Shader":
            continue
        path = str(prim.GetPath())
        if path.endswith("/UpperMaterial/DefaultMaterial"):
            _set_omni_pbr_diffuse(prim, upper_rgb)
            patched = True
        elif path.endswith("/LowerMaterial/DefaultMaterial"):
            _set_omni_pbr_diffuse(prim, lower_rgb)
            patched = True
    if patched:
        stage.GetRootLayer().Save()
    return patched


def split_top_bicolor(
    usd_path: Path,
    upper_rgb: tuple[float, float, float],
    lower_rgb: tuple[float, float, float],
) -> None:
    stage = Usd.Stage.Open(str(usd_path))
    mesh_prim = None
    for prim in stage.Traverse():
        if prim.GetTypeName() == "Mesh" and "mesh_upper" not in str(prim.GetPath()):
            mesh_prim = prim
            break
    if mesh_prim is None:
        raise RuntimeError(f"No mesh in {usd_path}")

    src_mesh = UsdGeom.Mesh(mesh_prim)
    points = src_mesh.GetPointsAttr().Get()
    counts = src_mesh.GetFaceVertexCountsAttr().Get()
    indices = list(src_mesh.GetFaceVertexIndicesAttr().Get())
    z_vals = [p[2] for p in points]
    z_mid = (min(z_vals) + max(z_vals)) * 0.5

    upper_counts: list[int] = []
    upper_indices: list[int] = []
    lower_counts: list[int] = []
    lower_indices: list[int] = []
    offset = 0
    for count in counts:
        face = indices[offset : offset + count]
        cz = sum(points[i][2] for i in face) / count
        if cz >= z_mid:
            upper_counts.append(count)
            upper_indices.extend(face)
        else:
            lower_counts.append(count)
            lower_indices.extend(face)
        offset += count

    parent_path = mesh_prim.GetPath().GetParentPath()
    src_shader = _find_mesh_shader(stage)
    if src_shader is None:
        raise RuntimeError(f"No shader in {usd_path}")
    src_mat_path = str(src_shader.GetPath().GetParentPath())
    looks_path = parent_path.AppendPath("Looks")

    upper_mat_path = str(looks_path.AppendPath("UpperMaterial"))
    lower_mat_path = str(looks_path.AppendPath("LowerMaterial"))
    upper_mat = _duplicate_material(stage, src_mat_path, upper_mat_path)
    lower_mat = _duplicate_material(stage, src_mat_path, lower_mat_path)

    upper_shader = stage.GetPrimAtPath(f"{upper_mat_path}/DefaultMaterial")
    lower_shader = stage.GetPrimAtPath(f"{lower_mat_path}/DefaultMaterial")
    _set_omni_pbr_diffuse(upper_shader, upper_rgb)
    _set_omni_pbr_diffuse(lower_shader, lower_rgb)

    def _make_split_mesh(name: str, face_counts, face_indices) -> Usd.Prim:
        path = str(parent_path.AppendPath(name))
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
        split = UsdGeom.Mesh.Define(stage, path)
        split.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
        split.CreateFaceVertexCountsAttr(face_counts)
        split.CreateFaceVertexIndicesAttr(face_indices)
        if src_mesh.GetNormalsAttr().HasAuthoredValue():
            split.CreateNormalsAttr(src_mesh.GetNormalsAttr().Get())
            split.SetNormalsInterpolation(src_mesh.GetNormalsInterpolation())
        split.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        return split.GetPrim()

    upper_mesh = _make_split_mesh("mesh_upper", upper_counts, upper_indices)
    lower_mesh = _make_split_mesh("mesh_lower", lower_counts, lower_indices)
    _bind_material(upper_mesh, upper_mat)
    _bind_material(lower_mesh, lower_mat)

    UsdGeom.Imageable(mesh_prim).GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    stage.GetRootLayer().Save()


def main() -> None:
    props_dir = Path(args_cli.props_dir).resolve()
    for name, rgb in SOLID_PROP_COLORS.items():
        usd = props_dir / name / f"{name}.usd"
        if not usd.is_file():
            print(f"[skip] missing {usd}", flush=True)
            continue
        apply_solid_color(usd, rgb)
        print(f"[colors] {name}: rgb={rgb} -> {usd}", flush=True)

    top_usd = props_dir / "TOP" / "TOP.usd"
    if top_usd.is_file():
        if patch_top_bicolor(top_usd, TOP_UPPER_GRAY, PURE_BLACK):
            print(
                f"[colors] TOP patched upper={TOP_UPPER_GRAY} lower={PURE_BLACK} -> {top_usd}",
                flush=True,
            )
        else:
            split_top_bicolor(top_usd, TOP_UPPER_GRAY, PURE_BLACK)
            print(
                f"[colors] TOP: upper={TOP_UPPER_GRAY} lower={PURE_BLACK} -> {top_usd}",
                flush=True,
            )


if __name__ == "__main__":
    main()
    simulation_app.close()
