#!/usr/bin/env python3
"""校验 CRP 仿真资产：URDF 存在且 mesh 路径可解析。"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "assets" / "robot"
PROPS_DIR = ROOT / "assets" / "props"
WORKSTATION_DIR = ROOT / "assets" / "workstation"

URDF_PKG = ROBOT_DIR / "RC09-05_urdf.SLDASM" / "urdf"
URDF_CANDIDATES = (
    "RC09-05_left.urdf",
    "RC09-05_right.urdf",
    "left_arm.urdf",
    "right_arm.urdf",
    "crp_arm.urdf",
)


def find_urdfs() -> list[Path]:
    found: list[Path] = []
    for name in URDF_CANDIDATES:
        for base in (ROBOT_DIR, URDF_PKG):
            p = base / name
            if p.is_file():
                found.append(p)
    found.extend(sorted(URDF_PKG.glob("*.urdf")))
    # dedupe
    seen: set[Path] = set()
    out: list[Path] = []
    for p in found:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def mesh_paths_from_urdf(urdf: Path) -> list[Path]:
    tree = ET.parse(urdf)
    root = tree.getroot()
    paths: list[Path] = []
    for mesh in root.iter("mesh"):
        fn = mesh.get("filename")
        if not fn:
            continue
        # package:// 或 ros 路径暂不解析
        if fn.startswith("package://") or fn.startswith("file://"):
            paths.append(Path(fn))
            continue
        p = Path(fn)
        if not p.is_absolute():
            p = (urdf.resolve().parent / p).resolve()
        paths.append(p)
    return paths


def check_dir_has_mesh_or_stl(d: Path, label: str) -> bool:
    stl = list(d.glob("**/*.stl")) + list(d.glob("**/*.STL"))
    ok = len(stl) > 0
    status = "OK" if ok else "MISSING"
    print(f"  [{status}] {label}: {len(stl)} STL file(s) under {d.relative_to(ROOT)}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Check CRP workstation sim assets")
    parser.add_argument("--strict", action="store_true", help="Fail if props/workstation empty")
    args = parser.parse_args()

    print(f"Root: {ROOT}\n")

    errors = 0
    warnings = 0

    urdfs = find_urdfs()
    if not urdfs:
        print(f"  [MISSING] No URDF in {ROBOT_DIR.relative_to(ROOT)}/")
        print(f"            Expected one of: {', '.join(URDF_CANDIDATES)}")
        errors += 1
    else:
        for urdf in urdfs:
            print(f"  [OK] URDF: {urdf.relative_to(ROOT)}")
            meshes = mesh_paths_from_urdf(urdf)
            if not meshes:
                print("        (no <mesh> tags found)")
            for mp in meshes:
                if str(mp).startswith("package://") or str(mp).startswith("file://"):
                    print(f"        [SKIP] unresolved URI: {mp}")
                    warnings += 1
                    continue
                if mp.is_file():
                    print(f"        [OK] mesh: {mp.relative_to(ROOT) if mp.is_relative_to(ROOT) else mp}")
                else:
                    print(f"        [MISSING] mesh: {mp}")
                    errors += 1

    print()
    props_ok = check_dir_has_mesh_or_stl(PROPS_DIR, "props")
    ws_ok = check_dir_has_mesh_or_stl(WORKSTATION_DIR, "workstation")
    if args.strict:
        if not props_ok:
            errors += 1
        if not ws_ok:
            errors += 1
    else:
        if not props_ok:
            warnings += 1
        if not ws_ok:
            warnings += 1

    print()
    if errors:
        print(f"Result: FAIL ({errors} error(s), {warnings} warning(s))")
        return 1
    if warnings:
        print(f"Result: OK with warnings ({warnings} warning(s)) — copy URDF/STL to assets/ then re-run")
        return 0
    print("Result: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
