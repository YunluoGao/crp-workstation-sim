#!/usr/bin/env python3
"""Convert CRP arm URDF → USD with PhysX Mimic joints enabled.

Isaac Lab maps ``UrdfConverterCfg.convert_mimic_joints_to_normal_joints``
directly to ``ImportConfig.set_parse_mimic(...)``. Isaac Sim semantics:

  set_parse_mimic(True)  → create PhysxMimicJointAPI (keep URDF <mimic>)
  set_parse_mimic(False) → treat fingers as independent revolute joints

We subclass the converter and always call ``set_parse_mimic(True)`` so the
Lab field name cannot invert the intended behavior.
"""

from __future__ import annotations

import argparse
import contextlib
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Convert CRP arm URDF to USD with mimic parsing.")
parser.add_argument("input", type=str, help="Input URDF path.")
parser.add_argument("output", type=str, help="Output USD path.")
parser.add_argument("--merge-joints", action="store_true", default=False)
parser.add_argument("--fix-base", action="store_true", default=False)
parser.add_argument("--joint-stiffness", type=float, default=100.0)
parser.add_argument("--joint-damping", type=float, default=1.0)
parser.add_argument(
    "--joint-target-type",
    type=str,
    default="position",
    choices=["position", "velocity", "none"],
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb
import isaacsim.core.utils.stage as stage_utils
import omni.kit.app
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.utils.assets import check_file_path
from isaaclab.utils.dict import print_dict


class MimicAwareUrdfConverter(UrdfConverter):
    """Force PhysX mimic joints regardless of Lab cfg naming."""

    def _get_urdf_import_config(self):
        import_config = super()._get_urdf_import_config()
        import_config.set_parse_mimic(True)
        print("[convert] set_parse_mimic(True) → PhysX Mimic Joints", flush=True)
        return import_config


def main() -> None:
    urdf_path = args_cli.input
    if not os.path.isabs(urdf_path):
        urdf_path = os.path.abspath(urdf_path)
    if not check_file_path(urdf_path):
        raise ValueError(f"Invalid file path: {urdf_path}")

    dest_path = args_cli.output
    if not os.path.isabs(dest_path):
        dest_path = os.path.abspath(dest_path)

    cfg = UrdfConverterCfg(
        asset_path=urdf_path,
        usd_dir=os.path.dirname(dest_path),
        usd_file_name=os.path.basename(dest_path),
        fix_base=args_cli.fix_base,
        merge_fixed_joints=args_cli.merge_joints,
        force_usd_conversion=True,
        # Lab name is misleading; we override via MimicAwareUrdfConverter anyway.
        convert_mimic_joints_to_normal_joints=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=args_cli.joint_stiffness,
                damping=args_cli.joint_damping,
            ),
            target_type=args_cli.joint_target_type,
        ),
    )

    print("-" * 80)
    print(f"Input URDF: {urdf_path}")
    print("URDF importer config:")
    print_dict(cfg.to_dict(), nesting=0)
    print("-" * 80)

    converter = MimicAwareUrdfConverter(cfg)
    print(f"Generated USD: {converter.usd_path}")
    print("-" * 80)

    carb_settings = carb.settings.get_settings()
    local_gui = carb_settings.get("/app/window/enabled")
    livestream_gui = carb_settings.get("/app/livestream/enabled")
    if local_gui or livestream_gui:
        stage_utils.open_stage(converter.usd_path)
        app = omni.kit.app.get_app_interface()
        with contextlib.suppress(KeyboardInterrupt):
            while app.is_running():
                app.update()


if __name__ == "__main__":
    main()
    simulation_app.close()
