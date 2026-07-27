# CRP RC09-05 机械臂 URDF

来源：`~/下载/RC09-05_urdf.SLDASM/`（SolidWorks URDF Exporter）

| 文件 | 用途 |
|------|------|
| `RC09-05_urdf.SLDASM/urdf/RC09-05_left.urdf` | 左臂（含转接法兰 + 夹爪） |
| `RC09-05_urdf.SLDASM/urdf/RC09-05_right.urdf` | 右臂（`adapter_flange_mount_joint` 绕 Z 转 180°） |
| `RC09-05_urdf.SLDASM/meshes/` | 连杆与夹爪 STL |

**J2 零位**：`J2_Joint` origin 已烘焙 `rpy=(0, π/2, 0)`，使 URDF 关节角与 CRP/数据集一致（home≈90° 立起）。
Isaac / `DualArmSim` 默认 `init_state` 将 **J2=90°**，预览仍为立起姿；全 0 是 CRP 机械零位（小臂收起）。

**仿真默认关闭 Fabric**（`use_fabric=False`）：Stage 连杆坐标轴会跟 PhysX。
另有 `/World/Debug/PhysXLinkFrames` 调试三色轴（跟 PhysX，不跟 USD rest）。
需要旧行为可加 `--fabric`（坐标轴又可能停在 J2=0）。
腕摄每帧用 Articulation J6 位姿驱动（`sync_wrist_cameras_from_arms`）。

转 USD（Isaac Lab）：

```bash
cd ~/IsaacLab
./isaaclab.sh -p scripts/tools/convert_urdf.py \
  ~/crp-workstation-sim/assets/robot/RC09-05_urdf.SLDASM/urdf/RC09-05_left.urdf \
  ~/crp-workstation-sim/assets/usd/robot/RC09-05_left/RC09-05_left.usd --fix-base --headless
./isaaclab.sh -p scripts/tools/convert_urdf.py \
  ~/crp-workstation-sim/assets/robot/RC09-05_urdf.SLDASM/urdf/RC09-05_right.urdf \
  ~/crp-workstation-sim/assets/usd/robot/RC09-05_right/RC09-05_right.usd --fix-base --headless
```

场景入口仍为 `assets/usd/robot/left_arm.usd` / `right_arm.usd`（符号链接到上述包）。

或一键：`~/crp-workstation-sim/scripts/convert_to_usd.sh`
