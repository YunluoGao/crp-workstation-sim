# CRP 工位仿真 — 接口与任务说明

## robot_type

`crp_arm_dual`

## 控制频率

**16 Hz**（与 `dataset.fps` 一致）

## observation.state（18 维 float32，单位：关节度，ui 0–255）

| 索引 | 键 | 说明 |
|------|-----|------|
| 0–5 | left_j1.pos … left_j6.pos | 左臂关节角 (°) |
| 6–11 | right_j1.pos … right_j6.pos | 右臂关节角 (°) |
| 12 | left_ui50 | 左夹爪开合 0=闭 255=开 |
| 13 | left_ui57 | 左夹爪速度反馈 |
| 14 | left_ui58 | 左夹爪力矩反馈 |
| 15 | right_ui50 | 右夹爪开合 |
| 16 | right_ui57 | 右夹爪速度反馈 |
| 17 | right_ui58 | 右夹爪力矩反馈 |

## action（14 维 float32）

12 关节角 (°) + `left_ui50` + `right_ui50`（无 ui57/58）

## 图像（uint8 RGB，HWC）

| LeRobot key | 分辨率 H×W | 真机 |
|-------------|------------|------|
| observation.images.top | 480 × 640 | Orbbec 顶视 |
| observation.images.left_wrist | 480 × 848 | RealSense 左腕 |
| observation.images.right_wrist | 480 × 848 | RealSense 右腕 |

## 真机网络（仿真不需 IP，仅作参考）

- 左臂 CRP：`192.168.0.100`（GJ 寄存器 10）
- 右臂 CRP：`192.168.0.101`（GJ 寄存器 20）

## 训练用 single_task 示例（与数据集必须一字不差）

录数时在 `CRP_DUAL_ARM.md` 中使用过的任务描述，例如：

- `Right arm: pick part, place in center yellow box, retreat.`
- `Left arm: grasp gray top, rotate 90deg CW, place on left base, release, retreat.`
- `Dual-arm assembly: right seats part in center yellow box; left rotates gray top 90deg CW, lifts with box to left base, releases.`

部署 SmolVLA / PI0 时 `--single_task` 必须与训练集一致。

## 参考数据集

- repo_id: `user/20260630_gyl_fixed_merged`
- path: `~/.cache/huggingface/lerobot/user/20260630_gyl_fixed_merged`
- episodes: 120, frames: 59110

## 仿真不包含

- SO101 主臂 → GP 遥操作映射（录数用，仿真直接关节控制）
- GJ 轨迹执行器（真机 `CrpDualGjExecutor`）
