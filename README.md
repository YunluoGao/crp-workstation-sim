# CRP 工位仿真（Isaac Lab + LeRobot）

CRP 双臂工位的 Isaac 仿真工程：资产、场景配置与脚本。与真机录数 / 训练 / 部署的观测–动作接口对齐。

本仓库**只包含业务工程**。NVIDIA 上游框架请单独 clone，不要与本仓合并。

## 软件栈关系

```
Isaac Sim（NVIDIA）
  └── Isaac Lab          https://github.com/isaac-sim/IsaacLab
        └── Isaac Lab Arena   https://github.com/isaac-sim/IsaacLab-Arena
              └── conda 环境：lerobot-arena
                    └── 本仓库 crp-workstation-sim
```

| 组件 | 职责 | 是否推入本仓 |
|------|------|--------------|
| Isaac Lab | 仿真 API、`isaaclab.sh`、URDF/Mesh→USD | 否（官方仓） |
| Isaac Lab Arena | 可组合环境、评测、对接 LeRobot | 否（官方仓） |
| **本仓库** | CRP 双臂资产、位姿、预览与观测脚本 | **是** |

脚本通过 Isaac Lab 启动，例如：

```bash
cd ~/IsaacLab
./isaaclab.sh -p ~/crp-workstation-sim/scripts/preview_scene.py
```

当前业务代码直接使用 `isaaclab.*` API；与 Arena 的交集主要是共用 `lerobot-arena` 环境与后续评测/EnvHub 路径。

## 目录结构

```
crp-workstation-sim/
├── assets/
│   ├── robot/          # URDF + mesh
│   ├── props/          # 零件 / 工装 STL
│   ├── workstation/    # 桌面、支架等
│   └── usd/            # 已转换 USD（随仓一并上传）
├── measurements/       # 实测几何与相机外参
├── configs/            # 场景默认 / 预览配置
├── scripts/            # 校验、转换、预览、phase 脚本
├── outputs/            # 运行输出 / 预览截图等
├── notes.md            # state / action / 相机接口说明
└── README.md
```

## 依赖与版本钉

在能复现的机器上建议固定：

| 依赖 | 建议 |
|------|------|
| Isaac Sim | 与所用 Isaac Lab 发行说明一致 |
| Isaac Lab | 本机开发参考 `VERSION` ≈ **2.3.0**（`~/IsaacLab`） |
| Isaac Lab Arena | 官方仓；用于创建/对齐 `lerobot-arena` |
| Conda 环境 | `lerobot-arena` |
| Python | 跟随 Lab / Arena 文档（通常 3.11） |

克隆上游（示例路径）：

```bash
git clone https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
git clone https://github.com/isaac-sim/IsaacLab-Arena.git ~/IsaacLab-Arena
# 按 Arena / Lab 文档安装 Isaac Sim，并创建 conda 环境 lerobot-arena
```

本仓库：

```bash
git clone <your-fork-or-org>/crp-workstation-sim.git ~/crp-workstation-sim
cd ~/crp-workstation-sim
```

## 仓库内容

本仓**全部上传**（含 `assets/robot`、`assets/usd`、`outputs` 等），无 `.gitignore`。仓库体量约数 GB；推送到 GitHub 时若单文件超限，再视情况启用 Git LFS。

克隆后若已有完整 `assets/usd/`，可直接预览，不必先跑转换。需要重建 USD 时再执行 `scripts/convert_to_usd.sh`。

## 快速开始

### 1. 校验源资产

```bash
cd ~/crp-workstation-sim
conda activate lerobot-arena   # 若仅跑 check，系统 Python 也可
python scripts/check_assets.py
```

### 2. URDF / STL → USD

```bash
conda activate lerobot-arena
export ACCEPT_EULA=Y PRIVACY_CONSENT=Y
~/crp-workstation-sim/scripts/convert_to_usd.sh
```

或手动见 `assets/robot/README.md`。

### 3. 预览整站场景

```bash
conda activate lerobot-arena
export ACCEPT_EULA=Y PRIVACY_CONSENT=Y
cd ~/IsaacLab
./isaaclab.sh -p ~/crp-workstation-sim/scripts/preview_scene.py
```

- 位姿：`configs/scene_preview.yaml`
- 零件 USD 用子目录版：`assets/usd/props/TOP/TOP.usd`（不要用旧扁平路径）
- 首次加载机械臂 USD 可能需 1–2 分钟

保存合成 stage：

```bash
./isaaclab.sh -p ~/crp-workstation-sim/scripts/preview_scene.py \
  --save-stage assets/usd/scenes/crp_preview.usd
```

无头生成静态预览 USD：

```bash
./isaaclab.sh -p ~/crp-workstation-sim/scripts/inspect_and_preview_scene.py --headless
```

## 常用脚本

| 脚本 | 用途 |
|------|------|
| `check_assets.py` | 检查 URDF/mesh/STL 路径 |
| `convert_to_usd.sh` | 一键 URDF/STL→USD + 上色/home 位姿 |
| `preview_scene.py` | 交互预览双臂 + 零件 |
| `preview_cameras.py` | 相机画面预览 |
| `run_phase1_obs.py` | 观测管线 |
| `run_phase2_act.py` | 策略动作回放 / 闭环相关 |
| `smoke_act_policy.py` | 在 `lerobot-arena` 中冒烟测 ACT checkpoint |

均需在激活 `lerobot-arena` 后，用 `~/IsaacLab/isaaclab.sh -p ...` 启动（shell 脚本除外）。

## 与真机 / LeRobot 对齐

详情见 [`notes.md`](notes.md)。摘要：

| 项目 | 约定 |
|------|------|
| `robot_type` | `crp_arm_dual` |
| 控制频率 | **16 Hz**（与 `dataset.fps` 一致） |
| `observation.state` | 18 维 float32（双臂关节° + 夹爪 ui） |
| `action` | 14 维 float32（12 关节° + 左右 `ui50`） |
| 图像 | top 480×640；left/right_wrist 480×848 |

| 侧 | 代码 / 环境 |
|----|-------------|
| 真机录数 / 训练 / 部署 | `lerobot_duo_arm` 等 |
| 仿真 | 本仓 + `lerobot-arena` |

参考数据集：`user/20260630_gyl_fixed_merged`。

仿真**不包含**：SO101→GP 遥操作映射、真机 `CrpDualGjExecutor`。

## 资产摆放约定

1. **机械臂 URDF** → `assets/robot/`  
   - 当前：`RC09-05_urdf.SLDASM/urdf/RC09-05_{left,right}.urdf`
2. **零件 STL** → `assets/props/`（如 `TOP.STL`、`MID.STL`）
3. **工位** → `assets/workstation/`
4. 实测 → `measurements/*.yaml`（基座位姿、相机外参、关节限位等）

## 许可与上游

- 本仓库业务代码与自有资产：按你们组织约定声明（推送前自行补充 `LICENSE`）。
- Isaac Lab / Isaac Lab Arena / Isaac Sim：遵循各自 NVIDIA / 开源许可证，**勿把上游源码整仓并入本仓库再发布**。
