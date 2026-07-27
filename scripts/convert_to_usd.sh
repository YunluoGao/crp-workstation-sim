#!/usr/bin/env bash
# URDF / STL → USD（需在 lerobot-arena 环境、IsaacLab 目录下运行）
set -euo pipefail

export TERM="${TERM:-xterm-256color}"

ISAACLAB="${ISAACLAB:-$HOME/IsaacLab}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/assets/usd"
HEADLESS="${HEADLESS:-true}"

HEADLESS_FLAG=""
if [[ "${HEADLESS}" == "true" ]]; then
  HEADLESS_FLAG="--headless"
fi

URDF_DIR="${ROOT}/assets/robot/RC09-05_urdf.SLDASM/urdf"
mkdir -p "${OUT}/robot" "${OUT}/props"

cd "${ISAACLAB}"

# Arms use convert_arm_urdf.py so URDF <mimic> becomes PhysX Mimic (finger linkage).
# Write into package dirs so configuration/*.usd stay next to the stage USD.
mkdir -p "${OUT}/robot/RC09-05_left" "${OUT}/robot/RC09-05_right"
echo "=== 1/3 左臂 URDF → USD (parse_mimic=True) ==="
./isaaclab.sh -p "${ROOT}/scripts/convert_arm_urdf.py" \
  "${URDF_DIR}/RC09-05_left.urdf" "${OUT}/robot/RC09-05_left/RC09-05_left.usd" \
  --fix-base ${HEADLESS_FLAG}
./isaaclab.sh -p "${ROOT}/scripts/apply_urdf_colors_to_usd.py" \
  "${URDF_DIR}/RC09-05_left.urdf" "${OUT}/robot/RC09-05_left/RC09-05_left.usd" \
  ${HEADLESS_FLAG}
# 默认关节角 = CRP home（J2=90°）：ASCII 叠加层 + 场景入口（勿用裸 symlink）
bash "${ROOT}/scripts/write_arm_home_pose_usd.sh" \
  "${OUT}/robot/RC09-05_left" left "${OUT}/robot/left_arm.usd"
# 可选：同时写入 physics 层（需可写）；失败不阻断
./isaaclab.sh -p "${ROOT}/scripts/set_usd_default_joint_pose.py" \
  "${OUT}/robot/RC09-05_left/RC09-05_left.usd" \
  ${HEADLESS_FLAG} || echo "[warn] set_usd_default_joint_pose left failed (ASCII overlay still applied)"

echo "=== 2/3 右臂 URDF → USD (parse_mimic=True) ==="
./isaaclab.sh -p "${ROOT}/scripts/convert_arm_urdf.py" \
  "${URDF_DIR}/RC09-05_right.urdf" "${OUT}/robot/RC09-05_right/RC09-05_right.usd" \
  --fix-base ${HEADLESS_FLAG}
./isaaclab.sh -p "${ROOT}/scripts/apply_urdf_colors_to_usd.py" \
  "${URDF_DIR}/RC09-05_right.urdf" "${OUT}/robot/RC09-05_right/RC09-05_right.usd" \
  ${HEADLESS_FLAG}
bash "${ROOT}/scripts/write_arm_home_pose_usd.sh" \
  "${OUT}/robot/RC09-05_right" right "${OUT}/robot/right_arm.usd"
./isaaclab.sh -p "${ROOT}/scripts/set_usd_default_joint_pose.py" \
  "${OUT}/robot/RC09-05_right/RC09-05_right.usd" \
  ${HEADLESS_FLAG} || echo "[warn] set_usd_default_joint_pose right failed (ASCII overlay still applied)"

echo "=== 3/3 零件 STL → USD（mm→m, scale=0.001）==="
./isaaclab.sh -p "${ROOT}/scripts/convert_props_to_usd.py" ${HEADLESS_FLAG}
./isaaclab.sh -p "${ROOT}/scripts/apply_prop_colors_to_usd.py" ${HEADLESS_FLAG}

echo "Done. USD 输出:"
find "${OUT}" -name '*.usd' -o -name '*.usda' | sort
