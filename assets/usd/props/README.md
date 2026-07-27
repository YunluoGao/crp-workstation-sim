# 零件 USD（请用子目录里的文件，不要用旧的 props/*.usd 平铺文件）

转换后路径（每个零件独立目录）：

| 零件 | 打开这个文件 |
|------|-------------|
| 上 (TOP) | `assets/usd/props/TOP/TOP.usd` |
| 下 (BOTTOM) | `assets/usd/props/BOTTOM/BOTTOM.usd` |
| 中 (MID) | `assets/usd/props/MID/MID.usd` |
| 上底座 (TOP_BASE) | `assets/usd/props/TOP_BASE/TOP_BASE.usd` |

**一键预览（机械臂 + 4 零件）：**  
`assets/usd/preview_scene.usd`

STL 需在 SolidWorks 中按参考坐标系（底面中心）导出；转换仅 mm→m 缩放，不改参考点、不旋转。

| 零件 | 碰撞 | 刚体 |
|------|------|------|
| TOP_BASE、BOTTOM | triangle mesh simplification（保留凹槽/细节） | kinematic |
| TOP、MID | convex decomposition | dynamic |

```bash
cd ~/IsaacLab
./isaaclab.sh -p ~/crp-workstation-sim/scripts/convert_props_to_usd.py --headless
```
