# 零件 STL（毫米）

从 SolidWorks 按 **坐标系1（底面中心）** 导出，放入此目录：

- `TOP.STL` / `MID.STL` / `TOP_BASE.STL` / `BOTTOM.STL`

转换 USD（保留 STL 参考点，仅 mm→m）：

```bash
cd ~/IsaacLab
./isaaclab.sh -p ~/crp-workstation-sim/scripts/convert_props_to_usd.py --headless
```

TOP_BASE、BOTTOM 使用 mesh 碰撞 + kinematic；TOP、MID 使用 convex decomposition + dynamic。
