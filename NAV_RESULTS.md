# 三场景导航验证结果（easy / medium / hard）

用本栈（pre_work 语义桥接 + elevation_mapping_cupy + move_base_flex/TEB）在 Offroad-Nav
的三套官方场景跑定点导航，目标点取上游 README 的 10/20/30 m 示例（`map` 帧）。

## 结果

| 场景 | 地形/障碍 | 目标点 (x, y) | 结果 | 落点误差 |
|------|-----------|---------------|------|----------|
| easy | 平地 + 81 方块 | (10.74, −6.22) ≈10 m | ✅ | 0.90 m |
| easy | 同上 | (20.48, 13.22) ≈20 m | ✅ | 0.88 m |
| easy | 同上 | (30.95, −13.47) ≈30 m | ✅ | 0.09 m |
| medium | 平地 + 74 树 / 28 岩石 | (10.74, −6.22) ≈10 m | ✅ | 0.23 m |
| hard | 起伏地形(3 m) + 树石 + 植被 | (10.74, −6.22) ≈10 m | ✅ | 0.37 m |
| hard | 同上（最新重跑，origin→10 m→20 m 连续两段） | (20.48, 13.22) ≈20 m | ✅ | 0.55 m |

最新 hard 重跑的轨迹图见 `Offroad-Nav/figs/fig4_final.png`，
原始数据 `Offroad-Nav/nav_runs/hard_g20/`（由 `scripts/run_isaacenv.py --record --output-dir .../nav_runs` 采集）。

判定标准：`/move_base_flex/move_base/status` 出现在线 `status: 3` 且
`text: "Action \"move_base\" succeeded!"`。

## 关键修复：相机静态 TF 的旋转必须用「光学系」

`nav_bridge` 输出的点云 `frame_id = struct_zed_support_link`，该帧需一条静态 TF 接进 TF 树。

- **平移**：取自 easy.usd 的真实外参 `0.9991407, 0.0807123, 0.6951989`
  （medium/hard 引用同一 `barakuda.usd`，相对 base_link 的外参相同）
- **旋转**：必须是相机**光学系**约定（x 右 / y 下 / z 前），即四元数 `0.5 -0.5 0.5 -0.5`

```xml
<node pkg="tf" type="static_transform_publisher" name="base_to_struct_zed_support"
      args="0.9991407 0.0807123 0.6951989 0.5 -0.5 0.5 -0.5 base_link struct_zed_support_link 100"/>
```

（已固化在 `nav_stack/src/Barakuda/barakuda_bringup/launch/vln_bringup.launch`）

### 为什么

若直接用 USD 里的挂载旋转，点云会被整体倾斜，高程图 `csf_gpu` 图层会把大片平地判成障碍：

| | 障碍占比 (`csf_gpu > 0.3`) | 表现 |
|---|---|---|
| 修复前（USD 旋转） | 41% | TEB 在障碍前原地震荡 / 顶住不动 |
| 修复后（光学系旋转） | 3% | 平滑到达目标 |

诊断方法：把 `/semantic_costmap/points` 变换到 `odom` 帧，看 z 分布是否紧贴地面
（修复前 z 达 +15 m，修复后地面临近 z≈0）。

## 其它注意事项

- 下发目标建议用 `rostopic pub` 到 `/move_base_flex/move_base/goal`（上游 README 写法），
  比 actionlib 客户端更稳；残留客户端较多时 actionlib 的 `wait_for_server` 会超时。
- **切换场景后必须重启 bridge 与导航栈**：Isaac 重启导致仿真时间归零，bridge 的
  `message_filters` 会因 "jump back in time" 卡住，不再发布点云。
- 标准运行顺序：改 `--stage` 重启 Isaac → 等 `/clock` 与 `/cam2/*` → 起 bridge →
  起 `vln_bringup.launch` → 发目标。
