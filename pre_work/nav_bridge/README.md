# nav_bridge — 接入 Offroad-Nav 的语义代价桥

把「语义分割 → 导航代价」的结果以 **PointCloud2** 形式喂给 Offroad-Nav 的
`elevation_mapping_cupy`，从而**不改动** Offroad-Nav 的 `nav_stack` 源码即可复用
move_base_flex / TEB / costmap。

```
Isaac Sim (mono)                 thesis_vln                      Offroad-Nav
─────────────────────────────────────────────────────────────────────────
/cam2/rgb     ───────▶  分割模型 → cost 图  ─┐
/cam2/depth   ───────▶  反投影 (xyz)        ─┼──▶ /semantic_costmap/points
/cam2/camera_info ───▶  内参                ─┘         │
                                                      ▼
                                        elevation_mapping_cupy (config/vln)
                                                      ▼
                                          move_base_flex + TEB → /cmd_vel
```

## 一、代码结构

| 文件 | 职责 | 依赖 ROS |
|---|---|---|
| `nav_bridge/pointcloud.py` | 深度反投影、点云校验、栅格投影 | ❌ 纯 NumPy |
| `nav_bridge/semantics.py` | cost 查表、灰度 RGB 编码、最近邻缩放 | ❌ 纯 NumPy |
| `nav_bridge/pipeline.py` | 分割 → cost → 点云（注入式模型） | ❌ 纯 NumPy |
| `nav_bridge/config.py` | 运行参数 | ❌ |
| `nav_bridge/bridge_node.py` | ROS 节点外壳（订阅/发布/参数） | ✅ rospy |
| `nav_bridge/launch/semantic_bridge.launch` | 启动文件 | ✅ |
| `nav_bridge/reactive_driver_node.py` | 自驱节点：RGB → 代价图 → 像素空间 A* → `/cmd_vel` | ✅ rospy |
| `nav_bridge/launch/reactive_driver.launch` | 自驱启动文件 | ✅ |
| `scripts/test_bridge_offline.py` | **无 ROS 冒烟测试** | ❌ |

> 设计要点：几何与语义逻辑全部放在不依赖 ROS 的模块里，因此可以在没有 ROS 的
> 开发机上用真实模型 + 真实 RUGD 图像跑通，把风险挡在租 GPU 之前。

> `reactive_driver_node.py` 与 `bridge_node.py` 是两条**互斥**的路线：前者用 pre_work
> 自己的规划器直接驱动底盘（自己发 `/cmd_vel`），后者只把代价点云喂给 Offroad-Nav
> 的 nav_stack。`reactive_driver` **不得**与 `vln_bringup.launch` 同时运行，否则两个
> 发布者会抢 `/cmd_vel`。它也不需要深度与相机内参，只订阅 `/cam2/rgb`。

## 二、本地验证（不需要 ROS，现在就能跑）

```bash
conda activate torch
cd ~/ros2_ws/thesis_vln
python scripts/test_bridge_offline.py --device cpu
```

预期输出：

```
[bridge-test] model=lraspp classes=24 image_size=512
[bridge-test] cost map shape=(550, 688) unique=[80, 90, 120, 130, 255]
[bridge-test] points=(42656, 3) rgb=(42656, 3)
[bridge-test] ok=True reason=ok
[bridge-test] PASSED
```

该脚本用**合成地面深度图**驱动真实分割模型，验证了：
- checkpoint 加载路径与节点完全一致
- 类别 → cost 映射走的是项目里同一套 `navigation/` 代码
- 反投影几何正确（中心像素落在 `(0, 0, d)`）
- cost 图与深度图分辨率对齐

## 三、在 GPU 机器上接入

### 1. 复制桥到 ROS 工作区

`bridge_node.py` 需要作为一个 catkin 包被发现。最小做法：

```bash
mkdir -p ~/ros2_ws/thesis_vln_ws/src
cp -r ~/ros2_ws/thesis_vln/nav_bridge ~/ros2_ws/thesis_vln_ws/src/
catkin build nav_bridge
```

（若不想建包，也可以把 `nav_bridge/` 放进 Offroad-Nav 容器的
`/workspace/Offroad-Nav/` 并用 `python nav_bridge/bridge_node.py` 直接运行，
但 launch 文件里的 `pkg="nav_bridge"` 需要改成 `type` 直接调用。）

### 2. 确认 Isaac 侧话题存在

```bash
rostopic list | grep cam2
rostopic hz /cam2/rgb
rostopic hz /cam2/depth
rostopic echo -n1 /cam2/camera_info
```

**关键阻塞点**：`/cam2/camera_info` 在原始 Offroad-Nav 的 SensorGraph 里**没有发布者**。
两条出路：
- 在 USD 的 `/map/odom/odom/barakuda/SensorGraph` 里给相机加 `ROS1CameraInfoHelper` 节点
- 或者不修，让 `bridge_node` 的 fallback 生效：从 USD 相机 prim 读出水平 FOV，
  设 `fallback_hfov_deg`

后者会打一条 warning，几何精度依赖你填的 FOV 是否准确。

### 3. 启动桥

```bash
roslaunch nav_bridge semantic_bridge.launch \
    checkpoint:=$HOME/ros2_ws/thesis_vln/outputs/segmentation_baseline/best_model.pt
```

### 4. 启动 Offroad-Nav 的 vln 配置

```bash
roslaunch barakuda_bringup vln_bringup.launch
```

`config/vln/` 是 `monovins/` 的克隆，唯一改动在 `emc_setup.yaml`：

```yaml
subscribers:
  semantic_costmap:
    topic_name: '/semantic_costmap/points'
    data_type: pointcloud
```

## 四、验证点云被正确消费

```bash
# 1. 桥在发布吗
rostopic hz /semantic_costmap/points

# 2. 点云内容
rostopic echo -n1 /semantic_costmap/points/width

# 3. 高程图是否更新（EMC 发布的话题）
rostopic hz /elevation_mapping/elevation_map_raw

# 4. RViz 里看：Fixed Frame = odom，加 PointCloud2(/semantic_costmap/points)
#    再开 ElevationMap 显示
```

桥还会在 `/semantic_costmap/points/stats` 发布统计信息，可直接看
`frames_seen / frames_published / frames_rejected / last_reject_reason`。

## 五、参数速查

| 参数 | 默认 | 说明 |
|---|---|---|
| `~stride` | 2 | 深度图降采样。550×688 采 2 → ~94k 点 |
| `~max_depth` | 20.0 | 与 Offroad-Nav 的 `max_depth_pcl` 对齐 |
| `~drop_ceiling` | 2.0 | 丢弃光轴上方超过 2 m 的点（天空/树冠） |
| `~max_rate_hz` | 10.0 | 发布频率上限 |
| `~min_points` | 100 | 少于此值拒绝发布（防止喂垃圾给 EMC） |
| `~fallback_hfov_deg` | 90.0 | 无 `camera_info` 时的水平 FOV |
| `~device` | cuda | 模型推理设备 |

## 六、已知限制

1. **RGB 是灰度代价编码**，不是真实颜色。EMC 会把 `rgb` 当作颜色层使用，
   所以 RViz 里看起来是灰度图 —— 这是刻意的（见 `semantics.py` 注释）。
   若需要真实颜色，需同时发布第二个点云或在 `emc_setup.yaml` 里关闭 color 融合。
2. **深度必须与内参分辨率一致**。`bridge_node` 会检查两者 shape，不一致直接拒绝。
3. **不要用单目相对深度直接喂**。相对深度没有度量尺度，喂给 EMC 会产生
   尺度错误的高程图。要么用 Isaac 的 `/cam2/depth`（真值深度），要么先用
   地面平面标定把相对深度换算成米。
4. **`hard.usd` 疑似自引用损坏**，先用 `easy.usd` / `medium.usd` 验证链路。

## 多语言语义导航

自然语言任务节点、中文/英语/俄语指令、运行方式和已知限制见
[`SEMANTIC_NAVIGATION.md`](SEMANTIC_NAVIGATION.md)。
