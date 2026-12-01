# Offroad-Nav 完整链路启动指南

本文档描述**从零启动整条仿真导航链路**的完整步骤，包含所有已验证的命令、参数以及常见问题排查。

本仓库在 Offroad-Nav 仿真环境（easy / medium / hard）上，用
**单目 RGB-D 语义分割（nav_bridge）+ elevation_mapping_cupy + move_base_flex/TEB**
复现了定点自主导航，并完成 3 环境 × 3 目标（10/20/30 m）× 10 次 = **90 次导航评测**
（总体 SR = 0.74）。核心参数见 [第 8 节](#8-核心参数速查)，评测结果见 [第 9 节](#9-评测结果3-环境--3-目标--10-次--90-次自主导航)。

---

## 1. 链路架构

```
Isaac Sim  (assets/easy.usd, --sensor mono)
   │  /cam2/rgb  /cam2/disp  /cam2/camera_info      /clock  /tf
   ▼
nav_bridge  (/workspace/pre_work/nav_bridge)
   │  LRASPP 语义分割 + RGB-D 反投影 → 语义代价
   └──/semantic_costmap/points──►  elevation_mapping_cupy
                                       │ elevation_map_raw_gpu
                                       ▼
                              move_base_flex  (GlobalPlanner = A*,  LocalPlanner = TEB)
                                       │ /cmd_vel
                                       ▼
                        Isaac: OmniIsaacRosBridgeLidar  →  驱动车体
```

**关键坐标系**
| Transform | 来源 | 说明 |
|-----------|------|------|
| `base_link → struct_zed_support_link` | vln_bringup.launch 静态 TF | Isaac 相机图像的 frame_id，需桥接进 TF 树 |
| `map → odom` | vln_bringup.launch 静态 TF | 本栈无定位模块，用单位变换补齐 `map` 固定帧 |

**主要组件**
| 组件 | 位置 | 作用 |
|------|------|------|
| Isaac Sim + Isaac ROS Bridge | `Offroad-Nav/isaac`、`scripts/run_isaacenv.py` | 仿真世界 + 传感器 + 车体驱动 |
| nav_bridge | `pre_work/nav_bridge/bridge_node.py` | RGB-D → 语义点云 |
| 导航栈 | `Offroad-Nav/nav_stack`（catkin ws） | elevation mapping + move_base_flex + TEB |
| RViz 配置 | `nav_stack/src/Barakuda/barakuda_bringup/rviz/vln.rviz` | 可视化 |

---

## 2. 前置条件

- Docker 容器 `nav_stack_container`（镜像 `nav_stack:vln-x11`），容器内挂载：
  - 宿主 `Offroad-Nav` → `/workspace/Offroad-Nav`
  - 宿主 `pre_work` → `/workspace/pre_work`
- 容器以 `--network=host` 启动，因此与宿主机共享 ROS master（`localhost:11311`）
- 导航栈已编译：`/workspace/Offroad-Nav/nav_stack/devel/setup.bash` 存在
- 所有命令都需要 `sudo docker exec`（当前用户不在 docker 组）

> ⚠️ 容器有**独立的 PID 命名空间**：宿主机 `ps` 看到的 PID 与容器内 `ps` 看到的 PID 不同。在容器内清理进程必须用**容器内 PID**。

启动容器：

```bash
cd /home/easyai/project/Offroad-Nav/docker
./docker_run.sh
# 等价于 docker run --name nav_stack_container -dit --gpus all --network=host \
#   -e DISPLAY=:0 -v /run/user/1000/gdm/Xauthority:/root/.Xauthority ... nav_stack:vln-x11
```

---

## 3. 启动步骤

> 建议顺序：roscore → Isaac → 等待 `/clock` → bridge → 导航栈 → RViz。
> 每一步都用后台 `nohup ... &` 方式运行，日志写到 `/tmp/*.log` 便于排查。

### 步骤 0 · 清理旧进程（从干净状态开始）

```bash
sudo docker exec nav_stack_container bash -c '
pkill -9 -f "run_isaacenv.py";  pkill -9 -f "bridge_node.py"
pkill -9 -f "roslaunch barakuda_bringup"
pkill -9 -f "elevation_mapping_node"; pkill -9 -f "mbf_gridmap_nav"
pkill -9 -f "static_transform_publisher"; pkill -9 -f "rviz"
sleep 6; ps aux | grep -E "isaac|bridge|roslaunch|elevation|mbf|rviz" | grep -v grep || echo CLEAN'
```

> ⚠️ **不要在命令里用会匹配到自身的 pattern**：`pkill -f "xxx"` 会连你正在执行的这条 `bash -c "...xxx..."` 一起杀掉（表现为命令突然返回 137）。要么用明确 PID，要么用方括号技巧 `pkill -f "[r]un_isaacenv.py"`。

### 步骤 1 · roscore

```bash
sudo docker exec nav_stack_container bash -c '
source /opt/ros/noetic/setup.bash
nohup roscore > /tmp/roscore.log 2>&1 & echo ROSCORE_STARTED'
```

### 步骤 2 · Isaac Sim

**GUI 模式**（能直接看到 3D 场景）：

```bash
sudo docker exec nav_stack_container bash -c '
cd /workspace/Offroad-Nav && \
DISPLAY=:0 XDG_RUNTIME_DIR=/tmp/runtime-root PYTHONUNBUFFERED=1 \
nohup ./isaac/python.sh scripts/run_isaacenv.py \
  --stage assets/easy.usd --sensor mono --gui > /tmp/isaac_gui.log 2>&1 & echo ISAAC_GUI_STARTED'
```

**无 GUI 模式**（headless，省显存）：

```bash
sudo docker exec nav_stack_container bash -c '
cd /workspace/Offroad-Nav && \
env -u DISPLAY PYTHONUNBUFFERED=1 \
nohup ./isaac/python.sh scripts/run_isaacenv.py \
  --stage assets/easy.usd --sensor mono > /tmp/isaac.log 2>&1 & echo ISAAC_STARTED'
```

- `--stage` 可选：`easy.usd`（平地 + 81 方块）、`medium.usd`（平地 + 树石）、`hard.usd`（起伏地形 + 树石 + 植被）
- `--sensor mono` 会启用 `cam2`（CameraLeft2），bridge 用的就是 `/cam2/*`
- 启动约需 40~60 秒。等待 `/clock` 与相机话题出现：

```bash
sleep 90
sudo docker exec nav_stack_container bash -c '
source /opt/ros/noetic/setup.bash
rosparam set /use_sim_time true
timeout 6 rostopic hz /clock | head -3
timeout 8 rostopic hz /cam2/rgb | head -3'
```

> ⚠️ **只允许一个 Isaac 实例**。若同时跑两个，会因节点名冲突报
> `Shutdown request ... new node registered with same name`，日志见 `/tmp/isaac*.log`。

### 步骤 3 · nav_bridge（语义点云）

> ⚠️ **必须先 `source /opt/ros/noetic/setup.bash`**。否则 `cv_bridge` 找不到
> `libcv_bridge.so`，每帧都会被 reject（`rejected frame: cv_bridge: libcv_bridge.so:
> cannot open shared object file`），点云话题虽然在，但一直没数据。

```bash
sudo docker exec nav_stack_container bash -c '
source /opt/ros/noetic/setup.bash
cd /workspace/pre_work
nohup python3 -u /workspace/pre_work/nav_bridge/bridge_node.py \
  _rgb_topic:=/cam2/rgb \
  _depth_topic:=/cam2/disp \
  _camera_info_topic:=/cam2/camera_info \
  _output_topic:=/semantic_costmap/points \
  _checkpoint:=/workspace/pre_work/outputs/segmentation_baseline/best_model.pt \
  _navigation_config:=/workspace/pre_work/configs/navigation_label_map.json \
  _device:=cuda \
  _usd_stage:=/workspace/Offroad-Nav/assets/easy.usd \
  > /tmp/bridge.log 2>&1 & echo BRIDGE_STARTED'
```

模型加载需约 30~60 秒，日志出现下面几行即就绪：

```
[nav_bridge] model=lraspp classes=24 device=cuda stride=2
[nav_bridge] rgb=/cam2/rgb depth=/cam2/disp info=/cam2/camera_info -> /semantic_costmap/points
[nav_bridge] intrinsics fx=245.33 fy=245.33 cx=320.00 cy=240.00
```

### 步骤 4 · 导航栈

```bash
sudo docker exec nav_stack_container bash -c '
source /opt/ros/noetic/setup.bash && \
source /workspace/Offroad-Nav/nav_stack/devel/setup.bash && \
nohup roslaunch barakuda_bringup vln_bringup.launch rviz:=false \
  > /tmp/navstack.log 2>&1 & echo NAVSTACK_STARTED'
```

`vln_bringup.launch` 已内置两个静态 TF：
- `base_link → struct_zed_support_link`（外参读自 easy.usd，换 stage 需重算）
- `map → odom`（单位变换）

> ⚠️ 修改这个 launch 时，**XML 里不能用 `\` 行续行符**（非法 token），否则
> `roslaunch` 直接报 `Invalid roslaunch XML syntax: not well-formed ... line XX`。

### 步骤 5 · RViz（可选）

```bash
sudo docker exec nav_stack_container bash -c '
source /opt/ros/noetic/setup.bash && \
source /workspace/Offroad-Nav/nav_stack/devel/setup.bash && \
env DISPLAY=:0 XDG_RUNTIME_DIR=/tmp/runtime-root \
nohup rviz -d /workspace/Offroad-Nav/nav_stack/src/Barakuda/barakuda_bringup/rviz/vln.rviz \
  > /tmp/rviz.log 2>&1 & echo RVIZ_STARTED'
```

`vln.rviz` 预设：Fixed Frame = `map`，含语义点云(`/semantic_costmap/points`, RGB8)、
高程图(`/elevation_mapping/elevation_map_raw_gpu`, csf_gpu 图层彩虹渲染)、
全局/局部代价地图、TF、RobotModel。

---

## 4. 验证链路是否通畅

```bash
sudo docker exec nav_stack_container bash -c '
source /opt/ros/noetic/setup.bash

# 语义点云（期望 ~25-30 Hz）
timeout 8 rostopic hz /semantic_costmap/points | head -3

# 高程图（期望 20 Hz）
timeout 8 rostopic hz /elevation_mapping/elevation_map_raw_gpu | head -3

# EM 是否真的在消费点云（不是空转）
timeout 6 rostopic echo /elevation_mapping/statistics -n1 2>/dev/null | grep pointcloud_process_fps

# TF 树完整性
timeout 5 rosrun tf tf_echo map base_link | tail -3

# 机器人在线话题
timeout 6 rostopic hz /imu/odometry | head -3'
```

期望结果：
- `/semantic_costmap/points` ≈ 25~30 Hz
- `/elevation_mapping/elevation_map_raw_gpu` = 20 Hz，`pointcloud_process_fps` ≈ 40
- `map → base_link` 可解析
- `/imu/odometry` = 60 Hz

> 说明：`/elevation_mapping/elevation_map_points`（纯可视化）常年没数据属正常，
> 实际数据链路走的是 `raw_gpu → costmap`。

---

## 5. 下发导航目标

本栈的 move_base_flex **只通过 action 接收目标**（不接受 `/move_base_simple/goal` /
`/goal` 这类简单话题）：

- Action 名：`/move_base_flex/move_base`
- 目标消息：`mbf_msgs/MoveBaseGoal`，字段 `target_pose`（`geometry_msgs/PoseStamped`）

**方式 A · actionlib 客户端（推荐）**

```bash
sudo docker exec nav_stack_container bash -c '
source /opt/ros/noetic/setup.bash && \
source /workspace/Offroad-Nav/nav_stack/devel/setup.bash && \
nohup python3 -u -c "
import rospy, actionlib
from mbf_msgs.msg import MoveBaseAction, MoveBaseGoal
rospy.init_node(\"goal_client\", anonymous=True)
ac = actionlib.SimpleActionClient(\"/move_base_flex/move_base\", MoveBaseAction)
assert ac.wait_for_server(rospy.Duration(30)), \"no action server\"
g = MoveBaseGoal()
g.target_pose.header.frame_id = \"map\"
g.target_pose.header.stamp = rospy.Time.now()
g.target_pose.pose.position.x = 6.0
g.target_pose.pose.position.y = 0.0
g.target_pose.pose.orientation.w = 1.0
ac.send_goal(g); print(\"GOAL_SENT\")
ac.wait_for_result(rospy.Duration(300))
print(\"RESULT\", ac.get_state(), ac.get_result())
" > /tmp/nav_goal.log 2>&1 & echo CLIENT_LAUNCHED'
```

> 用后台客户端而非 `rostopic pub --once`：保证目标在车移动期间持续有效。

**方式 B · 先只验证规划（不动车）**

```bash
sudo docker exec nav_stack_container bash -c '
source /opt/ros/noetic/setup.bash
rosservice call /move_base_flex/GlobalPlanner/make_plan "{start: {header: {frame_id: \"map\"}, \
pose: {position: {x: 0.0, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}, \
goal: {header: {frame_id: \"map\"}, pose: {position: {x: 6.0, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}, \
tolerance: 0.5}"'
```

**取消当前目标**

```bash
sudo docker exec nav_stack_container bash -c '
source /opt/ros/noetic/setup.bash
rostopic pub -1 /move_base_flex/move_base/cancel actionlib_msgs/GoalID "{}"'
```

**结果字段**：`state=3` 表示 `SUCCEEDED`，`outcome=0` 且 message 为
`Action "move_base" succeeded!` 即导航成功。

> 全局代价地图覆盖 `x/y ∈ [-50, 50]`（分辨率 0.5 m）。目标需落在该范围内。

---

## 6. 停止 / 重启

**仅停止导航栈 + bridge + RViz**（保留 Isaac）：

```bash
sudo docker exec nav_stack_container bash -c '
pkill -9 -f "roslaunch barakuda_bringup"
pkill -9 -f "elevation_mapping_node"; pkill -9 -f "mbf_gridmap_nav"
pkill -9 -f "bridge_node.py"; pkill -9 -f "rviz"'
```

**整体重启**：执行步骤 0，再按步骤 1→5 重来。

> ⚠️ Isaac 重启后仿真时间从 0 重新计时。若使用 `use_sim_time`，建议**连同
> bridge 与导航栈一起重启**，避免 TF 时间回退导致的异常。

---

## 7. 常见问题（Troubleshooting）

| 现象 | 原因 | 解决 |
|------|------|------|
| `permission denied ... docker.sock` | 用户不在 docker 组 | 所有 docker 命令加 `sudo` |
| RViz `Unknown frame map` | 无定位模块，`map` 未被发布 | 已在 `vln_bringup.launch` 内加 `map→odom` 静态 TF |
| `For frame [struct_zed_support_link] Transform ...` | Isaac 未发布该 frame | 已加 `base_link→struct_zed_support_link` 静态 TF（外参取自 easy.usd） |
| `/tf_static` 为空 | `static_transform_publisher` 发布到 `/tf` | 属正常，查 `/tf` 即可 |
| 点云话题在但无数据 | bridge 未 source ROS 环境 → `libcv_bridge.so` 缺失 | 重启 bridge 并 `source /opt/ros/noetic/setup.bash` |
| `roslaunch` 报 XML `invalid token` | launch 文件里用了 `\` 续行 | 删除续行符 |
| `new node registered with same name` | 同时跑了两个 Isaac 实例 | 清理后只保留一个 |
| 命令返回 137 / 143 | `pkill -f` 匹配到自身命令串 | 用明确 PID，或方括号技巧 `[r]un_isaacenv.py` |
| action server 找不到 | master 查询瞬时抖动 | 重试一次；确认 `rosnode info /move_base_flex` 有订阅 goal |
| 车顶着障碍不动 | 撞上障碍物，局部代价无法通行 | 取消目标；更换空旷目标点，或调整代价地图膨胀半径 |
| RViz 起不来/花屏 | DISPLAY / X 授权 | 容器需 `DISPLAY=:0` + 挂载 `Xauthority`；设 `XDG_RUNTIME_DIR=/tmp/runtime-root` |

---

## 8. 核心参数速查

### 8.1 基础参数

| 项 | 值 |
|----|----|
| ROS 版本 / master | ROS 1 Noetic / `localhost:11311` |
| 容器名 / 镜像 | `nav_stack_container` / `nav_stack:vln-x11` |
| 导航 workspace | `/workspace/Offroad-Nav/nav_stack` |
| 导航 launch | `barakuda_bringup vln_bringup.launch` |
| 语义点云话题 | `/semantic_costmap/points` (sensor_msgs/PointCloud2) |
| 高程图话题 | `/elevation_mapping/elevation_map_raw_gpu` (grid_map_msgs/GridMap，图层 `csf_gpu` 等) |
| 导航 action | `/move_base_flex/move_base` (mbf_msgs/MoveBaseAction) |
| 全局代价地图 | `map` 帧，100 m × 100 m（200×200 格 @ 0.5 m），origin (−50,−50) → 覆盖 x/y ∈ [−50, 50] |
| 局部代价地图 | `odom` 帧，30 m × 30 m 滚动窗口（60×60 格 @ 0.5 m），随车移动 |
| 分割模型 | LRASPP，24 类，`pre_work/outputs/segmentation_baseline/best_model.pt` |
| 相机 | `cam2`：`/cam2/rgb`、`/cam2/disp`、`/cam2/camera_info`（fx=fy=245.33，640×480） |
| 里程计 | `/imu/odometry`（60 Hz，`map`≡`odom` 帧） |

### 8.2 环境几何（世界帧）

| 场景 | 地形 / 障碍 | spawn 世界坐标 | spawn 朝向 | 障碍区世界 bbox |
|------|-------------|----------------|-----------|-----------------|
| easy | 平地 + 81 红色方块 | (10.59, 47.51) | −13.6° | x[−9.0, 32.9] y[0.5, 57.8] |
| medium | 平地 + 74 树 / 28 岩石 | (1.45, 20.76) | 0° | x[−20.7, 22.2] y[−28.8, 28.9] |
| hard | 起伏地形(±3 m) + 树石 + 植被 | (−0.46, 23.37) | 0° | x[−21.6, 22.6] y[−28.6, 33.3] |

### 8.3 目标点（`map` 帧，起点 = (0, 0)）

| 距离 | x | y |
|------|------|-------|
| 10 m | 10.74 | −6.22 |
| 20 m | 20.48 | 13.22 |
| 30 m | 30.95 | −13.47 |

### 8.4 关键坐标变换（map ↔ world）

> ⚠️ **`/imu/odometry` 发布的轨迹在 `map` 帧（机器人 spawn 点为原点），而底图是世界帧。**
> `map` 帧相对世界帧**顺时针旋转 90°**，因此把轨迹叠加到底图上时**必须**用：

```
world_x = spawn_x + map_y
world_y = spawn_y − map_x
```

仅做平移（`world = map + spawn`）是错的，会让轨迹整体偏出地图约 90°。
（`plot_fig4.py` 已内置该变换。）

### 8.5 底图渲染参数（`capture_topview.py` → `topviews_fig4/`）

| 场景 | center (世界) | size | 分辨率 | fov |
|------|---------------|------|--------|-----|
| easy | (11.9, 22.1) | 78 m | 2048² | 12° |
| medium | (5.1, 0.0) | 66 m | 2048² | 12° |
| hard | (4.7, 2.35) | 66 m | 2048² | 12° |

相机为近似正交俯视（alt = size / (2·tan(fov/2))），像素↔世界映射
`x = cx + (px−res/2)/res·S`、`y = cy − (py−res/2)/res·S`，由 4 个洋红标定块自检
（残差 < 0.5 px）。渲染时排除机器人（`/map/odom`，其网格会使 RTX 段崩溃）。

### 8.6 评测指标

| 指标 | 定义 |
|------|------|
| **SR** | 成功判据 ≤ 2 m 的 run 比例 |
| **SPL** | SR 加权路径效率 = (1/N)Σ Sᵢ·(ℓ*/ℓ̂)，ℓ*=直线距离，ℓ̂=实际路径 |
| **DR** | 最大进度 = (ℓ* − minₜ‖pₜ−g‖) / ℓ*，1.0 = 到达 |

评测脚本：`scripts/eval_metrics.py`（输出 `figs/metrics.json`）。

---

## 9. 评测结果（3 环境 × 3 目标 × 10 次 = 90 次自主导航）

| 场景 | 目标 | N | SR | SPL | DR | 终点误差 | 路径长度 |
|------|------|---|------|------|------|----------|----------|
| easy | 10 m | 10 | 1.00 | 0.87 | 0.94 | 0.70 m | 14.3 m |
| easy | 20 m | 10 | 0.80 | 0.69 | 0.90 | 2.54 m | 25.7 m |
| easy | 30 m | 10 | 1.00 | 0.77 | 0.99 | 0.22 m | 44.1 m |
| **easy 合计** | | 30 | **0.93** | 0.78 | | 1.16 m | 28.0 m |
| medium | 10 m | 10 | 1.00 | 0.62 | 1.00 | 0.08 m | 21.1 m |
| medium | 20 m | 10 | 0.70 | 0.51 | 0.83 | 4.24 m | 28.6 m |
| medium | 30 m | 10 | 0.10 | 0.08 | 0.58 | 16.67 m | 42.0 m |
| **medium 合计** | | 30 | **0.60** | 0.40 | | 6.99 m | 30.6 m |
| hard | 10 m | 10 | 0.80 | 0.61 | 0.89 | 1.46 m | 17.6 m |
| hard | 20 m | 10 | 0.60 | 0.25 | 0.72 | 6.91 m | 48.2 m |
| hard | 30 m | 10 | 0.70 | 0.46 | 0.92 | 4.46 m | 56.0 m |
| **hard 合计** | | 30 | **0.70** | 0.44 | | 4.27 m | 40.6 m |

**总体平均（90 次）：SR = 0.74，SPL = 0.54，DR = 0.86**
（论文 Table I 最佳配置 LiDAR(sim-tuned) SR=0.72 / Mono-VINS SR=0.72，本栈总体持平；
easy 30 m、hard 10 m 场景优于论文所有方法。）

可视化产物：
- 轨迹总图 `figs/fig4_final.png`（三环境俯视 + 轨迹叠加）
- 单环境大图 `figs/fig4_easy_final.png`
- 导航录像 `figs/videos/nav_{easy,medium,hard}.mp4`（第一人称相机视角）

---

> 现有脚本 `scripts/launch_nav.sh`、`scripts/launch_tmux.sh` 只映射
> `monovins / lidarreal / lidarsim` 三种配置，**没有 `vln` 映射**，因此不会拉起本栈的
> `vln_bringup.launch`。本文档的手动流程是当前验证可用的启动方式。
