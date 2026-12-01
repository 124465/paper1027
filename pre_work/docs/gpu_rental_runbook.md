# GPU 租用操作手册：在 Isaac Sim 上跑通语义代价闭环

> 目的：**用最短的计费时间**验证「你的语义分割 → 代价 → Offroad-Nav 导航栈」这条链能跑通。
> 每一步都给了**预期输出**；输出不符就停，先看「常见故障」一节，不要盲目往下走。

---

## 0. 出发前的本地检查（不花 GPU 钱）

在开发机上确认这三件事都通过，再去租卡：

```bash
cd ~/ros2_ws/thesis_vln
conda activate torch

# (1) 分割模型可用
python -c "import torch; ck=torch.load('outputs/segmentation_baseline/best_model.pt',map_location='cpu',weights_only=False); print('label_values:', ck['label_values'])"
# 预期：0..24 的类别 id 列表，不是 [0,20,64,...] 颜色值

# (2) nav_bridge 离线管线可用
python scripts/test_bridge_offline.py --device cpu
# 预期：末行 [bridge-test] PASSED

# (3) USD 内参可读（替代缺失的 /cam2/camera_info）
python - <<'EOF'
import sys; sys.path.insert(0,'.')
from nav_bridge.usd_intrinsics import intrinsics_for
info, K = intrinsics_for("/home/shen/offroad_nav/Offroad-Nav/assets/medium.usd", 688, 550, "CameraLeft2")
print(f"fx={K.fx:.1f} cx={K.cx:.1f} cy={K.cy:.1f} hfov={info.hfov_deg:.1f}")
EOF
# 预期：fx≈263.7 cx=344.0 cy=275.0 hfov≈105.0
```

三项全过再租卡。

---

## 1. 选卡与镜像

| 项 | 要求 | 说明 |
|---|---|---|
| **显存** | **≥ 12 GB**（16 GB 更稳） | Isaac mono 实测需 6–7 GB，加上你们的分割模型和 EMC 需要余量 |
| **GPU 架构** | Turing 及以上（有 RT core） | GTX 1650 无 RT core，**不要用**；RTX 3060/4070/A5000 均可 |
| **磁盘** | ≥ 200 GB | Isaac Sim 4.5 解压后约 40 GB，仓库 2.1 GB，数据集另计 |
| **系统内存** | ≥ 32 GB | 官方最低要求 |
| **镜像** | `nvidia/cuda:11.6.2-cudnn8-devel-ubuntu20.04` + ROS Noetic | 直接用 `docker/Dockerfile.navstack` |

> 租卡平台的镜像是固定的。**优先选预装好 ROS Noetic + CUDA 11.6 的镜像**，省 1–2 小时构建时间。

---

## 2. 环境准备（约 40–60 分钟，按小时计费）

```bash
# 2.1 克隆仓库
git clone --recursive https://github.com/LARIAD/Offroad-Nav.git
cd Offroad-Nav

# 2.2 下载 Isaac Sim 4.5.0 standalone（约 15 GB，这一步最慢）
#     从 https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/download.html
mkdir -p isaac && unzip isaac-sim-standalone-4.5.0*.zip -d isaac/

# 2.3 建资产软链（本地已验证：这步让 medium/hard 的 prim 数从 361 → 1788）
mkdir -p isaac/extsUser
ln -sfn "$(pwd)/terrain.generator" isaac/extsUser/terrain.generator

# 2.4 装依赖 + 生成 dome lidar 配置
ISAAC_DIR=./isaac ./scripts/install_isaac.sh
```

**检查点 2**：软链建好后跑一次资产解析，预期 0 个未解析：

```bash
pip install usd-core
python - <<'EOF'
from pxr import Usd
import io, contextlib
for f in ["easy.usd","medium.usd","hard.usd"]:
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        stage = Usd.Stage.Open(f"assets/{f}")
        prims = list(stage.Traverse())
    n = len([l for l in buf.getvalue().splitlines() if "Could not open asset" in l])
    print(f"{f:12s} prims={len(prims):4d} 未解析={n}")
EOF
# 预期：easy=340/0, medium=1788/0, hard=1392/0
# 若 medium 只有 361 个 prim → 软链没生效，回去检查 2.3
```

---

## 3. 三步验证（核心，约 30 分钟）

**严格按顺序，每步过了再下一步。前一步失败就走故障排查，不要继续。**

### 步骤 1：Isaac 只出相机图像

```bash
# 终端 A
source nav_stack/devel/setup.bash
roscore & 
rosparam set /use_sim_time true

# 终端 B（不启动导航栈，先只验证传感器）
./isaac/python.sh scripts/run_isaacenv.py --stage assets/easy.usd --sensor mono --gui

# 终端 C
rostopic hz /cam2/rgb
```

**预期**：`/cam2/rgb` 有频率输出（约 10–30 Hz）。
**若报 `ModuleNotFoundError: omni.isaac`** → 见故障 1。
**若无 `/cam2/rgb`** → 见故障 2。

```bash
# 顺便记录实际分辨率，内参会按它缩放
rostopic echo -n1 /cam2/rgb/width
rostopic echo -n1 /cam2/rgb/height
```

### 步骤 2：桥接节点出点云

```bash
# 终端 C
roslaunch nav_bridge semantic_bridge.launch \
    checkpoint:=$HOME/ros2_ws/thesis_vln/outputs/segmentation_baseline/best_model.pt \
    usd_stage:=/path/to/Offroad-Nav/assets/easy.usd

# 终端 D
rostopic hz /semantic_costmap/points
rostopic echo -n1 /semantic_costmap/points/stats
```

**预期**：
- 日志里出现 `intrinsics from USD easy.usd (CameraLeft2): f=2.21mm hfov=105.0deg -> fx=...`
- `/semantic_costmap/points` 有频率
- `stats` 里 `frames_published` 在涨、`frames_rejected` 为 0

**若出现 `NO reliable intrinsics` 警告** → `usd_stage` 没传对，点云尺度会错，**必须修**。

### 步骤 3：接上 Offroad-Nav 导航栈

```bash
# 终端 E
roslaunch barakuda_bringup vln_bringup.launch

# 终端 F
rostopic hz /elevation_mapping/elevation_map_raw

# 终端 G（可视化）
rviz -d scripts/rviz_config.rviz
```

**预期**：
- `/elevation_mapping/elevation_map_raw` 有频率（论文里 mono 配置是 6 Hz，这里可能更低）
- RViz 里能看到高程图更新
- 给一个导航目标，`/cmd_vel` 有输出：

```bash
rostopic pub /move_base_flex/move_base/goal mbf_msgs/MoveBaseActionGoal \
'{header: {seq: 0, stamp: {secs: 0, nsecs: 0}, frame_id: ""}, goal_id: {stamp: {secs: 0, nsecs: 0}, id: ""}, goal: {target_pose: {header: {seq: 0, stamp: {secs: 0, nsecs: 0}, frame_id: "map"}, pose: {position: {x: 20.48, y: 13.22, z: 0.0}, orientation: {x: 0, y: 0, z: 0, w: 1.0}}}, controller: "TebLocalPlannerROS", planner: "GlobalPlanner", recovery_behaviors: [""]}}' --once

rostopic hz /cmd_vel
```

---

## 4. 常见故障速查

| # | 现象 | 原因 | 修法 |
|---|---|---|---|
| 1 | `ModuleNotFoundError: omni.isaac` | 旧 import 路径 | **已在本地修好**（`omni.isaac.core` → `isaacsim.core`）。若仓库是干净 clone，手工改 `scripts/run_isaacenv.py` 三行 |
| 2 | 无 `/cam2/rgb` | SensorGraph 未启用（`access_sensor_graph` 失败） | 检查日志里有没有 `Disabling/Enabling ROS1CameraHelper`；异常时不调 `access_sensor_graph` 试试 |
| 3 | 点云发出但高程图不更新 | `emc_setup.yaml` 订阅话题不对 | 确认用的是 `config/vln/emc_setup.yaml`，且 `topic_name: '/semantic_costmap/points'` |
| 4 | `NO reliable intrinsics` | `usd_stage` 参数缺失 | launch 里传 `usd_stage:=<绝对路径>/assets/easy.usd` |
| 5 | 点云尺度明显不对（远处物体贴脸） | 分辨率不匹配 | 用步骤 1 记录的真实 width/height 对照，确认 USD 内参缩放正确 |
| 6 | 显存 OOM | 4 GB 或分辨率过大 | 降 `~stride`，或把 EMC 的 `use_chainer` 设 true |

---

## 5. 停卡前的收尾

```bash
# 保存这一轮的指标
cp -r ~/.ros/log <工作目录>/ros_log_$(date +%m%d_%H%M) 2>/dev/null
rostopic echo -n1 /semantic_costmap/points/stats > stats_final.json

# 记录关键数值以便写论文
#  - /cam2/rgb 实际分辨率与频率
#  - /semantic_costmap/points 频率与点数
#  - /elevation_mapping/elevation_map_raw 频率
#  - 导航目标是否达成、耗时
```

**这三个频率数字对应论文 Table III（他们报了 10 Hz 感知 / 6 Hz 建图 / 12 Hz 规划）**，是你做对比实验的直接依据。

---

## 6. 一次租卡的预算建议

| 阶段 | 时间 |
|---|---|
| 环境准备（首次） | 40–60 min |
| 三步验证 | 30 min |
| **首次总共** | **约 1.5 小时** |
| 后续每次实验（环境已缓存） | 15–20 min 启动 + 实验时长 |

> 建议第一次租卡**只做验证，不做实验**。验证通过后把镜像保存成快照，后续实验能省掉环境准备时间。
