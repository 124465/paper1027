# pre_work — 越野场景语义代价导航（Offroad-Nav 接入准备）

本仓库包含：**离线语义导航管线** + **接入 Offroad-Nav 的桥接层** + **租用 GPU 前的全部准备工作**。

数据与模型不入库（见 `.gitignore`），复现方法见下文。

---

## 1. 这是什么

围绕「非结构化环境下用语义分割构建可通行代价」的一组可运行代码，分为三层：

```
backend (RUGD 数据集)                     你的模型             Offroad-Nav
──────────────────────────────────────────────────────────────────────────
images + masks ──▶ 语义分割 (lraspp) ──▶ cost 图 ──▶ 路径规划
                                      │
                                      └──▶ nav_bridge ──▶ /semantic_costmap/points
                                                              │
                                                              ▼
                                              elevation_mapping_cupy (config/vln)
                                                              ▼
                                                 move_base_flex + TEB → /cmd_vel
```

---

## 2. 目录结构

```
pre_work/
├── configs/
│   └── navigation_label_map.json      RUGD 24 类 → nav_class / risk / cost
├── datasets/
│   └── rugd_dataset.py                数据集加载（含 RGB 注释解码）
├── navigation/                        导航核心逻辑（纯 NumPy，无 ROS）
│   ├── rugd_labels.py                 RUGD 官方 colormap 解码器
│   ├── cost_map.py                    mask → nav_class/risk/cost/traversable
│   ├── label_mapping.py               标签查表与覆盖率检查
│   ├── local_planner.py               像素空间 A*
│   ├── decision_policy.py             路径 → forward/turn/stop
│   ├── high_level_planner.py          heuristic / api / local 三种后端
│   ├── metrics.py                     分割指标
│   └── path_metrics.py                路径质量指标
├── nav_bridge/                        ★ Offroad-Nav 接入层
│   ├── pointcloud.py                  深度 → 点云（纯 NumPy，无 ROS）
│   ├── semantics.py                   cost → 灰度 RGB 编码
│   ├── pipeline.py                    分割 → cost → 点云（ROS-free）
│   ├── usd_intrinsics.py              ★ 从 USD 阶段读精确内参
│   ├── config.py                      运行参数
│   ├── bridge_node.py                 ROS 节点（唯一依赖 rospy）
│   └── launch/semantic_bridge.launch
├── scripts/
│   ├── prepare_rugd.py                数据准备
│   ├── split_dataset.py               按场景划分 train/val
│   ├── train.py                       分割训练
│   ├── evaluate.py                    分割 + 可通行性评估
│   ├── build_navigation_labels.py     生成导航监督图
│   ├── predict_and_plan.py            端到端：图 → 路径
│   ├── plan_local_path.py             纯规划
│   ├── evaluate_path.py               路径质量
│   ├── eval_offline_baseline.py       ★ 离线基线（GT vs 预测）
│   ├── test_bridge_offline.py         ★ nav_bridge 无 ROS 冒烟测试
│   ├── validate_metric_depth.py       metric 深度模型在 RUGD 上的验证
│   ├── validate_terrain_roughness.py  地形粗糙度一致性验证
│   └── eval_semantic_edge_masking.py  语义边界滤波 vs Sobel 对照
├── docs/
│   └── gpu_rental_runbook.md          ★ 租卡操作手册
├── integration/
│   ├── README.md                      Offroad-Nav 集成说明
│   └── patches/                       对 Offroad-Nav 的补丁
└── README.md
```

★ = 本次新增或关键文件

---

## 3. 快速开始

### 3.1 环境

```bash
conda create -n vln python=3.10
conda activate vln
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install usd-core          # 读取 USD 相机内参（接入 Offroad-Nav 时需要）
```

### 3.2 数据准备

从 [RUGD 数据集](http://rugd.vision.gofindme.com/) 下载，然后：

```bash
export RUGD_RAW_ROOT=/path/to/RUGD     # 含 RUGD_frames-with-annotations/ 和 RUGD_annotations/
python scripts/prepare_rugd.py
python scripts/split_dataset.py
```

预期输出：`7436 images across 18 scenes`，`14 train / 4 val scenes`。

### 3.3 训练

```bash
python scripts/train.py --data-root data/RUGD \
    --epochs 20 --batch-size 32 --image-size 512 --num-workers 8
```

参考结果（RTX 3090 24GB / 32 核）：batch-size 32、num-workers 8 约为原 1650 4GB 设置的 4 倍吞吐，显存占用远低于 24GB 上限。若需进一步提速可尝试 `--batch-size 64`；若偶发 OOM 则回退到 24 或 16。
- val mIoU **0.2168**，pixel acc **0.8403**
- **可通行性 IoU 0.8686**（导航真正关心的指标）

### 3.4 离线基线

```bash
python scripts/eval_offline_baseline.py --limit 60
```

参考结果（60 帧）：

| | GT 代价 | 预测代价 |
|---|---|---|
| 成功率 | 100% | 98.3% |
| 无碰撞率 | 100% | 100% |
| 路径长度 | 395 px | 303 px |

### 3.5 桥接层自检（不需要 ROS）

```bash
python scripts/test_bridge_offline.py --device cpu
# 预期末行：[bridge-test] PASSED
```

---

## 4. 关键设计说明

### 4.1 RUGD 注释是 RGB 彩色图，不是索引图

`navigation/rugd_labels.py` 是唯一正确的解码入口。直接 `np.array(Image.open(...))` 会得到 `(H,W,3)` 颜色值而非 `(H,W)` 类别 ID（0–24），这是本项目最早踩过的坑，详见该文件注释。

### 4.2 内参来源：USD 阶段，不是 `/cam2/camera_info`

Offroad-Nav 的 Isaac `SensorGraph` **不发布** `/cam2/camera_info`。`nav_bridge` 采用三级回退：

1. `/cam2/camera_info`（若存在）
2. **USD 阶段**的 `focalLength` + `horizontalAperture`（精确，实际路径）
3. `fallback_hfov_deg`（猜测，会打印告警）

实测 `CameraLeft2`：`f=2.208 mm`，`aperture=5.76 mm`，688×550 下 `fx=263.7`，HFOV=105°。

### 4.3 cost 编码进点云 rgb 通道

`elevation_mapping_cupy` 只认 `PointCloud2`，没有「语义」概念。桥接层把 cost（0–255，灰度）写进 `rgb` 字段，与 EMC 的解码方式（`(r<<16)|(g<<8)|b`）逐位对齐，已做往返验证。

---

## 5. 已验证的结论（含否定的方向）

为避免重复劳动，记录已被数据否定的方向：

| 方向 | 结论 | 依据 |
|---|---|---|
| 语义边界滤波替代 Sobel | ❌ 更差 | phantom rate 0.0134 vs 0.0043（`eval_semantic_edge_masking.py`） |
| 语义尺度恢复 | ❌ 不可行 | RUGD 无相机标定，且无可用的已知尺寸物体（person 出现率 0%） |
| Metric 深度模型直接替代 | ⚠️ 可用但不稳 | 地面平面 R²=0.85，但场景间偏移达 2 倍（`validate_metric_depth.py`） |
| 语义类别 → 地形粗糙度 | ⚠️ 排序对，类内不稳 | mulch < grass < gravel（6.5×），但类内 CV > 1 |
| **语义代价接入 Offroad-Nav** | ✅ 当前主线 | 离线成功率 98.3%，碰撞 0 |

---

## 6. 许可

代码基于 [Offroad-Nav](https://github.com/LARIAD/Offroad-Nav)（MIT）与 [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)（Apache-2.0）的工作构建。RUGD 数据集遵循其原始许可。
