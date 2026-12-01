# Offroad-Nav 集成说明

本目录记录把 `nav_bridge` 接入 [Offroad-Nav](https://github.com/LARIAD/Offroad-Nav) 所需的全部改动。

**设计原则：不改 Offroad-Nav 的 `nav_stack` 源码，只新增配置和 launch 文件**，保证与上游对比实验干净。

---

## 一、改动清单

| # | 文件 | 类型 | 说明 |
|---|---|---|---|
| 1 | `scripts/run_isaacenv.py` | 修改 | 修复 Isaac Sim 4.5 的失效 import |
| 2 | `nav_stack/.../config/vln/emc_core_param.yaml` | 新增 | EMC 参数，路径指向 `config/vln/` |
| 3 | `nav_stack/.../config/vln/emc_setup.yaml` | 新增 | **订阅源改为 `/semantic_costmap/points`** |
| 4 | `nav_stack/.../launch/vln_bringup.launch` | 新增 | `robot_name=vln` 的 bringup |
| 5 | `isaac/extsUser/terrain.generator` | 软链 | **必需**，否则植被/岩石全部加载失败 |

另有 `config/vln/` 下其余文件（`astar_default.yaml`、`teb_default.yaml`、`emc_weights.dat` 等）从 `config/monovins/` 原样复制，无改动。

---

## 二、应用补丁

```bash
git clone --recursive https://github.com/LARIAD/Offroad-Nav.git
cd Offroad-Nav

# 补丁 1：修复 Isaac Sim import
git apply /path/to/pre_work/integration/patches/01-fix-isaacsim-imports.patch

# 补丁 2：新增 vln 导航 profile（只含真正改动的 3 个文件）
git apply /path/to/pre_work/integration/patches/02-add-vln-navigation-profile.patch

# 其余配置从 monovins 复制
cp nav_stack/src/Barakuda/barakuda_bringup/config/monovins/* \
   nav_stack/src/Barakuda/barakuda_bringup/config/vln/
# 注意：复制会覆盖补丁里的两个文件，所以要用补丁重新覆盖
git apply /path/to/pre_work/integration/patches/02-add-vln-navigation-profile.patch
```

### 软链（关键）

```bash
mkdir -p isaac/extsUser
ln -sfn "$(pwd)/terrain.generator" isaac/extsUser/terrain.generator
```

**这一步不做，`medium.usd` 只有 361 个 prim（应为 1788），`hard.usd` 只有 372（应为 1392）** —— 所有树木、岩石、草都会静默加载失败，但 Isaac 不会报错。

验证：

```bash
pip install usd-core
python - <<'EOF'
from pxr import Usd
import io, contextlib
for f in ["easy.usd", "medium.usd", "hard.usd"]:
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        stage = Usd.Stage.Open(f"assets/{f}")
        prims = list(stage.Traverse())
    n = len([l for l in buf.getvalue().splitlines() if "Could not open asset" in l])
    print(f"{f:12s} prims={len(prims):4d} 未解析={n}")
EOF
# 预期：easy=340/0  medium=1788/0  hard=1392/0
```

---

## 三、补丁 1 详解

```diff
 from isaacsim.core.utils.stage import open_stage
-from omni.isaac.core.utils.prims import get_prim_at_path
-from omni.isaac.core import World
+from isaacsim.core.utils.prims import get_prim_at_path
+from isaacsim.core.api import World
```

`omni.isaac.core` 是 Isaac Lab 时代的路径，Isaac Sim 4.5 已改为 `isaacsim.core`。不修的话启动即 `ModuleNotFoundError`。

---

## 四、补丁 2 详解

### `emc_setup.yaml` 的订阅源

```yaml
subscribers:
  semantic_costmap:
    topic_name: '/semantic_costmap/points'
    data_type: pointcloud
  # ouster:                            # 原来的 monovins 订阅源，注释掉
  #   topic_name: '/depth_estimation/cam2/point_cloud'
```

### `emc_core_param.yaml` 的路径

```yaml
weight_file: '$(rospack find barakuda_bringup)/config/vln/emc_weights.dat'
plugin_config_file: '$(rospack find barakuda_bringup)/config/vln/emc_plugin_config.yaml'
```

原值指向 `config/monovins/`，不改会导致 vln profile 用错权重。

---

## 五、运行

```bash
# 终端 A
source nav_stack/devel/setup.bash
roscore &
rosparam set /use_sim_time true

# 终端 B — Isaac
./isaac/python.sh scripts/run_isaacenv.py --stage assets/easy.usd --sensor mono --gui

# 终端 C — 桥接层（注意传 usd_stage，用于精确内参）
roslaunch nav_bridge semantic_bridge.launch \
    checkpoint:=$HOME/ros2_ws/thesis_vln/outputs/segmentation_baseline/best_model.pt \
    usd_stage:=/abs/path/to/Offroad-Nav/assets/easy.usd

# 终端 D — 导航栈
roslaunch barakuda_bringup vln_bringup.launch
```

详细步骤与故障速查见 [`../docs/gpu_rental_runbook.md`](../docs/gpu_rental_runbook.md)。

---

## 六、已知限制

1. **`block.usd` 缺失**（`medium.usd` 的 `/map/block` payload）。不影响植被与岩石，只影响该 payload 对应的场景元素。若需要，需向仓库作者确认该资产的来源。
2. **`/cam2/camera_info` 不发布**。已由 `nav_bridge/usd_intrinsics.py` 从 USD 阶段解决，无需修改 ActionGraph。
3. **`use_chainer: false`**（默认走 PyTorch，比 chainer 多约 2 GB 显存）。若租用 12 GB 卡，建议改为 `true`。
