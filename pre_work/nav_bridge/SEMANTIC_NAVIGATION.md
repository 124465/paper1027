# 多语言语义导航（MVP）

本模块将受限自然语言指令接入现有 ROS1 / MBF 导航栈，不发布 `/cmd_vel`：

1. 解析中文、英语或俄语指令，提取目标类别与路线偏好。
2. 语义桥接节点持续发布建筑的相机坐标观测；任务节点通过 TF 转到 `map`。
3. 若当前画面没有建筑，任务节点让 MBF 在当前位置旋转扫描一周。
4. 选取建筑表面前方的安全站位，作为 MBF 导航目标。
5. “沿草地”会在桥接端临时降低草地代价，障碍物代价不变；任务结束后恢复默认代价。

当前支持的演示指令：

```text
沿着草地找到房子
Follow the grass to find the house
Иди по траве и найди дом
```

停止任务：

```text
停止
Stop
Стоп
```

## 启动

先按项目现有流程启动 Isaac、`bridge_node.py` 和 `vln_bringup.launch`。桥接代码需要使用本次新增版本，才能提供建筑观测和草地动态偏好。随后在容器的一个 shell 中启动任务节点：

```bash
source /opt/ros/noetic/setup.bash
source /workspace/Offroad-Nav/nav_stack/devel/setup.bash
export PYTHONPATH=/workspace/pre_work:$PYTHONPATH
python3 /workspace/pre_work/nav_bridge/semantic_task_node.py
```

在另一个 shell 中发送指令并等待任务结果：

```bash
source /opt/ros/noetic/setup.bash
source /workspace/Offroad-Nav/nav_stack/devel/setup.bash
export PYTHONPATH=/workspace/pre_work:$PYTHONPATH
python3 /workspace/pre_work/nav_bridge/semantic_nav_cli.py "沿着草地找到房子"
```

`--no-wait` 只发送指令，不等待完成。任务状态可用以下命令观察：

```bash
rostopic echo /semantic_nav/state
```

也可直接发布 ROS 消息：

```bash
rostopic pub -1 /semantic_nav/command std_msgs/String \
  "data: 'Follow the grass to find the house'"
```

## 当前范围和限制

- 这是有明确词汇表的离线解析器，不依赖网络模型；中、英、俄的示例词形已覆盖。未知目标会拒绝执行，而不是猜测。
- 目标类别使用现有分割模型的 `building` 类。模型若没有检测到房屋，任务节点只会在原地扫描一周然后报告未检测到；尚未实现自由探索或长期全局语义地图。
- 建筑落点来自语义分割和度量深度的中值投影，再通过 TF 转到地图坐标。TF、相机深度/内参必须有效；建筑点云质量不足时会报告失败，不会发出无定位目标。
- 目标是建筑表面外侧的近似站位，不代表室内导航或识别具体房屋实例。场景中多个建筑同时出现时，当前策略选择图像分割中面积/距离得分最高的目标。
- 草地偏好只降低语义代价，不覆盖高程、碰撞或其他导航安全约束。实际路径是否沿草地仍取决于代价地图是否正确消费新鲜语义点云。
- 首次在真实机器人或新 USD 场景运行前，应先在 easy 仿真里检查 `/semantic_nav/target/building`、TF、状态话题和最终路径。

## 离线测试

```bash
cd /workspace/pre_work
python3 scripts/test_semantic_navigation.py
```
