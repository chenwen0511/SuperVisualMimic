# SuperVisualMimic 能做什么

这个仓库是 **SuperVisualMimic** 的官方代码，用来训练 **Unitree G1 人形机器人的视觉感知全身控制**：机器人只靠机载深度图、本体感觉和用户指令，自己根据前方地形选择动作。

## 核心目标

1. **学成一套策略**  
   单个策略就能完成越障、跳沟、翻墙、落地滚翻等动作，并在看到地形后自行切换技能。论文标题是 *Learning Perceptive Humanoid Control in Hours*。

2. **训练尽量快**  
   在单块 GPU 上从零训练。README 给出的参考时间是：16 种障碍类型约 6.9 小时，PHP 的 5 类技能约 1.6 小时。方法建立在 [SuperMimic](https://github.com/HybridRobotics/supermimic) 之上，结合地形感知的世界模型。

3. **覆盖训练到部署的整条链路**
   - 训练入口：`uv run svm train --clips parkour16` 或 `php5`
   - 数据：`parkour16`（论文用的 16 类障碍片段）和 `php5`（来自 PHP 的 5 组动作包）
   - 对比基线：state tracker、DAgger 蒸馏、PPO、PHP 原方法等
   - 导出与仿真：导出 ONNX，在 MuJoCo 里做 sim2sim
   - 真机：`robot/g1_deploy/` 用深度相机和 Unitree SDK 在 G1 上跑策略

## 一句话

这是一个让 G1 在几小时内学会“看地形、做全身越障”的训练与部署仓库。
