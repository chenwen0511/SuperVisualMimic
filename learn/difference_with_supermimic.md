# SuperVisualMimic 与 SuperMimic 的关联和不同

**SuperVisualMimic 是 SuperMimic 的衍生工作**：训练引擎从对方仓库改过来，任务从「平地动作跟踪」扩展成「看地形做全身越障」。NOTICE 写明本仓是 [SuperMimic](https://github.com/HybridRobotics/supermimic) 的 derivative work，两边都是 Apache-2.0。

## 关联：同一套训练范式

两边共用同一条主循环：

1. 在 MuJoCo Warp / mjlab 里采集转移
2. 拟合一个可微世界模型
3. 策略在世界模型的想象 rollout 上做解析梯度更新
4. 梯度经过学习到的动力学模型，并绕开对仿真器本身求导

代码层面，世界模型、replay buffer、状态表示、policy / world-model learner、训练循环都从 `supermimic` 改名并改过来，例如：

- `models.py`、`replay_buffer.py`、`representations.py`
- `learners/`、`envs/`、`runners/runner.py`（原 `supermimic_runner.py`）
- `utils/` 以及对应测试

策略结构也沿用 SuperMimic 的 **多编码器 + 共享电机解码器**：每个任务一个 encoder，输出 32 维 latent，再进同一个 decoder。latent alignment 也来自 SuperMimic：视觉 encoder 对齐 privileged motion tracker 的 latent。

两边都在 Unitree G1 上做全身控制，都强调单卡、按小时计的训练时间。

## 不同：任务、观测、世界模型、部署接口

| | SuperMimic | SuperVisualMimic |
| --- | --- | --- |
| 论文 | *Scaling Humanoid Whole-Body Control with One Differentiable World Model*（UC Berkeley） | *Learning Perceptive Humanoid Control in Hours*（Yale / MIT / UCSD） |
| 问题 | 平地上的全身**动作跟踪** | 障碍地形上的**视觉感知全身控制** |
| 策略输入 | 参考动作（或速度指令）+ 本体感觉 | 深度图 + 方向指令 + 本体感觉历史 |
| 地形 | 平地，机器人依靠本体感觉执行动作 | 箱子障碍、跑酷技能、多段课程 |
| 世界模型 | SuperMimic 的可微动力学模型 | 在此基础上加入 **body-centric 地形探针**（论文用 48 个 probe 的距离和法向） |
| 训练方式 | 主要训练 motion tracker | 同一阶段联合训练 tracker 和 visual policy，各控制一半机器人 |
| 部署 | 跟踪参考动作 | 只跑视觉 encoder 和共享 decoder，部署时用深度图和方向指令 |
| 数据 | BONES-SEED 等大规模动作库 | `parkour16` / `php5`，动作和箱子地形成对出现 |

论文里写得很直接：SuperMimic 已经把平地全身控制压到单卡数小时，策略仍是 proprioceptive、地形是平的。SuperVisualMimic 要解决的是：让机器人感知周围几何，并在几小时内、单阶段训出通用视觉策略。

## 方法上多出来的部分

相对 SuperMimic，本仓主要加了这些：

1. **地形感知世界模型**  
   动力学条件从 `(s, a, ξ)` 变成 `(s, a, ξ, φ(s))`。`φ(s)` 是机身碰撞几何附近的距离和法向，给世界模型和 privileged critic 用。视觉策略通过深度图看地形。

2. **深度渲染与 stop-gradient**  
   想象 rollout 里按想象状态做 ray casting 出 87×58 深度图。梯度在深度图像处截断，避开对渲染器求导。论文里这样大约能让迭代快 2.2 倍。

3. **视觉任务接口**  
   SuperMimic 的 `task_spec` 是 motion + velocity。本仓改成 motion tracker + depth/direction vision，并建模相机延迟（3–4 个控制步）、噪声、以及画面里看到自身肢体。

4. **单阶段联合训练**  
   传统感知人形控制常是「多个专家 → 蒸馏 → 再 PPO」。本仓让 tracker 和视觉策略从头一起训，共享 decoder。tracker 在训练时使用，部署只保留视觉策略。

## 仓库形态

SuperMimic 更偏研究训练代码：`train.py` / `play.py`、两个平地任务 `SuperMimic-GenCoord-G1` 和 `SuperMimic-MaxCoord-G1`。

本仓在引擎外包了一整层工程：

- 命令行 `svm`（train / eval / score / export / sim2sim / rehearse）
- 地形与深度模块 `src/supervisualmimic/terrain/`
- 数据下载、clip 转换、评分
- 基线：tracker、DAgger 蒸馏、PPO、PHP
- `robot/g1_deploy/` 真机部署与 rehearsal

本仓仍保留平地任务 `SuperVisualMimic-Flat-G1`，以及旧导出名 `SuperMimic-Terrain-G1*`，说明它是从 SuperMimic 任务体系上长出来的。

## 一句话

SuperMimic 提供「可微世界模型 + 小时级全身动作学习」的引擎；SuperVisualMimic 把这套引擎接到深度相机和障碍地形上，训出一个部署时只看深度图和指令的 G1 跑酷策略。
