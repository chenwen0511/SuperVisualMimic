# PickMimic 轨迹数据对齐

首版范围已经定下来：

- 机器人：A2D **左臂 7 轴 + 左夹爪**
- 场景：`supermarket_shelf_16.usda`
- 目标：`/Root/ForegroundGoods/Position_01_S0631/Item_01`
- 示范来源：`data/pick/policy_code/pick_item.py`

这份文件规定示范轨迹怎么存、怎么和 MuJoCo 回放对齐。训练时教练看未来参考窗口，世界模型看机器人加物体状态；部署策略不读这份轨迹。

抓取相关数据都放在本仓 `data/pick/`，不再使用仓外的 `03-data`。

---

## 1. 一条 clip 是什么

一条 clip 是一次左臂抓取的逐帧记录，文件是一个 `.npz`：

```text
data/pick/pick_traj/<scene>__<item>__<stamp>.npz
```

例如：

```text
supermarket_shelf_16__Item_01__20261228_190000.npz
```

采样跟 `pick_item.py` 的控制周期走：物理 `240 Hz`，每步控制走 2 个物理步，所以轨迹是 **120 Hz**。训练前再重采样到设计里的 50 Hz。

坐标系全部用 **Isaac / MuJoCo 世界系，Z 向上，米，弧度**。四元数一律 `wxyz`。

---

## 2. 字段

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `fps` | `(1,)` | 采样频率，首版 `120` |
| `scene` | 字符串 | 场景文件名，例如 `supermarket_shelf_16` |
| `item_prim` | 字符串 | 目标物体 prim |
| `robot_prim` | 字符串 | `/ShelfPick/Robot` |
| `success` | `(1,)` | 这次脚本抓取是否成功 |
| `dof_names` | `(D,)` | Isaac 关节名，和下面关节数组列对齐 |
| `dof_pos` | `(T, D)` | 全部关节角，弧度 |
| `dof_vel` | `(T, D)` | 全部关节速度 |
| `arm_joint_names` | `(7,)` | `left_arm_joint1` … `left_arm_joint7` |
| `q` | `(T, 7)` | 左臂关节角 |
| `dq` | `(T, 7)` | 左臂关节速度。clip 里保存 Isaac 速度；学生 `history` 用相邻帧 `q` 的有限差分 |
| `gripper_joint` | `(T,)` | `left_hand_joint1` 实测角，弧度。只用于回放和调试 |
| `gripper_joint_vel` | `(T,)` | 夹爪关节速度 |
| `gripper_joint_cmd` | `(T,)` | `left_hand_joint1` 目标角，弧度。物理回放下发给电机 |
| `pad_opening` | `(T,)` | 左右指垫间距，米。设计里的开度 `w` |
| `pad_opening_vel` | `(T,)` | 指垫间距变化率 |
| `pad_force` | `(T, 2)` | 左右指夹持力，牛顿。设计里的 `f[2]` |
| `gripper_w_min` | `(1,)` | 空载全闭开度，米 |
| `gripper_w_max` | `(1,)` | 空载全开开度，米 |
| `tcp_pos_w` | `(T, 3)` | `gripper_center` 世界位置 |
| `tcp_quat_w` | `(T, 4)` | `gripper_center` 世界姿态 |
| `obj_pos_w` | `(T, 3)` | 目标物体世界位置 |
| `obj_quat_w` | `(T, 4)` | 目标物体世界姿态 |
| `obj_lin_vel_w` | `(T, 3)` | 目标线速度 |
| `obj_ang_vel_w` | `(T, 3)` | 目标角速度 |
| `action` | `(T, 8)` | 本步命令：左臂 7 维关节增量 + 夹爪目标开度 `w_cmd`（米） |
| `phase` | `(T,)` | `SETTLE` / `OPEN_GRIPPER` / `PREGRASP` / `APPROACH` / `CLOSE_GRIPPER` / `LIFT` / `RETREAT` |
| `robot_pos_w` | `(3,)` | 机器人根在场景中的位置 |
| `robot_quat_w` | `(4,)` | 机器人根在场景中的姿态 |

设计文档里的教练窗口、世界模型状态，都从这些字段算出来：

| 设计量 | 从哪来 |
| --- | --- |
| 参考 `q[7]`、`dq[7]` | `q`、`dq` |
| 夹爪开度 `w`、`dw`、夹持力 `f` | `pad_opening`、`pad_opening_vel`、`pad_force` |
| TCP `p_E`、`rot6d` | `tcp_pos_w`、`tcp_quat_w` 再转到末端系 |
| 物体 `p_obj`、姿态、速度 | `obj_*` |
| 动作 `u[8]` | `action` |
| 接触 | 首版不存；回放时由 MuJoCo 接触再算 |
| 夹持力 `f[2]` | `pad_force`。仿真里由左右指垫接触力求出；真机用夹爪力反馈或电流换算到同一量纲 |

学习接口里夹爪只保留一套米制开度：

```text
状态 w      = pad_opening
命令 w_cmd  = action[:, 7]
```

`pick_item.py` 仍向电机下发 `left_hand_joint1` 目标角，同时把该命令经空载标定写成 `w_cmd`。原始关节命令留在 `gripper_joint_cmd`，给物理回放用。`gripper_joint` 是实测角，不进 `s[31]` 和 `u[8]`。

空载换算见 `tools/pickmimic/gripper_opening.py`。当前标定：

```text
w_min ≈ 0.0096 m    # 关节目标 0
w_max ≈ 0.1056 m    # 关节目标 1
```

旧 clip 若 `action[:, 7]` 仍是关节角，用：

```bash
uv run python tools/pickmimic/unify_gripper_clip.py \
  --traj data/pick/pick_traj/supermarket_shelf_16__Item_01.npz
```

夹住物体后，`w` 可以停在瓶宽附近，`w_cmd` 仍是全闭开度，`f` 升到夹持力。开度差和夹持力一起留给世界模型和策略判断是否夹稳、会不会滑。

---

## 3. 和两份设计怎么对齐

`pickmimic_design.md` 要求教练看未来 6 帧：

```text
Δq[7] + dq[7] + Δw[1] + p_E[3] + rot6d[6]
```

这些都能从 clip 的当前帧和未来帧算出来。物体真值 `p_obj_E`、速度、接触留给训练时用特权信息，不进部署观测。

`docs/mimic_for_smt.md` 要求示范先经过带接触的物理回放，再拿去训练。所以本仓回放分两步：

1. **运动学回放**：按 `dof_pos` 和物体位姿逐帧摆上去，检查关节名、轴向、场景位置是否对齐。
2. **物理回放**：同一条轨迹在 MuJoCo 里用位置伺服跟踪，看夹爪和物体是否还能对上。首版先把第 1 步跑通。

---

## 4. 资产怎么对齐

目录：

```text
data/pick/
  scene_assert/                 Isaac 场景
  scene_assert_orig_paths/      改路径前的场景备份
  mujoco_assets/a2d_shelf16/    转换后的 MuJoCo 场景
  pick_traj/                    抓取 clip
  pick_obs/                     迁过来的 RGB-D / mask 观测
  robotrl_src/                  远程示教的原始副本
  policy_code/                  示范采集脚本
```

Isaac 资产：

```text
data/pick/scene_assert/supermarket_shelf_16.usda
/home/ubuntu/stephen/robots/A2D_physics.usd
```

场景里的机器人引用已改成相对本机 `robots/A2D_physics.usd` 的路径。网格仍引用 `/data/root/Documents/...`。

MuJoCo 资产：

```text
data/pick/mujoco_assets/a2d_shelf16/scene.xml
```

对齐约定：

- 关节名与 Isaac `dof_names` 相同
- 关节角单位是弧度，零位与 Isaac / USD 关节零位相同
- USD 装配姿态本身不是全零关节角，转换时写入 MuJoCo `ref`
- 机器人根位姿用 clip 里的 `robot_pos_w`、`robot_quat_w`
- 货架场景转到同一世界系
- 转换时带上 USD 材质颜色和贴图
- 目标物体做成可自由运动的刚体，回放时写入 `obj_pos_w`、`obj_quat_w`
- 机器人相机一并写入 MJCF：`HeadCamera`、`LeftWristCamera`、`RightWristCamera`
- 目标物体 mask 不进 clip；回放和训练时由 `item_01` 的分割图现算

转换脚本：

```bash
/home/ubuntu/stephen/05-venv/env_isaacsim/bin/python \
  tools/pickmimic/usd_to_mjcf.py
```

---

## 5. 怎么生成、怎么播

生成一条轨迹：

```bash
cd /home/ubuntu/stephen/01-code/SuperVisualMimic
/home/ubuntu/stephen/05-venv/env_isaacsim/bin/python data/pick/policy_code/pick_item.py \
  --headless \
  --traj-out data/pick/pick_traj/supermarket_shelf_16__Item_01.npz
```

本仓播放：

```bash
uv run svm pick-replay \
  --traj data/pick/pick_traj/supermarket_shelf_16__Item_01.npz \
  --output-file learn/videos/pick_replay.mp4
```

回放检查：左臂关节名对得上、TCP 轨迹和物体轨迹同步、货架和机器人没有整体错位。画面是 4×3 等大窗口：每一行依次是总览、头部相机、左腕相机、右腕相机，每一列依次是 RGB、depth、目标 mask。绿色是目标物体。腕部 D405 相机模型会出现在机器人和画面里。

---

## 6. 从 robotRL 迁过来的桌面示范

`192.168.100.63:/data3/xie/code/robotRL/runs/fixed-desk11-15` 里有 Desk11–15 的固定摆放示教。验收通过的 39 条已转到本仓 clip：左手 19 条、右手 20 条。Desk15 第 3 件没有左手示范。原来的货架 clip 仍保留。

转换脚本：

```bash
uv run python tools/pickmimic/convert_robotrl_clip.py \
  --src data/pick/robotrl_src/fixed-desk11-15 \
  --scene-dir data/pick/scene_assert \
  --out-dir data/pick/pick_traj \
  --obs-dir data/pick/pick_obs
```

对齐结果：

- 文件名：`supermarket_desk_<n>__<Item_xx_xxxx>__<left|right>.npz`
- `fps=60`，每条 468 帧
- `hand` 标明执行手；`dof_names` 是该手 7 轴加 3 个夹爪关节
- 源状态里的位置相对初始基座、坐标轴与世界系平行；转换时加上场景机器人位姿和 `base_shift`，得到 `tcp_*_w`、`obj_*_w`
- 源 `actions[:, :7]` 是绝对关节目标，这里改成 `action[:, :7] = q_cmd - q`
- 源夹爪命令是关节角，这里改成米制 `w_cmd`；`gripper_joint_cmd` 仍保留关节角
- 源数据没有实测指垫间距，`pad_opening` 用空载标定从 `gripper_joint` 近似，夹住物体后会偏大
- `pad_force` 来自源状态最后两维，单位牛顿
- 头部和执行手腕的 RGB、depth、mask 放在 `data/pick/pick_obs/<clip>/observations.npz`

远程还有更早的 Desk11–19 打包轨迹、横躺搜索轨迹和后续补采，字段或验收口径和这 39 条不一致，没有一并转进来。

桌面示范用来离线训练和部署学生：

```bash
uv run svm pick-train --hand both --iterations 2000
uv run svm pick-deploy --hand both --seconds 8 --images live
```

训练把 clip 重采样到 50 Hz。学生 `history` 的 `dq`、`dw` 用相邻帧有限差分，`a_prev` 是上一拍动作。部署默认看 Desk11 的左右手 clip，场景是 `data/pick/mujoco_assets/a2d_desk11/scene.xml`。
