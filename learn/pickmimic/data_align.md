# PickMimic 轨迹数据对齐

首版范围已经定下来：

- 机器人：A2D **左臂 7 轴 + 左夹爪**
- 场景：`supermarket_shelf_16.usda`
- 目标：`/Root/ForegroundGoods/Position_01_S0631/Item_01`
- 示范来源：`/home/ubuntu/stephen/03-data/policy_code/pick_item.py`

这份文件规定示范轨迹怎么存、怎么和 MuJoCo 回放对齐。训练时教练看未来参考窗口，世界模型看机器人加物体状态；部署策略不读这份轨迹。

---

## 1. 一条 clip 是什么

一条 clip 是一次左臂抓取的逐帧记录，文件是一个 `.npz`：

```text
/home/ubuntu/stephen/03-data/pick_traj/<scene>__<item>__<stamp>.npz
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
| `dq` | `(T, 7)` | 左臂关节速度 |
| `gripper_joint` | `(T,)` | `left_hand_joint1`，弧度 |
| `gripper_joint_vel` | `(T,)` | 夹爪关节速度 |
| `pad_opening` | `(T,)` | 左右指垫间距，米 |
| `pad_opening_vel` | `(T,)` | 指垫间距变化率 |
| `tcp_pos_w` | `(T, 3)` | `gripper_center` 世界位置 |
| `tcp_quat_w` | `(T, 4)` | `gripper_center` 世界姿态 |
| `obj_pos_w` | `(T, 3)` | 目标物体世界位置 |
| `obj_quat_w` | `(T, 4)` | 目标物体世界姿态 |
| `obj_lin_vel_w` | `(T, 3)` | 目标线速度 |
| `obj_ang_vel_w` | `(T, 3)` | 目标角速度 |
| `action` | `(T, 8)` | 本步命令：左臂 7 维关节增量 + 夹爪目标开度 |
| `phase` | `(T,)` | `SETTLE` / `OPEN_GRIPPER` / `PREGRASP` / `APPROACH` / `CLOSE_GRIPPER` / `LIFT` / `RETREAT` |
| `robot_pos_w` | `(3,)` | 机器人根在场景中的位置 |
| `robot_quat_w` | `(4,)` | 机器人根在场景中的姿态 |

设计文档里的教练窗口、世界模型状态，都从这些字段算出来：

| 设计量 | 从哪来 |
| --- | --- |
| 参考 `q[7]`、`dq[7]` | `q`、`dq` |
| 夹爪开度 `w`、`dw` | `pad_opening`、`pad_opening_vel` |
| TCP `p_E`、`rot6d` | `tcp_pos_w`、`tcp_quat_w` 再转到末端系 |
| 物体 `p_obj`、姿态、速度 | `obj_*` |
| 动作 `u[8]` | `action` |
| 接触 | 首版不存；回放时由 MuJoCo 接触再算 |

`action[:, 7]` 存的是 `pick_item.py` 下发的夹爪关节目标，范围大约 `0` 到 `1.05`。`pad_opening` 才是设计里的连续开度 `w`。

---

## 3. 和两份设计怎么对齐

`pickmimic_design.md` 要求教练看未来 6 帧：

```text
Δq[7] + dq[7] + Δw[1] + p_E[3] + rot6d[6]
```

这些都能从 clip 的当前帧和未来帧算出来。物体真值 `p_obj_E`、速度、接触留给训练时用特权信息，不进部署观测。

`mimic_for_smt.md` 要求示范先经过带接触的物理回放，再拿去训练。所以本仓回放分两步：

1. **运动学回放**：按 `dof_pos` 和物体位姿逐帧摆上去，检查关节名、轴向、场景位置是否对齐。
2. **物理回放**：同一条轨迹在 MuJoCo 里用位置伺服跟踪，看夹爪和物体是否还能对上。首版先把第 1 步跑通。

---

## 4. 资产怎么对齐

Isaac 资产：

```text
/home/ubuntu/stephen/03-data/scene_assert/supermarket_shelf_16.usda
/home/ubuntu/stephen/robots/A2D_physics.usd
```

MuJoCo 资产：

```text
/home/ubuntu/stephen/03-data/mujoco_assets/a2d_shelf16/scene.xml
```

对齐约定：

- 关节名与 Isaac `dof_names` 相同
- 关节角单位是弧度，零位与 Isaac / USD 关节零位相同
- USD 装配姿态本身不是全零关节角，转换时写入 MuJoCo `ref`
- 机器人根位姿用 clip 里的 `robot_pos_w`、`robot_quat_w`
- 货架场景转到同一世界系
- 转换时带上 USD 材质颜色和贴图
- 目标物体做成可自由运动的刚体，回放时写入 `obj_pos_w`、`obj_quat_w`

转换脚本：

```bash
/home/ubuntu/stephen/05-venv/env_isaacsim/bin/python \
  tools/pickmimic/usd_to_mjcf.py
```

---

## 5. 怎么生成、怎么播

生成一条轨迹：

```bash
cd /home/ubuntu/stephen/03-data
/home/ubuntu/stephen/05-venv/env_isaacsim/bin/python policy_code/pick_item.py \
  --headless \
  --traj-out /home/ubuntu/stephen/03-data/pick_traj/supermarket_shelf_16__Item_01.npz
```

本仓播放：

```bash
cd /home/ubuntu/stephen/01-code/SuperVisualMimic
uv run svm pick-replay \
  --traj /home/ubuntu/stephen/03-data/pick_traj/supermarket_shelf_16__Item_01.npz \
  --output-file learn/videos/pick_replay.mp4
```

回放检查三件事：左臂关节名对得上、TCP 轨迹和物体轨迹同步、货架和机器人没有整体错位。
