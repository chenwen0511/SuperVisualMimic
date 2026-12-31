# 环境安装与数据回放

本仓有回放功能。回放分两种：

1. **回放参考动作**：把 clip 里的参考姿态一帧帧摆到箱子上，不做物理，用来检查动作和地形是否对齐。入口是 `svm replay`。
2. **回放训练后的策略**：让训练好的策略在仿真里真正走一遍，并可导出视频。入口是 `svm eval` 或 `svm sim2sim`。

看参考动作不需要先训练策略，但需要先装好环境和动作数据。

---

## 1. 先装好环境和数据

在仓库根目录执行：

```bash
cd /home/ubuntu/stephen/01-code/SuperVisualMimic
./install.sh
```

`./install.sh` 会做这些事：

- 确认本机有 `uv`
- 创建 `.venv`，按 `uv.lock` 安装依赖
- 下载 `parkour16` 和 `php5` 两套 clip 到 `data/`

只看回放、暂时不训练时，也可以先只装环境，再单独拉一套数据：

```bash
./install.sh --no-data
uv run svm download php5
```

装完用下面命令检查：

```bash
uv run svm check
```

本机 GPU 是 RTX 4090，显存 24 GB。只做 `svm replay` 不需要训练；如果后面要训练，需要加：

```bash
uv run svm train --clips php5 \
  --runner.max-iterations 20001 \
  --num-envs 2048 \
  --runner.policy.batch-size 2048
```

### 这台机器上实际发生过什么

第一次在错误目录执行 `./install.sh` 会失败，因为脚本在仓库根目录，不在 `scene_assert` 里。正确做法是先进入仓库：

```bash
cd /home/ubuntu/stephen/01-code/SuperVisualMimic
./install.sh
```

后来环境已经装上：`.venv` 创建成功，147 个包装好，`supervisualmimic` 也装进了虚拟环境。

第一次下载数据失败。`parkour16` 要从 Google Drive 拉 `php_stage6_split.tar.gz`，当时报错：

```text
[ERROR] Could not fetch php_stage6_split.tar.gz:
  gdrive:... ConnectionError: ... drive.google.com ... Network is unreachable
```

如果本机访问不了 Google Drive，按 `docs/DATA.md` 的做法：先把压缩包放到某个目录，再指定镜像：

```bash
SVM_ASSET_MIRROR=/path/to/files uv run svm download
```

`php5` 大约 42 MB，`parkour16` 大约 294 MB。只想先看回放，可以先下 `php5`。

后来数据已经放到 `data/`。当前检查结果：

```text
[ OK ] GPU: NVIDIA GeForce RTX 4090, 24 GB
[ OK ] parkour16: .../data/parkour16
[ OK ] php5: .../data/php5
Ready. Try: uv run svm train
```

数量对得上官方说明：

| 数据集 | 训练 clip | 留出 clip |
| --- | ---: | ---: |
| `php5` | 266 | 30 |
| `parkour16` | 1,322 | 296 |

---

## 2. 回放参考动作

`svm replay` 把 clip 里的参考姿态直接摆到箱子上，**不做物理**。它检查的是：这段示范动作和配套箱子是否对得上。结果写成 MP4，不需要训练好的策略。

数据下载成功后：

```bash
# 先看有哪些 clip
ls data/php5/test | head

# 回放一条
uv run svm replay \
  --motion-file data/php5/test/<clip>.npz \
  --output-file replay.mp4
```

常用参数：

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `--variant` | `0` | 地形变体。`0`–`7` 训练用，`8`–`9` 评测用 |
| `--stride` | `2` | 每隔几帧取一帧；`2` 对应约 25 fps |
| `--width` / `--height` | `1280` / `720` | 视频分辨率 |
| `--distance` / `--azimuth` / `--elevation` | `3.5` / `120` / `-15` | 相机距离和角度 |

换到评测地形：

```bash
uv run svm replay \
  --motion-file data/php5/test/<clip>.npz \
  --output-file replay.mp4 \
  --variant 8
```

一份 clip 就是：**一段示范动作 + 这段动作要跨过的箱子地形。**  
`svm replay` 看到的是这份示范本身，不是策略自己做出来的动作。

A2D 货架抓取用另一条入口。先把场景转成 MuJoCo，再播 `pick_item.py` 导出的轨迹：

```bash
/home/ubuntu/stephen/05-venv/env_isaacsim/bin/python \
  tools/pickmimic/usd_to_mjcf.py

uv run svm pick-replay \
  --traj data/pick/pick_traj/supermarket_shelf_16__Item_01.npz \
  --output-file learn/videos/pick_replay.mp4
```

回放视频是 4×3 等大窗口：总览、头部相机、左腕相机、右腕相机，各自给出 RGB、depth 和目标物体 mask。字段约定见 `learn/pickmimic/data_align.md`。

桌面示范训练和闭环部署用另外两条入口：

```bash
uv run svm pick-train --hand both --iterations 2000
uv run svm pick-deploy --hand both --seconds 8 --images live
```

`pick-deploy` 把左右手学生视频写到 `learn/videos/pick_deploy/`。

### 本机已经回放过的一条

数据到位后，回放了 `php5` 测试集里的 76 cm 高速攀爬：

```bash
uv run svm replay \
  --motion-file data/php5/test/high_climb_76__run_forward_1.2s_step0.8s.npz \
  --output-file learn/videos/php5_high_climb_76_replay.mp4
```

这条 clip 长 13.3 秒、50 Hz。回放写出 333 帧、25 fps 的 MP4。画面里能看到：机器人助跑、跳上箱子、在箱顶走过、再从另一侧落地站稳。动作和箱子是对上的。

视频在：

```text
learn/videos/php5_high_climb_76_replay.mp4
```

---

## 3. 回放训练后的策略

策略回放要先有 checkpoint。本仓不附带现成策略，需要自己训，或使用已有 run。

在训练仿真里看策略：

```bash
uv run svm eval \
  --checkpoint-dir logs/SuperVisualMimic-G1/<run> \
  --video-dir videos
```

视频里相机会跟着机器人走，半透明人形是参考动作；视觉策略还会在右上角叠深度图。

导出后在普通 MuJoCo 里看：

```bash
uv run svm export --checkpoint-dir logs/SuperVisualMimic-G1/<run>
uv run svm sim2sim --deploy deploy/<name> --video-dir videos
```

---

## 4. 现在该怎么做

1. 环境已经装好，不必重装。
2. `php5` 和 `parkour16` 都已经在 `data/`，`svm check` 通过。
3. 参考动作回放已经跑通。还可以换 clip、换 `--variant 8` 再看评测地形。
4. 策略回放要等训练出 checkpoint 之后再做。这台 24 GB 显卡训练 `php5` 时用：

```bash
uv run svm train --clips php5 \
  --runner.max-iterations 20001 \
  --num-envs 2048 \
  --runner.policy.batch-size 2048
```
