# 训练命令、评估命令与训练时长

这台机器是 **RTX 4090，24 GB 显存**。论文默认的 4096 个并行环境需要超过 32 GB，所以训练必须把规模减半。

先进入仓库：

```bash
cd /home/ubuntu/stephen/01-code/SuperVisualMimic
```

## 训练命令

建议先训较短的 `php5`：

```bash
uv run svm train --clips php5 \
  --runner.max-iterations 20001 \
  --runner.snapshot-interval 2500 \
  --num-envs 2048 \
  --runner.policy.batch-size 2048
```

完整 16 类障碍用 `parkour16`：

```bash
uv run svm train --clips parkour16 \
  --runner.max-iterations 90001 \
  --num-envs 2048 \
  --runner.policy.batch-size 2048
```

checkpoint 会写到：

```text
logs/SuperVisualMimic-G1/<run>/snapshots/
```

训练结束时终端会打印实际的 run 目录，以及对应的 eval 命令。

## 评估命令

训练完成后，在留出 clip 和训练没见过的地形变体 8 上打分：

```bash
uv run svm eval \
  --checkpoint-dir logs/SuperVisualMimic-G1/<run> \
  --clips php5
```

`parkour16` 把 `--clips` 换成 `parkour16`。要同时导出视频：

```bash
uv run svm eval \
  --checkpoint-dir logs/SuperVisualMimic-G1/<run> \
  --clips php5 \
  --video-dir videos
```

如果训练时按上面的 `snapshot-interval` 存了中间 checkpoint，还可以对每个快照打分：

```bash
uv run svm score --run-dir logs/SuperVisualMimic-G1/<run> --clips php5
```

## 需要训练多久

README 给出的官方时间，是在 **一张 RTX PRO 6000 Blackwell（96 GB）、4096 个并行环境** 上测的：

| 数据集 | 迭代次数 | 官方平均时间 |
| --- | ---: | ---: |
| `php5` | 20,000 | **约 1.6 小时** |
| `parkour16` | 90,000 | **约 6.9 小时** |

这台 4090 只能跑 2048 环境，GPU 也比官方那张卡弱，所以实际会更久。本机还没有跑过完整训练，不能给出精确小时数。更稳妥的做法是先开 `php5`，看前几千步的速度，再按比例估完整 run。

训练前尽量把 GPU 空出来。4090 用 2048 环境大约需要 22 GB，剩余显存会比较紧。
