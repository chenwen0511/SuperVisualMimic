#!/usr/bin/env python3
"""把旧抓取 clip 的夹爪命令统一成米制目标开度。

旧格式：action[:, 7] 是 left_hand_joint1 目标角。
新格式：action[:, 7] 是空载目标开度 w_cmd（米），原始关节命令另存在
gripper_joint_cmd。

  uv run python tools/pickmimic/unify_gripper_clip.py \\
    --traj data/pick/pick_traj/supermarket_shelf_16__Item_01.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gripper_opening import (  # noqa: E402
  W_MAX,
  W_MIN,
  joint_cmd_to_opening,
  looks_like_joint_cmd,
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Unify pick clip gripper command to meters")
  parser.add_argument("--traj", required=True, help="输入 .npz")
  parser.add_argument("--out", default="", help="输出 .npz，默认覆盖输入")
  return parser.parse_args()


def unify_clip(src: Path, dst: Path) -> None:
  clip = dict(np.load(src, allow_pickle=False))
  if "action" not in clip:
    raise SystemExit(f"{src} 没有 action 字段")
  action = np.asarray(clip["action"], dtype=np.float64).copy()
  if action.ndim != 2 or action.shape[1] != 8:
    raise SystemExit(f"action 形状应为 (T, 8)，实际是 {action.shape}")

  already = "gripper_joint_cmd" in clip and not looks_like_joint_cmd(action[:, 7])
  if already:
    print(f"[skip] {src} 已经是米制开度命令")
    if src != dst:
      np.savez(dst, **clip)
    return

  if "gripper_joint_cmd" in clip and looks_like_joint_cmd(clip["gripper_joint_cmd"]):
    joint_cmd = np.asarray(clip["gripper_joint_cmd"], dtype=np.float64)
  elif looks_like_joint_cmd(action[:, 7]):
    joint_cmd = action[:, 7].copy()
  else:
    raise SystemExit(f"{src} 的 action[:, 7] 既不像关节角，也没有 gripper_joint_cmd")

  action[:, 7] = joint_cmd_to_opening(joint_cmd)
  clip["action"] = action
  clip["gripper_joint_cmd"] = joint_cmd.astype(np.float64)
  clip["gripper_w_min"] = np.array([W_MIN], dtype=np.float64)
  clip["gripper_w_max"] = np.array([W_MAX], dtype=np.float64)
  dst.parent.mkdir(parents=True, exist_ok=True)
  np.savez(dst, **clip)
  print(
    f"[unify] {src} -> {dst}\n"
    f"        gripper_joint_cmd {joint_cmd.min():.3f}..{joint_cmd.max():.3f} rad\n"
    f"        action[:,7] w_cmd {action[:, 7].min():.4f}..{action[:, 7].max():.4f} m\n"
    f"        w_min={W_MIN:.4f} m  w_max={W_MAX:.4f} m"
  )


def main() -> None:
  args = parse_args()
  src = Path(args.traj).expanduser()
  dst = Path(args.out).expanduser() if args.out else src
  unify_clip(src, dst)


if __name__ == "__main__":
  main()
