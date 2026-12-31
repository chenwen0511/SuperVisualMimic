#!/usr/bin/env python3
"""把 robotRL 已验收抓取示范转成本仓 pick clip。

源轨迹是 60 Hz、42 维状态、8 维绝对关节/夹爪命令。转换后字段与
`learn/pickmimic/data_align.md` 对齐：世界系位姿、执行手关节、米制夹爪开度。

  uv run python tools/pickmimic/convert_robotrl_clip.py \\
    --src data/pick/robotrl_src/fixed-desk11-15 \\
    --scene-dir data/pick/scene_assert \\
    --out-dir data/pick/pick_traj \\
    --obs-dir data/pick/pick_obs
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gripper_opening import W_MAX, W_MIN, joint_cmd_to_opening  # noqa: E402

HAND_JOINTS = {
  "left": [
    "left_arm_joint1",
    "left_arm_joint2",
    "left_arm_joint3",
    "left_arm_joint4",
    "left_arm_joint5",
    "left_arm_joint6",
    "left_arm_joint7",
    "left_hand_joint1",
    "left_Right_Support_Joint",
    "left_Left_Support_Joint",
  ],
  "right": [
    "right_arm_joint1",
    "right_arm_joint2",
    "right_arm_joint3",
    "right_arm_joint4",
    "right_arm_joint5",
    "right_arm_joint6",
    "right_arm_joint7",
    "right_hand_joint1",
    "right_Right_Support_Joint",
    "right_Left_Support_Joint",
  ],
}
_TRANSLATE = re.compile(
  r"double3 xformOp:translate = \(([^)]+)\)"
)
_ORIENT = re.compile(
  r"quatd xformOp:orient = \(([^)]+)\)"
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Convert robotRL demos to pick clips")
  parser.add_argument("--src", required=True, help="fixed-desk11-15 目录")
  parser.add_argument("--scene-dir", required=True, help="supermarket_desk_*.usda 目录")
  parser.add_argument("--out-dir", required=True, help="输出 clip 目录")
  parser.add_argument("--obs-dir", default="", help="可选，复制 RGB-D/mask 观测")
  return parser.parse_args()


def robot_pose_from_usda(path: Path) -> tuple[np.ndarray, np.ndarray]:
  text = path.read_text(encoding="utf-8", errors="ignore")
  marker = 'def Xform "Robot"'
  start = text.find(marker)
  if start < 0:
    raise ValueError(f"{path} 里没有 /ShelfPick/Robot")
  block = text[start : start + 800]
  translate = _TRANSLATE.search(block)
  orient = _ORIENT.search(block)
  if translate is None or orient is None:
    raise ValueError(f"{path} 里读不到机器人位姿")
  pos = np.array([float(x) for x in translate.group(1).split(",")], dtype=np.float64)
  quat = np.array([float(x) for x in orient.group(1).split(",")], dtype=np.float64)
  return pos, quat


def _item_tag(target: str, item: int) -> str:
  name = target.rstrip("/").split("/")[-1]
  if name.startswith("Item_"):
    return name
  return f"Item_{item:02d}"


def convert_states_actions(
  states: np.ndarray,
  actions: np.ndarray,
  robot_pos_w: np.ndarray,
) -> dict[str, np.ndarray]:
  states = np.asarray(states, dtype=np.float64)
  actions = np.asarray(actions, dtype=np.float64)
  if states.ndim != 2 or states.shape[1] != 42:
    raise ValueError(f"states 形状应为 (T, 42)，实际 {states.shape}")
  if actions.ndim != 2 or actions.shape[1] != 8:
    raise ValueError(f"actions 形状应为 (T-1, 8)，实际 {actions.shape}")
  if actions.shape[0] != states.shape[0] - 1:
    raise ValueError("actions 帧数应比 states 少 1")

  q = states[:, 0:7]
  dq = states[:, 10:17]
  grip = states[:, 7]
  grip_vel = states[:, 17]
  cmd = np.concatenate([actions[:, 7], actions[-1:, 7]])
  opening = joint_cmd_to_opening(grip)
  opening_vel = np.gradient(opening, 1.0 / 60.0)
  w_cmd = joint_cmd_to_opening(cmd)
  delta_q = np.zeros_like(q)
  delta_q[:-1] = actions[:, 0:7] - q[:-1]
  action = np.concatenate([delta_q, w_cmd[:, None]], axis=1)

  origin = np.asarray(robot_pos_w, dtype=np.float64).reshape(3)
  return {
    "dof_pos": states[:, 0:10],
    "dof_vel": states[:, 10:20],
    "q": q,
    "dq": dq,
    "gripper_joint": grip,
    "gripper_joint_vel": grip_vel,
    "gripper_joint_cmd": cmd,
    "pad_opening": opening,
    "pad_opening_vel": opening_vel,
    "pad_force": states[:, 40:42],
    "tcp_pos_w": states[:, 20:23] + origin,
    "tcp_quat_w": states[:, 23:27],
    "obj_pos_w": states[:, 27:30] + origin,
    "obj_quat_w": states[:, 30:34],
    "obj_lin_vel_w": states[:, 34:37],
    "obj_ang_vel_w": states[:, 37:40],
    "action": action,
  }


def convert_one(
  folder: Path,
  record: dict,
  scene_dir: Path,
  out_dir: Path,
  obs_dir: Path | None,
) -> Path:
  meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
  traj = np.load(folder / "trajectory.npz", allow_pickle=False)
  hand = str(meta.get("side") or record["hand"])
  desk = int(meta.get("desk") or record["desk"])
  item = int(meta.get("item") or record["item"])
  target = str(meta.get("target") or record["target"])
  scene = f"supermarket_desk_{desk}"
  scene_path = scene_dir / f"{scene}.usda"
  robot_pos, robot_quat = robot_pose_from_usda(scene_path)
  shift = np.asarray(meta.get("base_shift") or record.get("base_shift") or [0.0, 0.0])
  robot_pos = robot_pos.copy()
  robot_pos[0] += float(shift[0])
  robot_pos[1] += float(shift[1])

  arrays = convert_states_actions(traj["states"], traj["actions"], robot_pos)
  stem = f"{scene}__{_item_tag(target, item)}__{hand}"
  out_path = out_dir / f"{stem}.npz"
  payload = {
    "fps": np.array([60.0], dtype=np.float64),
    "scene": np.array(scene),
    "item_prim": np.array(target),
    "robot_prim": np.array("/ShelfPick/Robot"),
    "success": np.array([1], dtype=np.int32),
    "hand": np.array(hand),
    "dof_names": np.array(HAND_JOINTS[hand]),
    "arm_joint_names": np.array(HAND_JOINTS[hand][:7]),
    "robot_pos_w": robot_pos.astype(np.float64),
    "robot_quat_w": robot_quat.astype(np.float64),
    "gripper_w_min": np.array([W_MIN], dtype=np.float64),
    "gripper_w_max": np.array([W_MAX], dtype=np.float64),
    "phase": np.array(["UNKNOWN"] * arrays["q"].shape[0]),
    "source": np.array(str(folder)),
    **arrays,
  }
  out_dir.mkdir(parents=True, exist_ok=True)
  np.savez(out_path, **payload)

  if obs_dir is not None:
    dest = obs_dir / stem
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("observations.npz", "pre_stance.npz", "meta.json"):
      src = folder / name
      if src.is_file():
        shutil.copy2(src, dest / name)
  return out_path


def convert_dataset(
  src: Path,
  scene_dir: Path,
  out_dir: Path,
  obs_dir: Path | None,
) -> list[dict]:
  coverage = json.loads((src / "coverage.json").read_text(encoding="utf-8"))
  rows = []
  for record in coverage:
    if not record.get("accepted"):
      continue
    folder = src / record["folder"]
    if not (folder / "trajectory.npz").is_file():
      raise FileNotFoundError(folder / "trajectory.npz")
    if not (folder / "meta.json").is_file():
      raise FileNotFoundError(folder / "meta.json")
    path = convert_one(folder, record, scene_dir, out_dir, obs_dir)
    clip = np.load(path, allow_pickle=False)
    start = json.loads((folder / "meta.json").read_text(encoding="utf-8")).get(
      "start_poses_xyzw"
    )
    err = None
    if start:
      item = int(record["item"]) - 1
      world = np.asarray(start[item][:3], dtype=np.float64)
      err = float(np.linalg.norm(clip["obj_pos_w"][0] - world))
    rows.append(
      {
        "file": path.name,
        "scene": str(clip["scene"]),
        "item_prim": str(clip["item_prim"]),
        "hand": str(clip["hand"]),
        "frames": int(clip["q"].shape[0]),
        "obj0_err_m": err,
      }
    )
    print(
      f"[convert] {path.name} frames={clip['q'].shape[0]} "
      f"obj0_err={err if err is not None else 'n/a'}"
    )
  index = {
    "source": str(src),
    "clips": rows,
    "n": len(rows),
  }
  (out_dir / "robotrl_fixed_desk11_15.json").write_text(
    json.dumps(index, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
  )
  return rows


def main() -> None:
  args = parse_args()
  obs_dir = Path(args.obs_dir) if args.obs_dir else None
  rows = convert_dataset(
    Path(args.src),
    Path(args.scene_dir),
    Path(args.out_dir),
    obs_dir,
  )
  errs = [row["obj0_err_m"] for row in rows if row["obj0_err_m"] is not None]
  print(f"[convert] wrote {len(rows)} clips")
  if errs:
    print(f"[convert] obj0 world error max={max(errs):.6f} m mean={np.mean(errs):.6f} m")


if __name__ == "__main__":
  main()
