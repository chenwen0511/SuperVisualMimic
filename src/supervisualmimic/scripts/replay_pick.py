"""Kinematic replay of an A2D pick clip on the converted shelf scene.

No physics: each frame writes joint angles and the object pose. Use it to
check that the clip, joint names, and MuJoCo assets line up.

  svm pick-replay --traj /path/to/clip.npz --output-file pick_replay.mp4
"""

from __future__ import annotations

import os
from pathlib import Path

import mediapy as media
import mjlab  # noqa: F401  (selects the offscreen GL backend before mujoco loads)
import mujoco
import numpy as np
import tyro

DEFAULT_SCENE = "/home/ubuntu/stephen/03-data/mujoco_assets/a2d_shelf16/scene.xml"


def _decode_names(values) -> list[str]:
  names = []
  for item in np.asarray(values).reshape(-1):
    if isinstance(item, bytes):
      names.append(item.decode("utf-8"))
    else:
      names.append(str(item))
  return names


def _joint_qpos_map(model: mujoco.MjModel, dof_names: list[str]) -> list[int]:
  missing = []
  indices = []
  for name in dof_names:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
      missing.append(name)
      indices.append(-1)
      continue
    indices.append(int(model.jnt_qposadr[jid]))
  if missing:
    print(f"[WARN] {len(missing)} clip joints missing in MuJoCo: {missing[:12]}")
  matched = sum(i >= 0 for i in indices)
  print(f"[INFO] matched {matched}/{len(dof_names)} clip joints")
  return indices


def _set_free_pose(model, data, body_name: str, pos, quat) -> None:
  bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
  if bid < 0:
    return
  jnt_adr = int(model.body_jntadr[bid])
  jnt_num = int(model.body_jntnum[bid])
  if jnt_num < 1:
    return
  jid = jnt_adr
  if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
    return
  adr = int(model.jnt_qposadr[jid])
  data.qpos[adr : adr + 3] = pos
  data.qpos[adr + 3 : adr + 7] = quat


def replay(
  traj: str,
  output_file: str,
  scene: str = DEFAULT_SCENE,
  stride: int = 4,
  width: int = 1280,
  height: int = 720,
  distance: float = 1.8,
  azimuth: float = 140.0,
  elevation: float = -18.0,
) -> None:
  """Write an MP4 of the pick clip, one frame per ``stride`` trajectory frames."""
  clip = np.load(os.path.expanduser(traj), allow_pickle=False)
  scene_path = Path(os.path.expanduser(scene))
  if not scene_path.is_file():
    raise SystemExit(f"[ERROR] MuJoCo scene not found: {scene_path}")

  model = mujoco.MjModel.from_xml_path(str(scene_path))
  model.vis.global_.offwidth, model.vis.global_.offheight = width, height
  if "robot_pos_w" in clip.files and "robot_quat_w" in clip.files:
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_root")
    if root_id >= 0:
      model.body_pos[root_id] = np.asarray(clip["robot_pos_w"], dtype=np.float64)
      model.body_quat[root_id] = np.asarray(clip["robot_quat_w"], dtype=np.float64)
  data = mujoco.MjData(model)

  dof_names = _decode_names(clip["dof_names"])
  qpos_index = _joint_qpos_map(model, dof_names)

  look = np.asarray(clip["obj_pos_w"][0], dtype=np.float64)
  camera = mujoco.MjvCamera()
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.lookat[:] = look
  camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation

  fps = float(clip["fps"][0]) / stride
  output = Path(os.path.expanduser(output_file))
  output.parent.mkdir(parents=True, exist_ok=True)
  n_frames = int(clip["dof_pos"].shape[0])
  frames = range(0, n_frames, stride)

  tcp_err = []
  with (
    mujoco.Renderer(model, height=height, width=width) as renderer,
    media.VideoWriter(output, shape=(height, width), fps=fps) as writer,
  ):
    for frame in frames:
      data.qpos[:] = model.qpos0
      for src, adr in enumerate(qpos_index):
        if adr >= 0:
          data.qpos[adr] = clip["dof_pos"][frame, src]
      _set_free_pose(
        model,
        data,
        "item_01",
        clip["obj_pos_w"][frame],
        clip["obj_quat_w"][frame],
      )
      mujoco.mj_forward(model, data)
      tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper_center")
      if tcp_id < 0:
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper_center")
        if tcp_id >= 0:
          tcp_err.append(float(np.linalg.norm(data.site_xpos[tcp_id] - clip["tcp_pos_w"][frame])))
      else:
        tcp_err.append(float(np.linalg.norm(data.xpos[tcp_id] - clip["tcp_pos_w"][frame])))
      renderer.update_scene(data, camera=camera)
      writer.add_image(renderer.render())

  print(f"[INFO] {len(frames)} frames at {fps:g} fps -> {output}")
  if tcp_err:
    print(
      f"[INFO] TCP position error mean={np.mean(tcp_err):.4f} m "
      f"max={np.max(tcp_err):.4f} m"
    )
  else:
    print("[WARN] gripper_center body/site not found; skipped TCP check")


def main(argv: list[str] | None = None) -> None:
  tyro.cli(replay, args=argv)


if __name__ == "__main__":
  main()
