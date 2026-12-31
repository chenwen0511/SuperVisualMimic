"""Gripper close stops at pad-object contact instead of sinking into the carton."""

from pathlib import Path

import mujoco
import numpy as np

from supervisualmimic.pick.spec import CONTACT_MARGIN_M, LIFT_HEIGHT, LIFT_JOINT, W_MIN
from supervisualmimic.scripts.deploy_pick import (
  limit_close_to_contact,
  min_geom_distance,
  opening_to_joint_cmd,
  pad_geom_ids,
)
from supervisualmimic.scripts.replay_pick import _set_free_pose, item_geom_ids

_SCENE = (
  Path(__file__).resolve().parents[1]
  / "data/pick/mujoco_assets/a2d_desk11/scene.xml"
)
_CLIP = (
  Path(__file__).resolve().parents[1]
  / "data/pick/pick_traj/supermarket_desk_11__Item_01_S0546__left.npz"
)


def test_full_close_stops_before_the_pad_sinks_into_the_carton() -> None:
  if not _SCENE.is_file() or not _CLIP.is_file():
    return
  clip = np.load(_CLIP)
  model = mujoco.MjModel.from_xml_path(str(_SCENE))
  data = mujoco.MjData(model)
  data.qpos[:] = model.qpos0
  lift_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, LIFT_JOINT)
  data.qpos[int(model.jnt_qposadr[lift_id])] = LIFT_HEIGHT
  root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_root")
  model.body_pos[root] = clip["robot_pos_w"]
  model.body_quat[root] = clip["robot_quat_w"]
  grasp = 261
  for name, q in zip(clip["dof_names"], clip["dof_pos"][grasp], strict=False):
    if "Support_Joint" in str(name):
      continue
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
    if jid >= 0:
      data.qpos[int(model.jnt_qposadr[jid])] = float(q)
  _set_free_pose(model, data, "item_01", clip["obj_pos_w"][grasp], clip["obj_quat_w"][grasp])
  hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_hand_joint1")
  hand_adr = int(model.jnt_qposadr[hand])
  pad_geoms = pad_geom_ids(model, "left")
  item_geoms = item_geom_ids(model)

  data.qpos[hand_adr] = opening_to_joint_cmd(0.077)
  mujoco.mj_forward(model, data)
  sunk, _, _ = min_geom_distance(model, data, pad_geoms, item_geoms)
  assert sunk < -0.005

  limited = limit_close_to_contact(
    model, data, hand_adr, pad_geoms, item_geoms, W_MIN
  )
  data.qpos[hand_adr] = opening_to_joint_cmd(limited)
  mujoco.mj_forward(model, data)
  gap, _, _ = min_geom_distance(model, data, pad_geoms, item_geoms)
  assert limited > 0.07
  assert gap >= -CONTACT_MARGIN_M - 1e-4
