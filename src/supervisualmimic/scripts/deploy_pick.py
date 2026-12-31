"""Closed-loop deploy of a trained PickMimic student in MuJoCo.

  svm pick-deploy --hand left --checkpoint logs/PickMimic-left/<run>/ckpt_last.pt
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mediapy as media
import mjlab  # noqa: F401  (selects the offscreen GL backend before mujoco loads)
import mujoco
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from mjlab.utils.lab_api.math import subtract_frame_transforms

from supervisualmimic.paths import pick_dir
from supervisualmimic.pick.geometry import (
  command_to_action,
  infer_direction,
  map_command,
)
from supervisualmimic.pick.models import PickPolicy
from supervisualmimic.pick.reward import grasped_mask
from supervisualmimic.pick.spec import (
  CONTACT_MARGIN_M,
  CONTROL_HZ,
  FOLLOW_DIST_M,
  GRASP_CLOSE_M,
  HISTORY_DIM,
  HISTORY_LEN,
  HOLD_FORCE_N,
  IMAGE_H,
  IMAGE_W,
  LEFT_JOINTS,
  LIFT_HEIGHT,
  LIFT_JOINT,
  PAD_TOUCH_M,
  RIGHT_JOINTS,
  TCP_BODY,
  TRACK_GAIN,
  W_MAX,
  W_MIN,
  nominal_q,
)
from supervisualmimic.scripts.replay_pick import (
  ONBOARD_CAMERAS,
  TILE_BORDER,
  _label_tile,
  _render_rgbd_mask,
  _require_cameras,
  _set_free_pose,
  colorize_depth,
  compose_grid,
  item_geom_ids,
  mask_image,
)
from supervisualmimic.utils.helpers import quat_to_rot6d

_POLY = np.array([-0.02214868, 0.1181387, 0.00959361], dtype=np.float64)
DEFAULT_SCENE = str(pick_dir() / "mujoco_assets" / "a2d_desk11" / "scene.xml")
DEFAULT_LEFT_CKPT = "logs/PickMimic-left/dagger_20261231_132413/ckpt_last.pt"
DEFAULT_RIGHT_CKPT = "logs/PickMimic-right/mixdag_20261231_141315/ckpt_last.pt"
DEFAULT_LEFT_TRAJ = str(
  pick_dir() / "pick_traj" / "supermarket_desk_11__Item_01_S0546__left.npz"
)
DEFAULT_RIGHT_TRAJ = str(
  pick_dir() / "pick_traj" / "supermarket_desk_11__Item_01_S0546__right.npz"
)


def opening_to_joint_cmd(opening: float) -> float:
  a, b, c = _POLY
  disc = max(b * b - 4.0 * a * (c - opening), 0.0)
  theta = (-b + np.sqrt(disc)) / (2.0 * a)
  return float(np.clip(theta, 0.0, 1.05))


def _joint_qpos_qvel(model: mujoco.MjModel, name: str) -> tuple[int, int]:
  jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
  if jid < 0:
    raise RuntimeError(f"joint {name} missing from the scene")
  return int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])


def _prepare_xml(scene_path: Path, desk_z: float, desk_xy: tuple[float, float]) -> str:
  text = scene_path.read_text(encoding="utf-8")
  desk = (
    f'    <geom name="desk_support" type="box" pos="{desk_xy[0]} {desk_xy[1]} {desk_z - 0.16}" '
    f'size="0.45 0.40 0.02" rgba="0.55 0.42 0.30 0.35"/>\n'
  )
  if 'name="desk_support"' not in text:
    text = text.replace("  </worldbody>", desk + "  </worldbody>")
  if "<actuator>" not in text:
    actuators = ["  <actuator>"]
    # Joint names are filled after a first compile; write placeholders by known names later.
    actuators.append("  </actuator>")
    text = text.replace("</mujoco>", "\n".join(actuators) + "\n</mujoco>\n")
  return text


def _add_actuators(xml: str, joint_names: list[str]) -> str:
  lines = ["  <actuator>"]
  for name in joint_names:
    kp = 30.0 if "hand" in name or "Left_" in name or "Right_" in name else 80.0
    lines.append(
      f'    <position name="{name}_pos" joint="{name}" kp="{kp}" kv="8"/>'
    )
  lines.append("  </actuator>")
  if "<actuator>" in xml:
    start = xml.index("  <actuator>")
    end = xml.index("  </actuator>") + len("  </actuator>")
    return xml[:start] + "\n".join(lines) + xml[end:]
  return xml.replace("</mujoco>", "\n".join(lines) + "\n</mujoco>\n")


def _image_tensor(rgb: np.ndarray, depth: np.ndarray, mask: np.ndarray, device: torch.device) -> torch.Tensor:
  rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
  depth_t = torch.from_numpy(depth).float().clamp(0.0, 2.0) / 2.0
  mask_t = torch.from_numpy(mask.astype(np.float32))
  stacked = torch.cat([rgb_t, depth_t[None], mask_t[None]], dim=0)[None]
  resized = F.interpolate(stacked, size=(IMAGE_H, IMAGE_W), mode="bilinear", align_corners=False)
  return resized.to(device)


def _body_min_z(model: mujoco.MjModel, data: mujoco.MjData, body: int) -> float:
  min_z = 1e9
  for gid in range(model.ngeom):
    if int(model.geom_bodyid[gid]) != body or model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
      continue
    mesh = int(model.geom_dataid[gid])
    start = int(model.mesh_vertadr[mesh])
    count = int(model.mesh_vertnum[mesh])
    verts = model.mesh_vert[start : start + count]
    rot = data.geom_xmat[gid].reshape(3, 3)
    world = verts @ rot.T + data.geom_xpos[gid]
    min_z = min(min_z, float(world[:, 2].min()))
  return min_z


def gripper_geom_ids(model: mujoco.MjModel, hand: str) -> np.ndarray:
  body_ids = set()
  for body in range(model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
    if name.startswith(f"{hand}_") or name == TCP_BODY[hand]:
      body_ids.add(body)
  return np.flatnonzero(np.isin(model.geom_bodyid, list(body_ids))).astype(np.int32)


def pad_geom_ids(model: mujoco.MjModel, hand: str, side: str | None = None) -> np.ndarray:
  names = (
    (f"{hand}_{side}_Pad_Link",)
    if side is not None
    else (f"{hand}_Left_Pad_Link", f"{hand}_Right_Pad_Link")
  )
  ids: list[int] = []
  for name in names:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    ids.extend(np.flatnonzero(model.geom_bodyid == bid).tolist())
  return np.asarray(ids, dtype=np.int32)


def _quat_inv(quat: np.ndarray) -> np.ndarray:
  q = np.asarray(quat, dtype=np.float64)
  return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  w1, x1, y1, z1 = np.asarray(a, dtype=np.float64)
  w2, x2, y2, z2 = np.asarray(b, dtype=np.float64)
  return np.array(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ],
    dtype=np.float64,
  )


def capture_hold_pose(
  data: mujoco.MjData, tcp_id: int, item_body: int
) -> tuple[np.ndarray, np.ndarray]:
  """Store the carton pose in the TCP frame so the pinch survives wrist motion."""
  tcp_mat = data.xmat[tcp_id].reshape(3, 3)
  rel_pos = tcp_mat.T @ (data.xpos[item_body] - data.xpos[tcp_id])
  rel_quat = _quat_mul(_quat_inv(data.xquat[tcp_id]), data.xquat[item_body])
  return rel_pos, rel_quat


def apply_hold_pose(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  tcp_id: int,
  rel_pos: np.ndarray,
  rel_quat: np.ndarray,
  rest_z: float,
) -> None:
  tcp_mat = data.xmat[tcp_id].reshape(3, 3)
  held_pos = data.xpos[tcp_id] + tcp_mat @ rel_pos
  held_pos[2] = max(float(held_pos[2]), rest_z)
  held_quat = _quat_mul(data.xquat[tcp_id], rel_quat)
  _set_free_pose(model, data, "item_01", held_pos, held_quat)
  mujoco.mj_forward(model, data)


def min_geom_distance(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  geoms_a: np.ndarray,
  geoms_b: np.ndarray,
  distmax: float = 0.2,
) -> tuple[float, tuple[int, int] | None, np.ndarray | None]:
  best = float(distmax)
  pair = None
  fromto_best = None
  fromto = np.zeros(6, dtype=np.float64)
  for geom_a in geoms_a:
    for geom_b in geoms_b:
      dist = float(mujoco.mj_geomDistance(model, data, int(geom_a), int(geom_b), distmax, fromto))
      if dist < best:
        best = dist
        pair = (int(geom_a), int(geom_b))
        fromto_best = fromto.copy()
  return best, pair, fromto_best


def _free_pose(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> tuple[np.ndarray, np.ndarray]:
  bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
  jid = int(model.body_jntadr[bid])
  adr = int(model.jnt_qposadr[jid])
  return data.qpos[adr : adr + 3].copy(), data.qpos[adr + 3 : adr + 7].copy()


def gripper_item_distance(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  contact_geoms: np.ndarray,
  item_geoms: np.ndarray,
) -> float:
  dist, _, _ = min_geom_distance(model, data, contact_geoms, item_geoms)
  return dist


def limit_close_to_contact(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  hand_adr: int,
  contact_geoms: np.ndarray,
  item_geoms: np.ndarray,
  w_cmd: float,
) -> float:
  """Stop the closing command at the first pad-object contact.

  A fully shut gripper can pass through the carton and report a positive gap
  again, so the search walks from open to closed and keeps the last opening
  that still sits on the near surface.
  """
  w_cmd = float(np.clip(w_cmd, W_MIN, W_MAX))
  best = W_MAX
  prev_gap = None
  steps = 40
  for i in range(steps):
    opening = W_MAX + (w_cmd - W_MAX) * (i / (steps - 1))
    data.qpos[hand_adr] = opening_to_joint_cmd(opening)
    mujoco.mj_forward(model, data)
    gap = gripper_item_distance(model, data, contact_geoms, item_geoms)
    if gap < -CONTACT_MARGIN_M:
      return float(best)
    if (
      prev_gap is not None
      and prev_gap <= PAD_TOUCH_M
      and gap > prev_gap + CONTACT_MARGIN_M
    ):
      return float(best)
    best = opening
    prev_gap = gap
  return float(best)


def seat_item_between_pads(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  pad_ids: list[int],
  rest_z: float,
) -> None:
  """Yaw the carton so opposite faces meet the pads, then center it."""
  left = data.xpos[pad_ids[0]]
  right = data.xpos[pad_ids[1]]
  axis = right - left
  axis[2] = 0.0
  norm = float(np.linalg.norm(axis))
  if norm < 1e-8:
    return
  axis = axis / norm
  mid = 0.5 * (left + right)
  item = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item_01")
  pos, quat = _free_pose(model, data, "item_01")
  rot = data.xmat[item].reshape(3, 3)
  faces = []
  for col in (0, 1):
    face = rot[:, col].copy()
    face[2] = 0.0
    face_norm = float(np.linalg.norm(face))
    if face_norm > 1e-8:
      faces.append(face / face_norm)
  if faces:
    face = max(faces, key=lambda item_axis: abs(float(np.dot(item_axis, axis))))
    if float(np.dot(face, axis)) < 0.0:
      face = -face
    yaw = float(np.arctan2(face[0] * axis[1] - face[1] * axis[0], face[0] * axis[0] + face[1] * axis[1]))
    half = 0.5 * yaw
    quat = _quat_mul(np.array([np.cos(half), 0.0, 0.0, np.sin(half)]), quat)
  pos[0] = float(mid[0])
  pos[1] = float(mid[1])
  pos[2] = rest_z
  _set_free_pose(model, data, "item_01", pos, quat)
  mujoco.mj_forward(model, data)


def depenetrate_item(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  item_body: int,
  gripper_geoms: np.ndarray,
  item_geoms: np.ndarray,
  rest_z: float,
  attached: bool,
) -> None:
  """Push the carton out of the gripper along the contact normal."""
  for _ in range(16):
    mujoco.mj_forward(model, data)
    dist, pair, fromto = min_geom_distance(model, data, gripper_geoms, item_geoms)
    if dist >= -CONTACT_MARGIN_M or pair is None or fromto is None:
      break
    # mj_geomDistance fromto runs from the first geom to the second. When the
    # signed distance is negative the vector points into the carton, so flip it.
    direction = fromto[3:] - fromto[:3]
    if dist < 0.0:
      direction = -direction
    norm = float(np.linalg.norm(direction))
    if norm < 1e-8:
      direction = data.xpos[item_body] - data.geom_xpos[pair[0]]
      norm = float(np.linalg.norm(direction))
    if norm < 1e-8:
      break
    pos, quat = _free_pose(model, data, "item_01")
    push = min(-dist + CONTACT_MARGIN_M, 0.03)
    pos = pos + (push * direction / norm)
    if not attached:
      pos[2] = rest_z
    _set_free_pose(model, data, "item_01", pos, quat)
  mujoco.mj_forward(model, data)


def _pad_force(model: mujoco.MjModel, data: mujoco.MjData, pad_bodies: set[int], item_body: int) -> np.ndarray:
  force = np.zeros(2, dtype=np.float64)
  for i in range(data.ncon):
    contact = data.contact[i]
    b1 = int(model.geom_bodyid[contact.geom1])
    b2 = int(model.geom_bodyid[contact.geom2])
    pads = [b for b in (b1, b2) if b in pad_bodies]
    other = b2 if b1 in pad_bodies else b1
    if not pads or other != item_body:
      continue
    wrench = np.zeros(6)
    mujoco.mj_contactForce(model, data, i, wrench)
    mag = float(np.linalg.norm(wrench[:3]))
    # First pad body in the sorted name order is index 0.
    force[0 if pads[0] == min(pad_bodies) else 1] += mag
  return force


def deploy_one(
  hand: str,
  checkpoint: str,
  traj: str,
  output_file: str,
  scene: str = DEFAULT_SCENE,
  seconds: float = 8.0,
  width: int = 1440,
  height: int = 1080,
  images: str = "live",
) -> dict:
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  clip = np.load(os.path.expanduser(traj), allow_pickle=False)
  scene_path = Path(os.path.expanduser(scene))
  if not scene_path.is_file():
    raise SystemExit(f"[ERROR] MuJoCo scene not found: {scene_path}")

  obj0 = np.asarray(clip["obj_pos_w"][0], dtype=np.float64)
  # The converted MJCF is a visual model: gripper linkage joints are unstable
  # under mj_step. The student still runs closed loop on live camera renders.
  model = mujoco.MjModel.from_xml_path(str(scene_path))
  _require_cameras(model)
  tile_w, tile_h = width // 3, height // 4
  model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), tile_w)
  model.vis.global_.offheight = max(int(model.vis.global_.offheight), tile_h)
  model.vis.map.znear = min(float(model.vis.map.znear), 0.001)

  root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_root")
  if root_id >= 0:
    model.body_pos[root_id] = np.asarray(clip["robot_pos_w"], dtype=np.float64)
    model.body_quat[root_id] = np.asarray(clip["robot_quat_w"], dtype=np.float64)

  data = mujoco.MjData(model)
  data.qpos[:] = model.qpos0
  lift_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, LIFT_JOINT)
  lift_adr = int(model.jnt_qposadr[lift_id]) if lift_id >= 0 else -1
  if lift_adr >= 0:
    data.qpos[lift_adr] = LIFT_HEIGHT
  for name, q in zip(clip["dof_names"], clip["dof_pos"][0], strict=False):
    # Support joints from Isaac hold the converted pads open.
    if "Support_Joint" in str(name):
      continue
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
    if jid >= 0:
      data.qpos[int(model.jnt_qposadr[jid])] = float(q)
  _set_free_pose(model, data, "item_01", clip["obj_pos_w"][0], clip["obj_quat_w"][0])
  mujoco.mj_forward(model, data)

  arm_joints = LEFT_JOINTS if hand == "left" else RIGHT_JOINTS
  hand_joint = f"{hand}_hand_joint1"
  hand_adr = _joint_qpos_qvel(model, hand_joint)[0]
  w_open = float(clip["pad_opening"][0])
  pad_names = (
    ("left_Left_Pad_Link", "left_Right_Pad_Link")
    if hand == "left"
    else ("right_Left_Pad_Link", "right_Right_Pad_Link")
  )
  pad_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in pad_names]
  item_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item_01")
  tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TCP_BODY[hand])
  wrist_cam = "LeftWristCamera" if hand == "left" else "RightWristCamera"
  geom_ids = item_geom_ids(model)
  grip_geoms = gripper_geom_ids(model, hand)
  pad_geoms = pad_geom_ids(model, hand)
  left_pad_geoms = pad_geom_ids(model, hand, "Left")
  right_pad_geoms = pad_geom_ids(model, hand, "Right")
  rest_z = float(clip["obj_pos_w"][0, 2])
  rest_xy = np.asarray(clip["obj_pos_w"][0, :2], dtype=np.float64)

  ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
  policy = PickPolicy().to(device)
  policy.load_state_dict(ckpt["policy"])
  policy.eval()

  q_nom = nominal_q(hand, device)
  base_pos = torch.tensor(clip["robot_pos_w"], dtype=torch.float32, device=device)
  base_quat = torch.tensor(clip["robot_quat_w"], dtype=torch.float32, device=device)
  tcp_w = torch.tensor(clip["tcp_pos_w"], dtype=torch.float32, device=device)
  force_clip = torch.tensor(clip["pad_force"], dtype=torch.float32, device=device)
  obj_clip = torch.tensor(clip["obj_pos_w"], dtype=torch.float32, device=device)
  grasped_clip = grasped_mask(force_clip, obj_clip, tcp_w)
  direction = infer_direction(tcp_w, grasped_clip).to(device)[None]
  recorded = None
  if images == "recorded":
    obs_path = pick_dir() / "pick_obs" / Path(traj).stem / "observations.npz"
    # NpzFile.__getitem__ decompresses the whole array on every access.
    with np.load(obs_path) as obs:
      recorded = {
        "rgb": np.asarray(obs["rgb"]),
        "depth_m": np.asarray(obs["depth_m"]),
        "mask": np.asarray(obs["mask"]),
        "tick": np.asarray(obs["tick"]),
      }
  elif images != "live":
    raise SystemExit("[ERROR] --images must be recorded or live")

  history = torch.zeros(1, HISTORY_LEN, HISTORY_DIM, device=device)
  # Training history stores the previous action. At rest the arm holds still
  # and the gripper stays at the measured opening, so a_prev is that hold
  # command rather than zeros.
  q0 = np.array([data.qpos[_joint_qpos_qvel(model, n)[0]] for n in arm_joints])
  pad_pos0 = [data.xpos[i] for i in pad_ids]
  opening0 = float(np.clip(np.linalg.norm(pad_pos0[0] - pad_pos0[1]), W_MIN, W_MAX + 0.02))
  hold = torch.cat(
    [
      torch.tensor(q0, dtype=torch.float32, device=device),
      torch.tensor([opening0], dtype=torch.float32, device=device),
    ]
  )
  last_action = command_to_action(
    torch.tensor(q0, dtype=torch.float32, device=device)[None],
    hold[None],
  )
  history_ready = False
  prev_q = None
  prev_opening = None
  attached = False
  gripper_latched = False
  hold_opening = None
  rel_pos = np.zeros(3)
  rel_quat = np.array([1.0, 0.0, 0.0, 0.0])
  obj_z0 = float(clip["obj_pos_w"][0, 2])
  max_lift = 0.0
  n_steps = int(round(seconds * CONTROL_HZ))

  look = obj0.copy()
  camera = mujoco.MjvCamera()
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.lookat[:] = look
  camera.distance, camera.azimuth, camera.elevation = 1.6, 140.0, -18.0

  output = Path(os.path.expanduser(output_file))
  output.parent.mkdir(parents=True, exist_ok=True)
  with (
    mujoco.Renderer(model, height=tile_h, width=tile_w) as renderer,
    media.VideoWriter(output, shape=(tile_h * 4, tile_w * 3), fps=CONTROL_HZ) as writer,
  ):
    for step in range(n_steps):
      q = np.array([data.qpos[_joint_qpos_qvel(model, n)[0]] for n in arm_joints])
      dq = np.zeros(7) if prev_q is None else (q - prev_q) * CONTROL_HZ
      prev_q = q.copy()
      pad_pos = [data.xpos[i] for i in pad_ids]
      opening = float(np.clip(np.linalg.norm(pad_pos[0] - pad_pos[1]), W_MIN, W_MAX + 0.02))
      dw = 0.0 if prev_opening is None else (opening - prev_opening) * CONTROL_HZ
      prev_opening = opening
      force = np.array([HOLD_FORCE_N, HOLD_FORCE_N] if attached else [0.0, 0.0])

      tcp_pos_w = torch.tensor(data.xpos[tcp_id], dtype=torch.float32, device=device)
      tcp_quat_w = torch.tensor(data.xquat[tcp_id], dtype=torch.float32, device=device)
      tcp_pos, tcp_quat = subtract_frame_transforms(
        base_pos[None], base_quat[None], tcp_pos_w[None], tcp_quat_w[None]
      )
      frame = torch.cat(
        [
          torch.tensor(q, dtype=torch.float32, device=device) - q_nom,
          torch.tensor(dq, dtype=torch.float32, device=device),
          torch.tensor([opening, dw], dtype=torch.float32, device=device),
          torch.tensor(force, dtype=torch.float32, device=device),
          tcp_pos[0],
          quat_to_rot6d(tcp_quat[0]),
          last_action[0],
        ]
      )
      if not history_ready:
        history = frame[None, None].expand(1, HISTORY_LEN, HISTORY_DIM).clone()
        history_ready = True
      else:
        history = torch.cat([history[:, 1:], frame[None, None]], dim=1)

      if recorded is None:
        rgb_h, depth_h, mask_h = _render_rgbd_mask(renderer, data, "HeadCamera", geom_ids)
        rgb_w, depth_w, mask_w = _render_rgbd_mask(renderer, data, wrist_cam, geom_ids)
      else:
        tick = int(round(step * float(clip["fps"][0]) / CONTROL_HZ))
        obs_i = int(np.argmin(np.abs(recorded["tick"] - tick)))
        wrist_i = 1
        rgb_h, depth_h, mask_h = recorded["rgb"][obs_i, 0], recorded["depth_m"][obs_i, 0], recorded["mask"][obs_i, 0]
        rgb_w, depth_w, mask_w = recorded["rgb"][obs_i, wrist_i], recorded["depth_m"][obs_i, wrist_i], recorded["mask"][obs_i, wrist_i]
      image_head = _image_tensor(rgb_h, depth_h, mask_h, device)
      image_wrist = _image_tensor(rgb_w, depth_w, mask_w, device)

      tcp_before = data.xpos[tcp_id].copy()
      obj_before = data.xpos[item_body].copy()
      dist_before = float(np.linalg.norm(tcp_before - obj_before))
      with torch.no_grad():
        action, _ = policy.act_student(image_head, image_wrist, direction, history)
      # Live history still lags the demo pause, so the student often keeps the
      # gripper open after the TCP has already reached the object. Latch the
      # close command once the pads are on the item, then keep it shut.
      pad_before, _, _ = min_geom_distance(model, data, pad_geoms, geom_ids)
      if (dist_before < GRASP_CLOSE_M and pad_before < 0.02) or (
        dist_before < 0.05 and pad_before <= PAD_TOUCH_M
      ):
        gripper_latched = True
      if gripper_latched or attached:
        action = action.clone()
        action[:, 7] = -1.0
      with torch.no_grad():
        command = map_command(
          torch.tensor(q, dtype=torch.float32, device=device)[None], action
        )[0]
      q_cmd = command[:7].detach().cpu().numpy()
      w_cmd = float(command[7])
      q_next = q + TRACK_GAIN * (q_cmd - q)
      if lift_adr >= 0:
        data.qpos[lift_adr] = LIFT_HEIGHT
      for name, value in zip(arm_joints, q_next, strict=True):
        data.qpos[_joint_qpos_qvel(model, name)[0]] = float(value)
      mujoco.mj_forward(model, data)
      if gripper_latched and not attached:
        seat_item_between_pads(model, data, pad_ids, rest_z)
      if attached and hold_opening is not None:
        w_cmd = hold_opening
      else:
        w_cmd = limit_close_to_contact(
          model, data, hand_adr, pad_geoms, geom_ids, w_cmd
        )
      command = command.clone()
      command[7] = w_cmd
      action = command_to_action(
        torch.tensor(q, dtype=torch.float32, device=device)[None],
        command[None],
      )
      last_action = action
      data.qpos[hand_adr] = opening_to_joint_cmd(w_cmd)
      mujoco.mj_forward(model, data)
      depenetrate_item(
        model, data, item_body, grip_geoms, geom_ids, rest_z, attached
      )
      if not attached and not gripper_latched:
        pos, quat = _free_pose(model, data, "item_01")
        delta_xy = pos[:2] - rest_xy
        dist_xy = float(np.linalg.norm(delta_xy))
        if dist_xy > 0.03:
          pos[:2] = rest_xy + delta_xy * (0.03 / dist_xy)
          pos[2] = rest_z
          _set_free_pose(model, data, "item_01", pos, quat)
          mujoco.mj_forward(model, data)
          depenetrate_item(
            model, data, item_body, grip_geoms, geom_ids, rest_z, False
          )
      tcp_now = data.xpos[tcp_id].copy()
      obj_now = data.xpos[item_body].copy()
      grip_gap, _, _ = min_geom_distance(model, data, grip_geoms, geom_ids)
      left_gap, _, _ = min_geom_distance(model, data, left_pad_geoms, geom_ids)
      right_gap, _, _ = min_geom_distance(model, data, right_pad_geoms, geom_ids)
      opening_now = float(np.linalg.norm(data.xpos[pad_ids[0]] - data.xpos[pad_ids[1]]))
      pads_touch = (
        left_gap <= PAD_TOUCH_M
        and right_gap <= PAD_TOUCH_M
        and left_gap >= -CONTACT_MARGIN_M
        and right_gap >= -CONTACT_MARGIN_M
      )
      palm_clear = grip_gap >= -CONTACT_MARGIN_M
      closed_on_item = opening_now <= w_open - 0.006
      if (
        not attached
        and gripper_latched
        and closed_on_item
        and pads_touch
        and palm_clear
        and float(np.linalg.norm(tcp_now - obj_now)) < FOLLOW_DIST_M
      ):
        attached = True
        hold_opening = opening_now
        rel_pos, rel_quat = capture_hold_pose(data, tcp_id, item_body)
      if attached:
        if hold_opening is not None:
          data.qpos[hand_adr] = opening_to_joint_cmd(hold_opening)
          mujoco.mj_forward(model, data)
        apply_hold_pose(model, data, tcp_id, rel_pos, rel_quat, rest_z)
        depenetrate_item(
          model, data, item_body, grip_geoms, geom_ids, rest_z, True
        )
        rel_pos, rel_quat = capture_hold_pose(data, tcp_id, item_body)

      obj_z = float(data.xpos[item_body, 2])
      max_lift = max(max_lift, obj_z - obj_z0)

      views = [("overview", camera, TILE_BORDER["overview"])]
      views.extend((title, cam_name, border) for cam_name, title, border in ONBOARD_CAMERAS)
      tiles = []
      for title, cam, border in views:
        rgb, depth, mask = _render_rgbd_mask(renderer, data, cam, geom_ids)
        tiles.extend(
          (
            _label_tile(rgb, f"{title} rgb", border),
            _label_tile(colorize_depth(depth, 3.0 if title != "overview" else 4.0), f"{title} depth", border),
            _label_tile(mask_image(mask), f"{title} mask", border),
          )
        )
      writer.add_image(compose_grid(tiles, rows=4, cols=3))
      if step % 50 == 0:
        print(
          f"[deploy] {hand} t={step / CONTROL_HZ:.2f}s  "
          f"open={opening:.3f}  force={force[0]:.1f}/{force[1]:.1f}  "
          f"lift={obj_z - obj_z0:.3f}m",
          flush=True,
        )

  summary = {
    "hand": hand,
    "checkpoint": checkpoint,
    "traj": traj,
    "video": str(output),
    "images": images,
    "max_lift_m": max_lift,
    "final_lift_m": float(data.xpos[item_body, 2] - obj_z0),
    "attached": attached,
    "success_lift_5cm": bool(attached and max_lift >= 0.05),
  }
  output.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
  print(f"[deploy] {hand} attached={attached} max lift {max_lift:.3f} m -> {output}", flush=True)
  return summary


def deploy(
  hand: str = "both",
  left_checkpoint: str = DEFAULT_LEFT_CKPT,
  right_checkpoint: str = DEFAULT_RIGHT_CKPT,
  left_traj: str = DEFAULT_LEFT_TRAJ,
  right_traj: str = DEFAULT_RIGHT_TRAJ,
  scene: str = DEFAULT_SCENE,
  out_dir: str = "learn/videos/pick_deploy",
  seconds: float = 8.0,
  images: str = "live",
) -> None:
  """Run the student on one desk clip per hand and write overview videos."""
  out = Path(out_dir)
  jobs = []
  if hand in ("left", "both"):
    jobs.append(("left", left_checkpoint, left_traj, str(out / "left_student.mp4")))
  if hand in ("right", "both"):
    jobs.append(("right", right_checkpoint, right_traj, str(out / "right_student.mp4")))
  if not jobs:
    raise SystemExit("[ERROR] --hand must be left, right, or both")
  for job in jobs:
    deploy_one(*job, scene=scene, seconds=seconds, images=images)


def main(argv: list[str] | None = None) -> None:
  tyro.cli(deploy, args=argv)
