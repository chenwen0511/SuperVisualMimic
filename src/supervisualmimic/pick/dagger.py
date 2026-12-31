"""Closed-loop DAgger for the PickMimic student on the kinematic MuJoCo plant.

The offline student matches the desk clips, but deploy history is built from
the live plant. Joint velocity then leaves the training manifold and the arm
stops tracking. DAgger rolls the student out on the same plant as deploy and
labels each visited state with a joint-tracking expert.
"""

from __future__ import annotations

from pathlib import Path

import mjlab  # noqa: F401  (selects the offscreen GL backend before mujoco loads)
import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from mjlab.utils.lab_api.math import subtract_frame_transforms

from supervisualmimic.paths import pick_dir
from supervisualmimic.pick.data import PickDataset, load_clip
from supervisualmimic.pick.geometry import (
  command_to_action,
  corrective_action,
  map_command,
)
from supervisualmimic.pick.models import PickPolicy
from supervisualmimic.pick.spec import (
  CONTACT_MARGIN_M,
  CONTROL_HZ,
  FOLLOW_DIST_M,
  GRASP_CLOSE_M,
  HISTORY_DIM,
  HISTORY_LEN,
  HOLD_FORCE_N,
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
from supervisualmimic.scripts.deploy_pick import (
  DEFAULT_SCENE,
  _image_tensor,
  _joint_qpos_qvel,
  apply_hold_pose,
  capture_hold_pose,
  depenetrate_item,
  gripper_geom_ids,
  limit_close_to_contact,
  min_geom_distance,
  opening_to_joint_cmd,
  pad_geom_ids,
  seat_item_between_pads,
)
from supervisualmimic.scripts.replay_pick import (
  _render_rgbd_mask,
  _require_cameras,
  _set_free_pose,
  item_geom_ids,
)
from supervisualmimic.utils.helpers import quat_to_rot6d

_TILE_W = 480
_TILE_H = 270


def collect_student_rollouts(
  hand: str,
  checkpoint: str,
  traj_paths: list[Path],
  device: torch.device,
  scene: str = DEFAULT_SCENE,
  seconds: float = 8.0,
  extra_noise: int = 2,
  noise_std: float = 0.02,
  max_qerr: float = 0.08,
  execute: str = "student",
  label_mode: str = "corrective",
) -> dict[str, torch.Tensor]:
  """Roll the student on the deploy plant and label states with the tracker."""
  policy = PickPolicy().to(device)
  policy.load_state_dict(
    torch.load(checkpoint, map_location=device, weights_only=False)["policy"]
  )
  policy.eval()

  heads: list[torch.Tensor] = []
  wrists: list[torch.Tensor] = []
  directions: list[torch.Tensor] = []
  histories: list[torch.Tensor] = []
  labels: list[torch.Tensor] = []

  rng = np.random.default_rng(0)
  jobs: list[tuple[Path, np.ndarray | None]] = [(path, None) for path in traj_paths]
  for path in traj_paths:
    for _ in range(extra_noise):
      jobs.append((path, rng.normal(0.0, noise_std, size=7)))

  for path, q_noise in jobs:
    rollout = _rollout_clip(
      hand,
      policy,
      path,
      device,
      scene,
      seconds,
      q_noise,
      max_qerr,
      execute,
      label_mode,
    )
    if rollout["label"].shape[0] == 0:
      print(f"[dagger] {hand} {path.stem} kept 0 frames", flush=True)
      continue
    heads.append(rollout["image_head"])
    wrists.append(rollout["image_wrist"])
    directions.append(rollout["direction"])
    histories.append(rollout["history"])
    labels.append(rollout["label"])
    print(
      f"[dagger] {hand} {path.stem} frames={rollout['label'].shape[0]} "
      f"noise={q_noise is not None}",
      flush=True,
    )

  return {
    "image_head": torch.cat(heads, dim=0),
    "image_wrist": torch.cat(wrists, dim=0),
    "direction": torch.cat(directions, dim=0),
    "history": torch.cat(histories, dim=0),
    "label": torch.cat(labels, dim=0),
  }


def finetune_student(
  hand: str,
  checkpoint: str,
  dagger: dict[str, torch.Tensor],
  device: torch.device,
  iterations: int = 800,
  batch_size: int = 64,
  lr: float = 1e-4,
) -> dict:
  """Mix desk-clip BC with DAgger labels and return an updated checkpoint."""
  ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
  policy = PickPolicy().to(device)
  policy.load_state_dict(ckpt["policy"])
  data = PickDataset(hand, device)
  opt = torch.optim.Adam(policy.parameters(), lr=lr)
  n_dagger = dagger["label"].shape[0]

  for it in range(1, iterations + 1):
    policy.train()
    demo_index = data.sample_indices(batch_size, horizon=1)
    demo = data.window(demo_index, 1)
    demo_history = demo["history"][:, 0]
    policy.history_norm.update(demo_history.flatten(start_dim=1))

    pick = torch.randint(0, n_dagger, (batch_size,), device=device)
    student_demo, _ = policy.act_student(
      demo["image_head"],
      demo["image_wrist"],
      demo["direction"],
      demo_history,
    )
    student_dagger, _ = policy.act_student(
      dagger["image_head"][pick],
      dagger["image_wrist"][pick],
      dagger["direction"][pick],
      dagger["history"][pick],
    )
    teacher_action, _ = policy.act_teacher(demo["teacher"][:, 0], demo_history)
    bc_demo = F.mse_loss(student_demo, demo["action"][:, 0])
    bc_dagger = F.mse_loss(student_dagger, dagger["label"][pick])
    bc_teacher = F.mse_loss(teacher_action, demo["action"][:, 0])
    align = policy.align_loss(
      demo["teacher"][:, 0],
      demo["image_head"],
      demo["image_wrist"],
      demo["direction"],
      demo_history,
    )
    loss = bc_demo + bc_dagger + bc_teacher + 0.1 * align
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()
    if it % 100 == 0 or it == 1:
      print(
        f"[dagger] {hand} iter {it:4d}  demo {float(bc_demo.detach()):.4f}  "
        f"dagger {float(bc_dagger.detach()):.4f}  teacher {float(bc_teacher.detach()):.4f}",
        flush=True,
      )

  ckpt = dict(ckpt)
  ckpt["policy"] = policy.state_dict()
  ckpt["dagger_frames"] = int(n_dagger)
  return ckpt


def desk11_item01(hand: str) -> list[Path]:
  path = pick_dir() / "pick_traj" / f"supermarket_desk_11__Item_01_S0546__{hand}.npz"
  if not path.is_file():
    raise FileNotFoundError(path)
  return [path]


def _rollout_clip(
  hand: str,
  policy: PickPolicy,
  traj_path: Path,
  device: torch.device,
  scene: str,
  seconds: float,
  q_noise: np.ndarray | None,
  max_qerr: float,
  execute: str,
  label_mode: str,
) -> dict[str, torch.Tensor]:
  raw = np.load(traj_path, allow_pickle=False)
  clip = load_clip(
    traj_path, pick_dir() / "pick_obs" / traj_path.stem / "observations.npz", device
  )
  model = mujoco.MjModel.from_xml_path(str(scene))
  _require_cameras(model)
  model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), _TILE_W)
  model.vis.global_.offheight = max(int(model.vis.global_.offheight), _TILE_H)
  model.vis.map.znear = min(float(model.vis.map.znear), 0.001)

  root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_root")
  if root_id >= 0:
    model.body_pos[root_id] = np.asarray(raw["robot_pos_w"], dtype=np.float64)
    model.body_quat[root_id] = np.asarray(raw["robot_quat_w"], dtype=np.float64)

  data = mujoco.MjData(model)
  data.qpos[:] = model.qpos0
  lift_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, LIFT_JOINT)
  lift_adr = int(model.jnt_qposadr[lift_id]) if lift_id >= 0 else -1
  if lift_adr >= 0:
    data.qpos[lift_adr] = LIFT_HEIGHT
  arm_joints = LEFT_JOINTS if hand == "left" else RIGHT_JOINTS
  for name, q in zip(raw["dof_names"], raw["dof_pos"][0], strict=False):
    if "Support_Joint" in str(name):
      continue
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
    if jid >= 0:
      data.qpos[int(model.jnt_qposadr[jid])] = float(q)
  if q_noise is not None:
    for name, delta in zip(arm_joints, q_noise, strict=True):
      data.qpos[_joint_qpos_qvel(model, name)[0]] += float(delta)
  _set_free_pose(model, data, "item_01", raw["obj_pos_w"][0], raw["obj_quat_w"][0])
  mujoco.mj_forward(model, data)

  hand_adr = _joint_qpos_qvel(model, f"{hand}_hand_joint1")[0]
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
  rest_z = float(raw["obj_pos_w"][0, 2])
  w_open = float(raw["pad_opening"][0])
  rest_xy = np.asarray(raw["obj_pos_w"][0, :2], dtype=np.float64)
  q_nom = nominal_q(hand, device)
  base_pos = torch.tensor(raw["robot_pos_w"], dtype=torch.float32, device=device)
  base_quat = torch.tensor(raw["robot_quat_w"], dtype=torch.float32, device=device)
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
    torch.tensor(q0, dtype=torch.float32, device=device)[None], hold[None]
  )

  heads = []
  wrists = []
  histories = []
  labels = []
  history = None
  prev_q = None
  prev_opening = None
  attached = False
  gripper_latched = False
  hold_opening = None
  rel_pos = np.zeros(3)
  rel_quat = np.array([1.0, 0.0, 0.0, 0.0])
  n_steps = int(round(seconds * CONTROL_HZ))
  n_clip = int(clip.q.shape[0])

  with mujoco.Renderer(model, height=_TILE_H, width=_TILE_W) as renderer:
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
      history = (
        frame[None, None].expand(1, HISTORY_LEN, HISTORY_DIM).clone()
        if history is None
        else torch.cat([history[:, 1:], frame[None, None]], dim=1)
      )
      rgb_h, depth_h, mask_h = _render_rgbd_mask(renderer, data, "HeadCamera", geom_ids)
      rgb_w, depth_w, mask_w = _render_rgbd_mask(renderer, data, wrist_cam, geom_ids)
      image_head = _image_tensor(rgb_h, depth_h, mask_h, device)
      image_wrist = _image_tensor(rgb_w, depth_w, mask_w, device)
      t = min(step, n_clip - 1)
      q_t = torch.tensor(q, dtype=torch.float32, device=device)
      qerr = float(np.max(np.abs(q - clip.q[t].detach().cpu().numpy())))
      # Diverged frames only carry saturated recovery labels and teach the
      # student to slam the joints as soon as closed-loop history drifts.
      if qerr <= max_qerr:
        if label_mode == "demo":
          label = clip.action[t : t + 1]
        elif label_mode == "corrective":
          label = corrective_action(q_t[None], clip.q[t : t + 1], clip.action[t : t + 1])
        else:
          raise ValueError(f"label_mode must be demo or corrective, got {label_mode!r}")
        heads.append(image_head)
        wrists.append(image_wrist)
        histories.append(history.clone())
        labels.append(label)

      dist_before = float(np.linalg.norm(data.xpos[tcp_id] - data.xpos[item_body]))
      if execute == "expert":
        action = corrective_action(
          q_t[None], clip.q[t : t + 1], clip.action[t : t + 1]
        )
      elif execute == "student":
        with torch.no_grad():
          action, _ = policy.act_student(
            image_head, image_wrist, clip.direction[0:1], history
          )
      else:
        raise ValueError(f"execute must be student or expert, got {execute!r}")
      pad_before, _, _ = min_geom_distance(model, data, pad_geoms, geom_ids)
      if (dist_before < GRASP_CLOSE_M and pad_before < 0.02) or (
        dist_before < 0.05 and pad_before <= PAD_TOUCH_M
      ):
        gripper_latched = True
      if gripper_latched or attached:
        action = action.clone()
        action[:, 7] = -1.0
      command = map_command(q_t[None], action)[0]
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
      action = command_to_action(q_t[None], command[None])
      last_action = action
      data.qpos[hand_adr] = opening_to_joint_cmd(w_cmd)
      mujoco.mj_forward(model, data)
      depenetrate_item(
        model, data, item_body, grip_geoms, geom_ids, rest_z, attached
      )
      if not attached and not gripper_latched:
        pos = data.xpos[item_body].copy()
        quat = data.xquat[item_body].copy()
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

  n = len(labels)
  if n == 0:
    empty_img = torch.zeros(0, 5, 96, 128, device=device)
    return {
      "image_head": empty_img,
      "image_wrist": empty_img.clone(),
      "direction": torch.zeros(0, 7, device=device),
      "history": torch.zeros(0, HISTORY_LEN, HISTORY_DIM, device=device),
      "label": torch.zeros(0, 8, device=device),
    }
  return {
    "image_head": torch.cat(heads, dim=0),
    "image_wrist": torch.cat(wrists, dim=0),
    "direction": clip.direction[:1].expand(n, -1).contiguous(),
    "history": torch.cat(histories, dim=0),
    "label": torch.cat(labels, dim=0),
  }
