"""Load desk pick clips and RGB-D/mask observations into training tensors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mjlab.utils.lab_api.math import quat_apply_inverse

from supervisualmimic.paths import pick_dir
from supervisualmimic.pick.geometry import (
  clip_command_to_action,
  command_to_action,
  infer_direction,
  probe_features,
  world_to_base,
)
from supervisualmimic.pick.repr import pack_state
from supervisualmimic.pick.reward import grasped_mask
from supervisualmimic.pick.spec import (
  CONTROL_HZ,
  DEFAULT_CONTEXT,
  HEAD_CAM,
  HISTORY_DIM,
  HISTORY_LEN,
  IMAGE_H,
  IMAGE_W,
  TEACHER_FRAME_DIM,
  TEACHER_FRAMES,
  WRIST_CAM,
  nominal_q,
)
from supervisualmimic.utils.helpers import quat_to_rot6d


def _to_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
  return torch.as_tensor(np.asarray(array), dtype=torch.float32, device=device)


def _resample(times_src: np.ndarray, values: np.ndarray, times_dst: np.ndarray) -> np.ndarray:
  """Linear resample ``values`` of shape ``(T, ...)`` onto ``times_dst``."""
  flat = values.reshape(values.shape[0], -1)
  out = np.empty((times_dst.shape[0], flat.shape[1]), dtype=np.float32)
  for i in range(flat.shape[1]):
    out[:, i] = np.interp(times_dst, times_src, flat[:, i])
  return out.reshape(times_dst.shape[0], *values.shape[1:])


def _resize_obs(rgb: np.ndarray, depth: np.ndarray, mask: np.ndarray) -> torch.Tensor:
  """``(T, H, W, 3/1)`` to ``(T, 5, 96, 128)``."""
  rgb_t = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0
  depth_t = torch.from_numpy(depth).unsqueeze(1).float().clamp(0.0, 2.0) / 2.0
  mask_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(1)
  stacked = torch.cat([rgb_t, depth_t, mask_t], dim=1)
  return F.interpolate(stacked, size=(IMAGE_H, IMAGE_W), mode="bilinear", align_corners=False)


def _nearest_obs_index(clip_ticks: np.ndarray, query_ticks: np.ndarray) -> np.ndarray:
  idx = np.searchsorted(clip_ticks, query_ticks, side="left")
  idx = np.clip(idx, 0, len(clip_ticks) - 1)
  prev = np.clip(idx - 1, 0, len(clip_ticks) - 1)
  choose_prev = np.abs(clip_ticks[prev] - query_ticks) <= np.abs(clip_ticks[idx] - query_ticks)
  return np.where(choose_prev, prev, idx)


@dataclass
class PickClip:
  name: str
  hand: str
  state: torch.Tensor
  command: torch.Tensor
  action: torch.Tensor
  history: torch.Tensor
  teacher: torch.Tensor
  image_head: torch.Tensor
  image_wrist: torch.Tensor
  direction: torch.Tensor
  context: torch.Tensor
  probes: torch.Tensor
  tcp_pos: torch.Tensor
  tcp_quat: torch.Tensor
  q: torch.Tensor


def load_clip(traj_path: Path, obs_path: Path, device: torch.device) -> PickClip:
  raw = np.load(traj_path, allow_pickle=True)
  hand = str(raw["hand"])
  fps = float(np.asarray(raw["fps"]).reshape(-1)[0])
  n_src = int(raw["q"].shape[0])
  t_src = np.arange(n_src, dtype=np.float64) / fps
  duration = t_src[-1]
  n_dst = max(int(round(duration * CONTROL_HZ)) + 1, HISTORY_LEN + TEACHER_FRAMES + 2)
  t_dst = np.linspace(0.0, duration, n_dst)

  def rs(key: str) -> np.ndarray:
    return _resample(t_src, np.asarray(raw[key], dtype=np.float64), t_dst)

  q = _to_tensor(rs("q"), device)
  dq = _to_tensor(rs("dq"), device)
  opening = _to_tensor(rs("pad_opening"), device)
  opening_vel = _to_tensor(rs("pad_opening_vel"), device)
  force = _to_tensor(rs("pad_force"), device)
  action_clip = _to_tensor(rs("action"), device)
  tcp_pos_w = _to_tensor(rs("tcp_pos_w"), device)
  tcp_quat_w = _to_tensor(rs("tcp_quat_w"), device)
  tcp_quat_w = tcp_quat_w / tcp_quat_w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
  obj_pos_w = _to_tensor(rs("obj_pos_w"), device)
  obj_quat_w = _to_tensor(rs("obj_quat_w"), device)
  obj_quat_w = obj_quat_w / obj_quat_w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
  obj_vel_w = _to_tensor(rs("obj_lin_vel_w"), device)
  obj_omega_w = _to_tensor(rs("obj_ang_vel_w"), device)

  base_pos = _to_tensor(np.asarray(raw["robot_pos_w"], dtype=np.float64), device).expand(n_dst, 3)
  base_quat = _to_tensor(np.asarray(raw["robot_quat_w"], dtype=np.float64), device).expand(n_dst, 4)

  obj_pos, obj_quat = world_to_base(obj_pos_w, obj_quat_w, base_pos, base_quat)
  obj_vel = quat_apply_inverse(base_quat, obj_vel_w)
  obj_omega = quat_apply_inverse(base_quat, obj_omega_w)
  tcp_pos, tcp_quat = world_to_base(tcp_pos_w, tcp_quat_w, base_pos, base_quat)

  state = pack_state(
    q, dq, opening, opening_vel, force, obj_pos, obj_quat, obj_vel, obj_omega
  )
  command = torch.cat([q + action_clip[:, :7], action_clip[:, 7:8]], dim=-1)
  action = clip_command_to_action(q, action_clip)
  # History stores the previous command. Frame 0 has no predecessor, so the
  # arm holds still at the measured opening.
  hold = command_to_action(q[:1], torch.cat([q[:1], opening[:1, None]], dim=-1))
  prev_action = torch.cat([hold, action[:-1]], dim=0)

  grasped = grasped_mask(force, obj_pos, tcp_pos)
  direction = infer_direction(tcp_pos_w, grasped).to(device)

  q_nom = nominal_q(hand, device)
  # Deploy can only finite-difference measured q and opening. Clip dq is the
  # Isaac joint velocity, which has a different scale and would put closed
  # loop outside the training history.
  dq_hist = torch.zeros_like(q)
  dq_hist[1:] = (q[1:] - q[:-1]) * CONTROL_HZ
  dw_hist = torch.zeros_like(opening)
  dw_hist[1:] = (opening[1:] - opening[:-1]) * CONTROL_HZ
  hist_frame = torch.cat(
    [
      q - q_nom,
      dq_hist,
      opening[:, None],
      dw_hist[:, None],
      force,
      tcp_pos,
      quat_to_rot6d(tcp_quat),
      prev_action,
    ],
    dim=-1,
  )
  if hist_frame.shape[-1] != HISTORY_DIM:
    raise ValueError(f"history frame width {hist_frame.shape[-1]} != {HISTORY_DIM}")
  history = _history_window(hist_frame)

  teacher = _teacher_goal(q, dq, opening, tcp_pos, tcp_quat, obj_pos, obj_quat, obj_vel, obj_omega, force)

  obs = np.load(obs_path)
  ticks = np.asarray(obs["tick"])
  query = np.clip(np.round(t_dst * fps).astype(np.int64), 0, n_src - 1)
  obs_idx = _nearest_obs_index(ticks, query)
  image_head = _resize_obs(obs["rgb"][obs_idx, HEAD_CAM], obs["depth_m"][obs_idx, HEAD_CAM], obs["mask"][obs_idx, HEAD_CAM]).to(device)
  image_wrist = _resize_obs(obs["rgb"][obs_idx, WRIST_CAM], obs["depth_m"][obs_idx, WRIST_CAM], obs["mask"][obs_idx, WRIST_CAM]).to(device)

  context = torch.tensor(DEFAULT_CONTEXT, dtype=torch.float32, device=device).expand(n_dst, -1).contiguous()
  probes = probe_features(tcp_pos, tcp_quat, opening, obj_pos)
  direction_frames = direction.expand(n_dst, -1).contiguous()

  return PickClip(
    name=traj_path.stem,
    hand=hand,
    state=state,
    command=command,
    action=action,
    history=history,
    teacher=teacher,
    image_head=image_head,
    image_wrist=image_wrist,
    direction=direction_frames,
    context=context,
    probes=probes,
    tcp_pos=tcp_pos,
    tcp_quat=tcp_quat,
    q=q,
  )


def _history_window(frames: torch.Tensor) -> torch.Tensor:
  t = frames.shape[0]
  idx = torch.arange(t, device=frames.device)[:, None] - torch.arange(
    HISTORY_LEN - 1, -1, -1, device=frames.device
  )[None, :]
  idx = idx.clamp_min(0)
  return frames[idx]


def _teacher_goal(
  q: torch.Tensor,
  dq: torch.Tensor,
  opening: torch.Tensor,
  tcp_pos: torch.Tensor,
  tcp_quat: torch.Tensor,
  obj_pos: torch.Tensor,
  obj_quat: torch.Tensor,
  obj_vel: torch.Tensor,
  obj_omega: torch.Tensor,
  force: torch.Tensor,
) -> torch.Tensor:
  t = q.shape[0]
  offsets = torch.arange(1, TEACHER_FRAMES + 1, device=q.device)
  future = (torch.arange(t, device=q.device)[:, None] + offsets[None, :]).clamp_max(t - 1)
  q_f = q[future]
  dq_f = dq[future]
  w_f = opening[future]
  tcp_p_f = tcp_pos[future]
  tcp_q_f = tcp_quat[future]

  # Future TCP in the current TCP frame.
  cur_p = tcp_pos[:, None, :].expand_as(tcp_p_f).reshape(-1, 3)
  cur_q = tcp_quat[:, None, :].expand_as(tcp_q_f).reshape(-1, 4)
  rel_p, rel_q = world_to_base(
    tcp_p_f.reshape(-1, 3), tcp_q_f.reshape(-1, 4), cur_p, cur_q
  )
  rel_p = rel_p.reshape(t, TEACHER_FRAMES, 3)
  rel_r = quat_to_rot6d(rel_q).reshape(t, TEACHER_FRAMES, 6)
  frame = torch.cat(
    [
      q_f - q[:, None, :],
      dq_f,
      w_f[..., None] - opening[:, None, None],
      rel_p,
      rel_r,
    ],
    dim=-1,
  )
  if frame.shape[-1] != TEACHER_FRAME_DIM:
    raise ValueError(f"teacher frame width {frame.shape[-1]} != {TEACHER_FRAME_DIM}")

  obj_p, obj_q = world_to_base(obj_pos, obj_quat, tcp_pos, tcp_quat)
  obj_v = quat_apply_inverse(tcp_quat, obj_vel)
  obj_w = quat_apply_inverse(tcp_quat, obj_omega)
  contact = (force > 1.0).to(force.dtype)
  obj = torch.cat([obj_p, quat_to_rot6d(obj_q), obj_v, obj_w, contact], dim=-1)
  return torch.cat([frame.reshape(t, -1), obj], dim=-1)


class PickDataset:
  """All desk clips of one hand, concatenated with clip boundaries."""

  def __init__(self, hand: str, device: torch.device, root: Path | None = None):
    if hand not in ("left", "right"):
      raise ValueError(f"hand must be left or right, got {hand!r}")
    root = root or pick_dir()
    traj_dir = root / "pick_traj"
    obs_dir = root / "pick_obs"
    clips: list[PickClip] = []
    for traj in sorted(traj_dir.glob(f"supermarket_desk_*__{hand}.npz")):
      obs = obs_dir / traj.stem / "observations.npz"
      if not obs.is_file():
        raise FileNotFoundError(f"missing observations for {traj.name}: {obs}")
      clips.append(load_clip(traj, obs, device))
    if not clips:
      raise FileNotFoundError(f"no {hand} desk clips under {traj_dir}")
    self.hand = hand
    self.device = device
    self.clips = clips
    self.ends = torch.tensor(
      np.cumsum([clip.state.shape[0] for clip in clips]), device=device
    )
    self.state = torch.cat([c.state for c in clips], dim=0)
    self.command = torch.cat([c.command for c in clips], dim=0)
    self.action = torch.cat([c.action for c in clips], dim=0)
    self.history = torch.cat([c.history for c in clips], dim=0)
    self.teacher = torch.cat([c.teacher for c in clips], dim=0)
    self.image_head = torch.cat([c.image_head for c in clips], dim=0)
    self.image_wrist = torch.cat([c.image_wrist for c in clips], dim=0)
    self.direction = torch.cat([c.direction for c in clips], dim=0)
    self.context = torch.cat([c.context for c in clips], dim=0)
    self.probes = torch.cat([c.probes for c in clips], dim=0)
    self.tcp_pos = torch.cat([c.tcp_pos for c in clips], dim=0)
    self.tcp_quat = torch.cat([c.tcp_quat for c in clips], dim=0)
    self.q = torch.cat([c.q for c in clips], dim=0)
    self.num_frames = int(self.state.shape[0])

  def sample_indices(self, batch: int, horizon: int = 0) -> torch.Tensor:
    """Uniform frames that leave ``horizon`` steps before the clip end."""
    starts = torch.zeros_like(self.ends)
    starts[1:] = self.ends[:-1]
    clip = torch.randint(0, len(self.clips), (batch,), device=self.device)
    lo = starts[clip]
    hi = self.ends[clip] - 1 - horizon
    span = (hi - lo + 1).clamp_min(1)
    offset = (torch.rand(batch, device=self.device) * span.float()).long()
    return lo + offset

  def window(self, index: torch.Tensor, horizon: int) -> dict[str, torch.Tensor]:
    steps = torch.arange(horizon + 1, device=self.device)
    gather = index[:, None] + steps[None, :]
    return {
      "state": self.state[gather],
      "command": self.command[gather[:, :-1]],
      "action": self.action[gather[:, :-1]],
      "context": self.context[gather[:, :-1]],
      "probes": self.probes[gather],
      "tcp_pos": self.tcp_pos[gather],
      "tcp_quat": self.tcp_quat[gather],
      "history": self.history[gather[:, :-1]],
      "teacher": self.teacher[gather[:, :-1]],
      "image_head": self.image_head[index],
      "image_wrist": self.image_wrist[index],
      "direction": self.direction[index],
      "q": self.q[gather],
    }
