"""Frame transforms, action mapping, probes, and a differentiable TCP map."""

from __future__ import annotations

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  subtract_frame_transforms,
)

from supervisualmimic.pick.spec import (
  DIRECTION_AXES,
  DIRECTION_DIM,
  PROBE_COUNT,
  W_MAX,
  W_MIN,
  dq_max_tensor,
)
from supervisualmimic.utils.helpers import quat_to_rot6d


def world_to_base(
  pos_w: torch.Tensor,
  quat_w: torch.Tensor,
  base_pos: torch.Tensor,
  base_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Express a world pose in the robot base frame."""
  return subtract_frame_transforms(base_pos, base_quat, pos_w, quat_w)


def vec_world_to_base(vec_w: torch.Tensor, base_quat: torch.Tensor) -> torch.Tensor:
  return quat_apply_inverse(base_quat, vec_w)


def pose_in_frame(
  pos: torch.Tensor,
  quat: torch.Tensor,
  frame_pos: torch.Tensor,
  frame_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  return subtract_frame_transforms(frame_pos, frame_quat, pos, quat)


def map_command(q: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
  """Policy action in ``[-1, 1]`` to world-model command ``u[8]``."""
  dq = dq_max_tensor(action.device) * action[..., :7]
  opening = W_MIN + (action[..., 7:8] + 1.0) * 0.5 * (W_MAX - W_MIN)
  return torch.cat([q + dq, opening], dim=-1)


def command_to_action(q: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
  """Inverse of :func:`map_command`, clipped to the policy range."""
  delta = (command[..., :7] - q) / dq_max_tensor(command.device)
  opening = (command[..., 7:8] - W_MIN) / (W_MAX - W_MIN) * 2.0 - 1.0
  return torch.cat([delta, opening], dim=-1).clamp(-1.0, 1.0)


def tracking_action(
  q: torch.Tensor, q_ref: torch.Tensor, gripper_action: torch.Tensor
) -> torch.Tensor:
  """Policy action that commands ``q_ref`` and a gripper action in ``[-1, 1]``."""
  delta = (q_ref - q) / dq_max_tensor(q.device)
  if gripper_action.ndim == delta.ndim - 1:
    gripper_action = gripper_action.unsqueeze(-1)
  return torch.cat([delta, gripper_action], dim=-1).clamp(-1.0, 1.0)


def corrective_action(
  q: torch.Tensor,
  q_ref: torch.Tensor,
  demo_action: torch.Tensor,
  gain: float = 0.25,
) -> torch.Tensor:
  """Keep the demo command and add a mild joint correction toward ``q_ref``."""
  tracked = tracking_action(q, q_ref, demo_action[..., 7])
  arm = (demo_action[..., :7] + gain * tracked[..., :7]).clamp(-1.0, 1.0)
  return torch.cat([arm, tracked[..., 7:8]], dim=-1)


def clip_command_to_action(
  q: torch.Tensor, clip_action: torch.Tensor
) -> torch.Tensor:
  """Desk clips store ``[q_cmd - q, w_cmd]``. Convert that to policy action."""
  command = torch.cat([q + clip_action[..., :7], clip_action[..., 7:8]], dim=-1)
  return command_to_action(q, command)


def infer_direction(tcp_pos: torch.Tensor, grasped: torch.Tensor) -> torch.Tensor:
  """One-hot approach direction from TCP travel before the grasp.

  ``tcp_pos`` is ``(T, 3)``. ``grasped`` is ``(T,)``. Index 6 is unspecified
  when the pre-grasp travel is shorter than 2 cm.
  """
  direction = tcp_pos.new_zeros(DIRECTION_DIM)
  if tcp_pos.shape[0] < 2:
    direction[6] = 1.0
    return direction
  end = int(grasped.float().argmax().item()) if bool(grasped.any()) else tcp_pos.shape[0] - 1
  end = max(end, 1)
  delta = tcp_pos[end] - tcp_pos[0]
  if float(delta.norm()) < 0.02:
    direction[6] = 1.0
    return direction
  axes = tcp_pos.new_tensor(DIRECTION_AXES)
  direction[int(torch.argmax(axes @ delta))] = 1.0
  return direction


def probe_features(
  tcp_pos: torch.Tensor,
  tcp_quat: torch.Tensor,
  opening: torch.Tensor,
  obj_pos: torch.Tensor,
) -> torch.Tensor:
  """16 local probes: two pads, TCP, and 13 points around the object.

  Each probe writes clearance and a unit normal, both in the TCP frame.
  Clearance is distance to the object centre minus a 4 cm nominal radius,
  clipped to the design reach of 0.15 m.
  """
  batch = tcp_pos.shape[0]
  dtype = tcp_pos.dtype
  half = 0.5 * opening.reshape(batch, 1)
  pad_left = tcp_pos + quat_apply(tcp_quat, torch.cat([half, torch.zeros_like(half), torch.zeros_like(half)], dim=-1))
  pad_right = tcp_pos + quat_apply(tcp_quat, torch.cat([-half, torch.zeros_like(half), torch.zeros_like(half)], dim=-1))

  radius = 0.06
  offsets = obj_pos.new_tensor(
    [
      [radius, 0.0, 0.0],
      [-radius, 0.0, 0.0],
      [0.0, radius, 0.0],
      [0.0, -radius, 0.0],
      [0.0, 0.0, radius],
      [0.0, 0.0, -radius],
      [radius, radius, 0.0],
      [radius, -radius, 0.0],
      [-radius, radius, 0.0],
      [-radius, -radius, 0.0],
      [radius, 0.0, radius],
      [-radius, 0.0, radius],
      [0.0, radius, -radius],
    ]
  )
  around = obj_pos[:, None, :] + offsets[None, :, :]
  points = torch.cat([pad_left[:, None, :], pad_right[:, None, :], tcp_pos[:, None, :], around], dim=1)
  assert points.shape[1] == PROBE_COUNT

  to_obj = obj_pos[:, None, :] - points
  dist = to_obj.norm(dim=-1, keepdim=True).clamp_min(1e-6)
  normal_w = to_obj / dist
  clearance = (dist - 0.04).clamp(0.0, 0.15) / 0.15
  rot = matrix_from_quat(tcp_quat)  # (B, 3, 3)
  normal_e = torch.matmul(rot.transpose(-1, -2)[:, None, :, :], normal_w.unsqueeze(-1)).squeeze(-1)
  fade = (dist < 0.15).to(dtype)
  feat = torch.cat([clearance, normal_e * fade], dim=-1)
  return feat.reshape(batch, -1)


class TcpMap(nn.Module):
  """Differentiable stand-in for arm FK: ``q[7] -> (p_BE[3], rot6d[6])``."""

  def __init__(self) -> None:
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(7, 128),
      nn.GELU(),
      nn.Linear(128, 128),
      nn.GELU(),
      nn.Linear(128, 9),
    )

  def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = self.net(q)
    return out[..., :3], out[..., 3:]


def fit_tcp_map(
  q: torch.Tensor,
  pos: torch.Tensor,
  quat: torch.Tensor,
  steps: int = 2000,
) -> TcpMap:
  """Fit :class:`TcpMap` on recorded ``(q, TCP)`` pairs."""
  model = TcpMap().to(q.device)
  target = torch.cat([pos, quat_to_rot6d(quat)], dim=-1)
  opt = torch.optim.Adam(model.parameters(), lr=1e-3)
  n = q.shape[0]
  batch = min(512, n)
  model.train()
  for _ in range(steps):
    idx = torch.randint(0, n, (batch,), device=q.device)
    pred = model.net(q[idx])
    loss = torch.mean((pred - target[idx]) ** 2)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
  model.eval()
  for param in model.parameters():
    param.requires_grad_(False)
  return model


def relative_rot6d(quat: torch.Tensor, frame_quat: torch.Tensor) -> torch.Tensor:
  _, rel = subtract_frame_transforms(
    torch.zeros_like(quat[..., :3]),
    frame_quat,
    torch.zeros_like(quat[..., :3]),
    quat,
  )
  return quat_to_rot6d(rel)


def yaw_identity_quat(batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
  quat = torch.zeros(batch, 4, device=device, dtype=dtype)
  quat[:, 0] = 1.0
  return quat


# Re-export for callers that compose poses.
__all__ = [
  "TcpMap",
  "clip_command_to_action",
  "command_to_action",
  "fit_tcp_map",
  "infer_direction",
  "map_command",
  "pose_in_frame",
  "probe_features",
  "relative_rot6d",
  "vec_world_to_base",
  "world_to_base",
]
