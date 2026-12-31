"""Phase-split grasp reward from ``pickmimic_design.md`` section 5."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from supervisualmimic.pick.repr import SL_F, SL_P, SL_Q, SL_V
from supervisualmimic.pick.spec import (
  DT,
  FOLLOW_DIST_M,
  GRASP_FORCE_N,
  HOLD_FORCE_N,
  joint_limits,
)
from supervisualmimic.utils.helpers import rotation_error_magnitude


def gaussian(error: torch.Tensor, weight: float, std: float) -> torch.Tensor:
  return weight * torch.exp(-(error * error) / (std * std))


def grasped_mask(
  force: torch.Tensor,
  obj_pos: torch.Tensor,
  tcp_pos: torch.Tensor,
) -> torch.Tensor:
  """Grasp when both fingers carry force, or the object is already in the hand."""
  bilateral = force.amin(dim=-1) >= GRASP_FORCE_N
  held = (force.amax(dim=-1) >= GRASP_FORCE_N) & (
    (obj_pos - tcp_pos).norm(dim=-1) <= FOLLOW_DIST_M
  )
  return bilateral | held


def grasp_reward(
  state: torch.Tensor,
  tcp_pos: torch.Tensor,
  tcp_quat: torch.Tensor,
  ref_tcp_pos: torch.Tensor,
  ref_tcp_quat: torch.Tensor,
  ref_q: torch.Tensor,
  ref_obj_pos: torch.Tensor,
  ref_obj_vel: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  hand: str,
  dt: float = DT,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Score one control step. Privileged object state is allowed here."""
  force = state[..., SL_F]
  obj_pos = state[..., SL_P]
  obj_vel = state[..., SL_V]
  q = state[..., SL_Q]
  grasped = grasped_mask(force, obj_pos, tcp_pos)

  tcp_pos_err = (tcp_pos - ref_tcp_pos).norm(dim=-1)
  tcp_ori_err = rotation_error_magnitude(
    matrix_from_quat(tcp_quat), matrix_from_quat(ref_tcp_quat)
  )
  joint_err = (q - ref_q).pow(2).mean(dim=-1).sqrt()

  rel = obj_pos - tcp_pos
  ref_rel = ref_obj_pos - ref_tcp_pos
  rel_err = (rel - ref_rel).norm(dim=-1)
  rel_vel_err = (obj_vel - ref_obj_vel).norm(dim=-1)
  hold = (force.amin(dim=-1) / HOLD_FORCE_N).clamp(0.0, 1.0)

  approach = (
    gaussian(tcp_pos_err, 1.0, 0.03)
    + gaussian(tcp_ori_err, 0.3, 0.3)
    + gaussian(joint_err, 0.1, 0.5)
  )
  held = (
    gaussian(rel_err, 1.5, 0.01)
    + gaussian(rel_vel_err, 1.0, 0.05)
    + 0.5 * hold
  )
  task = torch.where(grasped, held, approach)

  action_rate = 0.1 * (action - last_action).pow(2).sum(dim=-1)
  lo, hi = joint_limits(hand, q.device)
  over = (lo - q).clamp_min(0.0) + (q - hi).clamp_min(0.0)
  joint_limit = 2.0 * over.sum(dim=-1)
  reward = dt * (task - action_rate - joint_limit)
  stats = {
    "task": task.mean().detach(),
    "grasped": grasped.float().mean().detach(),
    "action_rate": action_rate.mean().detach(),
    "joint_limit": joint_limit.mean().detach(),
  }
  return reward, stats
