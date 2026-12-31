"""Pick world-model state ``s[31]`` and the semi-implicit integrator."""

from __future__ import annotations

import torch

from supervisualmimic.pick.spec import DT, STATE_DIM, WM_PRED_DIM
from supervisualmimic.utils.helpers import quat_integrate

# s = q[7] + dq[7] + w[1] + dw[1] + f[2] + p[3] + quat[4] + v[3] + ω[3]
SL_Q = slice(0, 7)
SL_DQ = slice(7, 14)
SL_W = slice(14, 15)
SL_DW = slice(15, 16)
SL_F = slice(16, 18)
SL_P = slice(18, 21)
SL_QUAT = slice(21, 25)
SL_V = slice(25, 28)
SL_OMEGA = slice(28, 31)


def pack_state(
  q: torch.Tensor,
  dq: torch.Tensor,
  opening: torch.Tensor,
  opening_vel: torch.Tensor,
  force: torch.Tensor,
  obj_pos: torch.Tensor,
  obj_quat: torch.Tensor,
  obj_lin_vel: torch.Tensor,
  obj_ang_vel: torch.Tensor,
) -> torch.Tensor:
  if opening.ndim == q.ndim - 1:
    opening = opening.unsqueeze(-1)
  if opening_vel.ndim == q.ndim - 1:
    opening_vel = opening_vel.unsqueeze(-1)
  parts = [
    q,
    dq,
    opening,
    opening_vel,
    force,
    obj_pos,
    obj_quat,
    obj_lin_vel,
    obj_ang_vel,
  ]
  state = torch.cat(parts, dim=-1)
  if state.shape[-1] != STATE_DIM:
    raise ValueError(f"packed state width {state.shape[-1]} != {STATE_DIM}")
  return state


def apply_prediction(
  state: torch.Tensor, prediction: torch.Tensor, dt: float = DT
) -> torch.Tensor:
  """Integrate ``[Δdq, Δdw, f', Δv, Δω]`` into the next ``s[31]``."""
  if prediction.shape[-1] != WM_PRED_DIM:
    raise ValueError(f"prediction width {prediction.shape[-1]} != {WM_PRED_DIM}")
  dq = state[..., SL_DQ] + prediction[..., 0:7]
  dw = state[..., SL_DW] + prediction[..., 7:8]
  force = prediction[..., 8:10]
  vel = state[..., SL_V] + prediction[..., 10:13]
  omega = state[..., SL_OMEGA] + prediction[..., 13:16]
  q = state[..., SL_Q] + dq * dt
  opening = state[..., SL_W] + dw * dt
  pos = state[..., SL_P] + vel * dt
  quat = quat_integrate(state[..., SL_QUAT], omega, dt)
  return pack_state(q, dq, opening, dw, force, pos, quat, vel, omega)
