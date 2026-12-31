"""Offline PickMimic training on recorded desk clips.

The G1 runner still owns parkour. This loop trains one A2D hand: the world
model on clip transitions, then the teacher / student policy with behaviour
cloning, latent alignment, and a short imagined rollout scored by the grasp
reward.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from supervisualmimic.pick.data import PickDataset
from supervisualmimic.pick.geometry import fit_tcp_map, map_command, probe_features
from supervisualmimic.pick.models import PickDynamics, PickPolicy
from supervisualmimic.pick.repr import SL_P, SL_Q, SL_W
from supervisualmimic.pick.reward import grasp_reward
from supervisualmimic.pick.spec import DT, STATE_DIM, nominal_q
from supervisualmimic.utils.helpers import (
  matrix_to_quat,
  quat_to_rot6d,
  rot6d_to_matrix,
)


def _rot6d_to_quat(rot6d: torch.Tensor) -> torch.Tensor:
  return matrix_to_quat(rot6d_to_matrix(rot6d))


WM_GROUPS = {
  "q": (slice(0, 7), 0.1),
  "dq": (slice(7, 14), 3.14),
  "w": (slice(14, 15), 0.01),
  "dw": (slice(15, 16), 0.2),
  "f": (slice(16, 18), 5.0),
  "p": (slice(18, 21), 0.01),
  "quat": (slice(21, 25), 0.05),
  "v": (slice(25, 28), 0.2),
  "omega": (slice(28, 31), 1.0),
}


@dataclass
class TrainPickCfg:
  hand: str = "left"
  iterations: int = 2000
  batch_size: int = 64
  wm_horizon: int = 8
  imag_horizon: int = 6
  lr_wm: float = 2e-4
  lr_policy: float = 3e-4
  bc_weight: float = 1.0
  align_weight: float = 0.1
  imag_weight: float = 0.05
  aprev_drop: float = 0.5
  aprev_noise: float = 0.15
  dq_noise: float = 0.0
  dq_drop: float = 0.0
  q_noise: float = 0.0
  tcp_noise: float = 0.0
  log_interval: int = 50
  save_interval: int = 500
  device: str = "cuda"
  out_dir: str = ""


def _wm_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  loss = pred.new_zeros(())
  for sl, nominal in WM_GROUPS.values():
    err = (pred[..., sl] - target[..., sl]) / nominal
    loss = loss + err.pow(2).mean()
  return loss


def _tcp_from_map(tcp_map, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  pos, rot6d = tcp_map(q)
  return pos, _rot6d_to_quat(rot6d)


def train_hand(cfg: TrainPickCfg) -> Path:
  device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
  print(f"[pick] loading {cfg.hand} desk clips on {device}", flush=True)
  data = PickDataset(cfg.hand, device)
  print(f"[pick] {len(data.clips)} clips, {data.num_frames} frames at 50 Hz", flush=True)

  tcp_map = fit_tcp_map(data.q, data.tcp_pos, data.tcp_quat)
  with torch.no_grad():
    pred_p, pred_q = _tcp_from_map(tcp_map, data.q)
    pos_err = (pred_p - data.tcp_pos).norm(dim=-1).mean().item()
  print(f"[pick] TCP map mean position error {pos_err * 1000:.1f} mm", flush=True)

  dynamics = PickDynamics().to(device)
  policy = PickPolicy().to(device)
  opt_wm = torch.optim.Adam(dynamics.parameters(), lr=cfg.lr_wm)
  opt_pi = torch.optim.Adam(policy.parameters(), lr=cfg.lr_policy)

  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  out = Path(cfg.out_dir) if cfg.out_dir else Path("logs") / f"PickMimic-{cfg.hand}" / stamp
  out.mkdir(parents=True, exist_ok=True)
  (out / "config.json").write_text(json.dumps(cfg.__dict__, indent=1) + "\n")

  for it in range(1, cfg.iterations + 1):
    wm_stats = _update_world_model(dynamics, opt_wm, data, cfg)
    pi_stats = _update_policy(dynamics, policy, tcp_map, opt_pi, data, cfg)
    if it % cfg.log_interval == 0 or it == 1:
      print(
        f"[pick] {cfg.hand} iter {it:5d}  "
        f"wm {wm_stats['loss']:.4f}  "
        f"bc {pi_stats['bc']:.4f}  "
        f"align {pi_stats['align']:.4f}  "
        f"return {pi_stats['return']:.4f}  "
        f"grasp {pi_stats['grasped']:.2f}",
        flush=True,
      )
    if it % cfg.save_interval == 0 or it == cfg.iterations:
      _save(out / f"ckpt_{it:05d}.pt", dynamics, policy, tcp_map, cfg, it)

  _save(out / "ckpt_last.pt", dynamics, policy, tcp_map, cfg, cfg.iterations)
  print(f"[pick] wrote {out}", flush=True)
  return out


def _update_world_model(dynamics, opt, data: PickDataset, cfg: TrainPickCfg) -> dict[str, float]:
  dynamics.train()
  index = data.sample_indices(cfg.batch_size, horizon=cfg.wm_horizon)
  window = data.window(index, cfg.wm_horizon)
  state = window["state"][:, 0]
  loss = state.new_zeros(())
  for step in range(cfg.wm_horizon):
    command = window["command"][:, step]
    context = window["context"][:, step]
    probes = probe_features(
      window["tcp_pos"][:, step],
      window["tcp_quat"][:, step],
      state[:, SL_W].squeeze(-1),
      state[:, SL_P],
    )
    dynamics.update_norm(state, command)
    pred = dynamics(state, command, context, probes)
    target = window["state"][:, step + 1]
    loss = loss + _wm_loss(pred, target)
    state = pred
  loss = loss / cfg.wm_horizon
  opt.zero_grad(set_to_none=True)
  loss.backward()
  torch.nn.utils.clip_grad_norm_(dynamics.parameters(), 1.0)
  opt.step()
  return {"loss": float(loss.detach())}


def _update_policy(dynamics, policy, tcp_map, opt, data: PickDataset, cfg: TrainPickCfg) -> dict[str, float]:
  dynamics.eval()
  policy.train()
  index = data.sample_indices(cfg.batch_size, horizon=cfg.imag_horizon)
  window = data.window(index, cfg.imag_horizon)
  history = window["history"][:, 0]
  teacher_goal = window["teacher"][:, 0]
  image_head = window["image_head"]
  image_wrist = window["image_wrist"]
  direction = window["direction"]
  demo_action = window["action"][:, 0]

  policy.history_norm.update(history.flatten(start_dim=1))
  history = _perturb_history(history, cfg)

  half = cfg.batch_size // 2
  teacher_action, _ = policy.act_teacher(teacher_goal[:half], history[:half])
  student_action, _ = policy.act_student(
    image_head[half:], image_wrist[half:], direction[half:], history[half:]
  )
  bc = F.mse_loss(teacher_action, demo_action[:half]) + F.mse_loss(
    student_action, demo_action[half:]
  )
  align = policy.align_loss(teacher_goal, image_head, image_wrist, direction, history)

  imag_return, grasped = _imagine(
    dynamics, policy, tcp_map, window, cfg.imag_horizon, data.hand
  )
  loss = cfg.bc_weight * bc + cfg.align_weight * align - cfg.imag_weight * imag_return
  opt.zero_grad(set_to_none=True)
  loss.backward()
  torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
  opt.step()
  return {
    "bc": float(bc.detach()),
    "align": float(align.detach()),
    "return": float(imag_return.detach()),
    "grasped": float(grasped),
  }


def _imagine(dynamics, policy, tcp_map, window, horizon: int, hand: str):
  state = window["state"][:, 0]
  history = window["history"][:, 0]
  last_action = history[:, -1, -8:]
  image_head = window["image_head"]
  image_wrist = window["image_wrist"]
  direction = window["direction"]
  total = state.new_zeros(state.shape[0])
  grasped_acc = state.new_zeros(())
  half = state.shape[0] // 2

  for step in range(horizon):
    teacher_goal = window["teacher"][:, step]
    # Later imagined steps keep the start images. The teacher still reads the
    # clip's future reference on its half of the batch.
    t_action, _ = policy.act_teacher(teacher_goal[:half], history[:half])
    s_action, _ = policy.act_student(
      image_head[half:], image_wrist[half:], direction[half:], history[half:]
    )
    action = torch.cat([t_action, s_action], dim=0)

    q = state[:, SL_Q]
    command = map_command(q, action)
    tcp_pos, tcp_quat = _tcp_from_map(tcp_map, q)
    probes = probe_features(tcp_pos, tcp_quat, state[:, SL_W].squeeze(-1), state[:, SL_P])
    next_state = dynamics(state, command, window["context"][:, step], probes)
    next_q = next_state[:, SL_Q]
    next_tcp_pos, next_tcp_quat = _tcp_from_map(tcp_map, next_q)
    reward, stats = grasp_reward(
      next_state,
      next_tcp_pos,
      next_tcp_quat,
      window["tcp_pos"][:, step + 1],
      window["tcp_quat"][:, step + 1],
      window["q"][:, step + 1],
      window["state"][:, step + 1, SL_P],
      window["state"][:, step + 1, 25:28],
      action,
      last_action,
      hand,
      DT,
    )
    total = total + reward
    grasped_acc = grasped_acc + stats["grasped"]
    state = next_state
    last_action = action
    history = _roll_history(history, next_state, next_tcp_pos, next_tcp_quat, action, hand)

  return total.mean(), grasped_acc / horizon


def _perturb_history(history: torch.Tensor, cfg: TrainPickCfg) -> torch.Tensor:
  """Keep BC from copying a_prev or treating dq as the next command.

  Closed-loop deploy writes the student's own previous action and a finite
  difference velocity. If the policy follows those channels, a small first
  step error flips joint velocity and the arm leaves the demo.
  """
  out = history.clone()
  prev = out[..., -8:]
  if cfg.aprev_noise > 0.0:
    prev = (prev + cfg.aprev_noise * torch.randn_like(prev)).clamp(-1.0, 1.0)
  if cfg.aprev_drop > 0.0:
    drop = torch.rand(out.shape[0], device=out.device) < cfg.aprev_drop
    hold = prev.new_zeros(out.shape[0], 8)
    hold[:, 7] = 1.0
    prev = torch.where(drop[:, None, None], hold[:, None, :], prev)
  out[..., -8:] = prev
  dq = out[..., 7:14]
  if cfg.dq_noise > 0.0:
    dq = dq + cfg.dq_noise * torch.randn_like(dq)
  if cfg.dq_drop > 0.0:
    drop = torch.rand(out.shape[0], device=out.device) < cfg.dq_drop
    dq = torch.where(drop[:, None, None], torch.zeros_like(dq), dq)
  out[..., 7:14] = dq
  if cfg.q_noise > 0.0:
    out[..., 0:7] = out[..., 0:7] + cfg.q_noise * torch.randn_like(out[..., 0:7])
  if cfg.tcp_noise > 0.0:
    out[..., 18:21] = out[..., 18:21] + cfg.tcp_noise * torch.randn_like(out[..., 18:21])
  return out


def _roll_history(history, state, tcp_pos, tcp_quat, action, hand):
  q_nom = nominal_q(hand, state.device)
  frame = torch.cat(
    [
      state[:, SL_Q] - q_nom,
      state[:, 7:14],
      state[:, SL_W],
      state[:, 15:16],
      state[:, 16:18],
      tcp_pos,
      quat_to_rot6d(tcp_quat),
      action,
    ],
    dim=-1,
  )
  return torch.cat([history[:, 1:], frame[:, None, :]], dim=1)


def _save(path: Path, dynamics, policy, tcp_map, cfg: TrainPickCfg, iteration: int) -> None:
  torch.save(
    {
      "iteration": iteration,
      "hand": cfg.hand,
      "dynamics": dynamics.state_dict(),
      "policy": policy.state_dict(),
      "tcp_map": tcp_map.state_dict(),
      "state_dim": STATE_DIM,
    },
    path,
  )


def train(cfg: TrainPickCfg) -> list[Path]:
  hands = ("left", "right") if cfg.hand == "both" else (cfg.hand,)
  return [train_hand(TrainPickCfg(**{**cfg.__dict__, "hand": hand})) for hand in hands]
