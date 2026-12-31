"""Pick world model and the per-hand teacher / student policy."""

from __future__ import annotations

import torch
import torch.nn as nn

from supervisualmimic.models import build_mlp
from supervisualmimic.pick.geometry import map_command
from supervisualmimic.pick.repr import apply_prediction
from supervisualmimic.pick.spec import (
  ACTION_DIM,
  DECODER_IN_DIM,
  DT,
  HISTORY_FLAT,
  IMAGE_C,
  IMAGE_H,
  IMAGE_W,
  LATENT_DIM,
  POLICY_HIDDEN,
  STATE_DIM,
  STUDENT_IN_DIM,
  TEACHER_IN_DIM,
  VISUAL_DIM,
  WM_HIDDEN,
  WM_INPUT_DIM,
  WM_PRED_DIM,
)


class RunningNorm(nn.Module):
  """Channel-wise mean / std, updated only while the module is in train mode."""

  def __init__(self, dim: int, eps: float = 1e-4):
    super().__init__()
    self.eps = eps
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.tensor(eps))

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    flat = x.reshape(-1, x.shape[-1])
    batch_mean = flat.mean(dim=0)
    batch_var = flat.var(dim=0, unbiased=False)
    batch_count = torch.tensor(float(flat.shape[0]), device=x.device)
    delta = batch_mean - self.mean
    total = self.count + batch_count
    self.mean += delta * batch_count / total
    m_a = self.var * self.count
    m_b = batch_var * batch_count
    self.var = (m_a + m_b + delta.pow(2) * self.count * batch_count / total) / total
    self.count = total

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mean) / torch.sqrt(self.var + self.eps)


class PickDynamics(nn.Module):
  """``s[31], u[8], ξ[5], φ[64] -> s_next[31]``. Width 128, output 16."""

  def __init__(self) -> None:
    super().__init__()
    self.state_norm = RunningNorm(STATE_DIM)
    self.action_norm = RunningNorm(ACTION_DIM)
    self.mlp = build_mlp(WM_INPUT_DIM, WM_HIDDEN, WM_PRED_DIM)
    last = self.mlp[-1]
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)

  def forward(
    self,
    state: torch.Tensor,
    command: torch.Tensor,
    context: torch.Tensor,
    probes: torch.Tensor,
  ) -> torch.Tensor:
    inputs = torch.cat(
      [
        self.state_norm(state),
        self.action_norm(command),
        context,
        probes,
      ],
      dim=-1,
    )
    return apply_prediction(state, self.mlp(inputs), DT)

  def update_norm(self, state: torch.Tensor, command: torch.Tensor) -> None:
    self.state_norm.update(state)
    self.action_norm.update(command)


class RgbdMaskCnn(nn.Module):
  """5-channel CNN: kernels 5/3/3, stride 2, 64-d features."""

  def __init__(self) -> None:
    super().__init__()
    self.cnn = nn.Sequential(
      nn.Conv2d(IMAGE_C, 16, kernel_size=5, stride=2, padding=2),
      nn.ELU(inplace=True),
      nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
      nn.ELU(inplace=True),
      nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
      nn.ELU(inplace=True),
      nn.Flatten(),
    )
    with torch.no_grad():
      flat = self.cnn(torch.zeros(1, IMAGE_C, IMAGE_H, IMAGE_W)).shape[1]
    self.project = nn.Linear(flat, VISUAL_DIM)

  def forward(self, image: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.elu(self.project(self.cnn(image)))


class PickPolicy(nn.Module):
  """One hand: privileged teacher, two-camera student, shared decoder."""

  def __init__(self) -> None:
    super().__init__()
    self.cnn_head = RgbdMaskCnn()
    self.cnn_wrist = RgbdMaskCnn()
    self.teacher = build_mlp(TEACHER_IN_DIM, POLICY_HIDDEN, LATENT_DIM)
    self.student = build_mlp(STUDENT_IN_DIM, POLICY_HIDDEN, LATENT_DIM)
    self.decoder = build_mlp(DECODER_IN_DIM, POLICY_HIDDEN, ACTION_DIM)
    self.history_norm = RunningNorm(HISTORY_FLAT)

  def encode_teacher(self, goal: torch.Tensor) -> torch.Tensor:
    return torch.tanh(self.teacher(goal))

  def encode_student(
    self,
    image_head: torch.Tensor,
    image_wrist: torch.Tensor,
    direction: torch.Tensor,
    history: torch.Tensor,
  ) -> torch.Tensor:
    visual = torch.cat(
      [self.cnn_head(image_head), self.cnn_wrist(image_wrist), direction], dim=-1
    )
    history_n = self.history_norm(history.flatten(start_dim=1))
    return torch.tanh(self.student(torch.cat([visual, history_n], dim=-1)))

  def decode(self, latent: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    history_n = self.history_norm(history.flatten(start_dim=1))
    return torch.tanh(self.decoder(torch.cat([latent, history_n], dim=-1)))

  def act_teacher(self, goal: torch.Tensor, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    latent = self.encode_teacher(goal)
    return self.decode(latent, history), latent

  def act_student(
    self,
    image_head: torch.Tensor,
    image_wrist: torch.Tensor,
    direction: torch.Tensor,
    history: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    latent = self.encode_student(image_head, image_wrist, direction, history)
    return self.decode(latent, history), latent

  def align_loss(
    self,
    teacher_goal: torch.Tensor,
    image_head: torch.Tensor,
    image_wrist: torch.Tensor,
    direction: torch.Tensor,
    history: torch.Tensor,
  ) -> torch.Tensor:
    with torch.no_grad():
      z_teacher = self.encode_teacher(teacher_goal)
    z_student = self.encode_student(image_head, image_wrist, direction, history)
    return torch.mean((z_student - z_teacher) ** 2)

  def command(self, q: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    return map_command(q, action)
