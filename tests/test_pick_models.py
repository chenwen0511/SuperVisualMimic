"""PickMimic world model, policy, action map, and grasp reward."""

from __future__ import annotations

import torch

from supervisualmimic.pick.geometry import (
  command_to_action,
  corrective_action,
  map_command,
  probe_features,
  tracking_action,
)
from supervisualmimic.pick.models import PickDynamics, PickPolicy
from supervisualmimic.pick.repr import apply_prediction, pack_state
from supervisualmimic.pick.reward import grasp_reward
from supervisualmimic.pick.spec import (
  ACTION_DIM,
  HISTORY_DIM,
  HISTORY_LEN,
  IMAGE_C,
  IMAGE_H,
  IMAGE_W,
  STATE_DIM,
  STUDENT_IN_DIM,
  TEACHER_IN_DIM,
  WM_INPUT_DIM,
)


def _state(batch: int = 4) -> torch.Tensor:
  q = torch.zeros(batch, 7)
  dq = torch.zeros(batch, 7)
  opening = torch.full((batch, 1), 0.08)
  dw = torch.zeros(batch, 1)
  force = torch.zeros(batch, 2)
  pos = torch.zeros(batch, 3)
  quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(batch, 4).clone()
  vel = torch.zeros(batch, 3)
  omega = torch.zeros(batch, 3)
  return pack_state(q, dq, opening, dw, force, pos, quat, vel, omega)


def test_action_map_roundtrip():
  q = torch.zeros(3, 7)
  action = torch.tensor(
    [[0.2, -0.1, 0.0, 0.5, -0.5, 0.3, -0.2, 0.0]]
  ).expand(3, ACTION_DIM).clone()
  command = map_command(q, action)
  recovered = command_to_action(q, command)
  assert torch.allclose(recovered, action, atol=1e-5)
  tracked = tracking_action(q, command[:, :7], action[:, 7])
  assert torch.allclose(tracked, action, atol=1e-5)
  corrected = corrective_action(q, q, action)
  assert torch.allclose(corrected, action, atol=1e-5)
  pulled = corrective_action(q, command[:, :7], action, gain=0.25)
  assert torch.allclose(pulled[:, 7], action[:, 7], atol=1e-5)
  assert torch.all(pulled[:, :7].abs() <= 1.0 + 1e-6)


def test_world_model_shapes():
  assert WM_INPUT_DIM == 108
  state = _state()
  command = torch.zeros(4, 8)
  context = torch.zeros(4, 5)
  probes = torch.zeros(4, 64)
  nxt = PickDynamics()(state, command, context, probes)
  assert nxt.shape == (4, STATE_DIM)
  pred_state = apply_prediction(state, torch.zeros(4, 16))
  assert pred_state.shape == (4, STATE_DIM)
  assert torch.allclose(pred_state[:, 21:25].norm(dim=-1), torch.ones(4), atol=1e-5)


def test_policy_shapes():
  assert TEACHER_IN_DIM == 161
  assert STUDENT_IN_DIM == 415
  policy = PickPolicy()
  history = torch.zeros(2, HISTORY_LEN, HISTORY_DIM)
  teacher = torch.zeros(2, TEACHER_IN_DIM)
  image = torch.zeros(2, IMAGE_C, IMAGE_H, IMAGE_W)
  direction = torch.zeros(2, 7)
  direction[:, 6] = 1.0
  t_action, t_z = policy.act_teacher(teacher, history)
  s_action, s_z = policy.act_student(image, image, direction, history)
  assert t_action.shape == (2, ACTION_DIM)
  assert s_action.shape == (2, ACTION_DIM)
  assert t_z.shape == (2, 32)
  assert s_z.shape == (2, 32)
  assert policy.align_loss(teacher, image, image, direction, history).ndim == 0


def test_reward_switches_after_grasp():
  state = _state(2)
  tcp_pos = torch.zeros(2, 3)
  tcp_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, 4).clone()
  action = torch.zeros(2, 8)
  # First env: no force, TCP far from the reference.
  # Second env: both fingers at the hold threshold, object sitting on the TCP.
  state[0, 18:21] = torch.tensor([0.2, 0.0, 0.0])
  state[1, 16:18] = 5.0
  reward, stats = grasp_reward(
    state,
    tcp_pos,
    tcp_quat,
    ref_tcp_pos=torch.zeros(2, 3),
    ref_tcp_quat=tcp_quat,
    ref_q=torch.zeros(2, 7),
    ref_obj_pos=torch.zeros(2, 3),
    ref_obj_vel=torch.zeros(2, 3),
    action=action,
    last_action=action,
    hand="left",
  )
  assert reward.shape == (2,)
  assert stats["grasped"] == 0.5
  assert reward[1] > reward[0]


def test_probes_are_64():
  feat = probe_features(
    torch.zeros(3, 3),
    torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(3, 4),
    torch.full((3,), 0.08),
    torch.tensor([[0.1, 0.0, 0.0]]).expand(3, 3),
  )
  assert feat.shape == (3, 64)
