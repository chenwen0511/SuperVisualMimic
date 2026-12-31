"""A2D gripper joint command to metric pad opening."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "pickmimic"))
from gripper_opening import (  # noqa: E402
  W_MAX,
  W_MIN,
  joint_cmd_to_opening,
  looks_like_joint_cmd,
  opening_to_joint_cmd,
)


def test_open_and_close_commands_map_to_pad_opening() -> None:
  assert abs(float(joint_cmd_to_opening(1.0)) - W_MAX) < 1e-9
  assert abs(float(joint_cmd_to_opening(0.0)) - W_MIN) < 1e-9
  assert 0.009 < W_MIN < 0.02
  assert 0.10 < W_MAX < 0.11


def test_round_trip_joint_and_opening() -> None:
  theta = np.linspace(0.0, 1.0, 11)
  opening = joint_cmd_to_opening(theta)
  recovered = opening_to_joint_cmd(opening)
  np.testing.assert_allclose(recovered, theta, atol=1e-5)


def test_old_and_new_action_scales_are_separable() -> None:
  assert looks_like_joint_cmd(np.array([0.0, 1.0]))
  assert not looks_like_joint_cmd(np.array([W_MIN, W_MAX]))
