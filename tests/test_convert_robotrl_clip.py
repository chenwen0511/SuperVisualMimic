"""robotRL 示范转到 pick clip 字段。"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "pickmimic"))
from convert_robotrl_clip import convert_states_actions  # noqa: E402
from gripper_opening import joint_cmd_to_opening  # noqa: E402


def test_convert_states_actions_aligns_world_pose_and_metric_gripper() -> None:
  states = np.zeros((3, 42), dtype=np.float64)
  states[:, 0] = [0.1, 0.2, 0.3]
  states[:, 7] = [1.0, 0.8, 0.6]
  states[:, 10] = [0.01, 0.02, 0.03]
  states[:, 20:23] = [[0.0, 0.5, 1.0], [0.0, 0.4, 1.1], [0.0, 0.3, 1.2]]
  states[:, 23:27] = [1.0, 0.0, 0.0, 0.0]
  states[:, 27:30] = [[0.1, 0.6, 0.8], [0.1, 0.6, 0.9], [0.1, 0.6, 1.0]]
  states[:, 30:34] = [1.0, 0.0, 0.0, 0.0]
  states[:, 40:42] = [[0.0, 0.0], [2.0, 3.0], [4.0, 5.0]]
  actions = np.zeros((2, 8), dtype=np.float64)
  actions[:, 0] = [0.15, 0.25]
  actions[:, 7] = [0.9, 0.5]
  robot = np.array([3.0, 22.0, 0.0])

  out = convert_states_actions(states, actions, robot)
  np.testing.assert_allclose(out["tcp_pos_w"][0], [3.0, 22.5, 1.0])
  np.testing.assert_allclose(out["obj_pos_w"][2], [3.1, 22.6, 1.0])
  np.testing.assert_allclose(out["action"][0, 0], 0.05)
  np.testing.assert_allclose(out["action"][0, 7], joint_cmd_to_opening(0.9))
  np.testing.assert_allclose(out["pad_force"][1], [2.0, 3.0])
  assert out["action"].shape == (3, 8)
  assert out["dof_pos"].shape == (3, 10)
