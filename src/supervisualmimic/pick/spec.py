"""Locked PickMimic dimensions, action limits, and camera layout."""

from __future__ import annotations

import torch

CONTROL_HZ = 50.0
DT = 1.0 / CONTROL_HZ

STATE_DIM = 31
ACTION_DIM = 8
CONTEXT_DIM = 5
PROBE_COUNT = 16
PROBE_DIM = 4
PROBE_FEAT_DIM = PROBE_COUNT * PROBE_DIM
WM_INPUT_DIM = STATE_DIM + ACTION_DIM + CONTEXT_DIM + PROBE_FEAT_DIM  # 108
WM_PRED_DIM = 16
WM_HIDDEN = (128, 128, 128)

HISTORY_LEN = 8
HISTORY_DIM = 35
HISTORY_FLAT = HISTORY_LEN * HISTORY_DIM  # 280

IMAGE_C = 5
IMAGE_H = 96
IMAGE_W = 128
VISUAL_DIM = 64
DIRECTION_DIM = 7
STUDENT_IN_DIM = VISUAL_DIM + VISUAL_DIM + DIRECTION_DIM + HISTORY_FLAT  # 415

TEACHER_FRAMES = 6
TEACHER_FRAME_DIM = 24
TEACHER_OBJECT_DIM = 17
TEACHER_IN_DIM = TEACHER_FRAMES * TEACHER_FRAME_DIM + TEACHER_OBJECT_DIM  # 161

LATENT_DIM = 32
DECODER_IN_DIM = LATENT_DIM + HISTORY_FLAT  # 312
POLICY_HIDDEN = (256, 128)

W_MIN = 0.00959361
W_MAX = 0.10558363
DQ_MAX = (0.06, 0.06, 0.06, 0.06, 0.08, 0.08, 0.10)

HOLD_FORCE_N = 5.0
GRASP_FORCE_N = 1.5
FOLLOW_DIST_M = 0.08
# Demo closes once the TCP is on the object. The kinematic deploy plant latches
# the close command inside this distance, then stops at pad-object contact.
GRASP_CLOSE_M = 0.025
# Stop the pads on the carton surface. A 1 mm sink is the contact tolerance.
CONTACT_MARGIN_M = 0.001
PAD_TOUCH_M = 0.006

# Head camera is index 0, executing wrist is index 1 in the desk observations.
HEAD_CAM = 0
WRIST_CAM = 1

LEFT_JOINTS = tuple(f"left_arm_joint{i}" for i in range(1, 8))
RIGHT_JOINTS = tuple(f"right_arm_joint{i}" for i in range(1, 8))

# MJCF ref / range of the executing arm, radians.
LEFT_Q_NOM = (0.28972466, 1.329941, -0.15009834, -1.9460421, 1.478294, -0.0017453293, -0.19198622)
RIGHT_Q_NOM = (-0.78016219, -1.4782939, -1.9870372e-08, 2.3160519, -1.5358897, 1.813419e-13, -9.0156916e-14)
LEFT_Q_LO = (-3.1399998, -2.3561945, -3.1399998, -2.3561945, -3.1399998, -2.3561945, -6.2799996)
LEFT_Q_HI = (3.1399998, 2.3561945, 3.1399998, 2.3561945, 3.1399998, 2.3561945, 6.2799996)
RIGHT_Q_LO = (-3.1399998, -2.3561945, -3.1399998, -2.3561945, -3.1399998, -2.3561945, -3.1399998)
RIGHT_Q_HI = (3.1399998, 2.3561945, 3.1399998, 2.3561945, 3.1399998, 2.3561945, 3.1399998)

TCP_BODY = {"left": "gripper_center", "right": "right_gripper_center"}
# Desk clips were recorded with the torso raised. The converted MJCF rest pose
# leaves this joint at 0, which drops the TCP by the same 0.5 m.
LIFT_JOINT = "joint_lift_body"
LIFT_HEIGHT = 0.5
# Isaac PD does not reach q_cmd in one 50 Hz tick. Desk clips move about this
# fraction of the commanded joint delta.
TRACK_GAIN = 0.35

# Default object context when the clip has no mass / friction / size.
DEFAULT_CONTEXT = (0.08, 0.08, 0.12, 0.20, 0.80)

DIRECTION_AXES = (
  (-1.0, 0.0, 0.0),
  (1.0, 0.0, 0.0),
  (0.0, 1.0, 0.0),
  (0.0, -1.0, 0.0),
  (0.0, 0.0, -1.0),
  (0.0, 0.0, 1.0),
)


def dq_max_tensor(device: torch.device | str = "cpu") -> torch.Tensor:
  return torch.tensor(DQ_MAX, dtype=torch.float32, device=device)


def joint_limits(hand: str, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
  if hand == "left":
    lo, hi = LEFT_Q_LO, LEFT_Q_HI
  elif hand == "right":
    lo, hi = RIGHT_Q_LO, RIGHT_Q_HI
  else:
    raise ValueError(f"hand must be left or right, got {hand!r}")
  return (
    torch.tensor(lo, dtype=torch.float32, device=device),
    torch.tensor(hi, dtype=torch.float32, device=device),
  )


def nominal_q(hand: str, device: torch.device | str = "cpu") -> torch.Tensor:
  nom = LEFT_Q_NOM if hand == "left" else RIGHT_Q_NOM
  if hand not in ("left", "right"):
    raise ValueError(f"hand must be left or right, got {hand!r}")
  return torch.tensor(nom, dtype=torch.float32, device=device)
