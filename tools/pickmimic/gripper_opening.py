"""A2D 左夹爪：驱动关节角和空载指垫开度之间的换算。

学习接口统一用米制开度：
  状态 w     = pad_opening
  命令 w_cmd = 空载时关节目标角对应的指垫间距

标定来自 `supermarket_shelf_16__Item_01.npz` 的空载闭合段和张开段。
夹住物体后的 pad_opening 不能用来反推命令。
"""

from __future__ import annotations

import numpy as np

# pad = a * theta^2 + b * theta + c，theta 为 left_hand_joint1，单位弧度。
_POLY = np.array([-0.02214868, 0.1181387, 0.00959361], dtype=np.float64)
JOINT_CMD_MIN = 0.0
JOINT_CMD_MAX = 1.05
W_MIN = float(np.polyval(_POLY, 0.0))
W_MAX = float(np.polyval(_POLY, 1.0))


def joint_cmd_to_opening(theta: np.ndarray | float) -> np.ndarray:
  """空载时，驱动关节目标角 → 指垫间距（米）。"""
  theta_arr = np.clip(np.asarray(theta, dtype=np.float64), JOINT_CMD_MIN, JOINT_CMD_MAX)
  opening = np.polyval(_POLY, theta_arr)
  return np.clip(opening, W_MIN, float(np.polyval(_POLY, JOINT_CMD_MAX)))


def opening_to_joint_cmd(opening: np.ndarray | float) -> np.ndarray:
  """空载时，指垫目标开度（米）→ 驱动关节目标角。"""
  opening_arr = np.asarray(opening, dtype=np.float64)
  a, b, c = _POLY
  # a * th^2 + b * th + (c - w) = 0
  disc = np.maximum(b * b - 4.0 * a * (c - opening_arr), 0.0)
  # a < 0，取落在关节行程内的根
  theta = (-b + np.sqrt(disc)) / (2.0 * a)
  return np.clip(theta, JOINT_CMD_MIN, JOINT_CMD_MAX)


def looks_like_joint_cmd(action_gripper: np.ndarray) -> bool:
  """旧 clip 的 action[:, 7] 是关节角，大约 0~1；新 clip 是开度，大约 0.01~0.11。"""
  values = np.asarray(action_gripper, dtype=np.float64)
  return bool(values.size) and float(np.nanmax(values)) > 0.2
