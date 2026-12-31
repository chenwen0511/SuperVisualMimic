"""Pick replay shows RGB, depth, and the target mask for each camera."""

from pathlib import Path

import numpy as np

from supervisualmimic.scripts.replay_pick import (
  ONBOARD_CAMERAS,
  colorize_depth,
  compose_grid,
  mask_image,
  overlay_mask,
)

_SCENE = (
  Path(__file__).resolve().parents[1]
  / "data/pick/mujoco_assets/a2d_shelf16/scene.xml"
)


def test_overlay_mask_tints_the_target_pixels() -> None:
  rgb = np.full((8, 8, 3), 10, dtype=np.uint8)
  mask = np.zeros((8, 8), dtype=bool)
  mask[2:6, 2:6] = True
  out = overlay_mask(rgb, mask)
  assert (out[0, 0] == 10).all()
  assert out[4, 4, 1] > out[4, 4, 0]
  assert (out[2, 2] == np.array([40, 220, 90])).all()


def test_mask_image_is_green_on_black() -> None:
  mask = np.zeros((6, 6), dtype=bool)
  mask[1:4, 2:5] = True
  out = mask_image(mask)
  assert (out[0, 0] == 0).all()
  assert (out[2, 3] == np.array([40, 220, 90])).all()


def test_colorize_depth_makes_near_brighter_than_far() -> None:
  depth = np.array([[0.2, 1.0], [2.5, np.nan]], dtype=np.float32)
  out = colorize_depth(depth, far=2.0)
  assert out[0, 0, 0] > out[0, 1, 0]
  assert (out[1, 0] == 0).all()
  assert (out[1, 1] == 0).all()


def test_compose_grid_makes_equal_rgb_depth_mask_windows() -> None:
  tiles = [np.full((20, 30, 3), 10 * (i + 1), dtype=np.uint8) for i in range(12)]
  out = compose_grid(tiles, rows=4, cols=3)
  assert out.shape == (80, 90, 3)
  assert (out[0, 0] == 10).all()
  assert (out[0, 30] == 20).all()
  assert (out[0, 60] == 30).all()
  assert (out[20, 0] == 40).all()
  assert (out[60, 60] == 120).all()
  assert len(ONBOARD_CAMERAS) == 3


def test_converted_scene_has_head_and_wrist_cameras() -> None:
  if not _SCENE.is_file():
    return
  text = _SCENE.read_text(encoding="utf-8")
  for name, _, _ in ONBOARD_CAMERAS:
    assert f'camera name="{name}"' in text
  assert 'znear="0.001"' in text
  assert "A2D_left_base_link_01_00" in text
  assert "A2D_right_base_link_01_00" in text
