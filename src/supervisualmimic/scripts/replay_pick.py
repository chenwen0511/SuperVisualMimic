"""Kinematic replay of an A2D pick clip on the converted shelf scene.

No physics: each frame writes joint angles and the object pose. Use it to
check that the clip, joint names, and MuJoCo assets line up. The video is a
4x3 grid of equal windows: overview, head, left wrist, right wrist, each with
RGB, depth, and the target-object mask.

  svm pick-replay --traj /path/to/clip.npz --output-file pick_replay.mp4
"""

from __future__ import annotations

import os
from pathlib import Path

import mediapy as media
import mjlab  # noqa: F401  (selects the offscreen GL backend before mujoco loads)
import mujoco
import numpy as np
import tyro
from PIL import Image, ImageDraw, ImageFont

from supervisualmimic.paths import pick_dir
from supervisualmimic.pick.spec import LIFT_HEIGHT, LIFT_JOINT

DEFAULT_SCENE = str(pick_dir() / "mujoco_assets" / "a2d_shelf16" / "scene.xml")
DEFAULT_TRAJ = str(pick_dir() / "pick_traj" / "supermarket_shelf_16__Item_01.npz")

ONBOARD_CAMERAS = (
  ("HeadCamera", "head", (240, 240, 240)),
  ("LeftWristCamera", "left wrist", (80, 220, 255)),
  ("RightWristCamera", "right wrist", (255, 170, 70)),
)
MASK_COLOR = np.array([40, 220, 90], dtype=np.uint8)
TILE_BORDER = {
  "overview": (220, 220, 220),
  "head": (240, 240, 240),
  "left wrist": (80, 220, 255),
  "right wrist": (255, 170, 70),
}
DEPTH_FAR_M = {
  "overview": 4.0,
  "head": 3.0,
  "left wrist": 1.2,
  "right wrist": 1.2,
}


def _decode_names(values) -> list[str]:
  names = []
  for item in np.asarray(values).reshape(-1):
    if isinstance(item, bytes):
      names.append(item.decode("utf-8"))
    else:
      names.append(str(item))
  return names


def _joint_qpos_map(model: mujoco.MjModel, dof_names: list[str]) -> list[int]:
  missing = []
  indices = []
  for name in dof_names:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
      missing.append(name)
      indices.append(-1)
      continue
    indices.append(int(model.jnt_qposadr[jid]))
  if missing:
    print(f"[WARN] {len(missing)} clip joints missing in MuJoCo: {missing[:12]}")
  matched = sum(i >= 0 for i in indices)
  print(f"[INFO] matched {matched}/{len(dof_names)} clip joints")
  return indices


def _set_free_pose(model, data, body_name: str, pos, quat) -> None:
  bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
  if bid < 0:
    return
  jnt_adr = int(model.body_jntadr[bid])
  jnt_num = int(model.body_jntnum[bid])
  if jnt_num < 1:
    return
  jid = jnt_adr
  if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
    return
  adr = int(model.jnt_qposadr[jid])
  data.qpos[adr : adr + 3] = pos
  data.qpos[adr + 3 : adr + 7] = quat


def item_geom_ids(model: mujoco.MjModel, body_name: str = "item_01") -> np.ndarray:
  bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
  if bid < 0:
    return np.zeros(0, dtype=np.int32)
  return np.flatnonzero(model.geom_bodyid == bid).astype(np.int32)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
  """Tint ``rgb`` where ``mask`` is true, and draw a 1-pixel contour."""
  out = np.asarray(rgb, dtype=np.uint8).copy()
  hit = np.asarray(mask, dtype=bool)
  if hit.shape != out.shape[:2]:
    raise ValueError(f"mask shape {hit.shape} != image {out.shape[:2]}")
  if not np.any(hit):
    return out
  color = MASK_COLOR.astype(np.float32)
  blended = (1.0 - alpha) * out[hit].astype(np.float32) + alpha * color
  out[hit] = np.clip(blended, 0, 255).astype(np.uint8)
  contour = hit & ~_erode(hit)
  out[contour] = MASK_COLOR
  return out


def mask_image(mask: np.ndarray) -> np.ndarray:
  """Show the target mask as a green silhouette on black."""
  hit = np.asarray(mask, dtype=bool)
  out = np.zeros((*hit.shape, 3), dtype=np.uint8)
  out[hit] = MASK_COLOR
  return out


def colorize_depth(depth: np.ndarray, far: float) -> np.ndarray:
  """Near is bright, far is dark. Invalid or beyond ``far`` is black."""
  image = np.asarray(depth, dtype=np.float32)
  valid = np.isfinite(image) & (image > 0.0) & (image < far)
  shade = np.zeros(image.shape, dtype=np.uint8)
  if np.any(valid):
    near = float(np.min(image[valid]))
    span = max(far - near, 1e-3)
    scaled = np.clip((image - near) / span, 0.0, 1.0)
    shade[valid] = np.rint((1.0 - scaled[valid]) * 255.0).astype(np.uint8)
  return np.repeat(shade[..., None], 3, axis=-1)


def _erode(mask: np.ndarray) -> np.ndarray:
  padded = np.pad(mask, 1, constant_values=False)
  return (
    padded[1:-1, 1:-1]
    & padded[:-2, 1:-1]
    & padded[2:, 1:-1]
    & padded[1:-1, :-2]
    & padded[1:-1, 2:]
  )


def _label_tile(rgb: np.ndarray, title: str, border: tuple[int, int, int]) -> np.ndarray:
  image = Image.fromarray(rgb)
  draw = ImageDraw.Draw(image)
  draw.rectangle((0, 0, image.width - 1, image.height - 1), outline=border, width=2)
  font = ImageFont.load_default()
  draw.rectangle((2, 2, 2 + 8 * len(title) + 6, 16), fill=(0, 0, 0))
  draw.text((5, 3), title, fill=border, font=font)
  return np.asarray(image, dtype=np.uint8)


def compose_grid(tiles: list[np.ndarray], rows: int, cols: int) -> np.ndarray:
  """Lay out equal tiles in row-major order."""
  if len(tiles) != rows * cols:
    raise ValueError(f"expected {rows * cols} tiles, got {len(tiles)}")
  tile_h, tile_w = tiles[0].shape[:2]
  for tile in tiles:
    if tile.shape[:2] != (tile_h, tile_w):
      raise ValueError("all replay tiles must have the same size")
  canvas = np.zeros((tile_h * rows, tile_w * cols, 3), dtype=np.uint8)
  for index, tile in enumerate(tiles):
    row, col = divmod(index, cols)
    canvas[row * tile_h : (row + 1) * tile_h, col * tile_w : (col + 1) * tile_w] = tile
  return canvas


def _require_cameras(model: mujoco.MjModel) -> None:
  missing = [
    name
    for name, _, _ in ONBOARD_CAMERAS
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0
  ]
  if missing:
    raise SystemExit(
      "[ERROR] MuJoCo scene is missing onboard cameras: "
      + ", ".join(missing)
      + ".\n        Reconvert with tools/pickmimic/usd_to_mjcf.py."
    )


def _render_rgbd_mask(
  renderer: mujoco.Renderer,
  data: mujoco.MjData,
  camera,
  geom_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  renderer.disable_depth_rendering()
  renderer.disable_segmentation_rendering()
  renderer.update_scene(data, camera=camera)
  rgb = renderer.render()
  renderer.enable_depth_rendering()
  renderer.update_scene(data, camera=camera)
  depth = renderer.render()
  renderer.disable_depth_rendering()
  renderer.enable_segmentation_rendering()
  renderer.update_scene(data, camera=camera)
  seg = renderer.render()
  renderer.disable_segmentation_rendering()
  mask = np.isin(seg[..., 0], geom_ids)
  return rgb, depth, mask


def replay(
  traj: str,
  output_file: str,
  scene: str = DEFAULT_SCENE,
  stride: int = 4,
  width: int = 1440,
  height: int = 1080,
  distance: float = 1.8,
  azimuth: float = 140.0,
  elevation: float = -18.0,
) -> None:
  """Write an MP4 of the pick clip, one frame per ``stride`` trajectory frames."""
  clip = np.load(os.path.expanduser(traj), allow_pickle=False)
  scene_path = Path(os.path.expanduser(scene))
  if not scene_path.is_file():
    raise SystemExit(f"[ERROR] MuJoCo scene not found: {scene_path}")

  model = mujoco.MjModel.from_xml_path(str(scene_path))
  _require_cameras(model)
  tile_w, tile_h = width // 3, height // 4
  model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), tile_w)
  model.vis.global_.offheight = max(int(model.vis.global_.offheight), tile_h)
  # Wrist cameras sit ~0.2 m from the target; the default znear clips it.
  model.vis.map.znear = min(float(model.vis.map.znear), 0.001)
  if "robot_pos_w" in clip.files and "robot_quat_w" in clip.files:
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_root")
    if root_id >= 0:
      model.body_pos[root_id] = np.asarray(clip["robot_pos_w"], dtype=np.float64)
      model.body_quat[root_id] = np.asarray(clip["robot_quat_w"], dtype=np.float64)
  data = mujoco.MjData(model)
  geom_ids = item_geom_ids(model)
  if geom_ids.size == 0:
    raise SystemExit("[ERROR] MuJoCo scene has no item_01 geoms for the target mask")

  dof_names = _decode_names(clip["dof_names"])
  qpos_index = _joint_qpos_map(model, dof_names)

  look = np.asarray(clip["obj_pos_w"][0], dtype=np.float64)
  camera = mujoco.MjvCamera()
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.lookat[:] = look
  camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation

  fps = float(clip["fps"][0]) / stride
  output = Path(os.path.expanduser(output_file))
  output.parent.mkdir(parents=True, exist_ok=True)
  n_frames = int(clip["dof_pos"].shape[0])
  frames = range(0, n_frames, stride)
  tcp_err = []
  mask_hits = {name: 0 for name, _, _ in ONBOARD_CAMERAS}
  with (
    mujoco.Renderer(model, height=tile_h, width=tile_w) as renderer,
    media.VideoWriter(output, shape=(tile_h * 4, tile_w * 3), fps=fps) as writer,
  ):
    lift_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, LIFT_JOINT)
    lift_adr = int(model.jnt_qposadr[lift_id]) if lift_id >= 0 else -1
    for frame in frames:
      data.qpos[:] = model.qpos0
      if lift_adr >= 0:
        data.qpos[lift_adr] = LIFT_HEIGHT
      for src, adr in enumerate(qpos_index):
        # Isaac support joints fight the MuJoCo pad linkage and hold the
        # gripper open. The driving joint alone reproduces the recorded opening.
        if adr >= 0 and "Support_Joint" not in dof_names[src]:
          data.qpos[adr] = clip["dof_pos"][frame, src]
      _set_free_pose(
        model,
        data,
        "item_01",
        clip["obj_pos_w"][frame],
        clip["obj_quat_w"][frame],
      )
      mujoco.mj_forward(model, data)
      tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper_center")
      if tcp_id < 0:
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper_center")
        if tcp_id >= 0:
          tcp_err.append(float(np.linalg.norm(data.site_xpos[tcp_id] - clip["tcp_pos_w"][frame])))
      else:
        tcp_err.append(float(np.linalg.norm(data.xpos[tcp_id] - clip["tcp_pos_w"][frame])))

      views = [("overview", camera, TILE_BORDER["overview"])]
      views.extend(
        (title, cam_name, border) for cam_name, title, border in ONBOARD_CAMERAS
      )
      tiles = []
      for title, cam, border in views:
        rgb, depth, mask = _render_rgbd_mask(renderer, data, cam, geom_ids)
        if title != "overview" and np.any(mask):
          mask_hits[cam] += 1
        tiles.extend(
          (
            _label_tile(rgb, f"{title} rgb", border),
            _label_tile(colorize_depth(depth, DEPTH_FAR_M[title]), f"{title} depth", border),
            _label_tile(mask_image(mask), f"{title} mask", border),
          )
        )
      writer.add_image(compose_grid(tiles, rows=4, cols=3))

  print(f"[INFO] {len(frames)} frames at {fps:g} fps -> {output}")
  if tcp_err:
    print(
      f"[INFO] TCP position error mean={np.mean(tcp_err):.4f} m "
      f"max={np.max(tcp_err):.4f} m"
    )
  else:
    print("[WARN] gripper_center body/site not found; skipped TCP check")
  visible = ", ".join(
    f"{name} {mask_hits[name]}/{len(frames)}" for name, _, _ in ONBOARD_CAMERAS
  )
  print(f"[INFO] target mask visible frames: {visible}")


def main(argv: list[str] | None = None) -> None:
  tyro.cli(replay, args=argv)


if __name__ == "__main__":
  main()
