#!/usr/bin/env python3
"""把 A2D USD 和货架场景转成 MuJoCo MJCF，供抓取轨迹回放。

用 Isaac Sim 自带的 pxr 运行：

  /home/ubuntu/stephen/05-venv/env_isaacsim/bin/python \\
    tools/pickmimic/usd_to_mjcf.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = str(_REPO / "data" / "pick" / "scene_assert" / "supermarket_shelf_16.usda")
DEFAULT_ROBOT = "/home/ubuntu/stephen/robots/A2D_physics.usd"
DEFAULT_OUT = str(_REPO / "data" / "pick" / "mujoco_assets" / "a2d_shelf16")
ROBOT_PRIM = "/ShelfPick/Robot"
ITEM_BODY = "/Root/ForegroundGoods/Position_01_S0631/Item_01/Asset/Geom/body"
PICK_BOX = ((1.55, 20.30, 0.00), (2.85, 21.55, 1.70))


def parse_args():
  parser = argparse.ArgumentParser(description="Convert A2D + shelf USD to MJCF")
  parser.add_argument("--scene", default=DEFAULT_SCENE)
  parser.add_argument("--robot", default=DEFAULT_ROBOT)
  parser.add_argument("--out-dir", default=DEFAULT_OUT)
  parser.add_argument("--item-body", default=ITEM_BODY)
  parser.add_argument(
    "--pick-box",
    nargs=6,
    type=float,
    metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
    default=None,
    help="World AABB of meshes to keep. Defaults to the shelf pick box.",
  )
  parser.add_argument("--model-name", default="a2d_shelf16")
  return parser.parse_args()


def quat_wxyz(quat) -> np.ndarray:
  imag = quat.GetImaginary()
  out = np.array([quat.GetReal(), imag[0], imag[1], imag[2]], dtype=np.float64)
  n = np.linalg.norm(out)
  return out / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def mat_pose(mat: Gf.Matrix4d) -> tuple[np.ndarray, np.ndarray]:
  trans = mat.ExtractTranslation()
  quat = mat.ExtractRotationQuat()
  return (
    np.array([trans[0], trans[1], trans[2]], dtype=np.float64),
    quat_wxyz(quat),
  )


def world_pose(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
  mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
  return mat_pose(mat)


def invert_pose(pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  w, x, y, z = quat
  qinv = np.array([w, -x, -y, -z], dtype=np.float64)
  return (-rotate(qinv, pos), qinv)


def mul_pose(p1, q1, p2, q2):
  return (p1 + rotate(q1, p2), quat_mul(q1, q2))


def quat_mul(q1, q2):
  w1, x1, y1, z1 = q1
  w2, x2, y2, z2 = q2
  return np.array(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ],
    dtype=np.float64,
  )


def rotate(quat, vec):
  q = np.asarray(quat, dtype=np.float64)
  v = np.asarray(vec, dtype=np.float64)
  qv = np.array([0.0, v[0], v[1], v[2]])
  return quat_mul(quat_mul(q, qv), np.array([q[0], -q[1], -q[2], -q[3]]))[1:]


def axis_token(token) -> np.ndarray:
  name = str(token).upper()
  if name == "X":
    return np.array([1.0, 0.0, 0.0])
  if name == "Y":
    return np.array([0.0, 1.0, 0.0])
  return np.array([0.0, 0.0, 1.0])


def fmt(values) -> str:
  return " ".join(f"{float(v):.8g}" for v in values)


def safe_name(path: str) -> str:
  return path.strip("/").replace("/", "_")


def write_obj(
  path: Path,
  points: np.ndarray,
  faces: list[tuple[int, int, int]],
  uvs: list[tuple[float, float]] | None = None,
  face_uvs: list[tuple[int, int, int]] | None = None,
):
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("w", encoding="utf-8") as fh:
    for p in points:
      fh.write(f"v {p[0]:.7g} {p[1]:.7g} {p[2]:.7g}\n")
    if uvs:
      for uv in uvs:
        fh.write(f"vt {uv[0]:.7g} {uv[1]:.7g}\n")
      for (a, b, c), (ua, ub, uc) in zip(faces, face_uvs or [], strict=True):
        fh.write(f"f {a + 1}/{ua + 1} {b + 1}/{ub + 1} {c + 1}/{uc + 1}\n")
    else:
      for a, b, c in faces:
        fh.write(f"f {a + 1} {b + 1} {c + 1}\n")


def rgba_text(color, alpha: float = 1.0) -> str:
  rgb = list(color[:3]) if color is not None else [0.75, 0.75, 0.78]
  return f"{float(rgb[0]):.5g} {float(rgb[1]):.5g} {float(rgb[2]):.5g} {alpha:.5g}"


def material_look(stage: Usd.Stage, mat_path: str | None) -> dict:
  look = {"color": None, "texture": None}
  if not mat_path:
    return look
  prim = stage.GetPrimAtPath(mat_path)
  if not prim:
    return look
  for child in Usd.PrimRange(prim):
    if not child.IsA(UsdShade.Shader):
      continue
    shader = UsdShade.Shader(child)
    for key in ("diffuseColor", "diffuse_color_constant"):
      inp = shader.GetInput(key)
      if inp and inp.Get() is not None:
        look["color"] = tuple(float(c) for c in inp.Get())
    for key in ("diffuse_texture", "diffuseTexture"):
      inp = shader.GetInput(key)
      if inp and inp.Get() is not None:
        asset = inp.Get()
        resolved = getattr(asset, "resolvedPath", "") or ""
        if resolved and Path(resolved).is_file():
          look["texture"] = resolved
  return look


def prim_material_path(prim: Usd.Prim) -> str | None:
  current = prim
  while current:
    rel = current.GetRelationship("material:binding")
    if rel:
      targets = rel.GetTargets()
      if targets:
        return str(targets[0])
    current = current.GetParent()
  return None


def mesh_display_color(mesh_prim: Usd.Prim):
  if not mesh_prim.IsA(UsdGeom.Gprim):
    return None
  color = UsdGeom.Gprim(mesh_prim).GetDisplayColorAttr().Get()
  if color:
    return tuple(float(c) for c in color[0])
  return None


def mesh_face_uvs(mesh_prim: Usd.Prim):
  primvar = UsdGeom.PrimvarsAPI(mesh_prim).GetPrimvar("st")
  if not primvar or primvar.Get() is None:
    return None, None
  values = list(primvar.Get())
  interp = primvar.GetInterpolation()
  indices = primvar.GetIndices() if primvar.IsIndexed() else None
  uvs = [(float(v[0]), float(v[1])) for v in values]
  if indices:
    uvs = [uvs[int(i)] for i in indices]
  return uvs, str(interp)


class TextureBank:
  def __init__(self, tex_dir: Path):
    self.tex_dir = tex_dir
    self.tex_dir.mkdir(parents=True, exist_ok=True)
    self.textures: dict[str, str] = {}
    self.materials: dict[str, str] = {}

  def material_for(self, look: dict) -> str | None:
    texture = look.get("texture")
    if not texture:
      return None
    if texture not in self.materials:
      stem = safe_name(Path(texture).stem)
      name = stem
      suffix = 1
      while name in self.textures.values():
        suffix += 1
        name = f"{stem}_{suffix}"
      png_name = f"{name}.png"
      Image.open(texture).convert("RGB").save(self.tex_dir / png_name)
      self.textures[texture] = name
      self.materials[texture] = f"mat_{name}"
    return self.materials[texture]


def triangulate(mesh: UsdGeom.Mesh, face_ids: set[int] | None = None):
  points = mesh.GetPointsAttr().Get()
  counts = mesh.GetFaceVertexCountsAttr().Get()
  indices = mesh.GetFaceVertexIndicesAttr().Get()
  if not points or not counts or not indices:
    return None, None, None
  pts = np.asarray(points, dtype=np.float64)
  faces = []
  face_uv_ids = []
  cursor = 0
  for face_id, count in enumerate(counts):
    ids = list(indices[cursor : cursor + count])
    uv_ids = list(range(cursor, cursor + count))
    cursor += count
    if face_ids is not None and face_id not in face_ids:
      continue
    for i in range(1, count - 1):
      faces.append((ids[0], ids[i], ids[i + 1]))
      face_uv_ids.append((uv_ids[0], uv_ids[i], uv_ids[i + 1]))
  if not faces:
    return None, None, None
  return pts, faces, face_uv_ids


def transform_points(mesh_prim: Usd.Prim, frame_prim: Usd.Prim, pts: np.ndarray) -> np.ndarray:
  mesh_world = UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(
    Usd.TimeCode.Default()
  )
  frame_world = UsdGeom.Xformable(frame_prim).ComputeLocalToWorldTransform(
    Usd.TimeCode.Default()
  )
  frame_inv = frame_world.GetInverse()
  local = []
  for p in pts:
    world = mesh_world.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
    body = frame_inv.Transform(world)
    local.append((body[0], body[1], body[2]))
  return np.asarray(local, dtype=np.float64)


def mesh_points_in_frame(mesh_prim: Usd.Prim, frame_prim: Usd.Prim):
  mesh = UsdGeom.Mesh(mesh_prim)
  pts, faces, _ = triangulate(mesh)
  if pts is None:
    return None, None
  return transform_points(mesh_prim, frame_prim, pts), faces


def subset_parts(mesh_prim: Usd.Prim):
  parts = []
  covered = set()
  for child in mesh_prim.GetChildren():
    if child.GetTypeName() != "GeomSubset":
      continue
    indices = child.GetAttribute("indices").Get() or []
    face_ids = {int(i) for i in indices}
    covered |= face_ids
    rel = child.GetRelationship("material:binding")
    targets = [str(t) for t in rel.GetTargets()] if rel else []
    parts.append((face_ids, targets[0] if targets else prim_material_path(mesh_prim)))
  if not parts:
    parts.append((None, prim_material_path(mesh_prim)))
  return parts


def export_mesh_parts(
  mesh_prim: Usd.Prim,
  frame_prim: Usd.Prim,
  mesh_dir: Path,
  bank: TextureBank,
  prefix: str,
):
  mesh = UsdGeom.Mesh(mesh_prim)
  stage = mesh_prim.GetStage()
  uvs, interp = mesh_face_uvs(mesh_prim)
  exported = []
  for part_id, (face_ids, mat_path) in enumerate(subset_parts(mesh_prim)):
    pts, faces, face_uv_ids = triangulate(mesh, face_ids)
    if pts is None:
      continue
    look = material_look(stage, mat_path)
    if look["color"] is None:
      look["color"] = mesh_display_color(mesh_prim)
    local = transform_points(mesh_prim, frame_prim, pts)
    used = sorted({i for face in faces for i in face})
    remap = {old: new for new, old in enumerate(used)}
    compact_pts = local[used]
    compact_faces = [(remap[a], remap[b], remap[c]) for a, b, c in faces]
    obj_uvs = None
    obj_face_uvs = None
    if look.get("texture") and uvs and interp == "faceVarying":
      obj_uvs = uvs
      obj_face_uvs = face_uv_ids
    name = f"{prefix}_{part_id:02d}"
    write_obj(mesh_dir / f"{name}.obj", compact_pts, compact_faces, obj_uvs, obj_face_uvs)
    exported.append(
      {
        "name": name,
        "file": f"{name}.obj",
        "rgba": look["color"] or (0.75, 0.75, 0.78),
        "material": bank.material_for(look),
      }
    )
  return exported


def _is_wrist_camera_mesh(prim: Usd.Prim) -> bool:
  path = str(prim.GetPath())
  return "D405" in path or "CTAG2F120S" in path


def collect_body_meshes(body: Usd.Prim, child_bodies: set[str]):
  meshes = []
  for prim in Usd.PrimRange(body):
    if prim == body:
      continue
    path = str(prim.GetPath())
    if any(path == child or path.startswith(child + "/") for child in child_bodies):
      continue
    if prim.IsA(UsdGeom.Mesh):
      meshes.append(prim)
  visuals = [m for m in meshes if m.GetName() == "visuals"]
  collisions = [m for m in meshes if m.GetName() == "collisions"]
  camera_meshes = [
    m for m in meshes if m not in visuals and m not in collisions and _is_wrist_camera_mesh(m)
  ]
  if visuals:
    return visuals + camera_meshes
  if collisions:
    return collisions + camera_meshes
  return meshes


def joint_axis_in_child(joint_prim: Usd.Prim, child: Usd.Prim) -> np.ndarray:
  joint = UsdPhysics.Joint(joint_prim)
  if joint_prim.IsA(UsdPhysics.RevoluteJoint):
    axis = axis_token(UsdPhysics.RevoluteJoint(joint_prim).GetAxisAttr().Get())
  elif joint_prim.IsA(UsdPhysics.PrismaticJoint):
    axis = axis_token(UsdPhysics.PrismaticJoint(joint_prim).GetAxisAttr().Get())
  else:
    axis = np.array([0.0, 0.0, 1.0])
  local_rot1 = joint.GetLocalRot1Attr().Get()
  if local_rot1 is None:
    return axis
  axis_joint = Gf.Vec3d(float(axis[0]), float(axis[1]), float(axis[2]))
  axis_child = Gf.Rotation(local_rot1).TransformDir(axis_joint)
  out = np.array([axis_child[0], axis_child[1], axis_child[2]], dtype=np.float64)
  n = np.linalg.norm(out)
  return out / n if n > 1e-12 else axis


def quat_to_mat(quat) -> np.ndarray:
  return np.array(Gf.Matrix3d(Gf.Rotation(quat)), dtype=np.float64).reshape(3, 3).T


def world_rot_trans(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
  mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
  rot = quat_to_mat(mat.ExtractRotationQuat())
  trans = np.array(mat.ExtractTranslation(), dtype=np.float64)
  return rot, trans


def joint_rest_value(joint_prim: Usd.Prim, parent: Usd.Prim, child: Usd.Prim) -> float:
  """USD 当前装配姿态对应的关节角/位移，和 Isaac dof_pos 同一套零位。"""
  joint = UsdPhysics.Joint(joint_prim)
  parent_rot, parent_pos = world_rot_trans(parent)
  child_rot, child_pos = world_rot_trans(child)
  local_rot0 = joint.GetLocalRot0Attr().Get()
  local_rot1 = joint.GetLocalRot1Attr().Get()
  local_pos0 = np.array(joint.GetLocalPos0Attr().Get(), dtype=np.float64)
  local_pos1 = np.array(joint.GetLocalPos1Attr().Get(), dtype=np.float64)
  frame0 = parent_rot @ quat_to_mat(local_rot0)
  frame1 = child_rot @ quat_to_mat(local_rot1)
  if joint_prim.IsA(UsdPhysics.RevoluteJoint):
    axis = axis_token(UsdPhysics.RevoluteJoint(joint_prim).GetAxisAttr().Get())
  else:
    axis = axis_token(UsdPhysics.PrismaticJoint(joint_prim).GetAxisAttr().Get())
  if joint_prim.IsA(UsdPhysics.PrismaticJoint):
    axis_w = frame0 @ axis
    axis_w = axis_w / np.linalg.norm(axis_w)
    joint_pos0 = parent_pos + parent_rot @ local_pos0
    joint_pos1 = child_pos + child_rot @ local_pos1
    return float(np.dot(joint_pos1 - joint_pos0, axis_w))
  rel = frame0.T @ frame1
  if abs(axis[2]) > 0.5:
    angle = math.atan2(rel[1, 0], rel[0, 0])
  elif abs(axis[1]) > 0.5:
    angle = math.atan2(rel[0, 2], rel[0, 0])
  else:
    angle = math.atan2(rel[2, 1], rel[1, 1])
  if axis[0] + axis[1] + axis[2] < 0:
    angle = -angle
  return float(angle)


def joint_limits_rad(joint_prim: Usd.Prim):
  if joint_prim.IsA(UsdPhysics.RevoluteJoint):
    joint = UsdPhysics.RevoluteJoint(joint_prim)
    lo = joint.GetLowerLimitAttr().Get()
    hi = joint.GetUpperLimitAttr().Get()
    if lo is None or hi is None or not math.isfinite(lo) or not math.isfinite(hi):
      return None
    return math.radians(float(lo)), math.radians(float(hi))
  if joint_prim.IsA(UsdPhysics.PrismaticJoint):
    joint = UsdPhysics.PrismaticJoint(joint_prim)
    lo = joint.GetLowerLimitAttr().Get()
    hi = joint.GetUpperLimitAttr().Get()
    if lo is None or hi is None:
      return None
    return float(lo), float(hi)
  return None


def build_robot(robot_stage: Usd.Stage, mesh_dir: Path, bank: TextureBank):
  bodies = {}
  for prim in robot_stage.Traverse():
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
      bodies[str(prim.GetPath())] = prim

  parent_of = {}
  joint_of = {}
  children = {path: [] for path in bodies}
  candidates = {path: [] for path in bodies}
  for prim in robot_stage.Traverse():
    if not prim.IsA(UsdPhysics.Joint):
      continue
    joint = UsdPhysics.Joint(prim)
    body0 = [str(t) for t in joint.GetBody0Rel().GetTargets()]
    body1 = [str(t) for t in joint.GetBody1Rel().GetTargets()]
    if not body1:
      continue
    child = body1[0]
    parent = body0[0] if body0 else None
    if child not in bodies:
      continue
    candidates[child].append((parent, prim))

  def joint_score(child: str, parent: str | None, prim: Usd.Prim) -> tuple[int, int]:
    path = str(prim.GetPath())
    under_parent = int(bool(parent) and path.startswith(parent + "/"))
    tree_joint = int(
      prim.IsA(UsdPhysics.RevoluteJoint)
      or prim.IsA(UsdPhysics.PrismaticJoint)
      or prim.IsA(UsdPhysics.FixedJoint)
    )
    return (under_parent, tree_joint)

  for child, options in candidates.items():
    if not options:
      continue
    parent, prim = max(options, key=lambda item: joint_score(child, item[0], item[1]))
    parent_of[child] = parent
    joint_of[child] = prim
    if parent in children:
      children[parent].append(child)

  roots = [path for path in bodies if path not in parent_of]
  if "/A2D/base_link" in bodies:
    roots = ["/A2D/base_link"]

  mesh_files = {}
  child_body_paths = set(bodies)
  for path, prim in bodies.items():
    others = child_body_paths - {path}
    chosen = collect_body_meshes(prim, others)
    parts = []
    for mesh_id, mesh_prim in enumerate(chosen):
      parts.extend(
        export_mesh_parts(
          mesh_prim,
          prim,
          mesh_dir,
          bank,
          f"{safe_name(path)}_{mesh_id:02d}",
        )
      )
    if parts:
      mesh_files[path] = parts

  return bodies, roots, children, joint_of, mesh_files


def camera_fovy_deg(cam: UsdGeom.Camera) -> float:
  focal = float(cam.GetFocalLengthAttr().Get() or 0.0)
  vaperture = float(cam.GetVerticalApertureAttr().Get() or 0.0)
  if focal <= 1e-8 or vaperture <= 1e-8:
    return 45.0
  return math.degrees(2.0 * math.atan(vaperture / (2.0 * focal)))


def body_cameras(body_prim: Usd.Prim, child_bodies: set[str]) -> list[Usd.Prim]:
  """Cameras rigidly attached to ``body_prim``, excluding nested child bodies."""
  found = []

  def walk(prim: Usd.Prim):
    for child in prim.GetChildren():
      path = str(child.GetPath())
      if path in child_bodies:
        continue
      if child.IsA(UsdGeom.Camera):
        found.append(child)
      walk(child)

  walk(body_prim)
  return found


def emit_camera(cam_prim: Usd.Prim, body_prim: Usd.Prim, indent: int) -> str:
  cam_pos, cam_quat = world_pose(cam_prim)
  body_pos, body_quat = world_pose(body_prim)
  inv_p, inv_q = invert_pose(body_pos, body_quat)
  rel_pos, rel_quat = mul_pose(inv_p, inv_q, cam_pos, cam_quat)
  fovy = camera_fovy_deg(UsdGeom.Camera(cam_prim))
  pad = "  " * indent
  return (
    f'{pad}<camera name="{cam_prim.GetName()}" pos="{fmt(rel_pos)}" '
    f'quat="{fmt(rel_quat)}" fovy="{fovy:.8g}"/>'
  )


def emit_body(
  path: str,
  bodies,
  children,
  joint_of,
  mesh_files,
  indent: int,
  robot_stage: Usd.Stage,
) -> list[str]:
  prim = bodies[path]
  parent = None
  joint_prim = joint_of.get(path)
  if joint_prim is not None:
    targets = UsdPhysics.Joint(joint_prim).GetBody0Rel().GetTargets()
    parent = str(targets[0]) if targets else None

  if parent and parent in bodies:
    p_pos, p_quat = world_pose(bodies[parent])
    c_pos, c_quat = world_pose(prim)
    inv_p, inv_q = invert_pose(p_pos, p_quat)
    rel_pos, rel_quat = mul_pose(inv_p, inv_q, c_pos, c_quat)
  else:
    rel_pos, rel_quat = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])

  pad = "  " * indent
  lines = [
    f'{pad}<body name="{prim.GetName()}" pos="{fmt(rel_pos)}" quat="{fmt(rel_quat)}">'
  ]
  if joint_prim is not None and (
    joint_prim.IsA(UsdPhysics.RevoluteJoint) or joint_prim.IsA(UsdPhysics.PrismaticJoint)
  ):
    axis = joint_axis_in_child(joint_prim, prim)
    limits = joint_limits_rad(joint_prim)
    rest = 0.0
    if parent and parent in bodies:
      rest = joint_rest_value(joint_prim, bodies[parent], prim)
    jtype = "hinge" if joint_prim.IsA(UsdPhysics.RevoluteJoint) else "slide"
    limit_attr = ""
    if limits is not None:
      limit_attr = f' limited="true" range="{limits[0]:.8g} {limits[1]:.8g}"'
    lines.append(
      f'{pad}  <joint name="{joint_prim.GetName()}" type="{jtype}" '
      f'axis="{fmt(axis)}" ref="{rest:.8g}"{limit_attr} damping="1"/>'
    )
  for part in mesh_files.get(path, []):
    mat_attr = f' material="{part["material"]}"' if part["material"] else ""
    lines.append(
      f'{pad}  <geom type="mesh" mesh="{part["name"]}" '
      f'contype="0" conaffinity="0" group="1" rgba="{rgba_text(part["rgba"])}"{mat_attr}/>'
    )
  child_bodies = set(bodies)
  for cam_prim in body_cameras(prim, child_bodies - {path}):
    lines.append(emit_camera(cam_prim, prim, indent + 1))
  for child in children.get(path, []):
    lines.extend(
      emit_body(child, bodies, children, joint_of, mesh_files, indent + 1, robot_stage)
    )
  lines.append(f"{pad}</body>")
  return lines


def aabb_hits(prim: Usd.Prim, box_min, box_max) -> bool:
  try:
    bound = UsdGeom.Imageable(prim).ComputeWorldBound(
      Usd.TimeCode.Default(), UsdGeom.Tokens.default_
    )
  except Exception:
    return False
  rng = bound.ComputeAlignedBox()
  mn, mx = rng.GetMin(), rng.GetMax()
  return not (
    mx[0] < box_min[0]
    or mn[0] > box_max[0]
    or mx[1] < box_min[1]
    or mn[1] > box_max[1]
    or mx[2] < box_min[2]
    or mn[2] > box_max[2]
  )


def export_scene_meshes(
  scene_stage: Usd.Stage,
  mesh_dir: Path,
  bank: TextureBank,
  item_body: str = ITEM_BODY,
  pick_box: tuple[tuple[float, float, float], tuple[float, float, float]] = PICK_BOX,
):
  static_assets = []
  item_asset = None
  box_min, box_max = pick_box
  world = UsdGeom.Xform.Define(scene_stage, "/__pick_world_frame")
  world_prim = world.GetPrim()

  item_prim = scene_stage.GetPrimAtPath(item_body)
  if item_prim:
    item_parts = []
    mesh_id = 0
    for prim in Usd.PrimRange(item_prim):
      if not prim.IsA(UsdGeom.Mesh):
        continue
      item_parts.extend(
        export_mesh_parts(prim, item_prim, mesh_dir, bank, f"item_01_{mesh_id:02d}")
      )
      mesh_id += 1
    if item_parts:
      item_pos, item_quat = world_pose(item_prim)
      item_asset = {
        "pos": item_pos,
        "quat": item_quat,
        "parts": item_parts,
      }

  index = 0
  for prim in scene_stage.Traverse():
    path = str(prim.GetPath())
    if path.startswith(ROBOT_PRIM) or path.startswith(item_body):
      continue
    if not prim.IsA(UsdGeom.Mesh):
      continue
    if not aabb_hits(prim, box_min, box_max):
      continue
    pts, faces = mesh_points_in_frame(prim, world_prim)
    if pts is None or len(faces) == 0:
      continue
    # Skip extremely dense decorative meshes.
    if len(pts) > 80000:
      continue
    extent = pts.max(axis=0) - pts.min(axis=0)
    # Whole-store floors sit under the pick box; the MuJoCo plane already covers them.
    if float(extent[0]) > 8.0 or float(extent[1]) > 8.0:
      continue
    name = f"scene_{index:04d}"
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    extent = mx - mn
    look = material_look(scene_stage, prim_material_path(prim))
    color = look["color"] or mesh_display_color(prim) or (0.55, 0.55, 0.58)
    # Shelf boards are often coplanar; MuJoCo cannot build a convex hull for them.
    if float(np.min(extent)) < 0.004:
      static_assets.append(
        {
          "kind": "box",
          "name": name,
          "pos": 0.5 * (mn + mx),
          "size": np.maximum(0.5 * extent, 0.002),
          "rgba": color,
        }
      )
    else:
      parts = export_mesh_parts(prim, world_prim, mesh_dir, bank, name)
      for part in parts:
        static_assets.append({"kind": "mesh", **part})
    index += 1
  scene_stage.RemovePrim("/__pick_world_frame")
  return static_assets, item_asset


def main():
  args = parse_args()
  out_dir = Path(args.out_dir)
  mesh_dir = out_dir / "meshes"
  tex_dir = out_dir / "textures"
  mesh_dir.mkdir(parents=True, exist_ok=True)
  bank = TextureBank(tex_dir)

  robot_stage = Usd.Stage.Open(args.robot)
  scene_stage = Usd.Stage.Open(args.scene)
  if robot_stage is None or scene_stage is None:
    raise SystemExit("无法打开 USD")

  bodies, roots, children, joint_of, mesh_files = build_robot(robot_stage, mesh_dir, bank)
  pick_box = PICK_BOX
  if args.pick_box is not None:
    xmin, ymin, zmin, xmax, ymax, zmax = args.pick_box
    pick_box = ((xmin, ymin, zmin), (xmax, ymax, zmax))
  static_assets, item_asset = export_scene_meshes(
    scene_stage, mesh_dir, bank, item_body=args.item_body, pick_box=pick_box
  )

  robot_prim = scene_stage.GetPrimAtPath(ROBOT_PRIM)
  robot_pos, robot_quat = world_pose(robot_prim)

  lines = [
    f'<mujoco model="{args.model_name}">',
    '  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>',
    '  <option timestep="0.002" gravity="0 0 -9.81"/>',
    "  <asset>",
  ]
  for tex_name in bank.textures.values():
    lines.append(f'    <texture name="{tex_name}" type="2d" file="{tex_name}.png"/>')
    lines.append(
      f'    <material name="mat_{tex_name}" texture="{tex_name}" '
      f'texuniform="false" specular="0.2" shininess="0.2"/>'
    )
  for parts in mesh_files.values():
    for part in parts:
      lines.append(f'    <mesh name="{part["name"]}" file="{part["file"]}"/>')
  for asset in static_assets:
    if asset["kind"] == "mesh":
      lines.append(f'    <mesh name="{asset["name"]}" file="{asset["file"]}"/>')
  if item_asset is not None:
    for part in item_asset["parts"]:
      lines.append(
        f'    <mesh name="{part["name"]}" file="{part["file"]}" inertia="shell"/>'
      )
  lines += [
    "  </asset>",
    "  <visual>",
    '    <headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/>',
    '    <global offwidth="1280" offheight="720"/>',
    '    <map znear="0.001" zfar="50"/>',
    "  </visual>",
    "  <worldbody>",
    '    <light pos="2.2 20.8 2.4" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>',
    '    <light pos="1.6 21.4 1.8" dir="0.4 -0.3 -1" diffuse="0.45 0.45 0.45"/>',
    '    <geom name="floor" type="plane" size="8 8 0.05" rgba="0.42 0.40 0.36 1"/>',
  ]
  for asset in static_assets:
    if asset["kind"] == "box":
      lines.append(
        f'    <geom name="{asset["name"]}" type="box" pos="{fmt(asset["pos"])}" '
        f'size="{fmt(asset["size"])}" contype="1" conaffinity="1" '
        f'rgba="{rgba_text(asset.get("rgba"))}"/>'
      )
    else:
      mat_attr = f' material="{asset["material"]}"' if asset.get("material") else ""
      lines.append(
        f'    <geom type="mesh" mesh="{asset["name"]}" contype="0" conaffinity="0" '
        f'rgba="{rgba_text(asset.get("rgba"))}"{mat_attr}/>'
      )
  lines.append(
    f'    <body name="robot_root" pos="{fmt(robot_pos)}" quat="{fmt(robot_quat)}">'
  )
  for root in roots:
    lines.extend(
      emit_body(root, bodies, children, joint_of, mesh_files, 3, robot_stage)
    )
  lines.append("    </body>")
  if item_asset is not None:
    lines += [
      f'    <body name="item_01" pos="{fmt(item_asset["pos"])}" quat="{fmt(item_asset["quat"])}">',
      '      <freejoint name="item_01_free"/>',
    ]
    for i, part in enumerate(item_asset["parts"]):
      mat_attr = f' material="{part["material"]}"' if part["material"] else ""
      mass_attr = ' mass="0.5"' if i == 0 else ' mass="0.01"'
      lines.append(
        f'      <geom name="item_01_{i:02d}" type="mesh" mesh="{part["name"]}"{mass_attr} '
        f'rgba="{rgba_text(part["rgba"])}"{mat_attr}/>'
      )
    lines.append("    </body>")
  lines += [
    "  </worldbody>",
    "</mujoco>",
    "",
  ]
  xml_path = out_dir / "scene.xml"
  xml_path.write_text("\n".join(lines), encoding="utf-8")
  n_scene_mesh = sum(1 for asset in static_assets if asset["kind"] == "mesh")
  n_scene_box = sum(1 for asset in static_assets if asset["kind"] == "box")
  n_robot_mesh = sum(len(parts) for parts in mesh_files.values())
  print(
    f"[mjcf] bodies={len(bodies)} robot_meshes={n_robot_mesh} "
    f"scene_meshes={n_scene_mesh} scene_boxes={n_scene_box} "
    f"textures={len(bank.textures)}"
  )
  print(f"[mjcf] robot_pos={robot_pos.tolist()} robot_quat={robot_quat.tolist()}")
  if item_asset is not None:
    print(f"[mjcf] item_pos={item_asset['pos'].tolist()}")
  print(f"[mjcf] wrote {xml_path}")


if __name__ == "__main__":
  main()
