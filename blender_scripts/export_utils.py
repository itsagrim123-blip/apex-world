"""Shared Blender 3D modeling, PBR material, texture generation, studio preview,
GLB export, and asset-manifest utilities for APEX INFINITE.
"""

from __future__ import annotations

import datetime
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

# ---------------------------------------------------------------------------
# Project Directory Layout
# ---------------------------------------------------------------------------
ROOT_DIR = Path(r"C:\Users\itsag\.gemini\antigravity\scratch\apex-infinite")
SCRIPTS_DIR = ROOT_DIR / "blender_scripts"
TEXTURES_DIR = SCRIPTS_DIR / "textures"
PREVIEWS_DIR = SCRIPTS_DIR / "previews"
SOURCES_DIR = ROOT_DIR / "blender_sources"
MODELS_DIR = ROOT_DIR / "public" / "models"
MANIFEST_PATH = MODELS_DIR / "asset-manifest.json"

CATEGORIES = (
    "player",
    "traffic",
    "foliage",
    "geology",
    "props",
    "landmarks",
    "garage",
)

FORWARD_AXIS = "-Z"  # Confirmed from CannonCarPhysics.ts / CannonPhysicsContract.ts


def ensure_dirs() -> None:
    TEXTURES_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for cat in CATEGORIES:
        (SOURCES_DIR / cat).mkdir(parents=True, exist_ok=True)
        (MODELS_DIR / cat).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Scene Cleanup
# ---------------------------------------------------------------------------
def clear_scene() -> None:
    """Safely clears all objects, meshes, curves, materials, lights, and cameras."""
    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    for block_coll in (
        bpy.data.meshes,
        bpy.data.curves,
        bpy.data.materials,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.worlds,
        bpy.data.images,
    ):
        for item in list(block_coll):
            try:
                block_coll.remove(item, do_unlink=True)
            except Exception:
                if item.users == 0:
                    block_coll.remove(item)


# ---------------------------------------------------------------------------
# Blender Version Compatibility Guards
# ---------------------------------------------------------------------------
def set_bsdf(bsdf: bpy.types.ShaderNode, name: str, value: Any) -> None:
    """Version-safe Principled BSDF input setter for Blender 3.x / 4.x / 5.x."""
    aliases = {
        "Specular": ("Specular IOR Level", "Specular"),
        "Specular IOR Level": ("Specular IOR Level", "Specular"),
        "Clearcoat": ("Coat Weight", "Clearcoat"),
        "Coat Weight": ("Coat Weight", "Clearcoat"),
        "Clearcoat Roughness": ("Coat Roughness", "Clearcoat Roughness"),
        "Coat Roughness": ("Coat Roughness", "Clearcoat Roughness"),
        "Transmission": ("Transmission Weight", "Transmission"),
        "Transmission Weight": ("Transmission Weight", "Transmission"),
        "Emission": ("Emission Color", "Emission"),
        "Emission Color": ("Emission Color", "Emission"),
        "Subsurface": ("Subsurface Weight", "Subsurface"),
        "Subsurface Weight": ("Subsurface Weight", "Subsurface"),
    }
    candidates = aliases.get(name, (name,))
    for key in candidates:
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = value
            return


def apply_smooth_by_angle(obj: bpy.types.Object, angle_deg: float = 38.0) -> None:
    """Applies smooth polygon shading + crisp crease splitting across Blender versions."""
    if obj.type != "MESH" or not obj.data:
        return
    mesh = obj.data
    for poly in mesh.polygons:
        poly.use_smooth = True

    if bpy.app.version >= (4, 1, 0):
        # Remove previous EdgeSplit if re-applied
        for mod in list(obj.modifiers):
            if mod.type == "EDGE_SPLIT" and mod.name == "ApexEdgeSplit":
                obj.modifiers.remove(mod)
        mod = obj.modifiers.new(name="ApexEdgeSplit", type="EDGE_SPLIT")
        mod.use_edge_angle = True
        mod.split_angle = math.radians(angle_deg)
        mod.use_edge_sharp = True
    else:
        if hasattr(mesh, "use_auto_smooth"):
            mesh.use_auto_smooth = True
            mesh.auto_smooth_angle = math.radians(angle_deg)


# ---------------------------------------------------------------------------
# Mesh Cleanup, Pivots & Grounding
# ---------------------------------------------------------------------------
def clean_mesh_bmesh(
    obj: bpy.types.Object,
    weld_dist: float = 0.0002,
    recalc_normals: bool = True,
) -> None:
    if obj.type != "MESH" or not obj.data:
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    if weld_dist > 0:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld_dist)
    if recalc_normals and len(bm.faces) > 0:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def set_object_origin_to_point(obj: bpy.types.Object, world_pt: Vector) -> None:
    """Moves obj.location to world_pt while keeping vertices fixed in world space."""
    if obj.type != "MESH":
        obj.location = world_pt
        return
    mw = obj.matrix_world.copy()
    inv_mw = mw.inverted()
    local_target = inv_mw @ world_pt
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.translate(bm, verts=bm.verts, vec=-local_target)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    obj.matrix_world = Matrix.Translation(world_pt) @ mw.to_3x3().to_4x4()


def set_object_origin_to_bounds_center(obj: bpy.types.Object) -> Vector:
    """Centers local origin at bounding-box center (for Wheel_*, Fan_Blades, etc.)."""
    if obj.type != "MESH" or len(obj.data.vertices) == 0:
        return obj.location.copy()
    mw = obj.matrix_world
    pts = [mw @ v.co for v in obj.data.vertices]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    center = (mn + mx) * 0.5
    set_object_origin_to_point(obj, center)
    return center


def compute_world_bounds(objects: Sequence[bpy.types.Object]) -> Tuple[Vector, Vector]:
    """Computes exact world-space AABB over all mesh objects (evaluated depsgraph)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        mw = eval_obj.matrix_world
        for v in mesh.vertices:
            p = mw @ v.co
            xs.append(p.x)
            ys.append(p.y)
            zs.append(p.z)
        eval_obj.to_mesh_clear()
    if not xs:
        return Vector((0, 0, 0)), Vector((0, 0, 0))
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def recalc_normals_and_ground(
    objects: Sequence[bpy.types.Object],
    ground_z: float = 0.0,
    center_xy: bool = True,
    embed_offset: float = 0.0,
    preserve_pivots_prefixes: Tuple[str, ...] = (
        "Wheel_",
        "Steering_Wheel",
        "Active_Spoiler",
        "Fan_Blades",
        "Caliper_",
        "Rotor_",
    ),
) -> Vector:
    """Applies rotation/scale, cleans normals, and shifts group so min Z = ground_z - embed_offset.
    Returns the translation vector applied to the whole group."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        if obj.type == "MESH":
            skip_weld = bool(obj.get("skip_weld", False))
            skip_normals = bool(obj.get("skip_recalc_normals", False))
            if not (skip_weld and skip_normals):
                clean_mesh_bmesh(
                    obj,
                    weld_dist=0.0 if skip_weld else 0.0002,
                    recalc_normals=not skip_normals,
                )

    # Apply rotation & scale cleanly without moving preserved-pivot origins
    for obj in objects:
        if obj.type != "MESH":
            continue
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    mn, mx = compute_world_bounds(objects)
    shift_x = -0.5 * (mn.x + mx.x) if center_xy else 0.0
    shift_y = -0.5 * (mn.y + mx.y) if center_xy else 0.0
    shift_z = (ground_z - embed_offset) - mn.z
    shift = Vector((shift_x, shift_y, shift_z))

    if shift.length > 1e-6:
        for obj in objects:
            if obj.parent is None:
                # Move object location; if non-pivot mesh, bake location back to origin 0 for tidy root
                if any(obj.name.startswith(p) for p in preserve_pivots_prefixes):
                    obj.location += shift
                else:
                    obj.location += shift
                    if obj.type == "MESH" and obj.name not in preserve_pivots_prefixes:
                        # Keep vertex coords accurate while keeping origin clean when unparented
                        pass

    bpy.context.view_layer.update()
    return shift


def to_gltf_coords(pt: Sequence[float]) -> List[float]:
    """Converts Blender Z-up (+Y forward, +X right) -> glTF Y-up (-Z forward, +X right)."""
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    return [round(x, 4), round(z, 4), round(-y, 4)]


def convert_anchors_to_gltf(anchors: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively converts 3D coordinate lists/tuples in anchors from Blender Z-up to glTF Y-up."""
    def conv(v: Any) -> Any:
        if isinstance(v, Vector):
            return to_gltf_coords((v.x, v.y, v.z))
        if isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(n, (int, float)) for n in v):
            return to_gltf_coords(v)
        if isinstance(v, list):
            return [conv(item) for item in v]
        if isinstance(v, dict):
            return {k: conv(val) for k, val in v.items()}
        return v

    return conv(anchors)


# ---------------------------------------------------------------------------
# Procedural Image Texture Generation (pure numpy + bpy.data.images)
# ---------------------------------------------------------------------------
def _save_rgba_array(filepath: Path, rgba_float: np.ndarray) -> bpy.types.Image:
    h, w, c = rgba_float.shape
    assert c == 4
    # Blender image buffers are bottom-up
    flipped = np.flipud(np.clip(rgba_float, 0.0, 1.0)).astype(np.float32)
    img_name = filepath.name
    if img_name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[img_name])
    img = bpy.data.images.new(img_name, width=w, height=h, alpha=True, float_buffer=False)
    img.pixels.foreach_set(flipped.ravel())
    img.filepath_raw = str(filepath)
    img.file_format = "PNG"
    img.save()
    return img


def generate_texture_if_missing(
    filename: str,
    width: int,
    height: int,
    draw_fn: Callable[[int, int], np.ndarray],
    force: bool = False,
) -> Path:
    ensure_dirs()
    filepath = TEXTURES_DIR / filename
    if force or not filepath.exists() or filepath.stat().st_size < 128:
        arr = draw_fn(width, height)
        img = _save_rgba_array(filepath, arr)
        bpy.data.images.remove(img)
    return filepath


def load_image_cached(filepath: Path, colorspace: str = "sRGB") -> bpy.types.Image:
    img = bpy.data.images.load(str(filepath), check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def _fbm_2d(h: int, w: int, octaves: int = 4, base_freq: int = 8, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for o in range(octaves):
        freq = base_freq * (2 ** o)
        grid = rng.random((freq, freq), dtype=np.float32)
        yy = np.linspace(0, freq, h, endpoint=False)
        xx = np.linspace(0, freq, w, endpoint=False)
        y0 = np.floor(yy).astype(np.int32) % freq
        x0 = np.floor(xx).astype(np.int32) % freq
        y1 = (y0 + 1) % freq
        x1 = (x0 + 1) % freq
        fy = (yy - np.floor(yy))[:, None]
        fx = (xx - np.floor(xx))[None, :]
        fy = fy * fy * (3 - 2 * fy)
        fx = fx * fx * (3 - 2 * fx)
        v00 = grid[np.ix_(y0, x0)]
        v10 = grid[np.ix_(y0, x1)]
        v01 = grid[np.ix_(y1, x0)]
        v11 = grid[np.ix_(y1, x1)]
        interp = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy
        out += interp * amp
        norm += amp
        amp *= 0.5
    return out / max(norm, 1e-6)


def _height_to_normal(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgba = np.ones((height.shape[0], height.shape[1], 4), dtype=np.float32)
    rgba[..., 0] = (nx * inv_len) * 0.5 + 0.5
    rgba[..., 1] = (ny * inv_len) * 0.5 + 0.5
    rgba[..., 2] = (nz * inv_len) * 0.5 + 0.5
    return rgba


def ensure_all_shared_textures() -> Dict[str, Path]:
    """Generates all shared procedural PNG maps once into /blender_scripts/textures/."""
    paths: Dict[str, Path] = {}

    def gen_carbon_albedo(w: int, h: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        cell = ((x // 8) + (y // 8)) % 2
        diag = ((x + y) % 16) < 8
        pat = np.where(cell == 0, np.where(diag, 0.14, 0.06), np.where(~diag, 0.12, 0.05))
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = pat
        arr[..., 1] = pat * 1.02
        arr[..., 2] = pat * 1.06
        return arr

    def gen_carbon_normal(w: int, h: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        ht = np.sin((x + y) * (math.pi / 8.0)) * 0.5 + 0.5
        return _height_to_normal(ht, strength=1.2)

    def gen_tire_tread(w: int, h: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        u = x / float(w)
        v = y / float(h)
        grooves = ((np.abs(u - 0.30) < 0.03) | (np.abs(u - 0.50) < 0.025) | (np.abs(u - 0.70) < 0.03))
        sipes = np.sin(v * math.pi * 44.0 + np.abs(u - 0.5) * 14.0) > 0.65
        ht = np.where(grooves | sipes, 0.15, 0.85).astype(np.float32)
        return _height_to_normal(ht, strength=2.6)

    def gen_tire_albedo(w: int, h: int) -> np.ndarray:
        n = _fbm_2d(h, w, 4, 12, seed=42)
        arr = np.ones((h, w, 4), dtype=np.float32)
        val = 0.06 + n * 0.03
        arr[..., 0] = val
        arr[..., 1] = val
        arr[..., 2] = val * 1.04
        return arr

    def gen_steel_galvanized(w: int, h: int) -> np.ndarray:
        n1 = _fbm_2d(h, w, 4, 10, seed=11)
        n2 = _fbm_2d(h, w, 3, 28, seed=12)
        v = 0.44 + (n1 - 0.5) * 0.16 + (n2 - 0.5) * 0.08
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = v * 0.98
        arr[..., 1] = v * 1.00
        arr[..., 2] = v * 1.03
        return arr

    def gen_concrete_albedo(w: int, h: int) -> np.ndarray:
        n = _fbm_2d(h, w, 5, 8, seed=21)
        # subtle vertical rain streaks
        streak = _fbm_2d(h, w, 3, 16, seed=22)
        streak_col = np.mean(streak, axis=0, keepdims=True)
        v = 0.50 + (n - 0.5) * 0.18 - (streak_col - 0.45) * 0.14
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = v * 1.01
        arr[..., 1] = v * 1.00
        arr[..., 2] = v * 0.96
        return arr

    def gen_concrete_normal(w: int, h: int) -> np.ndarray:
        n = _fbm_2d(h, w, 5, 12, seed=23)
        return _height_to_normal(n, strength=2.2)

    def gen_timber_albedo(w: int, h: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        n = _fbm_2d(h, w, 4, 12, seed=31)
        grain = np.sin(x * 0.35 + n * 10.0) * 0.5 + 0.5
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = 0.24 + grain * 0.09
        arr[..., 1] = 0.19 + grain * 0.07
        arr[..., 2] = 0.15 + grain * 0.05
        return arr

    def gen_timber_normal(w: int, h: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        n = _fbm_2d(h, w, 4, 12, seed=32)
        grain = np.sin(x * 0.45 + n * 12.0) * 0.5 + 0.5
        return _height_to_normal(grain, strength=2.8)

    def gen_bark(w: int, h: int, r0: float, g0: float, b0: float, seed: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        n = _fbm_2d(h, w, 5, 10, seed=seed)
        ridge = np.abs(np.sin(x * 0.20 + n * 9.0))
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = r0 * (0.55 + 0.65 * ridge)
        arr[..., 1] = g0 * (0.55 + 0.65 * ridge)
        arr[..., 2] = b0 * (0.55 + 0.65 * ridge)
        return arr

    def gen_bark_normal(w: int, h: int, seed: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        n = _fbm_2d(h, w, 5, 10, seed=seed)
        ridge = np.abs(np.sin(x * 0.20 + n * 9.0))
        return _height_to_normal(ridge, strength=3.6)

    def gen_granite_albedo(w: int, h: int) -> np.ndarray:
        n1 = _fbm_2d(h, w, 5, 10, seed=51)
        speck = _fbm_2d(h, w, 3, 48, seed=52)
        v = 0.38 + (n1 - 0.5) * 0.24 + np.where(speck > 0.62, 0.14, np.where(speck < 0.36, -0.14, 0.0))
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = v * 0.99
        arr[..., 1] = v * 1.00
        arr[..., 2] = v * 0.97
        return arr

    def gen_sandstone_albedo(w: int, h: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        n = _fbm_2d(h, w, 5, 8, seed=61)
        strata = np.sin((y / float(h)) * math.pi * 16.0 + n * 4.5) * 0.5 + 0.5
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = 0.52 + strata * 0.24
        arr[..., 1] = 0.25 + strata * 0.20
        arr[..., 2] = 0.14 + strata * 0.14
        return arr

    def gen_basalt_albedo(w: int, h: int) -> np.ndarray:
        n = _fbm_2d(h, w, 5, 10, seed=71)
        v = 0.14 + n * 0.12
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = v * 0.95
        arr[..., 1] = v * 0.98
        arr[..., 2] = v * 1.04
        return arr

    def gen_chevron(w: int, h: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        u = x / float(w)
        v = y / float(h)
        stripe = ((u + np.abs(v - 0.5) * 0.95) * 4.0) % 1.0
        is_black = stripe < 0.48
        arr = np.ones((h, w, 4), dtype=np.float32)
        # Yellow #F59E0B vs Dark #111827
        arr[..., 0] = np.where(is_black, 0.067, 0.96)
        arr[..., 1] = np.where(is_black, 0.094, 0.62)
        arr[..., 2] = np.where(is_black, 0.153, 0.04)
        return arr

    def gen_dot_tape(w: int, h: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        u = (x / float(w)) * 6.0
        is_red = (u % 1.0) < 0.55
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = np.where(is_red, 0.85, 0.95)
        arr[..., 1] = np.where(is_red, 0.08, 0.96)
        arr[..., 2] = np.where(is_red, 0.08, 0.96)
        return arr

    def gen_corrugated_normal(w: int, h: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        ht = np.sin((x / float(w)) * math.pi * 32.0) * 0.5 + 0.5
        return _height_to_normal(ht, strength=2.4)

    def gen_rust_corrugated(w: int, h: int) -> np.ndarray:
        n = _fbm_2d(h, w, 5, 10, seed=81)
        rust = np.clip((n - 0.48) * 3.0, 0.0, 1.0)
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = 0.42 * (1 - rust) + 0.48 * rust
        arr[..., 1] = 0.44 * (1 - rust) + 0.24 * rust
        arr[..., 2] = 0.46 * (1 - rust) + 0.14 * rust
        return arr

    def gen_stone_parapet(w: int, h: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w]
        n = _fbm_2d(h, w, 4, 14, seed=91)
        row = (y // (h // 6))
        col = ((x + (row % 2) * (w // 8)) // (w // 4))
        mortar = ((y % (h // 6)) < 5) | (((x + (row % 2) * (w // 8)) % (w // 4)) < 5)
        tone = 0.36 + (((row * 17 + col * 31) % 7) / 7.0) * 0.16 + (n - 0.5) * 0.10
        arr = np.ones((h, w, 4), dtype=np.float32)
        arr[..., 0] = np.where(mortar, 0.55, tone * 1.04)
        arr[..., 1] = np.where(mortar, 0.54, tone * 1.00)
        arr[..., 2] = np.where(mortar, 0.50, tone * 0.92)
        return arr

    def gen_foliage_cluster(
        w: int, h: int, kind: str, base_rgb: Tuple[float, float, float], tip_rgb: Tuple[float, float, float], seed: int
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        arr = np.zeros((h, w, 4), dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        u = xx / float(w)
        v = yy / float(h)
        alpha = np.zeros((h, w), dtype=np.float32)
        shade = np.zeros((h, w), dtype=np.float32)

        if kind == "palm_frond":
            # Central rachis spine + 28 paired curved feathered leaflets
            dx = u - 0.5
            curve = (v - 0.1) ** 2 * 0.04
            rachis = (np.abs(dx - curve) < 0.012) & (v > 0.04) & (v < 0.96)
            alpha = np.where(rachis, 1.0, alpha)
            shade = np.where(rachis, 0.25, shade)
            for i in range(28):
                t = 0.08 + 0.86 * (i / 27.0)
                span = 0.44 * math.sin(math.pi * (i / 27.0) ** 0.78) + 0.04
                for sgn in (-1.0, 1.0):
                    # Line from (0.5, t) outward and slightly upward
                    lx = u - 0.5
                    ly = v - t
                    proj = lx * sgn * 0.92 + ly * 0.38
                    perp = np.abs(-lx * sgn * 0.38 + ly * 0.92)
                    width_l = 0.016 * (1.0 - np.clip(proj / max(span, 0.05), 0.0, 1.0) * 0.75)
                    mask = (proj >= 0.0) & (proj <= span) & (perp <= width_l)
                    alpha = np.where(mask, 1.0, alpha)
                    shade = np.where(mask, np.clip(proj / max(span, 0.05), 0.0, 1.0), shade)
        elif kind == "pine":
            # Fine branching pine twig + dense thin radiating needle sprays
            twig = (np.abs(u - 0.5) < 0.008) & (v > 0.04) & (v < 0.90)
            alpha = np.where(twig, 1.0, alpha)
            shade = np.where(twig, 0.10, shade)
            for b in range(7):
                by = 0.18 + b * 0.11
                for sgn in (-1.0, 1.0):
                    # Sub-branch twig
                    dx = u - 0.5
                    dy = v - by
                    proj = dx * sgn * 0.85 + dy * 0.52
                    perp = np.abs(-dx * sgn * 0.52 + dy * 0.85)
                    b_mask = (proj >= 0.0) & (proj <= 0.30) & (perp <= 0.0045)
                    alpha = np.where(b_mask, 1.0, alpha)
                    shade = np.where(b_mask, 0.15, shade)
                    # Dense fine needles along sub-branch
                    for n_i in range(28):
                        t_b = 0.03 + 0.27 * (n_i / 27.0)
                        cx = 0.5 + sgn * 0.85 * t_b
                        cy = by + 0.52 * t_b
                        ang = math.atan2(0.52, sgn * 0.85) + rng.uniform(-1.15, 1.15)
                        nlen = rng.uniform(0.06, 0.13)
                        ndx = u - cx
                        ndy = v - cy
                        ca, sa = math.cos(ang), math.sin(ang)
                        np_proj = ndx * ca + ndy * sa
                        np_perp = np.abs(-ndx * sa + ndy * ca)
                        n_mask = (np_proj >= 0.0) & (np_proj <= nlen) & (np_perp <= 0.0032)
                        alpha = np.where(n_mask, 1.0, alpha)
                        shade = np.where(n_mask, 0.25 + 0.75 * (np_proj / nlen), shade)
        else:
            # Broadleaf / cypress / juniper / coastal scrub spray
            count = 95 if kind in ("oak", "maple") else 135
            rx = 0.042 if kind in ("oak", "maple") else 0.022
            ry = 0.075 if kind in ("oak", "maple") else 0.048
            for _ in range(count):
                r_rad = math.sqrt(rng.uniform(0.02, 0.95)) * 0.42
                theta = rng.uniform(0, 2 * math.pi)
                cx = 0.5 + math.cos(theta) * r_rad
                cy = 0.5 + math.sin(theta) * r_rad
                ang = theta + rng.uniform(-0.6, 0.6)
                ca, sa = math.cos(ang), math.sin(ang)
                dx = u - cx
                dy = v - cy
                lx = dx * ca + dy * sa
                ly = -dx * sa + dy * ca
                s = rng.uniform(0.7, 1.3)
                d = (lx / (rx * s)) ** 2 + (ly / (ry * s)) ** 2
                mask = d <= 1.0
                alpha = np.where(mask, 1.0, alpha)
                occ = np.clip((r_rad / 0.42) * 0.75 + rng.uniform(0.05, 0.25), 0.0, 1.0)
                shade = np.where(mask, occ, shade)

        # Fill RGB with occluded interior -> sunlit tips
        arr[..., 0] = base_rgb[0] * (1.0 - shade) + tip_rgb[0] * shade
        arr[..., 1] = base_rgb[1] * (1.0 - shade) + tip_rgb[1] * shade
        arr[..., 2] = base_rgb[2] * (1.0 - shade) + tip_rgb[2] * shade
        arr[..., 3] = alpha
        return arr

    specs: List[Tuple[str, int, int, Callable[[int, int], np.ndarray]]] = [
        ("carbon_weave_albedo.png", 512, 512, gen_carbon_albedo),
        ("carbon_weave_normal.png", 512, 512, gen_carbon_normal),
        ("tire_tread_albedo.png", 512, 512, gen_tire_albedo),
        ("tire_tread_normal.png", 512, 512, gen_tire_tread),
        ("galvanized_steel_albedo.png", 512, 512, gen_steel_galvanized),
        ("concrete_weathered_albedo.png", 1024, 1024, gen_concrete_albedo),
        ("concrete_weathered_normal.png", 1024, 1024, gen_concrete_normal),
        ("timber_creosote_albedo.png", 512, 512, gen_timber_albedo),
        ("timber_creosote_normal.png", 512, 512, gen_timber_normal),
        ("bark_pine_albedo.png", 1024, 1024, lambda w, h: gen_bark(w, h, 0.26, 0.16, 0.11, 101)),
        ("bark_pine_normal.png", 1024, 1024, lambda w, h: gen_bark_normal(w, h, 101)),
        ("bark_oak_albedo.png", 1024, 1024, lambda w, h: gen_bark(w, h, 0.24, 0.21, 0.18, 102)),
        ("bark_oak_normal.png", 1024, 1024, lambda w, h: gen_bark_normal(w, h, 102)),
        ("bark_palm_albedo.png", 1024, 1024, lambda w, h: gen_bark(w, h, 0.28, 0.23, 0.18, 103)),
        ("bark_palm_normal.png", 1024, 1024, lambda w, h: gen_bark_normal(w, h, 103)),
        ("rock_granite_albedo.png", 1024, 1024, gen_granite_albedo),
        ("rock_granite_normal.png", 1024, 1024, lambda w, h: _height_to_normal(_fbm_2d(h, w, 5, 14, 53), 3.0)),
        ("rock_sandstone_albedo.png", 1024, 1024, gen_sandstone_albedo),
        ("rock_sandstone_normal.png", 1024, 1024, lambda w, h: _height_to_normal(_fbm_2d(h, w, 5, 12, 62), 3.2)),
        ("rock_basalt_albedo.png", 1024, 1024, gen_basalt_albedo),
        ("rock_basalt_normal.png", 1024, 1024, lambda w, h: _height_to_normal(_fbm_2d(h, w, 5, 14, 72), 3.4)),
        ("chevron_warning_sign.png", 512, 512, gen_chevron),
        ("dot_conspicuity_tape.png", 512, 128, gen_dot_tape),
        ("corrugated_metal_normal.png", 512, 512, gen_corrugated_normal),
        ("rust_corrugated_albedo.png", 512, 512, gen_rust_corrugated),
        ("stone_parapet_albedo.png", 512, 512, gen_stone_parapet),
        ("stone_parapet_normal.png", 512, 512, lambda w, h: _height_to_normal(_fbm_2d(h, w, 4, 14, 92), 2.5)),
        ("foliage_pine_card.png", 1024, 1024, lambda w, h: gen_foliage_cluster(w, h, "pine", (0.06, 0.14, 0.06), (0.15, 0.27, 0.12), 201)),
        ("foliage_cypress_card.png", 1024, 1024, lambda w, h: gen_foliage_cluster(w, h, "cypress", (0.07, 0.15, 0.07), (0.18, 0.28, 0.13), 202)),
        ("foliage_oak_card.png", 1024, 1024, lambda w, h: gen_foliage_cluster(w, h, "oak", (0.09, 0.17, 0.06), (0.24, 0.34, 0.12), 203)),
        ("foliage_maple_card.png", 1024, 1024, lambda w, h: gen_foliage_cluster(w, h, "maple", (0.10, 0.19, 0.07), (0.25, 0.36, 0.14), 204)),
        ("foliage_palm_frond.png", 1024, 1024, lambda w, h: gen_foliage_cluster(w, h, "palm_frond", (0.09, 0.19, 0.06), (0.22, 0.34, 0.12), 205)),
        ("foliage_juniper_card.png", 1024, 1024, lambda w, h: gen_foliage_cluster(w, h, "juniper", (0.12, 0.17, 0.11), (0.26, 0.31, 0.20), 206)),
        ("foliage_coastal_shrub_card.png", 1024, 1024, lambda w, h: gen_foliage_cluster(w, h, "shrub", (0.12, 0.16, 0.08), (0.31, 0.29, 0.15), 207)),
    ]

    for fname, w, h, fn in specs:
        paths[fname] = generate_texture_if_missing(fname, w, h, fn)
    return paths


# ---------------------------------------------------------------------------
# Shared glTF-Compatible PBR Materials
# ---------------------------------------------------------------------------
def _new_principled_mat(
    name: str,
    base_color: Tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.5,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.05,
    alpha: float = 1.0,
    emission_color: Optional[Tuple[float, float, float, float]] = None,
    emission_strength: float = 0.0,
    blend_method: str = "OPAQUE",
    alpha_threshold: float = 0.45,
    double_sided: bool = False,
    albedo_tex: Optional[Path] = None,
    normal_tex: Optional[Path] = None,
    normal_strength: float = 1.0,
    alpha_cutout: bool = False,
) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (360, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (40, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    set_bsdf(bsdf, "Base Color", base_color)
    set_bsdf(bsdf, "Metallic", metallic)
    set_bsdf(bsdf, "Roughness", roughness)
    if coat_weight > 0.0:
        set_bsdf(bsdf, "Coat Weight", coat_weight)
        set_bsdf(bsdf, "Coat Roughness", coat_roughness)
    if alpha < 1.0:
        set_bsdf(bsdf, "Alpha", alpha)
    if emission_color is not None:
        set_bsdf(bsdf, "Emission Color", emission_color)
        set_bsdf(bsdf, "Emission Strength", emission_strength)

    if hasattr(mat, "blend_method"):
        mat.blend_method = blend_method
    if hasattr(mat, "alpha_threshold"):
        mat.alpha_threshold = alpha_threshold
    mat.use_backface_culling = not double_sided

    if albedo_tex is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.location = (-340, 140)
        tex.image = load_image_cached(albedo_tex, "sRGB")
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_cutout:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])

    if normal_tex is not None:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.location = (-420, -180)
        ntex.image = load_image_cached(normal_tex, "Non-Color")
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-160, -180)
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def get_material(name: str) -> bpy.types.Material:
    """Returns or creates a standardized glTF-ready PBR material by canonical name."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]

    tex_paths = ensure_all_shared_textures()

    presets: Dict[str, Dict[str, Any]] = {
        "Paint_Body_Mat": dict(
            base_color=(0.38, 0.41, 0.45, 1.0),  # Neutral metallic silver (#9AA2AA sRGB -> linear ~0.38)
            metallic=0.68,
            roughness=0.16,
            coat_weight=1.0,
            coat_roughness=0.04,
        ),
        "Paint_Player_Mat": dict(
            base_color=(0.45, 0.03, 0.04, 1.0),  # Deep crimson hero paint
            metallic=0.72,
            roughness=0.15,
            coat_weight=1.0,
            coat_roughness=0.04,
        ),
        "Carbon_Aero_Mat": dict(
            base_color=(0.06, 0.06, 0.07, 1.0),
            metallic=0.20,
            roughness=0.28,
            coat_weight=0.90,
            coat_roughness=0.06,
            albedo_tex=tex_paths["carbon_weave_albedo.png"],
            normal_tex=tex_paths["carbon_weave_normal.png"],
            normal_strength=0.6,
        ),
        "Trim_Dark_Mat": dict(base_color=(0.014, 0.016, 0.022, 1.0), metallic=0.0, roughness=0.56),
        "Wheelwell_Liner_Mat": dict(base_color=(0.006, 0.007, 0.009, 1.0), metallic=0.0, roughness=0.90),
        "Interior_Cabin_Mat": dict(base_color=(0.018, 0.020, 0.024, 1.0), metallic=0.0, roughness=0.82),
        "Tire_Rubber_Mat": dict(
            base_color=(0.014, 0.015, 0.018, 1.0),
            metallic=0.0,
            roughness=0.78,
            albedo_tex=tex_paths["tire_tread_albedo.png"],
            normal_tex=tex_paths["tire_tread_normal.png"],
            normal_strength=0.9,
        ),
        "Alloy_Rim_Mat": dict(base_color=(0.50, 0.53, 0.57, 1.0), metallic=0.92, roughness=0.22),
        "Alloy_Gold_Mat": dict(base_color=(0.58, 0.43, 0.14, 1.0), metallic=0.90, roughness=0.24),
        "Brake_Rotor_Mat": dict(base_color=(0.20, 0.22, 0.24, 1.0), metallic=0.90, roughness=0.30),
        "Brake_Caliper_Mat": dict(base_color=(0.55, 0.02, 0.03, 1.0), metallic=0.35, roughness=0.28, coat_weight=0.8),
        "Brake_Caliper_NPC_Mat": dict(base_color=(0.14, 0.15, 0.17, 1.0), metallic=0.30, roughness=0.42),
        "Chrome_Mat": dict(base_color=(0.72, 0.76, 0.80, 1.0), metallic=1.0, roughness=0.08),
        "Glass_Tinted_Mat": dict(
            base_color=(0.008, 0.014, 0.022, 1.0),
            metallic=0.10,
            roughness=0.05,
            alpha=0.76,
            blend_method="BLEND",
        ),
        "Headlight_Glass_Mat": dict(
            base_color=(0.80, 0.87, 0.94, 1.0),
            metallic=0.0,
            roughness=0.04,
            alpha=0.26,
            blend_method="BLEND",
        ),
        "Headlight_Emitter_Mat": dict(
            base_color=(1.0, 0.96, 0.88, 1.0),
            metallic=0.0,
            roughness=0.12,
            emission_color=(1.0, 0.96, 0.88, 1.0),
            emission_strength=8.0,
        ),
        "Taillight_Emitter_Mat": dict(
            base_color=(0.60, 0.015, 0.02, 1.0),
            metallic=0.0,
            roughness=0.15,
            emission_color=(1.0, 0.02, 0.03, 1.0),
            emission_strength=6.0,
        ),
        "Blinker_Amber_Mat": dict(
            base_color=(0.70, 0.22, 0.01, 1.0),
            metallic=0.0,
            roughness=0.20,
            emission_color=(1.0, 0.34, 0.0, 1.0),
            emission_strength=0.0,
        ),
        "DOT_Tape_Mat": dict(
            base_color=(0.8, 0.8, 0.8, 1.0),
            metallic=0.15,
            roughness=0.30,
            albedo_tex=tex_paths["dot_conspicuity_tape.png"],
        ),
        "Corrugated_Cargo_Mat": dict(
            base_color=(0.64, 0.66, 0.68, 1.0),
            metallic=0.55,
            roughness=0.40,
            normal_tex=tex_paths["corrugated_metal_normal.png"],
            normal_strength=0.8,
        ),
        "Steel_Galvanized_Mat": dict(
            base_color=(0.24, 0.26, 0.28, 1.0),
            metallic=0.78,
            roughness=0.42,
            albedo_tex=tex_paths["galvanized_steel_albedo.png"],
        ),
        "Concrete_Weathered_Mat": dict(
            base_color=(0.28, 0.27, 0.25, 1.0),
            metallic=0.0,
            roughness=0.85,
            albedo_tex=tex_paths["concrete_weathered_albedo.png"],
            normal_tex=tex_paths["concrete_weathered_normal.png"],
            normal_strength=0.75,
        ),
        "Timber_Creosote_Mat": dict(
            base_color=(0.12, 0.09, 0.07, 1.0),
            metallic=0.0,
            roughness=0.88,
            albedo_tex=tex_paths["timber_creosote_albedo.png"],
            normal_tex=tex_paths["timber_creosote_normal.png"],
            normal_strength=1.0,
        ),
        "Bark_Pine_Mat": dict(
            base_color=(0.24, 0.14, 0.09, 1.0),
            metallic=0.0,
            roughness=0.92,
            albedo_tex=tex_paths["bark_pine_albedo.png"],
            normal_tex=tex_paths["bark_pine_normal.png"],
            normal_strength=1.2,
        ),
        "Bark_Oak_Mat": dict(
            base_color=(0.22, 0.19, 0.16, 1.0),
            metallic=0.0,
            roughness=0.92,
            albedo_tex=tex_paths["bark_oak_albedo.png"],
            normal_tex=tex_paths["bark_oak_normal.png"],
            normal_strength=1.2,
        ),
        "Bark_Palm_Mat": dict(
            base_color=(0.26, 0.21, 0.16, 1.0),
            metallic=0.0,
            roughness=0.90,
            albedo_tex=tex_paths["bark_palm_albedo.png"],
            normal_tex=tex_paths["bark_palm_normal.png"],
            normal_strength=1.1,
        ),
        "Cactus_Skin_Mat": dict(base_color=(0.14, 0.21, 0.11, 1.0), metallic=0.0, roughness=0.78),
        "Foliage_Alpha_Pine_Mat": dict(
            base_color=(1.0, 1.0, 1.0, 1.0),
            roughness=0.78,
            blend_method="CLIP",
            alpha_threshold=0.45,
            double_sided=True,
            albedo_tex=tex_paths["foliage_pine_card.png"],
            alpha_cutout=True,
        ),
        "Foliage_Alpha_Cypress_Mat": dict(
            base_color=(1.0, 1.0, 1.0, 1.0),
            roughness=0.76,
            blend_method="CLIP",
            alpha_threshold=0.45,
            double_sided=True,
            albedo_tex=tex_paths["foliage_cypress_card.png"],
            alpha_cutout=True,
        ),
        "Foliage_Alpha_Oak_Mat": dict(
            base_color=(1.0, 1.0, 1.0, 1.0),
            roughness=0.72,
            blend_method="CLIP",
            alpha_threshold=0.45,
            double_sided=True,
            albedo_tex=tex_paths["foliage_oak_card.png"],
            alpha_cutout=True,
        ),
        "Foliage_Alpha_Maple_Mat": dict(
            base_color=(1.0, 1.0, 1.0, 1.0),
            roughness=0.72,
            blend_method="CLIP",
            alpha_threshold=0.45,
            double_sided=True,
            albedo_tex=tex_paths["foliage_maple_card.png"],
            alpha_cutout=True,
        ),
        "Foliage_Alpha_Palm_Mat": dict(
            base_color=(1.0, 1.0, 1.0, 1.0),
            roughness=0.70,
            blend_method="CLIP",
            alpha_threshold=0.42,
            double_sided=True,
            albedo_tex=tex_paths["foliage_palm_frond.png"],
            alpha_cutout=True,
        ),
        "Foliage_Alpha_Juniper_Mat": dict(
            base_color=(1.0, 1.0, 1.0, 1.0),
            roughness=0.82,
            blend_method="CLIP",
            alpha_threshold=0.45,
            double_sided=True,
            albedo_tex=tex_paths["foliage_juniper_card.png"],
            alpha_cutout=True,
        ),
        "Foliage_Alpha_CoastalShrub_Mat": dict(
            base_color=(1.0, 1.0, 1.0, 1.0),
            roughness=0.82,
            blend_method="CLIP",
            alpha_threshold=0.45,
            double_sided=True,
            albedo_tex=tex_paths["foliage_coastal_shrub_card.png"],
            alpha_cutout=True,
        ),
        "Rock_Granite_Mat": dict(
            base_color=(0.35, 0.36, 0.34, 1.0),
            roughness=0.88,
            albedo_tex=tex_paths["rock_granite_albedo.png"],
            normal_tex=tex_paths["rock_granite_normal.png"],
            normal_strength=1.1,
        ),
        "Rock_Sandstone_Mat": dict(
            base_color=(0.55, 0.25, 0.14, 1.0),
            roughness=0.86,
            albedo_tex=tex_paths["rock_sandstone_albedo.png"],
            normal_tex=tex_paths["rock_sandstone_normal.png"],
            normal_strength=1.2,
        ),
        "Rock_Basalt_Dry_Mat": dict(
            base_color=(0.14, 0.15, 0.17, 1.0),
            roughness=0.85,
            albedo_tex=tex_paths["rock_basalt_albedo.png"],
            normal_tex=tex_paths["rock_basalt_normal.png"],
            normal_strength=1.3,
        ),
        "Rock_Basalt_Wet_Mat": dict(
            base_color=(0.06, 0.065, 0.075, 1.0),
            roughness=0.14,
            coat_weight=0.8,
            coat_roughness=0.06,
            albedo_tex=tex_paths["rock_basalt_albedo.png"],
            normal_tex=tex_paths["rock_basalt_normal.png"],
            normal_strength=1.2,
        ),
        "Safety_Orange_PVC_Mat": dict(base_color=(0.88, 0.18, 0.02, 1.0), roughness=0.40),
        "Retro_White_Mat": dict(
            base_color=(0.92, 0.94, 0.96, 1.0),
            roughness=0.24,
            emission_color=(0.92, 0.94, 0.96, 1.0),
            emission_strength=0.25,
        ),
        "Highway_Sign_Green_Mat": dict(base_color=(0.02, 0.22, 0.10, 1.0), roughness=0.38, metallic=0.1),
        "Chevron_Warning_Mat": dict(
            base_color=(1.0, 1.0, 1.0, 1.0),
            roughness=0.32,
            albedo_tex=tex_paths["chevron_warning_sign.png"],
        ),
        "Rust_Tank_Mat": dict(
            base_color=(0.5, 0.45, 0.42, 1.0),
            metallic=0.48,
            roughness=0.64,
            albedo_tex=tex_paths["rust_corrugated_albedo.png"],
            normal_tex=tex_paths["corrugated_metal_normal.png"],
            normal_strength=0.9,
        ),
        "Stone_Parapet_Mat": dict(
            base_color=(0.45, 0.43, 0.39, 1.0),
            roughness=0.88,
            albedo_tex=tex_paths["stone_parapet_albedo.png"],
            normal_tex=tex_paths["stone_parapet_normal.png"],
            normal_strength=1.1,
        ),
        "Crane_Industrial_Red_Mat": dict(base_color=(0.32, 0.045, 0.025, 1.0), metallic=0.45, roughness=0.48),
        "Crane_Slate_Mat": dict(base_color=(0.11, 0.13, 0.15, 1.0), metallic=0.55, roughness=0.46),
        "Aviation_Beacon_Mat": dict(
            base_color=(0.8, 0.02, 0.02, 1.0),
            roughness=0.18,
            emission_color=(1.0, 0.04, 0.02, 1.0),
            emission_strength=10.0,
        ),
        "Neon_Cyan_Mat": dict(
            base_color=(0.10, 0.72, 0.96, 1.0),
            roughness=0.15,
            emission_color=(0.16, 0.78, 1.0, 1.0),
            emission_strength=6.5,
        ),
        "Neon_Magenta_Mat": dict(
            base_color=(0.95, 0.14, 0.38, 1.0),
            roughness=0.15,
            emission_color=(1.0, 0.18, 0.44, 1.0),
            emission_strength=6.5,
        ),
        "Canopy_Light_Mat": dict(
            base_color=(0.95, 0.97, 1.0, 1.0),
            roughness=0.12,
            emission_color=(0.95, 0.97, 1.0, 1.0),
            emission_strength=7.0,
        ),
        "Sail_Dacron_Mat": dict(base_color=(0.82, 0.80, 0.75, 1.0), roughness=0.72, double_sided=True),
        "Hull_Fiberglass_Mat": dict(base_color=(0.76, 0.77, 0.78, 1.0), roughness=0.22, coat_weight=0.8),
        "Ceramic_Insulator_Mat": dict(base_color=(0.55, 0.68, 0.72, 1.0), roughness=0.14, coat_weight=0.9),
        "Safety_Yellow_Mat": dict(base_color=(0.85, 0.52, 0.02, 1.0), roughness=0.38),
    }
    kw = presets.get(name, dict(base_color=(0.5, 0.5, 0.5, 1.0), roughness=0.5))
    return _new_principled_mat(name, **kw)


# ---------------------------------------------------------------------------
# Preview Studio Rendering
# ---------------------------------------------------------------------------
def _choose_render_engine() -> str:
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    for candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"):
        if candidate in engines:
            return candidate
    return engines[0]


def render_preview(
    name: str,
    objects: Sequence[bpy.types.Object],
    views: Sequence[str] = ("34",),
) -> List[str]:
    """Renders 960x540 studio verification PNGs and cleans up temporary studio objects."""
    ensure_dirs()
    mn, mx = compute_world_bounds(objects)
    center = (mn + mx) * 0.5
    ext = mx - mn
    radius = max(0.4, ext.length * 0.5)

    created_objs: List[bpy.types.Object] = []
    created_mats: List[bpy.types.Material] = []

    # Studio floor plane at min Z
    floor_z = min(0.0, mn.z)
    bpy.ops.mesh.primitive_plane_add(size=max(40.0, radius * 10.0), location=(center.x, center.y, floor_z - 0.002))
    floor = bpy.context.active_object
    floor.name = "_Studio_Floor"
    floor_mat = _new_principled_mat("_Studio_Floor_Mat", base_color=(0.14, 0.15, 0.17, 1.0), roughness=0.78)
    floor.data.materials.append(floor_mat)
    created_objs.append(floor)
    created_mats.append(floor_mat)

    # 3-Point Softbox Studio Lighting
    def add_area_light(lname: str, loc: Vector, energy: float, color: Tuple[float, float, float], size: float) -> None:
        ldata = bpy.data.lights.new(name=lname, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.size = size
        lobj = bpy.data.objects.new(name=lname, object_data=ldata)
        bpy.context.scene.collection.objects.link(lobj)
        lobj.location = loc
        direction = (center - loc).normalized()
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        created_objs.append(lobj)

    scale_e = (radius / 2.5) ** 2
    add_area_light("_Studio_Key", center + Vector((radius * 2.2, radius * 2.4, radius * 2.1)), 650.0 * scale_e, (1.0, 0.98, 0.95), radius * 1.4)
    add_area_light("_Studio_Fill", center + Vector((-radius * 2.4, radius * 1.5, radius * 1.2)), 260.0 * scale_e, (0.85, 0.92, 1.0), radius * 1.8)
    add_area_light("_Studio_Rim", center + Vector((-radius * 1.2, -radius * 2.6, radius * 1.8)), 420.0 * scale_e, (1.0, 0.92, 0.84), radius * 1.2)

    # World background
    prev_world = bpy.context.scene.world
    studio_world = bpy.data.worlds.new("_Studio_World")
    studio_world.use_nodes = True
    bg = studio_world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.16, 0.18, 0.21, 1.0)
        bg.inputs[1].default_value = 0.85
    bpy.context.scene.world = studio_world

    # Camera
    cam_data = bpy.data.cameras.new("_Studio_Cam")
    cam_data.lens = 45.0
    cam_data.clip_end = 500.0
    cam_obj = bpy.data.objects.new("_Studio_Cam", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    created_objs.append(cam_obj)

    scene = bpy.context.scene
    scene.camera = cam_obj
    scene.render.engine = _choose_render_engine()
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 16

    view_dirs = {
        "34": Vector((0.78, 0.86, 0.42)).normalized(),   # Front-right 3/4 (+Y is front in Blender)
        "side": Vector((1.0, 0.0, 0.10)).normalized(),
        "rear": Vector((-0.78, -0.86, 0.42)).normalized(),
    }

    dist = max(radius * 2.65, ext.z * 2.35, ext.x * 1.45, ext.y * 1.45) + 0.6
    out_paths: List[str] = []
    for vkey in views:
        vdir = view_dirs.get(vkey, view_dirs["34"])
        cam_obj.location = center + vdir * dist
        look_dir = (center - cam_obj.location).normalized()
        cam_obj.rotation_euler = look_dir.to_track_quat("-Z", "Y").to_euler()
        png_path = PREVIEWS_DIR / f"{name}_{vkey}.png"
        scene.render.filepath = str(png_path)
        bpy.ops.render.render(write_still=True)
        out_paths.append(str(png_path).replace("\\", "/"))

    # Cleanup studio objects & world
    scene.world = prev_world
    if studio_world.users == 0:
        bpy.data.worlds.remove(studio_world)
    for obj in created_objs:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if isinstance(data, bpy.types.Mesh) and data.users == 0:
            bpy.data.meshes.remove(data)
        elif isinstance(data, bpy.types.Light) and data.users == 0:
            bpy.data.lights.remove(data)
        elif isinstance(data, bpy.types.Camera) and data.users == 0:
            bpy.data.cameras.remove(data)
    for mat in created_mats:
        if mat.users == 0:
            bpy.data.materials.remove(mat)

    return out_paths


# ---------------------------------------------------------------------------
# Export, Manifest & Resume Helpers
# ---------------------------------------------------------------------------
def _count_tris_verts(objects: Sequence[bpy.types.Object]) -> Tuple[int, int]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total_tris = 0
    total_verts = 0
    for obj in objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        mesh.calc_loop_triangles()
        total_tris += len(mesh.loop_triangles)
        total_verts += len(mesh.vertices)
        eval_obj.to_mesh_clear()
    return total_tris, total_verts


def _human_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.1f} KB"
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MB"


def load_manifest() -> Dict[str, Any]:
    if MANIFEST_PATH.exists():
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "project": "APEX INFINITE",
        "blenderVersion": bpy.app.version_string,
        "gltfForwardAxis": FORWARD_AXIS,
        "dracoEnabled": True,
        "imageFormat": "WEBP",
        "updatedAt": "",
        "assets": [],
    }


def is_asset_done(name: str, category: str) -> bool:
    glb = MODELS_DIR / category / f"{name}.glb"
    blend = SOURCES_DIR / category / f"{name}.blend"
    if not (glb.exists() and glb.stat().st_size > 10240 and blend.exists() and blend.stat().st_size > 10240):
        return False
    manifest = load_manifest()
    return any(a.get("name") == name and a.get("status") == "verified" for a in manifest.get("assets", []))


def export_asset(
    asset_id: int,
    name: str,
    category: str,
    root_objects: Sequence[bpy.types.Object],
    preview_paths: List[str],
    anchors_blender: Optional[Dict[str, Any]] = None,
    origin_ground_offset: float = 0.0,
    notes: str = "",
    use_draco: bool = True,
) -> Dict[str, Any]:
    ensure_dirs()
    blend_path = SOURCES_DIR / category / f"{name}.blend"
    glb_path = MODELS_DIR / category / f"{name}.glb"

    # Pack generated textures so .blend is portable
    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    # Select hierarchy for export
    bpy.ops.object.select_all(action="DESELECT")
    export_set: List[bpy.types.Object] = []
    for obj in root_objects:
        obj.select_set(True)
        export_set.append(obj)
        for ch in obj.children_recursive:
            ch.select_set(True)
            export_set.append(ch)
    if export_set:
        bpy.context.view_layer.objects.active = export_set[0]

    rna_props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    kwargs: Dict[str, Any] = {
        "filepath": str(glb_path),
        "export_format": "GLB",
        "use_selection": True,
        "export_apply": True,
        "export_yup": True,
        "export_texcoords": True,
        "export_normals": True,
        "export_materials": "EXPORT",
    }
    if "export_image_format" in rna_props:
        kwargs["export_image_format"] = "WEBP"
    draco_used = False
    if use_draco and "export_draco_mesh_compression_enable" in rna_props:
        kwargs["export_draco_mesh_compression_enable"] = True
        if "export_draco_mesh_compression_level" in rna_props:
            kwargs["export_draco_mesh_compression_level"] = 6
        if "export_draco_position_quantization" in rna_props:
            kwargs["export_draco_position_quantization"] = 14
        if "export_draco_normal_quantization" in rna_props:
            kwargs["export_draco_normal_quantization"] = 10
        if "export_draco_texcoord_quantization" in rna_props:
            kwargs["export_draco_texcoord_quantization"] = 12
        draco_used = True

    bpy.ops.export_scene.gltf(**kwargs)

    # Metrics & Y-up bounds
    tris, verts = _count_tris_verts(export_set)
    mn_b, mx_b = compute_world_bounds(export_set)
    # Convert Blender bounds -> glTF Y-up bounds (x, z, -y)
    g_min = {"x": round(mn_b.x, 4), "y": round(mn_b.z, 4), "z": round(-mx_b.y, 4)}
    g_max = {"x": round(mx_b.x, 4), "y": round(mx_b.z, 4), "z": round(-mn_b.y, 4)}
    dims = {
        "width": round(g_max["x"] - g_min["x"], 3),
        "height": round(g_max["y"] - g_min["y"], 3),
        "length": round(g_max["z"] - g_min["z"], 3),
    }

    mat_names = sorted(
        {
            slot.material.name
            for obj in export_set
            if obj.type == "MESH"
            for slot in obj.material_slots
            if slot.material is not None
        }
    )
    child_names = [obj.name for obj in export_set]
    file_bytes = glb_path.stat().st_size

    entry: Dict[str, Any] = {
        "id": asset_id,
        "name": name,
        "category": category,
        "status": "verified",
        "integrated": False,
        "glbAbsolutePath": str(glb_path).replace("\\", "/"),
        "glbWebPath": f"/models/{category}/{name}.glb",
        "blendAbsolutePath": str(blend_path).replace("\\", "/"),
        "previewPaths": preview_paths,
        "triangleCount": tris,
        "vertexCount": verts,
        "fileSizeBytes": file_bytes,
        "fileSizeHuman": _human_size(file_bytes),
        "dimensionsMeters": dims,
        "boundsMin": g_min,
        "boundsMax": g_max,
        "originGroundOffset": round(origin_ground_offset, 4),
        "forwardAxis": FORWARD_AXIS,
        "dracoCompressed": draco_used,
        "materials": mat_names,
        "childNodes": child_names,
        "anchors": convert_anchors_to_gltf(anchors_blender or {}),
        "notes": notes,
    }

    manifest = load_manifest()
    manifest["blenderVersion"] = bpy.app.version_string
    manifest["gltfForwardAxis"] = FORWARD_AXIS
    manifest["dracoEnabled"] = draco_used
    manifest["updatedAt"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    assets = [a for a in manifest.get("assets", []) if a.get("name") != name]
    assets.append(entry)
    assets.sort(key=lambda a: int(a.get("id", 999)))
    manifest["assets"] = assets

    tmp_path = MANIFEST_PATH.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_path, MANIFEST_PATH)

    return entry
