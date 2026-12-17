"""Category C: Geological Rocks & Cliffs (Assets 17-20)."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_utils as eu


def _hash3(x: int, y: int, z: int, seed: int) -> float:
    n = (x * 374761393 + y * 668265263 + z * 2147483647 + seed * 1442695041) & 0x7FFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0x7FFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0x1000000)


def _noise3(p: Vector, seed: int) -> float:
    ix, iy, iz = math.floor(p.x), math.floor(p.y), math.floor(p.z)
    fx, fy, fz = p.x - ix, p.y - iy, p.z - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    def c(dx: int, dy: int, dz: int) -> float:
        return _hash3(ix + dx, iy + dy, iz + dz, seed)

    x00 = c(0, 0, 0) * (1 - ux) + c(1, 0, 0) * ux
    x10 = c(0, 1, 0) * (1 - ux) + c(1, 1, 0) * ux
    x01 = c(0, 0, 1) * (1 - ux) + c(1, 0, 1) * ux
    x11 = c(0, 1, 1) * (1 - ux) + c(1, 1, 1) * ux
    y0 = x00 * (1 - uy) + x10 * uy
    y1 = x01 * (1 - uy) + x11 * uy
    return y0 * (1 - uz) + y1 * uz


def _ridged_fbm(p: Vector, seed: int, octaves: int = 4) -> float:
    val = 0.0
    amp = 0.55
    freq = 1.0
    for o in range(octaves):
        n = _noise3(p * freq, seed + o * 31)
        ridge = 1.0 - abs(n * 2.0 - 1.0)
        val += ridge * ridge * amp
        freq *= 2.08
        amp *= 0.48
    return val


def _build_rock_mesh(
    name: str,
    size_xyz: Tuple[float, float, float],
    subdivisions: int,
    seed: int,
    mat_name: str,
    strata_strength: float = 0.0,
    undercut_tidal: bool = False,
    flat_top: bool = False,
    n_planes: int = 6,
    wet_mat_name: Optional[str] = None,
    wet_band_frac: float = 0.28,
) -> Tuple[bpy.types.Object, float]:
    rng = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=1.0)

    planes: List[Tuple[Vector, float]] = []
    for _ in range(n_planes):
        n = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.4, 1.0))).normalized()
        d = rng.uniform(0.58, 0.86)
        planes.append((n, d))

    sx, sy, sz = size_xyz[0] * 0.5, size_xyz[1] * 0.5, size_xyz[2] * 0.5

    for v in bm.verts:
        p = v.co.copy()
        fbm = _ridged_fbm(p * 1.45, seed, octaves=4)
        rad = 0.72 + 0.44 * fbm

        # Planar geological fracture clipping
        for pn, pd in planes:
            proj = p.dot(pn)
            if proj > pd:
                p -= pn * (proj - pd) * 0.78

        p *= rad

        # Horizontal strata shelves for sandstone mesas / sea stacks
        if strata_strength > 0.0:
            step = math.sin(p.z * 9.5 + _noise3(p * 2.0, seed + 99) * 1.6)
            p.x *= 1.0 + strata_strength * step
            p.y *= 1.0 + strata_strength * step

        # Flattened mesa / road-cut outcrop top
        if flat_top and p.z > 0.45:
            p.z = 0.45 + (p.z - 0.45) * 0.22

        # Coastal wave-cut notch near lower tidal zone
        if undercut_tidal and -0.68 < p.z < -0.15:
            notch = 1.0 - 0.26 * math.sin(math.pi * (p.z + 0.68) / 0.53)
            p.x *= notch
            p.y *= notch

        v.co = Vector((p.x * sx, p.y * sy, p.z * sz))

    # Triplanar/cylindrical clean UVs
    uv_l = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        for lp in f.loops:
            co = lp.vert.co
            if abs(n.z) > 0.65:
                lp[uv_l].uv = (co.x / max(sx * 2, 1.0) + 0.5, co.y / max(sy * 2, 1.0) + 0.5)
            else:
                ang = math.atan2(co.y, co.x) / (2.0 * math.pi) + 0.5
                lp[uv_l].uv = (ang * 2.0, co.z / max(sz * 2, 1.0) + 0.5)

    # Assign wet lower tidal material band if requested
    zs = [v.co.z for v in bm.verts]
    min_z, max_z = min(zs), max(zs)
    height = max(0.1, max_z - min_z)
    if wet_mat_name is not None:
        wet_thresh = min_z + height * wet_band_frac
        for f in bm.faces:
            fz = sum(v.co.z for v in f.verts) / len(f.verts)
            f.material_index = 1 if fz <= wet_thresh else 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(eu.get_material(mat_name))
    if wet_mat_name is not None:
        mesh.materials.append(eu.get_material(wet_mat_name))

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    eu.apply_smooth_by_angle(obj, 52.0)

    embed_offset = round(height * 0.30, 4)
    return obj, embed_offset


def build_geology_asset(
    asset_id: int,
    name: str,
    size_xyz: Tuple[float, float, float],
    subdivisions: int,
    seed: int,
    mat_name: str,
    strata_strength: float = 0.0,
    undercut_tidal: bool = False,
    flat_top: bool = False,
    n_planes: int = 6,
    wet_mat_name: Optional[str] = None,
    notes: str = "",
    force: bool = False,
) -> Dict:
    if not force and eu.is_asset_done(name, "geology"):
        print(f"[{asset_id:02d}/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    obj, embed_offset = _build_rock_mesh(
        "Rock_Mesh", size_xyz, subdivisions, seed, mat_name,
        strata_strength=strata_strength, undercut_tidal=undercut_tidal,
        flat_top=flat_top, n_planes=n_planes, wet_mat_name=wet_mat_name,
    )
    eu.recalc_normals_and_ground([obj], ground_z=0.0, center_xy=True, embed_offset=embed_offset)
    previews = eu.render_preview(name, [obj], views=("34",))
    entry = eu.export_asset(
        asset_id=asset_id, name=name, category="geology", root_objects=[obj],
        preview_paths=previews, anchors_blender={"extra": {"embedOffset": embed_offset}},
        origin_ground_offset=embed_offset, notes=notes,
    )
    print(f"[{asset_id:02d}/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_all_geology(force: bool = False) -> None:
    build_geology_asset(
        17, "rock-granite-boulder-a", (3.2, 2.8, 2.1), 5, 301, "Rock_Granite_Mat",
        n_planes=7, notes="Angular alpine granite boulder with fractured faces; origin 30% above base.", force=force,
    )
    build_geology_asset(
        18, "rock-granite-boulder-b", (5.2, 4.0, 2.6), 5, 302, "Rock_Granite_Mat",
        strata_strength=0.06, flat_top=True, n_planes=6,
        notes="Wide flat-topped road-cut granite outcrop; origin 30% above base.", force=force,
    )
    build_geology_asset(
        19, "rock-red-sandstone-mesa", (14.0, 10.5, 8.2), 5, 303, "Rock_Sandstone_Mat",
        strata_strength=0.14, flat_top=True, n_planes=8,
        notes="Stratified Navajo red sandstone bluff mesa with flat shelves; origin 30% above base.", force=force,
    )
    build_geology_asset(
        20, "rock-coastal-sea-stack", (10.0, 8.8, 12.5), 5, 304, "Rock_Basalt_Dry_Mat",
        strata_strength=0.08, undercut_tidal=True, n_planes=7, wet_mat_name="Rock_Basalt_Wet_Mat",
        notes="Ocean-eroded coastal sea stack with lower wave-cut notch & glossy wet tidal band.", force=force,
    )


if __name__ == "__main__":
    build_all_geology()
