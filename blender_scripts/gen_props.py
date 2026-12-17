"""Category D: Highway Infrastructure & Streetlights (Assets 21-28)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_utils as eu


def _add_tube(bm: bmesh.types.BMesh, pts: Sequence[Vector], radii: Sequence[float], segs: int = 12, mat_idx: int = 0) -> None:
    rings: List[List[bmesh.types.BMVert]] = []
    prev_t = Vector((0, 0, 1))
    ref_x = Vector((1, 0, 0))
    for i, (pt, rad) in enumerate(zip(pts, radii)):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        q = prev_t.rotation_difference(t)
        ref_x = (q @ ref_x).normalized()
        ref_y = t.cross(ref_x).normalized()
        prev_t = t
        rings.append([bm.verts.new(pt + (ref_x * math.cos((s / segs) * 2 * math.pi) + ref_y * math.sin((s / segs) * 2 * math.pi)) * rad) for s in range(segs)])
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(segs):
            ns = (s + 1) % segs
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            f.material_index = mat_idx
    if len(rings[0]) >= 3:
        f0 = bm.faces.new(rings[0][::-1])
        f0.material_index = mat_idx
        f1 = bm.faces.new(rings[-1])
        f1.material_index = mat_idx


def _add_box(bm: bmesh.types.BMesh, c: Tuple[float, float, float], s: Tuple[float, float, float], rot: Tuple[float, float, float] = (0, 0, 0), mat_idx: int = 0) -> None:
    res = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, verts=res["verts"], vec=s)
    if any(abs(a) > 1e-4 for a in rot):
        bmesh.ops.rotate(bm, verts=res["verts"], cent=(0, 0, 0), matrix=Euler(rot, "XYZ").to_matrix())
    bmesh.ops.translate(bm, verts=res["verts"], vec=c)
    for v in res["verts"]:
        for f in v.link_faces:
            f.material_index = mat_idx


def _add_cyl(bm: bmesh.types.BMesh, c: Tuple[float, float, float], r1: float, r2: float, depth: float, segs: int = 12, rot: Tuple[float, float, float] = (0, 0, 0), mat_idx: int = 0) -> None:
    res = bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth,
        matrix=Matrix.Translation(c) @ Euler(rot, "XYZ").to_matrix().to_4x4(),
    )
    for v in res["verts"]:
        for f in v.link_faces:
            f.material_index = mat_idx


def _box_uv_bm(bm: bmesh.types.BMesh, scale: float = 0.5) -> None:
    uv_l = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        for lp in f.loops:
            p = lp.vert.co
            if abs(n.x) >= abs(n.y) and abs(n.x) >= abs(n.z):
                lp[uv_l].uv = (p.y * scale, p.z * scale)
            elif abs(n.y) >= abs(n.x) and abs(n.y) >= abs(n.z):
                lp[uv_l].uv = (p.x * scale, p.z * scale)
            else:
                lp[uv_l].uv = (p.x * scale, p.y * scale)


def _finish_mesh(name: str, bm: bmesh.types.BMesh, mat_names: Sequence[str], bevel: float = 0.0) -> bpy.types.Object:
    if bevel > 0 and len(bm.edges) > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=1, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _box_uv_bm(bm)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for mn in mat_names:
        mesh.materials.append(eu.get_material(mn))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    eu.apply_smooth_by_angle(obj, 38.0)
    return obj


# ---------------------------------------------------------------------------
# Assets 21-28
# ---------------------------------------------------------------------------
def build_asset_21_lamp_cobra(force: bool = False) -> Dict:
    name = "lamp-cobra-highway"
    if not force and eu.is_asset_done(name, "props"):
        print(f"[21/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # Octagonal concrete foundation + 4 bolted anchor nuts + flange collar
    _add_cyl(bm, (0, 0, 0.25), 0.34, 0.32, 0.50, segs=8, mat_idx=0)
    _add_cyl(bm, (0, 0, 0.52), 0.22, 0.22, 0.04, segs=12, mat_idx=1)
    for ax, ay in ((-0.16, -0.16), (0.16, -0.16), (-0.16, 0.16), (0.16, 0.16)):
        _add_cyl(bm, (ax, ay, 0.55), 0.024, 0.024, 0.05, segs=6, mat_idx=1)
    # Tapered 12-seg galvanized pole (up to 9.4m) + wiring hatch
    _add_cyl(bm, (0, 0, 4.95), 0.14, 0.075, 8.90, segs=12, mat_idx=1)
    _add_box(bm, (0.0, -0.12, 1.35), (0.11, 0.04, 0.34), mat_idx=2)
    # Curved cantilevered davit arm reaching +X 2.8m, peak 10.1m
    arm_pts = [
        Vector((0.0, 0.0, 9.25)), Vector((0.35, 0.0, 9.75)), Vector((1.05, 0.0, 10.08)),
        Vector((1.95, 0.0, 10.12)), Vector((2.68, 0.0, 9.98)),
    ]
    _add_tube(bm, arm_pts, [0.068, 0.062, 0.055, 0.048, 0.042], segs=12, mat_idx=1)
    # Cobra-head luminaire shell with cooling fins
    _add_box(bm, (2.98, 0.0, 9.98), (0.76, 0.34, 0.14), rot=(0, 0.08, 0), mat_idx=1)
    for fx in (2.78, 2.90, 3.02, 3.14):
        _add_box(bm, (fx, 0.0, 10.06), (0.03, 0.28, 0.04), rot=(0, 0.08, 0), mat_idx=2)

    pole_obj = _finish_mesh("Lamp_Structure", bm, ("Concrete_Weathered_Mat", "Steel_Galvanized_Mat", "Trim_Dark_Mat"), bevel=0.004)

    bm_l = bmesh.new()
    _add_box(bm_l, (3.06, 0.0, 9.90), (0.48, 0.24, 0.04), rot=(0, 0.08, 0), mat_idx=0)
    lens_obj = _finish_mesh("Lamp_Lens", bm_l, ("Headlight_Emitter_Mat",))

    objs = [pole_obj, lens_obj]
    shift = eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=False, embed_offset=0.0)
    bulb = Vector((3.06, 0.0, 9.86)) + shift
    previews = eu.render_preview(name, objs, views=("34",))
    entry = eu.export_asset(
        21, name, "props", objs, previews,
        {"extra": {"bulbPos": [bulb.x, bulb.y, bulb.z]}}, 0.0,
        "10.2m cobra-head highway streetlight; Lamp_Lens emissive & bulbPos anchor.",
    )
    print(f"[21/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_22_lamp_median_twin(force: bool = False) -> Dict:
    name = "lamp-median-twin-led"
    if not force and eu.is_asset_done(name, "props"):
        print(f"[22/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    _add_box(bm, (0, 0, 0.35), (0.72, 0.72, 0.70), mat_idx=0)
    _add_cyl(bm, (0, 0, 0.72), 0.24, 0.24, 0.05, segs=12, mat_idx=1)
    _add_cyl(bm, (0, 0, 5.45), 0.16, 0.09, 9.50, segs=12, mat_idx=1)
    for sgn in (-1.0, 1.0):
        arm_pts = [Vector((0, 0, 9.85)), Vector((sgn * 1.1, 0, 10.45)), Vector((sgn * 2.4, 0, 10.72))]
        _add_tube(bm, arm_pts, [0.065, 0.055, 0.045], segs=10, mat_idx=1)
        # Diagonal gusset truss brace
        _add_tube(bm, [Vector((0, 0, 9.05)), Vector((sgn * 1.25, 0, 10.45))], [0.03, 0.03], segs=8, mat_idx=1)
        # Slim rectangular finned LED head
        _add_box(bm, (sgn * 2.75, 0, 10.72), (0.82, 0.38, 0.10), rot=(0, -sgn * 0.06, 0), mat_idx=2)
    pole_obj = _finish_mesh("Lamp_Structure", bm, ("Concrete_Weathered_Mat", "Steel_Galvanized_Mat", "Trim_Dark_Mat"), bevel=0.005)

    bm_ll = bmesh.new()
    _add_box(bm_ll, (-2.80, 0, 10.66), (0.64, 0.28, 0.03), rot=(0, 0.06, 0))
    lens_l = _finish_mesh("Lamp_Lens_L", bm_ll, ("Headlight_Emitter_Mat",))

    bm_lr = bmesh.new()
    _add_box(bm_lr, (2.80, 0, 10.66), (0.64, 0.28, 0.03), rot=(0, -0.06, 0))
    lens_r = _finish_mesh("Lamp_Lens_R", bm_lr, ("Headlight_Emitter_Mat",))

    objs = [pole_obj, lens_l, lens_r]
    shift = eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, objs, views=("34",))
    entry = eu.export_asset(
        22, name, "props", objs, previews,
        {"extra": {"bulbPosL": [(-2.80 + shift.x), shift.y, 10.62 + shift.z], "bulbPosR": [(2.80 + shift.x), shift.y, 10.62 + shift.z]}}, 0.0,
        "11m Metropolis twin-arm median LED streetlight with truss gussets.",
    )
    print(f"[22/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_23_utility_pole(force: bool = False) -> Dict:
    name = "prop-utility-pole"
    if not force and eu.is_asset_done(name, "props"):
        print(f"[23/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # Tapered creosote timber pole (9.5m)
    _add_cyl(bm, (0, 0, 4.75), 0.19, 0.12, 9.50, segs=12, mat_idx=0)
    # Twin horizontal wooden cross-arms at Z=8.25 & Z=8.95
    for cz in (8.25, 8.95):
        _add_box(bm, (0, 0.14, cz), (2.75, 0.11, 0.12), mat_idx=0)
        # Steel V-braces
        _add_tube(bm, [Vector((0, 0.11, cz - 0.52)), Vector((-0.78, 0.12, cz))], [0.016, 0.016], segs=6, mat_idx=1)
        _add_tube(bm, [Vector((0, 0.11, cz - 0.52)), Vector((0.78, 0.12, cz))], [0.016, 0.016], segs=6, mat_idx=1)
    # Cylindrical step-down transformer drum + bushings
    _add_cyl(bm, (0.0, -0.38, 6.85), 0.24, 0.24, 0.92, segs=16, mat_idx=1)
    _add_box(bm, (0.0, -0.16, 6.85), (0.14, 0.22, 0.55), mat_idx=1)
    # Side climbing pegs
    for i in range(10):
        sgn = -1.0 if i % 2 == 0 else 1.0
        _add_cyl(bm, (sgn * 0.20, 0, 2.2 + i * 0.55), 0.014, 0.014, 0.18, segs=6, rot=(0, math.pi * 0.5, 0), mat_idx=1)

    # 6 Ribbed ceramic pin insulators
    wire_pts: List[Vector] = []
    for cz in (8.95, 8.25):
        for ix in (-1.18, 0.0, 1.18):
            _add_cyl(bm, (ix, 0.14, cz + 0.11), 0.052, 0.036, 0.14, segs=12, mat_idx=2)
            _add_cyl(bm, (ix, 0.14, cz + 0.15), 0.060, 0.060, 0.025, segs=12, mat_idx=2)
            wire_pts.append(Vector((ix, 0.14, cz + 0.19)))
    # Transformer HV bushings
    for bx in (-0.10, 0.10):
        _add_cyl(bm, (bx, -0.38, 7.42), 0.035, 0.025, 0.24, segs=10, mat_idx=2)

    pole_obj = _finish_mesh("Utility_Pole", bm, ("Timber_Creosote_Mat", "Steel_Galvanized_Mat", "Ceramic_Insulator_Mat"), bevel=0.004)
    shift = eu.recalc_normals_and_ground([pole_obj], ground_z=0.0, center_xy=True, embed_offset=0.0)
    anchors = {"extra": {"wireAnchors": [[(p + shift).x, (p + shift).y, (p + shift).z] for p in wire_pts]}}
    previews = eu.render_preview(name, [pole_obj], views=("34",))
    entry = eu.export_asset(
        23, name, "props", [pole_obj], previews, anchors, 0.0,
        "9.5m creosote timber utility pole with transformer drum, 6 insulators & wireAnchors.",
    )
    print(f"[23/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_24_guardrail(force: bool = False) -> Dict:
    name = "prop-guardrail-segment"
    if not force and eu.is_asset_done(name, "props"):
        print(f"[24/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # Closed W-beam cross-section profile extruded along X from -2.0 to +2.0 (4.0m tileable)
    w_front = [
        (0.0, 0.44), (-0.075, 0.49), (-0.075, 0.56), (0.015, 0.60),
        (-0.075, 0.64), (-0.075, 0.71), (0.0, 0.76),
    ]
    t_w = 0.016
    w_closed = w_front + [(y + t_w, z) for y, z in reversed(w_front)]
    r0 = [bm.verts.new((-2.0, y, z)) for y, z in w_closed]
    r1 = [bm.verts.new((2.0, y, z)) for y, z in w_closed]
    n_p = len(w_closed)
    for i in range(n_p):
        ni = (i + 1) % n_p
        f = bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
        f.material_index = 0
    f_cap0 = bm.faces.new(r0[::-1])
    f_cap1 = bm.faces.new(r1)
    f_cap0.material_index = 0
    f_cap1.material_index = 0

    # 2 I-beam steel posts + wooden offset blocks + splice bolts + reflective tabs
    for px in (-1.0, 1.0):
        _add_box(bm, (px, 0.14, 0.37), (0.018, 0.11, 0.74), mat_idx=0)
        _add_box(bm, (px, 0.08, 0.37), (0.11, 0.018, 0.74), mat_idx=0)
        _add_box(bm, (px, 0.20, 0.37), (0.11, 0.018, 0.74), mat_idx=0)
        _add_box(bm, (px, 0.04, 0.60), (0.14, 0.09, 0.34), mat_idx=1)
        _add_box(bm, (px, -0.02, 0.77), (0.10, 0.02, 0.07), mat_idx=2)
        # Splice bolt heads on rail face
        for bz in (0.52, 0.68):
            _add_cyl(bm, (px, -0.08, bz), 0.016, 0.016, 0.025, segs=6, rot=(math.pi * 0.5, 0, 0), mat_idx=0)

    obj = _finish_mesh("Guardrail_WBeam", bm, ("Steel_Galvanized_Mat", "Timber_Creosote_Mat", "Retro_White_Mat"), bevel=0.002)
    eu.recalc_normals_and_ground([obj], ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, [obj], views=("34",))
    entry = eu.export_asset(
        24, name, "props", [obj], previews, {"extra": {"tileAxis": "X", "tileLengthM": 4.0}}, 0.0,
        "4.0m tileable W-beam guardrail with I-beam posts, offset blocks & reflective tabs.",
    )
    print(f"[24/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_25_jersey_barrier(force: bool = False) -> Dict:
    name = "prop-jersey-barrier"
    if not force and eu.is_asset_done(name, "props"):
        print(f"[25/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # Classic flared Jersey profile extruded along X (-2.0 .. +2.0)
    prof = [
        (-0.31, 0.0), (0.31, 0.0), (0.31, 0.12), (0.18, 0.28),
        (0.09, 0.90), (0.06, 0.92), (-0.06, 0.92), (-0.09, 0.90),
        (-0.18, 0.28), (-0.31, 0.12),
    ]
    for seg_x0, seg_x1 in ((-1.99, -0.01), (0.01, 1.99)):
        r0 = [bm.verts.new((seg_x0, y, z)) for y, z in prof]
        r1 = [bm.verts.new((seg_x1, y, z)) for y, z in prof]
        for i in range(len(prof)):
            ni = (i + 1) % len(prof)
            f = bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
            f.material_index = 0
        f_a = bm.faces.new(r0[::-1])
        f_b = bm.faces.new(r1)
        f_a.material_index = 0
        f_b.material_index = 0
    # Top amber reflector stud
    _add_box(bm, (0.0, 0.0, 0.935), (0.12, 0.08, 0.03), mat_idx=1)

    obj = _finish_mesh("Jersey_Barrier", bm, ("Concrete_Weathered_Mat", "Blinker_Amber_Mat"), bevel=0.008)
    eu.recalc_normals_and_ground([obj], ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, [obj], views=("34",))
    entry = eu.export_asset(
        25, name, "props", [obj], previews, {"extra": {"tileAxis": "X", "tileLengthM": 4.0}}, 0.0,
        "4.0m concrete Jersey barrier with expansion seam & top reflector stud.",
    )
    print(f"[25/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_26_overhead_sign_gantry(force: bool = False) -> Dict:
    name = "prop-overhead-sign-gantry"
    if not force and eu.is_asset_done(name, "props"):
        print(f"[26/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    span = 17.2
    half_s = span * 0.5
    # Twin concrete plinth footings + vertical box towers with X-bracing
    for sx in (-half_s, half_s):
        _add_box(bm, (sx, 0.0, 0.45), (0.95, 1.35, 0.90), mat_idx=0)
        for dy in (-0.38, 0.38):
            _add_cyl(bm, (sx, dy, 4.15), 0.13, 0.12, 6.70, segs=10, mat_idx=1)
        # Tower X-braces
        for zi in range(5):
            z0 = 1.1 + zi * 1.2
            z1 = z0 + 1.2
            _add_tube(bm, [Vector((sx, -0.38, z0)), Vector((sx, 0.38, z1))], [0.03, 0.03], segs=6, mat_idx=1)
            _add_tube(bm, [Vector((sx, 0.38, z0)), Vector((sx, -0.38, z1))], [0.03, 0.03], segs=6, mat_idx=1)

    # Overhead tubular lattice truss bridge (4 longitudinal chords + diagonal bracing)
    for dy in (-0.38, 0.38):
        for dz in (5.95, 7.25):
            _add_cyl(bm, (0.0, dy, dz), 0.095, 0.095, span + 0.3, segs=10, rot=(0, math.pi * 0.5, 0), mat_idx=1)
    n_bays = 12
    for bi in range(n_bays):
        x0 = -half_s + bi * (span / n_bays)
        x1 = x0 + (span / n_bays)
        for dy in (-0.38, 0.38):
            _add_tube(bm, [Vector((x0, dy, 5.95)), Vector((x1, dy, 7.25))], [0.032, 0.032], segs=6, mat_idx=1)
            _add_tube(bm, [Vector((x0, dy, 7.25)), Vector((x1, dy, 5.95))], [0.032, 0.032], segs=6, mat_idx=1)
        _add_tube(bm, [Vector((x0, -0.38, 5.95)), Vector((x0, 0.38, 5.95))], [0.035, 0.035], segs=6, mat_idx=1)
        _add_tube(bm, [Vector((x0, -0.38, 7.25)), Vector((x0, 0.38, 7.25))], [0.035, 0.035], segs=6, mat_idx=1)
    # Maintenance catwalk grating
    _add_box(bm, (0.0, 0.58, 5.88), (span - 1.4, 0.52, 0.05), mat_idx=2)

    gantry_obj = _finish_mesh("Gantry_Structure", bm, ("Concrete_Weathered_Mat", "Steel_Galvanized_Mat", "Trim_Dark_Mat"), bevel=0.004)

    # Two blank flat green reflective sign boards facing +Y (-Z in glTF) with exact 0..1 planar UVs
    def make_sign_board(sname: str, cx: float) -> bpy.types.Object:
        bm_s = bmesh.new()
        w, h = 4.6, 2.1
        y_face = -0.46
        v0 = bm_s.verts.new((cx - w * 0.5, y_face, 6.60 - h * 0.5))
        v1 = bm_s.verts.new((cx + w * 0.5, y_face, 6.60 - h * 0.5))
        v2 = bm_s.verts.new((cx + w * 0.5, y_face, 6.60 + h * 0.5))
        v3 = bm_s.verts.new((cx - w * 0.5, y_face, 6.60 + h * 0.5))
        # Front face (facing -Y or +Y? Wait: traffic approaches from +Y facing -Y, or player drives along -Z in glTF = +Y in Blender! Wait: if player drives toward +Y in Blender (-Z in glTF), front of sign faces -Y toward oncoming player!)
        # Build thin double-backed panel so sign board has thickness and clean 0..1 UVs on both front (-Y) and back (+Y)
        b0 = bm_s.verts.new((cx - w * 0.5, y_face + 0.05, 6.60 - h * 0.5))
        b1 = bm_s.verts.new((cx + w * 0.5, y_face + 0.05, 6.60 - h * 0.5))
        b2 = bm_s.verts.new((cx + w * 0.5, y_face + 0.05, 6.60 + h * 0.5))
        b3 = bm_s.verts.new((cx - w * 0.5, y_face + 0.05, 6.60 + h * 0.5))
        uv_l = bm_s.loops.layers.uv.verify()
        f_front = bm_s.faces.new((v0, v1, v2, v3))
        for lp, uv_val in zip(f_front.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            lp[uv_l].uv = uv_val
        f_back = bm_s.faces.new((b1, b0, b3, b2))
        for lp, uv_val in zip(f_back.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            lp[uv_l].uv = uv_val
        for side_quad in ((v0, b0, b1, v1), (v1, b1, b2, v2), (v2, b2, b3, v3), (v3, b3, b0, v0)):
            f_s = bm_s.faces.new(side_quad)
            for lp in f_s.loops:
                lp[uv_l].uv = (0.02, 0.02)
        bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
        m = bpy.data.meshes.new(sname)
        bm_s.to_mesh(m)
        bm_s.free()
        m.materials.append(eu.get_material("Highway_Sign_Green_Mat"))
        o = bpy.data.objects.new(sname, m)
        bpy.context.scene.collection.objects.link(o)
        return o

    panel_l = make_sign_board("Sign_Panel_L", -3.4)
    panel_r = make_sign_board("Sign_Panel_R", 3.4)
    objs = [gantry_obj, panel_l, panel_r]
    eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, objs, views=("34",))
    entry = eu.export_asset(
        26, name, "props", objs, previews, {"extra": {"spanM": 17.2}}, 0.0,
        "17.2m 4-lane tubular steel overhead sign gantry with planar 0..1 UV Sign_Panel_L & Sign_Panel_R.",
    )
    print(f"[26/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_27_traffic_cone(force: bool = False) -> Dict:
    name = "prop-traffic-cone"
    if not force and eu.is_asset_done(name, "props"):
        print(f"[27/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # Heavy octagonal rubber base pad (mat 0) + beveled fillet
    _add_cyl(bm, (0, 0, 0.022), 0.21, 0.195, 0.044, segs=8, rot=(0, 0, math.pi / 8), mat_idx=0)
    # Tapered hollow-top PVC orange cone body (36 segs, smooth fillet)
    segs = 36
    prof = [
        (0.165, 0.044, 1), (0.148, 0.062, 1), (0.135, 0.10, 1), (0.112, 0.24, 1),
        (0.092, 0.385, 1), (0.080, 0.48, 1), (0.062, 0.625, 1),
        (0.046, 0.75, 1), (0.032, 0.75, 1), (0.036, 0.64, 1),
    ]
    rings = []
    for rad, z, _ in prof:
        rings.append([bm.verts.new((math.cos((s / segs) * 2 * math.pi) * rad, math.sin((s / segs) * 2 * math.pi) * rad, z)) for s in range(segs)])
    for ri in range(len(rings) - 1):
        mat_i = prof[ri][2]
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(segs):
            ns = (s + 1) % segs
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            f.material_index = mat_i

    cone_obj = _finish_mesh("Traffic_Cone", bm, ("Trim_Dark_Mat", "Safety_Orange_PVC_Mat"), bevel=0.0)

    # Separate Reflective_Bands child mesh
    bm_r = bmesh.new()
    for z0, z1, r0, r1 in ((0.24, 0.38, 0.115, 0.097), (0.48, 0.62, 0.084, 0.066)):
        ring0 = [bm_r.verts.new((math.cos((s / segs) * 2 * math.pi) * r0, math.sin((s / segs) * 2 * math.pi) * r0, z0)) for s in range(segs)]
        ring1 = [bm_r.verts.new((math.cos((s / segs) * 2 * math.pi) * r1, math.sin((s / segs) * 2 * math.pi) * r1, z1)) for s in range(segs)]
        for s in range(segs):
            ns = (s + 1) % segs
            bm_r.faces.new((ring0[s], ring0[ns], ring1[ns], ring1[s]))
    bmesh.ops.solidify(bm_r, geom=bm_r.faces[:], thickness=0.004)
    bands_obj = _finish_mesh("Reflective_Bands", bm_r, ("Retro_White_Mat",))

    objs = [cone_obj, bands_obj]
    eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, objs, views=("34",))
    entry = eu.export_asset(
        27, name, "props", objs, previews, {"extra": {}}, 0.0,
        "0.75m safety-orange PVC traffic cone with weighted base & dual retro-reflective collars.",
        use_draco=False,
    )
    print(f"[27/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_28_chevron_sign(force: bool = False) -> Dict:
    name = "prop-chevron-sign"
    if not force and eu.is_asset_done(name, "props"):
        print(f"[28/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    _add_cyl(bm, (0, 0, 0.08), 0.14, 0.12, 0.16, segs=16, mat_idx=0)
    _add_box(bm, (0, 0, 1.12), (0.06, 0.05, 2.08), mat_idx=1)
    _add_box(bm, (0, -0.04, 1.80), (0.75, 0.02, 0.90), mat_idx=1)
    for bz in (1.55, 2.05):
        _add_cyl(bm, (0.0, -0.05, bz), 0.015, 0.015, 0.02, segs=8, rot=(math.pi * 0.5, 0, 0), mat_idx=1)
    post_obj = _finish_mesh("Sign_Post", bm, ("Concrete_Weathered_Mat", "Steel_Galvanized_Mat"), bevel=0.005)

    bm_f = bmesh.new()
    w, h = 0.72, 0.86
    y_f = -0.055
    v0 = bm_f.verts.new((-w * 0.5, y_f, 1.80 - h * 0.5))
    v1 = bm_f.verts.new((w * 0.5, y_f, 1.80 - h * 0.5))
    v2 = bm_f.verts.new((w * 0.5, y_f, 1.80 + h * 0.5))
    v3 = bm_f.verts.new((-w * 0.5, y_f, 1.80 + h * 0.5))
    f = bm_f.faces.new((v0, v1, v2, v3))
    uv_l = bm_f.loops.layers.uv.verify()
    for lp, uv_val in zip(f.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        lp[uv_l].uv = uv_val
    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
    fm = bpy.data.meshes.new("Chevron_Face")
    bm_f.to_mesh(fm)
    bm_f.free()
    fm.materials.append(eu.get_material("Chevron_Warning_Mat"))
    face_obj = bpy.data.objects.new("Chevron_Face", fm)
    bpy.context.scene.collection.objects.link(face_obj)

    objs = [post_obj, face_obj]
    eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, objs, views=("34", "rear"))
    entry = eu.export_asset(
        28, name, "props", objs, previews, {"extra": {}}, 0.0,
        "2.25m galvanized post with yellow/black reflective curve-warning chevron panel.",
    )
    print(f"[28/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_all_props(force: bool = False) -> None:
    build_asset_21_lamp_cobra(force)
    build_asset_22_lamp_median_twin(force)
    build_asset_23_utility_pole(force)
    build_asset_24_guardrail(force)
    build_asset_25_jersey_barrier(force)
    build_asset_26_overhead_sign_gantry(force)
    build_asset_27_traffic_cone(force)
    build_asset_28_chevron_sign(force)


if __name__ == "__main__":
    build_all_props()
