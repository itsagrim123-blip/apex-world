"""Category B: Botanical Trees, Cacti & Shrubs (Assets 09-16)."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_utils as eu


# ---------------------------------------------------------------------------
# Organic Trunk / Branch & Foliage Card Builders
# ---------------------------------------------------------------------------
def _add_tube_chain(
    bm: bmesh.types.BMesh,
    points: Sequence[Vector],
    radii: Sequence[float],
    radial_segs: int = 12,
    root_flare: float = 0.0,
    cap_top: bool = True,
) -> None:
    """Sweeps a tapered circular tube with optional flared root buttresses along `points`."""
    rings: List[List[bmesh.types.BMVert]] = []
    n_pts = len(points)
    prev_t = Vector((0, 0, 1))
    ref_x = Vector((1, 0, 0))

    for i, (pt, rad) in enumerate(zip(points, radii)):
        if i == 0:
            tangent = (points[1] - points[0]).normalized()
        elif i == n_pts - 1:
            tangent = (points[-1] - points[-2]).normalized()
        else:
            tangent = (points[i + 1] - points[i - 1]).normalized()
        if tangent.length < 1e-6:
            tangent = prev_t
        q = prev_t.rotation_difference(tangent)
        ref_x = (q @ ref_x).normalized()
        ref_y = tangent.cross(ref_x).normalized()
        prev_t = tangent

        ring: List[bmesh.types.BMVert] = []
        for s in range(radial_segs):
            a = (s / radial_segs) * 2.0 * math.pi
            r_local = rad
            if i == 0 and root_flare > 0.0:
                r_local *= 1.0 + root_flare * (0.55 + 0.45 * math.cos(5.0 * a))
            elif i == 1 and root_flare > 0.0:
                r_local *= 1.0 + root_flare * 0.35 * (0.55 + 0.45 * math.cos(5.0 * a))
            pos = pt + (ref_x * math.cos(a) + ref_y * math.sin(a)) * r_local
            ring.append(bm.verts.new(pos))
        rings.append(ring)

    uv_l = bm.loops.layers.uv.verify()
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        v0 = ri * 0.55
        v1 = (ri + 1) * 0.55
        for s in range(radial_segs):
            ns = (s + 1) % radial_segs
            u0 = s / float(radial_segs) * 2.0
            u1 = (s + 1) / float(radial_segs) * 2.0
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for lp, uv_val in zip(f.loops, uvs):
                lp[uv_l].uv = uv_val

    if cap_top and len(rings[-1]) >= 3:
        tip = bm.verts.new(points[-1] + prev_t * (radii[-1] * 0.8))
        for s in range(radial_segs):
            ns = (s + 1) % radial_segs
            f = bm.faces.new((rings[-1][s], rings[-1][ns], tip))
            for lp in f.loops:
                lp[uv_l].uv = (0.5, 0.5)


def _add_crossed_foliage_cluster(
    bm: bmesh.types.BMesh,
    center: Vector,
    size: float,
    rng: random.Random,
    droop_pitch: float = 0.2,
    cards_per_cluster: int = 3,
) -> None:
    """Adds curved, crossed double-sided foliage cards at `center`."""
    uv_l = bm.loops.layers.uv.verify()
    for ci in range(cards_per_cluster):
        yaw = rng.uniform(0, 2.0 * math.pi)
        pitch = droop_pitch + rng.uniform(-0.35, 0.35)
        roll = rng.uniform(-0.3, 0.3) + (ci * 1.05)
        rot = Euler((pitch, roll, yaw), "XYZ").to_matrix()
        w = size * rng.uniform(0.85, 1.15)
        h = size * rng.uniform(0.85, 1.15)
        # 2x2 curved card (9 verts, 4 quads) for natural organic camber
        grid: List[List[bmesh.types.BMVert]] = []
        for iy in range(3):
            vy = (iy - 1) * 0.5 * h
            row: List[bmesh.types.BMVert] = []
            for ix in range(3):
                vx = (ix - 1) * 0.5 * w
                # Subtle parabolic arch across card
                vz = -0.14 * size * ((ix - 1) ** 2 * 0.6 + (iy - 1) ** 2 * 0.4)
                p = center + rot @ Vector((vx, vy, vz))
                row.append(bm.verts.new(p))
            grid.append(row)
        for iy in range(2):
            for ix in range(2):
                f = bm.faces.new((grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]))
                uvs = [
                    (ix * 0.5, iy * 0.5),
                    ((ix + 1) * 0.5, iy * 0.5),
                    ((ix + 1) * 0.5, (iy + 1) * 0.5),
                    (ix * 0.5, (iy + 1) * 0.5),
                ]
                for lp, uv_val in zip(f.loops, uvs):
                    lp[uv_l].uv = uv_val


def _apply_spherical_canopy_normals(canopy_obj: bpy.types.Object, canopy_center: Vector) -> None:
    """Blends vertex normals outward from canopy center so leaf cards shade volumetrically."""
    mesh = canopy_obj.data
    if not mesh or len(mesh.vertices) == 0:
        return
    try:
        norms = []
        for v in mesh.vertices:
            d = (v.co - canopy_center)
            if d.length < 1e-4:
                d = Vector((0, 0, 1))
            else:
                d.normalize()
            # Bias slightly upward for sunlit crown
            n = (d + Vector((0.0, 0.0, 0.35))).normalized()
            norms.append((n.x, n.y, n.z))
        if hasattr(mesh, "normals_split_custom_set_from_vertices"):
            mesh.normals_split_custom_set_from_vertices(norms)
    except Exception:
        pass


def _finalize_tree_objects(
    asset_id: int,
    name: str,
    trunk_bm: Optional[bmesh.types.BMesh],
    trunk_mat: str,
    canopy_bm: Optional[bmesh.types.BMesh],
    canopy_mat: str,
    canopy_center: Vector,
    extra_objs: Sequence[bpy.types.Object] = (),
    notes: str = "",
) -> Dict:
    objs: List[bpy.types.Object] = []

    if trunk_bm is not None:
        bmesh.ops.recalc_face_normals(trunk_bm, faces=trunk_bm.faces)
        tmesh = bpy.data.meshes.new("Trunk_Bark")
        trunk_bm.to_mesh(tmesh)
        trunk_bm.free()
        tmesh.materials.append(eu.get_material(trunk_mat))
        tobj = bpy.data.objects.new("Trunk_Bark", tmesh)
        bpy.context.scene.collection.objects.link(tobj)
        eu.apply_smooth_by_angle(tobj, 55.0)
        objs.append(tobj)

    if canopy_bm is not None:
        cmesh = bpy.data.meshes.new("Canopy_Foliage")
        canopy_bm.to_mesh(cmesh)
        canopy_bm.free()
        cmesh.materials.append(eu.get_material(canopy_mat))
        cobj = bpy.data.objects.new("Canopy_Foliage", cmesh)
        cobj["skip_weld"] = True
        cobj["skip_recalc_normals"] = True
        bpy.context.scene.collection.objects.link(cobj)
        for poly in cmesh.polygons:
            poly.use_smooth = True
        _apply_spherical_canopy_normals(cobj, canopy_center)
        objs.append(cobj)

    objs.extend(extra_objs)
    shift = eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    if canopy_bm is not None:
        _apply_spherical_canopy_normals(objs[1] if trunk_bm else objs[0], canopy_center + shift)

    previews = eu.render_preview(name, objs, views=("34",))
    entry = eu.export_asset(
        asset_id=asset_id, name=name, category="foliage", root_objects=objs,
        preview_paths=previews, anchors_blender={"extra": {}}, origin_ground_offset=0.0, notes=notes,
    )
    print(f"[{asset_id:02d}/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


# ---------------------------------------------------------------------------
# Assets 09-16
# ---------------------------------------------------------------------------
def build_asset_09_alpine_pine(force: bool = False) -> Dict:
    name = "tree-alpine-pine"
    if not force and eu.is_asset_done(name, "foliage"):
        print(f"[09/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()
    # Ensure improved pine card texture is up-to-date
    eu.ensure_all_shared_textures()
    rng = random.Random(1009)

    bm_t = bmesh.new()
    bm_c = bmesh.new()
    height = 16.0
    trunk_pts = [Vector((math.sin(t * 1.8) * 0.25, math.cos(t * 1.3) * 0.16, t * height)) for t in [i / 10.0 for i in range(11)]]
    trunk_r = [0.42 * (1.0 - 0.88 * (i / 10.0)) for i in range(11)]
    _add_tube_chain(bm_t, trunk_pts, trunk_r, radial_segs=14, root_flare=0.45)

    # 16 tiered drooping whorl branches
    n_tiers = 16
    for ti in range(n_tiers):
        u = 0.22 + 0.74 * (ti / float(n_tiers - 1))
        tz = u * height
        tx = math.sin(u * 1.8) * 0.25
        ty = math.cos(u * 1.3) * 0.16
        base = Vector((tx, ty, tz))
        tier_len = (1.0 - (u - 0.18) * 0.92) * 3.8 + 0.55
        n_branches = 4 if u > 0.75 else 5
        for bi in range(n_branches):
            ang = (bi / n_branches) * 2.0 * math.pi + ti * 0.72 + rng.uniform(-0.2, 0.2)
            dx, dy = math.cos(ang), math.sin(ang)
            b_pts = [
                base,
                base + Vector((dx * tier_len * 0.45, dy * tier_len * 0.45, -0.35 * (1.0 - u))),
                base + Vector((dx * tier_len, dy * tier_len, -0.45 * (1.0 - u) + 0.18)),
            ]
            _add_tube_chain(bm_t, b_pts, [0.095 * (1.0 - u * 0.5), 0.055, 0.022], radial_segs=8)
            for frac in (0.45, 0.75, 1.0):
                p_card = b_pts[0].lerp(b_pts[2], frac)
                _add_crossed_foliage_cluster(bm_c, p_card, size=1.45 * (1.15 - u * 0.45), rng=rng, droop_pitch=0.35, cards_per_cluster=3)

    # Apex needle crown
    _add_crossed_foliage_cluster(bm_c, Vector((0, 0, height - 0.2)), size=1.2, rng=rng, droop_pitch=0.1, cards_per_cluster=4)
    return _finalize_tree_objects(
        9, name, bm_t, "Bark_Pine_Mat", bm_c, "Foliage_Alpha_Pine_Mat",
        Vector((0, 0, height * 0.60)),
        notes="Douglas Fir / Ponderosa Pine with bowed trunk, root buttresses, 16 tiered drooping bough whorls.",
    )


def build_asset_10_coastal_cypress(force: bool = False) -> Dict:
    name = "tree-coastal-cypress"
    if not force and eu.is_asset_done(name, "foliage"):
        print(f"[10/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()
    rng = random.Random(1010)

    bm_t = bmesh.new()
    bm_c = bmesh.new()
    # Leaning wind-sculpted gnarled Monterey Cypress (~10.5m H)
    trunk_pts = [
        Vector((0.0, 0.0, 0.0)), Vector((0.35, -0.10, 1.4)), Vector((0.95, 0.15, 2.9)),
        Vector((1.35, 0.22, 4.4)), Vector((1.65, 0.18, 5.6)),
    ]
    _add_tube_chain(bm_t, trunk_pts, [0.48, 0.36, 0.30, 0.24, 0.18], radial_segs=14, root_flare=0.50)

    limbs = [
        (trunk_pts[3], Vector((2.8, -1.4, 7.6)), Vector((3.9, -2.1, 8.6))),
        (trunk_pts[3], Vector((0.4, 2.2, 7.4)), Vector((0.2, 3.4, 8.4))),
        (trunk_pts[4], Vector((2.4, 1.2, 8.2)), Vector((3.4, 1.8, 9.2))),
        (trunk_pts[4], Vector((-0.6, -1.6, 7.8)), Vector((-1.4, -2.3, 8.9))),
        (trunk_pts[4], Vector((1.8, 0.1, 8.8)), Vector((2.2, 0.2, 10.1))),
    ]
    for p0, p1, p2 in limbs:
        _add_tube_chain(bm_t, [p0, p1, p2], [0.16, 0.10, 0.045], radial_segs=10)
        for sub_i in range(6):
            off = Vector((rng.uniform(-1.3, 1.3), rng.uniform(-1.3, 1.3), rng.uniform(-0.35, 0.45)))
            _add_crossed_foliage_cluster(bm_c, p2 + off, size=2.15, rng=rng, droop_pitch=0.08, cards_per_cluster=4)

    return _finalize_tree_objects(
        10, name, bm_t, "Bark_Oak_Mat", bm_c, "Foliage_Alpha_Cypress_Mat",
        Vector((1.4, 0.0, 8.4)),
        notes="Wind-sculpted Monterey Cypress leaning asymmetrically with flat-layered emerald-olive pads.",
    )


def build_asset_11_valley_oak(force: bool = False) -> Dict:
    name = "tree-valley-oak"
    if not force and eu.is_asset_done(name, "foliage"):
        print(f"[11/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()
    rng = random.Random(1011)

    bm_t = bmesh.new()
    bm_c = bmesh.new()
    trunk_pts = [Vector((0, 0, 0)), Vector((0.12, 0.05, 1.4)), Vector((0.05, -0.08, 3.0)), Vector((0.0, 0.0, 4.4))]
    _add_tube_chain(bm_t, trunk_pts, [0.58, 0.44, 0.36, 0.28], radial_segs=14, root_flare=0.55)

    for bi in range(6):
        ang = (bi / 6.0) * 2.0 * math.pi + rng.uniform(-0.25, 0.25)
        r_reach = rng.uniform(3.4, 4.6)
        p1 = trunk_pts[-1] + Vector((math.cos(ang) * r_reach * 0.48, math.sin(ang) * r_reach * 0.48, rng.uniform(1.8, 2.8)))
        p2 = trunk_pts[-1] + Vector((math.cos(ang) * r_reach, math.sin(ang) * r_reach, rng.uniform(3.6, 5.2)))
        _add_tube_chain(bm_t, [trunk_pts[-1], p1, p2], [0.22, 0.13, 0.05], radial_segs=10)
        for s_off in (Vector((0.8, 0.6, 0.8)), Vector((-0.7, -0.5, 1.1))):
            sp = p1.lerp(p2, 0.65) + s_off
            _add_tube_chain(bm_t, [p1, sp], [0.09, 0.035], radial_segs=8)
            for _ in range(4):
                c = sp + Vector((rng.uniform(-1.1, 1.1), rng.uniform(-1.1, 1.1), rng.uniform(-0.6, 0.9)))
                _add_crossed_foliage_cluster(bm_c, c, size=2.3, rng=rng, droop_pitch=0.15, cards_per_cluster=4)
        for _ in range(5):
            c = p2 + Vector((rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2), rng.uniform(-0.6, 1.0)))
            _add_crossed_foliage_cluster(bm_c, c, size=2.45, rng=rng, droop_pitch=0.12, cards_per_cluster=4)

    return _finalize_tree_objects(
        11, name, bm_t, "Bark_Oak_Mat", bm_c, "Foliage_Alpha_Oak_Mat",
        Vector((0, 0, 8.2)),
        notes="Broad spreading Valley Oak with buttressed trunk, forked limbs, asymmetric serrated leaf crown.",
    )


def build_asset_12_coastal_palm(force: bool = False) -> Dict:
    name = "tree-coastal-palm"
    if not force and eu.is_asset_done(name, "foliage"):
        print(f"[12/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()
    rng = random.Random(1012)

    bm_t = bmesh.new()
    bm_c = bmesh.new()
    height = 13.8
    # 16-segment curved ringed trunk
    n_segs = 16
    pts = []
    rads = []
    for i in range(n_segs + 1):
        t = i / float(n_segs)
        pts.append(Vector((math.sin(t * 1.45) * 1.25, math.cos(t * 0.9) * 0.35 - 0.35, t * height)))
        ring_notch = 1.0 + 0.045 * math.sin(i * math.pi)
        rads.append((0.34 - 0.16 * t) * ring_notch)
    _add_tube_chain(bm_t, pts, rads, radial_segs=16, root_flare=0.25)

    crown = pts[-1]
    uv_l = bm_c.loops.layers.uv.verify()
    # 16 individually arched feathered V-folded palm fronds
    for fi in range(16):
        ang = (fi / 16.0) * 2.0 * math.pi + rng.uniform(-0.1, 0.1)
        layer = fi % 3  # upper, mid, lower skirt
        arch_pitch = 0.55 if layer == 0 else (0.18 if layer == 1 else -0.35)
        frond_len = 3.2 if layer == 0 else (3.6 if layer == 1 else 2.9)
        frond_w = 1.05

        dir_xy = Vector((math.cos(ang), math.sin(ang), 0.0))
        side_xy = Vector((-math.sin(ang), math.cos(ang), 0.0))
        n_spine = 6
        left_vs = []
        mid_vs = []
        right_vs = []
        for si in range(n_spine + 1):
            t = si / float(n_spine)
            # Parabolic arch droop
            z_off = math.sin(t * math.pi * 0.65) * (0.95 if layer == 0 else 0.55) + arch_pitch * t * 1.2 - (t ** 2) * 1.45
            spine_pt = crown + dir_xy * (t * frond_len) + Vector((0, 0, z_off))
            w_here = frond_w * (0.25 + 0.75 * math.sin(math.pi * (t ** 0.75)))
            v_droop = -0.18 * w_here  # V-folded leaflet cross-section
            left_vs.append(bm_c.verts.new(spine_pt - side_xy * w_here + Vector((0, 0, v_droop))))
            mid_vs.append(bm_c.verts.new(spine_pt))
            right_vs.append(bm_c.verts.new(spine_pt + side_xy * w_here + Vector((0, 0, v_droop))))

        for si in range(n_spine):
            v0, v1 = si / float(n_spine), (si + 1) / float(n_spine)
            f1 = bm_c.faces.new((left_vs[si], mid_vs[si], mid_vs[si + 1], left_vs[si + 1]))
            for lp, uv_val in zip(f1.loops, [(0.0, v0), (0.5, v0), (0.5, v1), (0.0, v1)]):
                lp[uv_l].uv = uv_val
            f2 = bm_c.faces.new((mid_vs[si], right_vs[si], right_vs[si + 1], mid_vs[si + 1]))
            for lp, uv_val in zip(f2.loops, [(0.5, v0), (1.0, v0), (1.0, v1), (0.5, v1)]):
                lp[uv_l].uv = uv_val

    return _finalize_tree_objects(
        12, name, bm_t, "Bark_Palm_Mat", bm_c, "Foliage_Alpha_Palm_Mat",
        crown + Vector((0, 0, 0.5)),
        notes="Curved 16-seg ringed coastal palm with 16 arched V-folded feathered fronds.",
    )


def build_asset_13_desert_saguaro(force: bool = False) -> Dict:
    name = "tree-desert-saguaro"
    if not force and eu.is_asset_done(name, "foliage"):
        print(f"[13/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    n_ribs = 18
    rad_segs = n_ribs * 2  # 36 segs for crisp longitudinal pleats

    def add_ribbed_limb(points: Sequence[Vector], radii: Sequence[float]) -> None:
        rings: List[List[bmesh.types.BMVert]] = []
        prev_t = Vector((0, 0, 1))
        ref_x = Vector((1, 0, 0))
        for i, (pt, rad) in enumerate(zip(points, radii)):
            if i == 0:
                tangent = (points[1] - points[0]).normalized()
            elif i == len(points) - 1:
                tangent = (points[-1] - points[-2]).normalized()
            else:
                tangent = (points[i + 1] - points[i - 1]).normalized()
            q = prev_t.rotation_difference(tangent)
            ref_x = (q @ ref_x).normalized()
            ref_y = tangent.cross(ref_x).normalized()
            prev_t = tangent
            ring = []
            for s in range(rad_segs):
                a = (s / rad_segs) * 2.0 * math.pi
                pleat = 1.0 + 0.13 * math.cos(n_ribs * a)
                pos = pt + (ref_x * math.cos(a) + ref_y * math.sin(a)) * (rad * pleat)
                ring.append(bm.verts.new(pos))
            rings.append(ring)
        for ri in range(len(rings) - 1):
            r0, r1 = rings[ri], rings[ri + 1]
            for s in range(rad_segs):
                ns = (s + 1) % rad_segs
                bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
        # Rounded dome cap
        dome_top = bm.verts.new(points[-1] + prev_t * (radii[-1] * 0.72))
        for s in range(rad_segs):
            ns = (s + 1) % rad_segs
            bm.faces.new((rings[-1][s], rings[-1][ns], dome_top))

    # Main trunk (6.6m H)
    trunk_pts = [Vector((0, 0, z)) for z in (0.0, 1.2, 2.6, 4.0, 5.4, 6.2, 6.55)]
    trunk_r = [0.34, 0.36, 0.35, 0.33, 0.30, 0.25, 0.14]
    add_ribbed_limb(trunk_pts, trunk_r)

    # 3 smooth elbow-curved upward arms
    arm1 = [Vector((0.20, 0.0, 2.4)), Vector((0.88, 0.08, 2.38)), Vector((1.22, 0.12, 2.80)), Vector((1.24, 0.14, 3.85)), Vector((1.22, 0.14, 4.75)), Vector((1.20, 0.14, 5.05))]
    arm2 = [Vector((-0.20, 0.08, 3.0)), Vector((-0.82, 0.18, 2.98)), Vector((-1.12, 0.24, 3.40)), Vector((-1.14, 0.26, 4.55)), Vector((-1.12, 0.26, 5.30)), Vector((-1.10, 0.26, 5.55))]
    arm3 = [Vector((0.04, -0.20, 3.6)), Vector((0.12, -0.78, 3.62)), Vector((0.16, -1.04, 4.05)), Vector((0.18, -1.06, 4.85)), Vector((0.18, -1.06, 5.15))]
    add_ribbed_limb(arm1, [0.18, 0.21, 0.23, 0.22, 0.19, 0.11])
    add_ribbed_limb(arm2, [0.17, 0.20, 0.22, 0.21, 0.18, 0.10])
    add_ribbed_limb(arm3, [0.15, 0.18, 0.19, 0.17, 0.10])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Cactus_Body")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(eu.get_material("Cactus_Skin_Mat"))
    obj = bpy.data.objects.new("Cactus_Body", mesh)
    bpy.context.scene.collection.objects.link(obj)
    eu.apply_smooth_by_angle(obj, 50.0)

    eu.recalc_normals_and_ground([obj], ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, [obj], views=("34",))
    entry = eu.export_asset(
        13, name, "foliage", [obj], previews, {"extra": {}}, 0.0,
        "18-rib pleated Saguaro cactus with 3 smooth elbow-curved arms (Cactus_Body).",
    )
    print(f"[13/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_14_urban_maple(force: bool = False) -> Dict:
    name = "tree-urban-maple"
    if not force and eu.is_asset_done(name, "foliage"):
        print(f"[14/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()
    rng = random.Random(1014)

    bm_t = bmesh.new()
    bm_c = bmesh.new()
    trunk_pts = [Vector((0, 0, 0.12)), Vector((0.04, 0.02, 1.5)), Vector((-0.02, 0.04, 3.0)), Vector((0.0, 0.0, 4.2))]
    _add_tube_chain(bm_t, trunk_pts, [0.24, 0.20, 0.16, 0.13], radial_segs=12, root_flare=0.20)

    for bi in range(6):
        ang = (bi / 6.0) * 2.0 * math.pi + 0.3
        p1 = trunk_pts[-1] + Vector((math.cos(ang) * 1.3, math.sin(ang) * 1.3, 1.6))
        p2 = trunk_pts[-1] + Vector((math.cos(ang) * 2.4, math.sin(ang) * 2.4, 3.4))
        _add_tube_chain(bm_t, [trunk_pts[-1], p1, p2], [0.11, 0.07, 0.03], radial_segs=8)
        for pt in (p1, p2):
            for _ in range(4):
                c = pt + Vector((rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(-0.4, 0.9)))
                _add_crossed_foliage_cluster(bm_c, c, size=1.9, rng=rng, droop_pitch=0.1, cards_per_cluster=3)
    for _ in range(4):
        _add_crossed_foliage_cluster(bm_c, Vector((rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(7.5, 9.0))), size=2.1, rng=rng, droop_pitch=0.05, cards_per_cluster=3)

    # Concrete curb planter + slotted cast-iron tree grate (Tree_Grate_Base)
    bm_g = bmesh.new()
    # Outer concrete curb ring
    for c, s, mat_idx in [
        ((0.0, 0.82, 0.09), (1.84, 0.20, 0.18), 0),
        ((0.0, -0.82, 0.09), (1.84, 0.20, 0.18), 0),
        ((-0.82, 0.0, 0.09), (0.20, 1.44, 0.18), 0),
        ((0.82, 0.0, 0.09), (0.20, 1.44, 0.18), 0),
        # Slotted dark cast-iron grate bars
        *(((-0.62 + i * 0.20, 0.0, 0.12), (0.06, 1.40, 0.04), 1) for i in range(7) if abs(-0.62 + i * 0.20) > 0.22),
        *(((0.0, -0.62 + i * 0.20, 0.12), (1.40, 0.06, 0.04), 1) for i in range(7) if abs(-0.62 + i * 0.20) > 0.22),
    ]:
        res = bmesh.ops.create_cube(bm_g, size=1.0)
        bmesh.ops.scale(bm_g, verts=res["verts"], vec=s)
        bmesh.ops.translate(bm_g, verts=res["verts"], vec=c)
        for v in res["verts"]:
            for f in v.link_faces:
                f.material_index = mat_idx
    bmesh.ops.bevel(bm_g, geom=bm_g.edges[:], offset=0.012, segments=1, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
    uv_g = bm_g.loops.layers.uv.verify()
    for f in bm_g.faces:
        for lp in f.loops:
            lp[uv_g].uv = (lp.vert.co.x * 0.5, lp.vert.co.y * 0.5)
    gmesh = bpy.data.meshes.new("Tree_Grate_Base")
    bm_g.to_mesh(gmesh)
    bm_g.free()
    gmesh.materials.append(eu.get_material("Concrete_Weathered_Mat"))
    gmesh.materials.append(eu.get_material("Trim_Dark_Mat"))
    grate_obj = bpy.data.objects.new("Tree_Grate_Base", gmesh)
    bpy.context.scene.collection.objects.link(grate_obj)
    eu.apply_smooth_by_angle(grate_obj, 38.0)

    return _finalize_tree_objects(
        14, name, bm_t, "Bark_Oak_Mat", bm_c, "Foliage_Alpha_Maple_Mat",
        Vector((0, 0, 6.8)), extra_objs=[grate_obj],
        notes="Urban boulevard maple seated in concrete planter with slotted cast-iron Tree_Grate_Base.",
    )


def build_asset_15_desert_juniper(force: bool = False) -> Dict:
    name = "flora-desert-juniper"
    if not force and eu.is_asset_done(name, "foliage"):
        print(f"[15/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()
    rng = random.Random(1015)

    bm_t = bmesh.new()
    bm_c = bmesh.new()
    for si in range(5):
        ang = (si / 5.0) * 2.0 * math.pi + rng.uniform(-0.2, 0.2)
        dx, dy = math.cos(ang), math.sin(ang)
        pts = [
            Vector((dx * 0.1, dy * 0.1, 0.0)),
            Vector((dx * 0.55, dy * 0.55, 0.75)),
            Vector((dx * 1.05, dy * 1.05, 1.55 + rng.uniform(0.0, 0.6))),
            Vector((dx * 1.35, dy * 1.35, 2.15 + rng.uniform(0.0, 0.6))),
        ]
        _add_tube_chain(bm_t, pts, [0.11, 0.08, 0.05, 0.025], radial_segs=10, root_flare=0.3)
        for pt in pts[2:]:
            for _ in range(4):
                c = pt + Vector((rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-0.25, 0.4)))
                _add_crossed_foliage_cluster(bm_c, c, size=1.05, rng=rng, droop_pitch=0.1, cards_per_cluster=3)

    return _finalize_tree_objects(
        15, name, bm_t, "Bark_Oak_Mat", bm_c, "Foliage_Alpha_Juniper_Mat",
        Vector((0, 0, 1.6)),
        notes="Multi-stemmed gnarled desert juniper shrub with sparse dusty sage-olive sprays.",
    )


def build_asset_16_coastal_shrub(force: bool = False) -> Dict:
    name = "flora-coastal-shrub"
    if not force and eu.is_asset_done(name, "foliage"):
        print(f"[16/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()
    rng = random.Random(1016)

    bm_t = bmesh.new()
    bm_c = bmesh.new()
    for si in range(7):
        ang = (si / 7.0) * 2.0 * math.pi + rng.uniform(-0.2, 0.2)
        dx, dy = math.cos(ang), math.sin(ang)
        pts = [
            Vector((0.0, 0.0, 0.0)),
            Vector((dx * 0.45, dy * 0.45, 0.45)),
            Vector((dx * 0.92, dy * 0.92, 0.92 + rng.uniform(0.0, 0.4))),
        ]
        _add_tube_chain(bm_t, pts, [0.06, 0.04, 0.018], radial_segs=8)
        for pt in pts[1:]:
            for _ in range(4):
                c = pt + Vector((rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(-0.15, 0.35)))
                _add_crossed_foliage_cluster(bm_c, c, size=0.95, rng=rng, droop_pitch=0.15, cards_per_cluster=4)

    return _finalize_tree_objects(
        16, name, bm_t, "Timber_Creosote_Mat", bm_c, "Foliage_Alpha_CoastalShrub_Mat",
        Vector((0, 0, 0.8)),
        notes="Layered wild coastal brush mound with arching woody stems and golden-olive twig cards.",
    )


def build_all_foliage(force: bool = False) -> None:
    build_asset_09_alpine_pine(force)
    build_asset_10_coastal_cypress(force)
    build_asset_11_valley_oak(force)
    build_asset_12_coastal_palm(force)
    build_asset_13_desert_saguaro(force)
    build_asset_14_urban_maple(force)
    build_asset_15_desert_juniper(force)
    build_asset_16_coastal_shrub(force)


if __name__ == "__main__":
    build_all_foliage()
