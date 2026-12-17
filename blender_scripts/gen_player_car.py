"""Asset 01: Hero Player Supercar (player-apex-supercar) + shared automotive wheel/interior builders."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_utils as eu


# ---------------------------------------------------------------------------
# Shared High-Detail Automotive Sub-Assemblies (Reusable by gen_traffic.py)
# ---------------------------------------------------------------------------
def build_profiled_wheel(
    name: str,
    center: Vector,
    radius: float,
    width: float,
    is_left: bool,
    spoke_count: int = 10,
    spoke_style: str = "split10",
    radial_segs: int = 36,
    rim_mat_name: str = "Alloy_Rim_Mat",
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    """Builds a single high-detail wheel mesh (tire + stepped barrel + concave spokes + hub + lugs)
    with origin centered exactly at `center` (world axle center)."""
    bm = bmesh.new()

    rim_r = radius * 0.67
    half_w = width * 0.5
    sign = -1.0 if is_left else 1.0  # outboard face normal direction (-X on left, +X on right)

    # 1. Profiled Tire (Spin around X axis)
    profile = [
        (-half_w * 0.78, rim_r * 0.96),
        (-half_w * 0.94, rim_r * 1.03),
        (-half_w * 1.01, radius * 0.86),
        (-half_w * 0.95, radius * 0.975),
        (-half_w * 0.76, radius * 1.00),
        (0.0, radius * 1.004),
        (half_w * 0.76, radius * 1.00),
        (half_w * 0.95, radius * 0.975),
        (half_w * 1.01, radius * 0.86),
        (half_w * 0.94, rim_r * 1.03),
        (half_w * 0.78, rim_r * 0.96),
    ]
    rings: List[List[bmesh.types.BMVert]] = []
    for px, pr in profile:
        ring = []
        for s in range(radial_segs):
            a = (s / radial_segs) * 2.0 * math.pi
            ring.append(bm.verts.new((px, math.cos(a) * pr, math.sin(a) * pr)))
        rings.append(ring)

    tire_faces = []
    tread_faces = set()
    for ri in range(len(rings) - 1):
        r0 = rings[ri]
        r1 = rings[ri + 1]
        is_tread = (3 <= ri <= 6)
        for s in range(radial_segs):
            ns = (s + 1) % radial_segs
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            f.material_index = 0
            tire_faces.append(f)
            if is_tread:
                tread_faces.add(f)

    # 2. Stepped Rim Barrel (inner + outer lip)
    barrel_prof = [
        (-sign * half_w * 0.80, rim_r * 0.88),
        (-sign * half_w * 0.80, rim_r * 0.97),
        (sign * half_w * 0.76, rim_r * 0.97),
        (sign * half_w * 0.90, rim_r * 1.01),
        (sign * half_w * 0.91, rim_r * 0.93),
        (sign * half_w * 0.68, rim_r * 0.88),
        (-sign * half_w * 0.72, rim_r * 0.88),
    ]
    brings: List[List[bmesh.types.BMVert]] = []
    for px, pr in barrel_prof:
        ring = []
        for s in range(radial_segs):
            a = (s / radial_segs) * 2.0 * math.pi
            ring.append(bm.verts.new((px, math.cos(a) * pr, math.sin(a) * pr)))
        brings.append(ring)

    for ri in range(len(brings) - 1):
        r0 = brings[ri]
        r1 = brings[ri + 1]
        for s in range(radial_segs):
            ns = (s + 1) % radial_segs
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            f.material_index = 1

    # 3. Recessed Center Hub & Lug Nuts
    hub_x_out = sign * half_w * 0.44
    hub_x_in = sign * half_w * 0.12
    hub_r = rim_r * 0.27
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=24,
        radius1=hub_r * 1.12,
        radius2=hub_r * 0.86,
        depth=abs(hub_x_out - hub_x_in),
        matrix=Matrix.Translation((0.5 * (hub_x_out + hub_x_in), 0, 0)) @ Matrix.Rotation(math.pi * 0.5, 4, "Y"),
    )
    for f in bm.faces:
        if f not in tire_faces and f.material_index == 0:
            f.material_index = 1

    # 5 Lug nuts
    for l_idx in range(5):
        la = (l_idx / 5.0) * 2.0 * math.pi
        ly = math.cos(la) * (hub_r * 0.64)
        lz = math.sin(la) * (hub_r * 0.64)
        res = bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=6,
            radius1=0.014,
            radius2=0.011,
            depth=0.036,
            matrix=Matrix.Translation((sign * half_w * 0.48, ly, lz)) @ Matrix.Rotation(math.pi * 0.5, 4, "Y"),
        )
        for v in res["verts"]:
            for f in v.link_faces:
                f.material_index = 2

    # 4. Sculpted Concave Spokes
    r_inner = hub_r * 0.72
    r_outer = rim_r * 0.93
    x_inner = sign * half_w * 0.34
    x_outer = sign * half_w * 0.78
    spoke_w = 0.024 if spoke_count >= 10 else 0.036
    spoke_t = 0.030

    if spoke_style == "turbofan":
        n_vanes = 20
        for si in range(n_vanes):
            ang = (si / n_vanes) * 2.0 * math.pi
            mid_r = 0.5 * (r_inner + r_outer)
            span_r = r_outer - r_inner
            rot_x = Matrix.Rotation(ang, 4, "X")
            tilt = Matrix.Rotation(0.38 * sign, 4, "Z")
            tr = Matrix.Translation((x_outer * 0.92, mid_r, 0.0))
            res = bmesh.ops.create_cube(bm, size=1.0)
            bmesh.ops.scale(bm, verts=res["verts"], vec=(0.024, span_r, 0.014))
            bmesh.ops.transform(bm, verts=res["verts"], matrix=rot_x @ tr @ tilt)
            for v in res["verts"]:
                for f in v.link_faces:
                    f.material_index = 1
    else:
        for si in range(spoke_count):
            ang = (si / spoke_count) * 2.0 * math.pi
            pair_off = 0.0
            if spoke_style == "split10":
                pair_off = 0.085 if (si % 2 == 0) else -0.085
            elif spoke_style == "mesh":
                pair_off = 0.14 if (si % 2 == 0) else -0.14

            p0 = Vector((x_inner, math.cos(ang) * r_inner, math.sin(ang) * r_inner))
            p1 = Vector((x_outer, math.cos(ang + pair_off) * r_outer, math.sin(ang + pair_off) * r_outer))
            mid = (p0 + p1) * 0.5
            dvec = p1 - p0
            length = dvec.length
            quat = Vector((0, 1, 0)).rotation_difference(dvec.normalized())
            res = bmesh.ops.create_cube(bm, size=1.0)
            bmesh.ops.scale(bm, verts=res["verts"], vec=(spoke_t, length * 1.04, spoke_w))
            bmesh.ops.transform(bm, verts=res["verts"], matrix=Matrix.Translation(mid) @ quat.to_matrix().to_4x4())
            for v in res["verts"]:
                for f in v.link_faces:
                    f.material_index = 1

    # Clean UV mapping: cylindrical tread UVs only on tread band; flat rubber point on sidewalls
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        if f in tread_faces:
            for loop in f.loops:
                co = loop.vert.co
                ang = math.atan2(co.z, co.y)
                loop[uv_layer].uv = (co.x / max(width, 0.1) + 0.5, (ang / (2.0 * math.pi) + 0.5) * 4.0)
        elif f in tire_faces:
            # Sidewall: map to smooth rubber corner so tread lines don't streak across sidewall
            for loop in f.loops:
                loop[uv_layer].uv = (0.04, 0.04)
        else:
            for loop in f.loops:
                co = loop.vert.co
                loop[uv_layer].uv = (co.y * 0.5 + 0.5, co.z * 0.5 + 0.5)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(eu.get_material("Tire_Rubber_Mat"))
    mesh.materials.append(eu.get_material(rim_mat_name))
    mesh.materials.append(eu.get_material("Chrome_Mat"))

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = center
    if parent is not None:
        obj.parent = parent
    eu.apply_smooth_by_angle(obj, 38.0)
    return obj


def build_brake_rotor_and_caliper(
    rotor_name: str,
    caliper_name: str,
    center: Vector,
    wheel_radius: float,
    wheel_width: float,
    is_left: bool,
    is_front: bool,
    caliper_mat_name: str = "Brake_Caliper_Mat",
    parent: Optional[bpy.types.Object] = None,
) -> Tuple[bpy.types.Object, bpy.types.Object]:
    sign = -1.0 if is_left else 1.0
    rotor_r = wheel_radius * 0.51
    rotor_x = center.x + sign * wheel_width * 0.05

    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=28,
        radius1=rotor_r, radius2=rotor_r, depth=0.026,
        matrix=Matrix.Rotation(math.pi * 0.5, 4, "Y"),
    )
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=20,
        radius1=rotor_r * 0.48, radius2=rotor_r * 0.44, depth=0.044,
        matrix=Matrix.Rotation(math.pi * 0.5, 4, "Y"),
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    rmesh = bpy.data.meshes.new(rotor_name)
    bm.to_mesh(rmesh)
    bm.free()
    rmesh.materials.append(eu.get_material("Brake_Rotor_Mat"))
    rotor_obj = bpy.data.objects.new(rotor_name, rmesh)
    bpy.context.scene.collection.objects.link(rotor_obj)
    rotor_obj.location = Vector((rotor_x, center.y, center.z))
    if parent:
        rotor_obj.parent = parent
    eu.apply_smooth_by_angle(rotor_obj, 38.0)

    bm_c = bmesh.new()
    cal_y_dir = -1.0 if is_front else 1.0
    res = bmesh.ops.create_cube(bm_c, size=1.0)
    bmesh.ops.scale(bm_c, verts=res["verts"], vec=(0.072, 0.130, 0.185))
    bmesh.ops.bevel(bm_c, geom=bm_c.edges[:], offset=0.014, segments=2, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    cmesh = bpy.data.meshes.new(caliper_name)
    bm_c.to_mesh(cmesh)
    bm_c.free()
    cmesh.materials.append(eu.get_material(caliper_mat_name))
    cal_obj = bpy.data.objects.new(caliper_name, cmesh)
    bpy.context.scene.collection.objects.link(cal_obj)
    cal_obj.location = Vector((rotor_x + sign * 0.010, center.y + cal_y_dir * rotor_r * 0.66, center.z + 0.02))
    if parent:
        cal_obj.parent = parent
    eu.apply_smooth_by_angle(cal_obj, 38.0)
    return rotor_obj, cal_obj


def build_interior_cabin(
    name: str,
    y_front: float,
    y_rear: float,
    half_w: float,
    floor_z: float,
    dash_z: float,
    has_steering_wheel: bool = True,
    steering_pos: Optional[Vector] = None,
    parent: Optional[bpy.types.Object] = None,
) -> Tuple[bpy.types.Object, Optional[bpy.types.Object]]:
    bm = bmesh.new()

    def add_beveled_box(center: Tuple[float, float, float], size: Tuple[float, float, float], tilt_x: float = 0.0) -> None:
        res = bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, verts=res["verts"], vec=size)
        if abs(tilt_x) > 1e-4:
            bmesh.ops.rotate(bm, verts=res["verts"], cent=(0, 0, 0), matrix=Matrix.Rotation(tilt_x, 3, "X"))
        bmesh.ops.translate(bm, verts=res["verts"], vec=center)

    cabin_len = y_front - y_rear
    y_mid = 0.5 * (y_front + y_rear)

    add_beveled_box((0.0, y_mid, floor_z + 0.03), (half_w * 1.80, cabin_len, 0.06))
    add_beveled_box((0.0, y_rear + 0.06, floor_z + 0.28), (half_w * 1.70, 0.10, 0.48))
    add_beveled_box((0.0, y_mid + 0.04, floor_z + 0.15), (0.20, cabin_len * 0.78, 0.20))
    add_beveled_box((0.0, y_front - 0.16, dash_z), (half_w * 1.66, 0.30, 0.18))
    add_beveled_box((-half_w * 0.44, y_front - 0.19, dash_z + 0.10), (0.30, 0.20, 0.08))

    seat_y = y_mid - 0.06
    for sx in (-half_w * 0.44, half_w * 0.44):
        add_beveled_box((sx, seat_y, floor_z + 0.12), (0.40, 0.42, 0.11))
        add_beveled_box((sx, seat_y - 0.17, floor_z + 0.36), (0.38, 0.10, 0.44), tilt_x=0.22)
        add_beveled_box((sx, seat_y - 0.23, floor_z + 0.62), (0.19, 0.08, 0.15), tilt_x=0.15)

    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.015, segments=1, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(eu.get_material("Interior_Cabin_Mat"))
    cabin_obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(cabin_obj)
    if parent:
        cabin_obj.parent = parent
    eu.apply_smooth_by_angle(cabin_obj, 40.0)

    sw_obj = None
    if has_steering_wheel:
        sw_pos = steering_pos or Vector((-half_w * 0.44, y_front - 0.34, dash_z + 0.04))
        bm_s = bmesh.new()
        ring_segs = 24
        tube_segs = 8
        R_sw = 0.155
        r_sw = 0.017
        sw_rings = []
        for i in range(ring_segs):
            a = (i / ring_segs) * 2.0 * math.pi
            cx = math.cos(a) * R_sw
            cz = math.sin(a) * R_sw
            n_rad = Vector((math.cos(a), 0.0, math.sin(a)))
            t_ring = []
            for j in range(tube_segs):
                b = (j / tube_segs) * 2.0 * math.pi
                pt = Vector((cx, 0, cz)) + n_rad * (math.cos(b) * r_sw) + Vector((0, math.sin(b) * r_sw, 0))
                t_ring.append(bm_s.verts.new(pt))
            sw_rings.append(t_ring)
        for i in range(ring_segs):
            ni = (i + 1) % ring_segs
            for j in range(tube_segs):
                nj = (j + 1) % tube_segs
                bm_s.faces.new((sw_rings[i][j], sw_rings[ni][j], sw_rings[ni][nj], sw_rings[i][nj]))
        bmesh.ops.create_cone(
            bm_s, cap_ends=True, segments=14, radius1=0.052, radius2=0.046, depth=0.045,
            matrix=Matrix.Rotation(math.pi * 0.5, 4, "X")
        )
        for sa in (0.0, math.pi, -math.pi * 0.5):
            res = bmesh.ops.create_cube(bm_s, size=1.0)
            bmesh.ops.scale(bm_s, verts=res["verts"], vec=(R_sw * 0.85, 0.016, 0.024))
            bmesh.ops.translate(bm_s, verts=res["verts"], vec=(R_sw * 0.45, 0, 0))
            bmesh.ops.rotate(bm_s, verts=res["verts"], cent=(0, 0, 0), matrix=Matrix.Rotation(sa, 3, "Y"))
        bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
        sw_mesh = bpy.data.meshes.new("Steering_Wheel")
        bm_s.to_mesh(sw_mesh)
        bm_s.free()
        sw_mesh.materials.append(eu.get_material("Trim_Dark_Mat"))
        sw_obj = bpy.data.objects.new("Steering_Wheel", sw_mesh)
        bpy.context.scene.collection.objects.link(sw_obj)
        sw_obj.location = sw_pos
        sw_obj.rotation_euler = Euler((math.radians(-22.0), 0.0, 0.0), "XYZ")
        if parent:
            sw_obj.parent = parent
        eu.apply_smooth_by_angle(sw_obj, 38.0)

    return cabin_obj, sw_obj


def carve_wheel_wells_and_add_liners(
    body_obj: bpy.types.Object,
    wheel_specs: Sequence[Tuple[Vector, float, float]],
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    """Cuts recessed wheel arches out of body_obj using clean Boolean cylinders
    and creates closed matte Wheelwell_Liner tubs tucked strictly inside the fender skin."""
    liner_bm = bmesh.new()

    for idx, (w_pos, w_r, w_w) in enumerate(wheel_specs):
        cut_r = w_r + 0.055
        cut_w = w_w + 0.16
        sign = -1.0 if w_pos.x < 0 else 1.0
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=32,
            radius=cut_r,
            depth=cut_w + 0.25,
            location=(w_pos.x + sign * 0.05, w_pos.y, w_pos.z + 0.005),
            rotation=(0.0, math.pi * 0.5, 0.0),
        )
        cutter = bpy.context.active_object
        cutter.name = f"_ArchCutter_{idx}"

        mod = body_obj.modifiers.new(name=f"ArchCut_{idx}", type="BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cutter
        bpy.context.view_layer.objects.active = body_obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(cutter, do_unlink=True)

        # Keep liner strictly recessed inside fender outer surface so it never pokes above/outside paint
        liner_r = cut_r - 0.014
        inboard_x = w_pos.x - sign * (w_w * 0.58)
        outboard_x = w_pos.x + sign * (w_w * 0.28)
        arc_segs = 20
        in_ring = []
        out_ring = []
        for s in range(arc_segs + 1):
            a = -0.10 + (s / arc_segs) * (math.pi + 0.20)
            ly = w_pos.y + math.cos(a) * liner_r
            lz = max(0.13, w_pos.z + math.sin(a) * liner_r)
            in_ring.append(liner_bm.verts.new((inboard_x, ly, lz)))
            out_ring.append(liner_bm.verts.new((outboard_x, ly, lz)))
        for s in range(arc_segs):
            liner_bm.faces.new((in_ring[s], in_ring[s + 1], out_ring[s + 1], out_ring[s]))
        center_in = liner_bm.verts.new((inboard_x, w_pos.y, w_pos.z + 0.05))
        for s in range(arc_segs):
            liner_bm.faces.new((center_in, in_ring[s + 1], in_ring[s]))

    bmesh.ops.recalc_face_normals(liner_bm, faces=liner_bm.faces)
    lmesh = bpy.data.meshes.new("Wheelwell_Liners")
    liner_bm.to_mesh(lmesh)
    liner_bm.free()
    lmesh.materials.append(eu.get_material("Wheelwell_Liner_Mat"))
    liner_obj = bpy.data.objects.new("Wheelwell_Liners", lmesh)
    bpy.context.scene.collection.objects.link(liner_obj)
    if parent:
        liner_obj.parent = parent
    eu.apply_smooth_by_angle(liner_obj, 45.0)
    return liner_obj


# ---------------------------------------------------------------------------
# Hero Player Supercar Builder (Asset 01)
# ---------------------------------------------------------------------------
def build_player_supercar(force: bool = False) -> Dict:
    name = "player-apex-supercar"
    category = "player"
    if not force and eu.is_asset_done(name, category):
        print(f"[01/41] {name} | SKIPPED (already verified)")
        return {}

    eu.clear_scene()
    eu.ensure_dirs()

    fl_pos = Vector((-0.85, 1.36, 0.345))
    fr_pos = Vector((0.85, 1.36, 0.345))
    rl_pos = Vector((-0.87, -1.34, 0.360))
    rr_pos = Vector((0.87, -1.34, 0.360))
    front_r, front_w = 0.345, 0.265
    rear_r, rear_w = 0.360, 0.315

    # 1. Lofted 22-Station Supercar Fuselage (higher wheel haunches + recessed greenhouse pocket for crisp glass!)
    # (y, half_w, bottom_z, rocker_z, belt_z, crown_z, cabin_w, roof_z)
    stations: List[Tuple[float, float, float, float, float, float, float, float]] = [
        (2.28, 0.68, 0.14, 0.19, 0.30, 0.31, 0.0, 0.31),
        (2.16, 0.88, 0.14, 0.21, 0.39, 0.43, 0.0, 0.43),
        (1.98, 0.96, 0.14, 0.24, 0.50, 0.55, 0.0, 0.55),
        (1.75, 1.00, 0.14, 0.26, 0.62, 0.68, 0.0, 0.68),
        (1.52, 1.02, 0.15, 0.28, 0.72, 0.76, 0.0, 0.76),
        (1.36, 1.03, 0.15, 0.28, 0.75, 0.78, 0.0, 0.78),  # Front axle haunch clears 0.345+0.40 cleanly
        (1.14, 1.00, 0.14, 0.26, 0.71, 0.75, 0.0, 0.75),
        (0.92, 0.97, 0.13, 0.24, 0.69, 0.73, 0.52, 0.74),  # Windshield base cowl
        (0.66, 0.95, 0.13, 0.23, 0.69, 0.74, 0.54, 0.94),
        (0.38, 0.93, 0.13, 0.23, 0.70, 0.74, 0.54, 1.11),  # Roof A-pillar apex
        (0.10, 0.93, 0.13, 0.23, 0.71, 0.75, 0.54, 1.15),  # Roof crown
        (-0.20, 0.95, 0.13, 0.24, 0.73, 0.76, 0.52, 1.13),
        (-0.50, 0.97, 0.13, 0.25, 0.76, 0.79, 0.48, 1.03),  # Side intake pocket
        (-0.78, 1.00, 0.14, 0.27, 0.81, 0.83, 0.44, 0.93),
        (-1.05, 1.04, 0.15, 0.29, 0.85, 0.87, 0.40, 0.88),
        (-1.34, 1.05, 0.16, 0.30, 0.87, 0.89, 0.0, 0.89),  # Rear axle haunch
        (-1.60, 1.02, 0.17, 0.30, 0.86, 0.88, 0.0, 0.88),
        (-1.82, 0.98, 0.19, 0.31, 0.83, 0.85, 0.0, 0.85),
        (-2.02, 0.93, 0.22, 0.32, 0.80, 0.81, 0.0, 0.81),
        (-2.15, 0.87, 0.25, 0.34, 0.76, 0.77, 0.0, 0.77),
        (-2.24, 0.80, 0.28, 0.36, 0.72, 0.73, 0.0, 0.73),
        (-2.28, 0.70, 0.30, 0.38, 0.67, 0.68, 0.0, 0.68),
    ]

    bm_body = bmesh.new()
    rings: List[List[bmesh.types.BMVert]] = []
    for st in stations:
        y, hw, bz, rz, beltz, crz, cabw, roofz = st
        intake_tuck = 0.075 * math.sin(math.pi * (y + 0.95) / 1.0) if (-0.95 < y < 0.05) else 0.0
        hood_dip = 0.045 * math.sin(math.pi * (y - 1.15) / 0.90) if (1.15 < y < 2.05) else 0.0
        cw = cabw if cabw > 0.05 else hw * 0.58
        rz_top = roofz if cabw > 0.05 else (crz + 0.015)

        pts = [
            (0.0, y, bz),
            (hw * 0.72, y, bz),
            (hw * 0.95, y, rz),
            (hw - intake_tuck * 0.6, y, 0.5 * (rz + beltz)),
            (hw - intake_tuck * 0.25, y, beltz),
            (hw * 0.88, y, crz),
            (cw * 0.96, y, (beltz + rz_top) * 0.52),
            (cw * 0.80, y, rz_top - 0.03),
            (cw * 0.42, y, rz_top - hood_dip * 0.6),
            (0.0, y, rz_top + 0.01 - hood_dip),
            (-cw * 0.42, y, rz_top - hood_dip * 0.6),
            (-cw * 0.80, y, rz_top - 0.03),
            (-cw * 0.96, y, (beltz + rz_top) * 0.52),
            (-hw * 0.88, y, crz),
            (-(hw - intake_tuck * 0.25), y, beltz),
            (-(hw - intake_tuck * 0.6), y, 0.5 * (rz + beltz)),
            (-hw * 0.95, y, rz),
            (-hw * 0.72, y, bz),
        ]
        rings.append([bm_body.verts.new(p) for p in pts])

    n_ring = len(rings[0])
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(n_ring):
            ns = (s + 1) % n_ring
            bm_body.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
    bm_body.faces.new(rings[0][::-1])
    bm_body.faces.new(rings[-1])

    bmesh.ops.recalc_face_normals(bm_body, faces=bm_body.faces)
    body_mesh = bpy.data.meshes.new("Paint_Body")
    bm_body.to_mesh(body_mesh)
    bm_body.free()
    body_mesh.materials.append(eu.get_material("Paint_Player_Mat"))
    body_obj = bpy.data.objects.new("Paint_Body", body_mesh)
    bpy.context.scene.collection.objects.link(body_obj)

    # Subsurf level 2 for silky compound curves and ~33k target tris
    sub = body_obj.modifiers.new("BodySub", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    bpy.context.view_layer.objects.active = body_obj
    bpy.ops.object.modifier_apply(modifier=sub.name)

    # Extra smooth bevel on Carbon_Aero and subtle higher wheel segments (44) to hit 30k-48k hero budget
    # Carve cabin window opening cleanly so Interior_Cabin & Steering_Wheel are visible through tinted glass!
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.24, 0.94))
    cab_cut = bpy.context.active_object
    cab_cut.scale = (1.16, 1.12, 0.38)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bm_cc = bmesh.new()
    bm_cc.from_mesh(cab_cut.data)
    for v in bm_cc.verts:
        if v.co.z > 0.0:
            v.co.x *= 0.80
            if v.co.y > 0.0:
                v.co.y *= 0.56
    bm_cc.to_mesh(cab_cut.data)
    bm_cc.free()

    for v in cab_cut.data.vertices:
        if v.co.z > 0.13:
            v.co.z = 0.13
    mod_cab = body_obj.modifiers.new(name="CabinCut", type="BOOLEAN")
    mod_cab.operation = "DIFFERENCE"
    mod_cab.object = cab_cut
    bpy.context.view_layer.objects.active = body_obj
    bpy.ops.object.modifier_apply(modifier=mod_cab.name)
    bpy.data.objects.remove(cab_cut, do_unlink=True)

    # Carve 4 real wheel wells + add tucked inner wheelwell liners
    liner_obj = carve_wheel_wells_and_add_liners(
        body_obj,
        [(fl_pos, front_r, front_w), (fr_pos, front_r, front_w), (rl_pos, rear_r, rear_w), (rr_pos, rear_r, rear_w)],
    )
    eu.apply_smooth_by_angle(body_obj, 38.0)

    # 2. Carbon_Aero: Flush-mounted front splitter + end fences, side skirts, tucked rear diffuser, wing uprights
    bm_aero = bmesh.new()

    def add_aero_box(c: Tuple[float, float, float], s: Tuple[float, float, float], rot_x: float = 0.0) -> None:
        res = bmesh.ops.create_cube(bm_aero, size=1.0)
        bmesh.ops.scale(bm_aero, verts=res["verts"], vec=s)
        if abs(rot_x) > 1e-4:
            bmesh.ops.rotate(bm_aero, verts=res["verts"], cent=(0, 0, 0), matrix=Matrix.Rotation(rot_x, 3, "X"))
        bmesh.ops.translate(bm_aero, verts=res["verts"], vec=c)

    # Flush front chin splitter + endplates
    add_aero_box((0.0, 2.15, 0.14), (1.76, 0.34, 0.036))
    for sx in (-0.88, 0.88):
        add_aero_box((sx, 2.09, 0.18), (0.025, 0.22, 0.10))
    # Flush sculpted side skirts tucked cleanly into lower rocker sill
    for sx in (-0.90, 0.90):
        add_aero_box((sx, 0.02, 0.145), (0.18, 1.82, 0.045))
        add_aero_box((sx * 1.07, -0.78, 0.19), (0.024, 0.24, 0.11))
    # Tucked rear multi-fin diffuser
    add_aero_box((0.0, -2.14, 0.24), (1.46, 0.34, 0.05), rot_x=0.18)
    for fx in (-0.56, -0.28, 0.0, 0.28, 0.56):
        add_aero_box((fx, -2.16, 0.25), (0.024, 0.30, 0.17), rot_x=0.15)
    # Rear wing uprights
    for ux in (-0.52, 0.52):
        add_aero_box((ux, -2.02, 0.87), (0.035, 0.18, 0.20), rot_x=-0.18)

    bmesh.ops.bevel(bm_aero, geom=bm_aero.edges[:], offset=0.006, segments=1, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm_aero, faces=bm_aero.faces)
    uv_l = bm_aero.loops.layers.uv.verify()
    for f in bm_aero.faces:
        for lp in f.loops:
            lp[uv_l].uv = (lp.vert.co.x * 2.0, lp.vert.co.y * 2.0)
    aero_mesh = bpy.data.meshes.new("Carbon_Aero")
    bm_aero.to_mesh(aero_mesh)
    bm_aero.free()
    aero_mesh.materials.append(eu.get_material("Carbon_Aero_Mat"))
    aero_obj = bpy.data.objects.new("Carbon_Aero", aero_mesh)
    bpy.context.scene.collection.objects.link(aero_obj)
    eu.apply_smooth_by_angle(aero_obj, 38.0)

    # 3. Active_Spoiler
    bm_w = bmesh.new()
    foil_pts = [
        (0.0, 0.14, 0.006), (0.0, 0.08, 0.022), (0.0, -0.02, 0.024),
        (0.0, -0.14, 0.030), (0.0, -0.15, 0.020), (0.0, 0.02, 0.002),
    ]
    w_r0 = [bm_w.verts.new((-0.88, p[1], p[2])) for p in foil_pts]
    w_r1 = [bm_w.verts.new((0.88, p[1], p[2])) for p in foil_pts]
    for i in range(len(foil_pts)):
        ni = (i + 1) % len(foil_pts)
        bm_w.faces.new((w_r0[i], w_r0[ni], w_r1[ni], w_r1[i]))
    bm_w.faces.new(w_r0[::-1])
    bm_w.faces.new(w_r1)
    for ex in (-0.89, 0.89):
        res = bmesh.ops.create_cube(bm_w, size=1.0)
        bmesh.ops.scale(bm_w, verts=res["verts"], vec=(0.022, 0.34, 0.14))
        bmesh.ops.translate(bm_w, verts=res["verts"], vec=(ex, -0.01, 0.015))
    bmesh.ops.recalc_face_normals(bm_w, faces=bm_w.faces)
    uv_w = bm_w.loops.layers.uv.verify()
    for f in bm_w.faces:
        for lp in f.loops:
            lp[uv_w].uv = (lp.vert.co.x * 2.0, lp.vert.co.y * 2.0)
    wing_mesh = bpy.data.meshes.new("Active_Spoiler")
    bm_w.to_mesh(wing_mesh)
    bm_w.free()
    wing_mesh.materials.append(eu.get_material("Carbon_Aero_Mat"))
    wing_obj = bpy.data.objects.new("Active_Spoiler", wing_mesh)
    bpy.context.scene.collection.objects.link(wing_obj)
    wing_obj.location = Vector((0.0, -2.05, 0.96))
    eu.apply_smooth_by_angle(wing_obj, 38.0)

    # 4. Glass_Windows (smooth flush wrap-around windshield + side glass + rear glass engine deck)
    bm_g = bmesh.new()
    ws_r0 = [bm_g.verts.new((-0.53, 0.87, 0.76)), bm_g.verts.new((0.0, 0.91, 0.77)), bm_g.verts.new((0.53, 0.87, 0.76))]
    ws_r1 = [bm_g.verts.new((-0.49, 0.62, 0.95)), bm_g.verts.new((0.0, 0.65, 0.97)), bm_g.verts.new((0.49, 0.62, 0.95))]
    ws_r2 = [bm_g.verts.new((-0.44, 0.36, 1.09)), bm_g.verts.new((0.0, 0.40, 1.11)), bm_g.verts.new((0.44, 0.36, 1.09))]
    for ring_pair in ((ws_r0, ws_r1), (ws_r1, ws_r2)):
        for i in range(2):
            bm_g.faces.new((ring_pair[0][i], ring_pair[0][i + 1], ring_pair[1][i + 1], ring_pair[1][i]))
    # Side windows tucked cleanly inside A/B-pillar frame
    for sgn in (-1.0, 1.0):
        v0 = bm_g.verts.new((sgn * 0.63, 0.76, 0.74))
        v1 = bm_g.verts.new((sgn * 0.65, -0.32, 0.76))
        v2 = bm_g.verts.new((sgn * 0.50, -0.32, 1.06))
        v3 = bm_g.verts.new((sgn * 0.48, 0.34, 1.08))
        bm_g.faces.new((v0, v1, v2, v3) if sgn > 0 else (v3, v2, v1, v0))
    # Rear glass engine deck cover
    rg0 = [bm_g.verts.new((-0.42, -0.52, 1.04)), bm_g.verts.new((0.42, -0.52, 1.04))]
    rg1 = [bm_g.verts.new((-0.36, -1.62, 0.89)), bm_g.verts.new((0.36, -1.62, 0.89))]
    bm_g.faces.new((rg0[0], rg0[1], rg1[1], rg1[0]))
    bmesh.ops.solidify(bm_g, geom=bm_g.faces[:], thickness=0.012)
    bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
    glass_mesh = bpy.data.meshes.new("Glass_Windows")
    bm_g.to_mesh(glass_mesh)
    bm_g.free()
    glass_mesh.materials.append(eu.get_material("Glass_Tinted_Mat"))
    glass_obj = bpy.data.objects.new("Glass_Windows", glass_mesh)
    bpy.context.scene.collection.objects.link(glass_obj)
    eu.apply_smooth_by_angle(glass_obj, 42.0)

    # 5. Trim_Dark (front grille, side intake vanes, wing mirrors, window pillar frame, V10 plenum)
    bm_t = bmesh.new()

    def add_trim_box(c: Tuple[float, float, float], s: Tuple[float, float, float], rot_z: float = 0.0) -> None:
        res = bmesh.ops.create_cube(bm_t, size=1.0)
        bmesh.ops.scale(bm_t, verts=res["verts"], vec=s)
        if abs(rot_z) > 1e-4:
            bmesh.ops.rotate(bm_t, verts=res["verts"], cent=(0, 0, 0), matrix=Matrix.Rotation(rot_z, 3, "Z"))
        bmesh.ops.translate(bm_t, verts=res["verts"], vec=c)

    add_trim_box((0.0, 2.21, 0.22), (1.16, 0.10, 0.14))
    for sx in (-0.92, 0.92):
        for iz in (0.40, 0.50, 0.60):
            add_trim_box((sx, -0.42, iz), (0.08, 0.42, 0.025))
    for sx in (-1.0, 1.0):
        add_trim_box((sx * 0.94, 0.56, 0.74), (0.14, 0.08, 0.03), rot_z=sx * 0.25)
        add_trim_box((sx * 1.03, 0.54, 0.77), (0.18, 0.12, 0.08), rot_z=sx * 0.15)
    # Rear lower mesh (positioned above exhausts so exhaust tips protrude cleanly below/through)
    add_trim_box((0.0, -2.25, 0.48), (1.36, 0.06, 0.18))

    bmesh.ops.bevel(bm_t, geom=bm_t.edges[:], offset=0.004, segments=1, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm_t, faces=bm_t.faces)
    trim_mesh = bpy.data.meshes.new("Trim_Dark")
    bm_t.to_mesh(trim_mesh)
    bm_t.free()
    trim_mesh.materials.append(eu.get_material("Trim_Dark_Mat"))
    trim_obj = bpy.data.objects.new("Trim_Dark", trim_mesh)
    bpy.context.scene.collection.objects.link(trim_obj)
    eu.apply_smooth_by_angle(trim_obj, 38.0)

    # 6. Trim_Chrome: Quad brushed titanium exhaust tips protruding cleanly at rear diffuser
    bm_ex = bmesh.new()
    exhaust_pts = [
        Vector((-0.42, -2.28, 0.34)), Vector((-0.29, -2.28, 0.34)),
        Vector((0.29, -2.28, 0.34)), Vector((0.42, -2.28, 0.34)),
    ]
    for ep in exhaust_pts:
        bmesh.ops.create_cone(
            bm_ex, cap_ends=True, segments=18, radius1=0.048, radius2=0.048, depth=0.16,
            matrix=Matrix.Translation(ep + Vector((0, 0.04, 0))) @ Matrix.Rotation(math.pi * 0.5, 4, "X"),
        )
    bmesh.ops.recalc_face_normals(bm_ex, faces=bm_ex.faces)
    ex_mesh = bpy.data.meshes.new("Trim_Chrome")
    bm_ex.to_mesh(ex_mesh)
    bm_ex.free()
    ex_mesh.materials.append(eu.get_material("Chrome_Mat"))
    ex_obj = bpy.data.objects.new("Trim_Chrome", ex_mesh)
    bpy.context.scene.collection.objects.link(ex_obj)
    eu.apply_smooth_by_angle(ex_obj, 38.0)

    # 7. Interior Cabin & Separate Steering_Wheel
    cabin_obj, sw_obj = build_interior_cabin(
        "Interior_Cabin",
        y_front=0.68, y_rear=-0.38, half_w=0.62, floor_z=0.22, dash_z=0.66,
        has_steering_wheel=True, steering_pos=Vector((-0.34, 0.34, 0.72)),
    )

    # 8. Optics
    def make_optic_mesh(mname: str, mat_name: str, boxes: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float], float]]) -> bpy.types.Object:
        bm_o = bmesh.new()
        for c, s, rz in boxes:
            res = bmesh.ops.create_cube(bm_o, size=1.0)
            bmesh.ops.scale(bm_o, verts=res["verts"], vec=s)
            if abs(rz) > 1e-4:
                bmesh.ops.rotate(bm_o, verts=res["verts"], cent=(0, 0, 0), matrix=Matrix.Rotation(rz, 3, "Z"))
            bmesh.ops.translate(bm_o, verts=res["verts"], vec=c)
        bmesh.ops.bevel(bm_o, geom=bm_o.edges[:], offset=0.004, segments=1, affect="EDGES")
        bmesh.ops.recalc_face_normals(bm_o, faces=bm_o.faces)
        m = bpy.data.meshes.new(mname)
        bm_o.to_mesh(m)
        bm_o.free()
        m.materials.append(eu.get_material(mat_name))
        o = bpy.data.objects.new(mname, m)
        bpy.context.scene.collection.objects.link(o)
        eu.apply_smooth_by_angle(o, 38.0)
        return o

    hl_emit_obj = make_optic_mesh("Headlight_Emitter", "Headlight_Emitter_Mat", [
        ((-0.68, 2.02, 0.47), (0.16, 0.08, 0.045), 0.22),
        ((0.68, 2.02, 0.47), (0.16, 0.08, 0.045), -0.22),
    ])
    hl_glass_obj = make_optic_mesh("Headlight_Glass", "Headlight_Glass_Mat", [
        ((-0.69, 2.04, 0.48), (0.24, 0.14, 0.065), 0.22),
        ((0.69, 2.04, 0.48), (0.24, 0.14, 0.065), -0.22),
    ])
    tl_emit_obj = make_optic_mesh("Taillight_Emitter", "Taillight_Emitter_Mat", [
        ((-0.66, -2.23, 0.64), (0.38, 0.05, 0.048), -0.06),
        ((0.66, -2.23, 0.64), (0.38, 0.05, 0.048), 0.06),
    ])
    tl_glass_obj = make_optic_mesh("Taillight_Glass", "Headlight_Glass_Mat", [
        ((-0.66, -2.25, 0.64), (0.42, 0.04, 0.065), -0.06),
        ((0.66, -2.25, 0.64), (0.42, 0.04, 0.065), 0.06),
    ])
    third_brake_obj = make_optic_mesh("Brake_ThirdLight", "Taillight_Emitter_Mat", [
        ((0.0, -1.70, 0.87), (0.46, 0.03, 0.025), 0.0),
    ])
    bl_fl = make_optic_mesh("Blinker_FL", "Blinker_Amber_Mat", [((-0.82, 1.96, 0.46), (0.06, 0.05, 0.028), 0.22)])
    bl_fr = make_optic_mesh("Blinker_FR", "Blinker_Amber_Mat", [((0.82, 1.96, 0.46), (0.06, 0.05, 0.028), -0.22)])
    bl_rl = make_optic_mesh("Blinker_RL", "Blinker_Amber_Mat", [((-0.84, -2.20, 0.62), (0.08, 0.04, 0.032), -0.08)])
    bl_rr = make_optic_mesh("Blinker_RR", "Blinker_Amber_Mat", [((0.84, -2.20, 0.62), (0.08, 0.04, 0.032), 0.08)])

    # 9. Four Wheels (36-seg, 10-spoke forged), Rotors & Stationary Calipers
    w_fl = build_profiled_wheel("Wheel_FL", fl_pos, front_r, front_w, True, 10, "split10", 36)
    w_fr = build_profiled_wheel("Wheel_FR", fr_pos, front_r, front_w, False, 10, "split10", 36)
    w_rl = build_profiled_wheel("Wheel_RL", rl_pos, rear_r, rear_w, True, 10, "split10", 36)
    w_rr = build_profiled_wheel("Wheel_RR", rr_pos, rear_r, rear_w, False, 10, "split10", 36)

    rot_fl, cal_fl = build_brake_rotor_and_caliper("Rotor_FL", "Caliper_FL", fl_pos, front_r, front_w, True, True)
    rot_fr, cal_fr = build_brake_rotor_and_caliper("Rotor_FR", "Caliper_FR", fr_pos, front_r, front_w, False, True)
    rot_rl, cal_rl = build_brake_rotor_and_caliper("Rotor_RL", "Caliper_RL", rl_pos, rear_r, rear_w, True, False)
    rot_rr, cal_rr = build_brake_rotor_and_caliper("Rotor_RR", "Caliper_RR", rr_pos, rear_r, rear_w, False, False)

    all_objs = [
        body_obj, liner_obj, aero_obj, wing_obj, glass_obj, trim_obj, ex_obj,
        cabin_obj, sw_obj, hl_emit_obj, hl_glass_obj, tl_emit_obj, tl_glass_obj,
        third_brake_obj, bl_fl, bl_fr, bl_rl, bl_rr,
        w_fl, w_fr, w_rl, w_rr, rot_fl, cal_fl, rot_fr, cal_fr, rot_rl, cal_rl, rot_rr, cal_rr,
    ]
    shift = eu.recalc_normals_and_ground(all_objs, ground_z=0.0, center_xy=True, embed_offset=0.0)

    def shifted(v: Vector) -> List[float]:
        p = v + shift
        return [p.x, p.y, p.z]

    anchors_bl = {
        "wheelCenters": {
            "fl": shifted(fl_pos), "fr": shifted(fr_pos),
            "rl": shifted(rl_pos), "rr": shifted(rr_pos),
        },
        "wheelRadius": front_r,
        "rearWheelRadius": rear_r,
        "headlights": [shifted(Vector((-0.68, 2.04, 0.47))), shifted(Vector((0.68, 2.04, 0.47)))],
        "taillights": [shifted(Vector((-0.66, -2.25, 0.64))), shifted(Vector((0.66, -2.25, 0.64)))],
        "exhausts": [shifted(ep) for ep in exhaust_pts],
        "cockpitCam": shifted(Vector((-0.34, 0.02, 0.98))),
        "hoodCam": shifted(Vector((0.0, 1.35, 0.88))),
        "extra": {
            "activeSpoilerPivot": shifted(Vector((0.0, -2.05, 0.96))),
            "steeringWheelPivot": shifted(Vector((-0.34, 0.34, 0.72))),
        },
    }

    previews = eu.render_preview(name, all_objs, views=("34", "side", "rear"))
    entry = eu.export_asset(
        asset_id=1, name=name, category=category, root_objects=all_objs,
        preview_paths=previews, anchors_blender=anchors_bl, origin_ground_offset=0.0,
        notes="Hero mid-engine supercar; Active_Spoiler rear hinge pivot; Steering_Wheel column pivot; 36-seg wheels + stationary calipers.",
    )
    print(f"[01/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


if __name__ == "__main__":
    build_player_supercar()
