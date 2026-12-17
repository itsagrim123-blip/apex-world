"""Category A: High-Detail NPC Traffic Fleet (Assets 02-08)."""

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
import gen_player_car as gpc


def _lerp_station(
    stations: Sequence[Tuple[float, float, float, float, float, float, float, float]],
    y: float,
) -> Tuple[float, float, float, float, float, float, float, float]:
    """C1 smoothstep interpolation along longitudinal station table (sorted descending in y)."""
    if y >= stations[0][0]:
        return stations[0]
    if y <= stations[-1][0]:
        return stations[-1]
    for i in range(len(stations) - 1):
        a = stations[i]
        b = stations[i + 1]
        if a[0] >= y >= b[0]:
            span = max(1e-5, a[0] - b[0])
            t = (a[0] - y) / span
            # Keep cabin step crisp when transitioning cabw 0 -> >0
            st = t * t * (3.0 - 2.0 * t)
            return tuple(a[k] + (b[k] - a[k]) * st for k in range(8))  # type: ignore
    return stations[-1]


def _loft_stations_mesh(
    name: str,
    stations: Sequence[Tuple[float, float, float, float, float, float, float, float]],
    mat_name: str,
    longitudinal_steps: int = 32,
    taper_cabin: bool = True,
    window_band: Optional[Tuple[float, float]] = None,
) -> bpy.types.Object:
    """Lofts a smooth automotive body shell from Hermite-interpolated longitudinal stations
    without Catmull-Clark shrinkage so roof rails, spoilers, and windows fit flush.
    Station: (y, half_w, bottom_z, rocker_z, belt_z, crown_z, cabin_half_w, roof_z)."""
    y_max = stations[0][0]
    y_min = stations[-1][0]
    bm = bmesh.new()
    rings: List[List[bmesh.types.BMVert]] = []

    for si in range(longitudinal_steps + 1):
        u = si / float(longitudinal_steps)
        y = y_max + (y_min - y_max) * u
        _, hw, bz, rz, beltz, crz, cabw, roofz = _lerp_station(stations, y)
        has_cab = cabw > 0.08
        cw = cabw if has_cab else hw * 0.56
        rz_top = roofz if has_cab else (crz + 0.015)
        tumble = 0.85 if (taper_cabin and has_cab) else 0.93

        # Recess greenhouse wall slightly inside window_band so Glass_Windows sits 100% proud with zero z-fighting
        win_recess = 1.0
        if has_cab and window_band is not None:
            wb_front, wb_rear = window_band
            if wb_rear <= y <= wb_front:
                win_recess = 0.84

        pts = [
            (0.0, y, bz),
            (hw * 0.74, y, bz),
            (hw * 0.96, y, rz),
            (hw, y, 0.5 * (rz + beltz)),
            (hw * 0.97, y, beltz),
            (hw * 0.88, y, crz),
            (cw * 0.96 * win_recess, y, beltz + (rz_top - beltz) * 0.38),
            (cw * tumble * (0.94 if win_recess < 1.0 else 1.0), y, rz_top - 0.02),
            (cw * 0.45, y, rz_top),
            (0.0, y, rz_top + 0.012),
            (-cw * 0.45, y, rz_top),
            (-cw * tumble * (0.94 if win_recess < 1.0 else 1.0), y, rz_top - 0.02),
            (-cw * 0.96 * win_recess, y, beltz + (rz_top - beltz) * 0.38),
            (-hw * 0.88, y, crz),
            (-hw * 0.97, y, beltz),
            (-hw, y, 0.5 * (rz + beltz)),
            (-hw * 0.96, y, rz),
            (-hw * 0.74, y, bz),
        ]
        rings.append([bm.verts.new(p) for p in pts])

    n_ring = len(rings[0])
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(n_ring):
            ns = (s + 1) % n_ring
            bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(eu.get_material(mat_name))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _make_boxes_mesh(
    name: str,
    mat_name: str,
    boxes: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]],
    bevel: float = 0.006,
    box_uv: bool = False,
) -> bpy.types.Object:
    bm = bmesh.new()
    for c, s, rot in boxes:
        res = bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, verts=res["verts"], vec=s)
        if any(abs(a) > 1e-4 for a in rot):
            bmesh.ops.rotate(bm, verts=res["verts"], cent=(0, 0, 0), matrix=Euler(rot, "XYZ").to_matrix())
        bmesh.ops.translate(bm, verts=res["verts"], vec=c)
    if bevel > 0 and len(bm.edges) > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if box_uv:
        uv_l = bm.loops.layers.uv.verify()
        for f in bm.faces:
            n = f.normal
            for lp in f.loops:
                p = lp.vert.co
                if abs(n.x) >= abs(n.y) and abs(n.x) >= abs(n.z):
                    lp[uv_l].uv = (p.y * 0.5, p.z * 0.5)
                elif abs(n.y) >= abs(n.x) and abs(n.y) >= abs(n.z):
                    lp[uv_l].uv = (p.x * 0.5, p.z * 0.5)
                else:
                    lp[uv_l].uv = (p.x * 0.5, p.y * 0.5)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(eu.get_material(mat_name))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    eu.apply_smooth_by_angle(obj, 38.0)
    return obj


def _build_fitted_greenhouse(
    stations: Sequence[Tuple[float, float, float, float, float, float, float, float]],
    y_ws_bot: float,
    y_ws_top: float,
    y_rear_top: float,
    y_rear_bot: float,
    taper_cabin: bool = True,
) -> Tuple[bpy.types.Object, bpy.types.Object]:
    """Builds flush-fitted Glass_Windows + matching Trim_Dark A/B/C-pillar & window surrounds
    directly from the lofted stations so zero corners protrude or sink into Paint_Body."""
    bm_g = bmesh.new()
    bm_p = bmesh.new()
    tumble = 0.85 if taper_cabin else 0.93

    def cab_ring_pts(y: float, out_off: float = 0.016) -> Tuple[float, float, float, float, float]:
        _, hw, _, _, beltz, crz, cabw, roofz = _lerp_station(stations, y)
        cw = cabw if cabw > 0.08 else hw * 0.56
        z_bot = max(beltz, crz) + 0.02
        z_top = roofz - 0.025
        w_bot = cw * 0.96 + out_off
        w_top = cw * tumble + out_off * 0.8
        return w_bot, w_top, z_bot, z_top, roofz

    # Windshield (y_ws_bot -> y_ws_top, curved across 3 points)
    wb_bot, wb_top, zb_ws, zt_ws, _ = cab_ring_pts(y_ws_bot, out_off=0.024)
    wt_bot, wt_top, _, zt_top, _ = cab_ring_pts(y_ws_top, out_off=0.024)
    ws_w0 = wb_bot * 0.82
    ws_w1 = wt_top * 0.82
    r0 = [
        bm_g.verts.new((-ws_w0, y_ws_bot + 0.05, zb_ws + 0.01)),
        bm_g.verts.new((0.0, y_ws_bot + 0.08, zb_ws + 0.01)),
        bm_g.verts.new((ws_w0, y_ws_bot + 0.05, zb_ws + 0.01)),
    ]
    r1 = [
        bm_g.verts.new((-ws_w1, y_ws_top + 0.06, zt_top - 0.02)),
        bm_g.verts.new((0.0, y_ws_top + 0.09, zt_top - 0.01)),
        bm_g.verts.new((ws_w1, y_ws_top + 0.06, zt_top - 0.02)),
    ]
    for i in range(2):
        bm_g.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i]))

    # Rear glass (y_rear_top -> y_rear_bot)
    _, rt_top, _, zt_rt, _ = cab_ring_pts(y_rear_top)
    rb_bot, _, zb_rb, _, _ = cab_ring_pts(y_rear_bot)
    rg_w0 = rt_top * 0.86
    rg_w1 = rb_bot * 0.84
    rr0 = [
        bm_g.verts.new((-rg_w0, y_rear_top, zt_rt - 0.02)),
        bm_g.verts.new((0.0, y_rear_top - 0.02, zt_rt - 0.01)),
        bm_g.verts.new((rg_w0, y_rear_top, zt_rt - 0.02)),
    ]
    rr1 = [
        bm_g.verts.new((-rg_w1, y_rear_bot + 0.01, zb_rb + 0.02)),
        bm_g.verts.new((0.0, y_rear_bot - 0.02, zb_rb + 0.02)),
        bm_g.verts.new((rg_w1, y_rear_bot + 0.01, zb_rb + 0.02)),
    ]
    for i in range(2):
        bm_g.faces.new((rr0[i], rr0[i + 1], rr1[i + 1], rr1[i]))

    # Side windows (sampled across 4 Y slices between ws and rear so curved beltline fits flush!)
    side_ys = [
        y_ws_bot - 0.14,
        y_ws_top - 0.02,
        y_rear_top + 0.04,
        y_rear_bot + 0.16,
    ]
    for sgn in (-1.0, 1.0):
        bot_vs = []
        top_vs = []
        for idx, sy in enumerate(side_ys):
            wb, wt, zb, zt, _ = cab_ring_pts(sy, out_off=0.018)
            if idx == 0:
                bot_vs.append(bm_g.verts.new((sgn * wb, sy, zb + 0.04)))
                top_vs.append(bm_g.verts.new((sgn * (wb * 0.96 + wt * 0.04), sy - 0.08, zb + 0.14)))
            elif idx == 3:
                bot_vs.append(bm_g.verts.new((sgn * wb, sy, zb + 0.04)))
                top_vs.append(bm_g.verts.new((sgn * (wb * 0.96 + wt * 0.04), sy + 0.08, zb + 0.14)))
            else:
                bot_vs.append(bm_g.verts.new((sgn * wb, sy, zb + 0.03)))
                top_vs.append(bm_g.verts.new((sgn * wt, sy, zt - 0.03)))
        for k in range(3):
            quad = (bot_vs[k], bot_vs[k + 1], top_vs[k + 1], top_vs[k])
            bm_g.faces.new(quad if sgn > 0 else quad[::-1])

        # B-pillar vertical divider bar
        ymid = 0.5 * (y_ws_top + y_rear_top)
        wb_m, wt_m, zb_m, zt_m, _ = cab_ring_pts(ymid, out_off=0.024)
        p_bot = Vector((sgn * wb_m, ymid, zb_m + 0.02))
        p_top = Vector((sgn * wt_m, ymid, zt_m - 0.02))
        mid = (p_bot + p_top) * 0.5
        d = p_top - p_bot
        q = Vector((0, 0, 1)).rotation_difference(d.normalized())
        res = bmesh.ops.create_cube(bm_p, size=1.0)
        bmesh.ops.scale(bm_p, verts=res["verts"], vec=(0.025, 0.065, d.length))
        bmesh.ops.transform(bm_p, verts=res["verts"], matrix=Matrix.Translation(mid) @ q.to_matrix().to_4x4())

    bmesh.ops.solidify(bm_g, geom=bm_g.faces[:], thickness=0.012)
    bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
    g_mesh = bpy.data.meshes.new("Glass_Windows")
    bm_g.to_mesh(g_mesh)
    bm_g.free()
    g_mesh.materials.append(eu.get_material("Glass_Tinted_Mat"))
    g_obj = bpy.data.objects.new("Glass_Windows", g_mesh)
    bpy.context.scene.collection.objects.link(g_obj)
    eu.apply_smooth_by_angle(g_obj, 42.0)

    bmesh.ops.recalc_face_normals(bm_p, faces=bm_p.faces)
    p_mesh = bpy.data.meshes.new("_Pillar_Dividers")
    bm_p.to_mesh(p_mesh)
    bm_p.free()
    p_mesh.materials.append(eu.get_material("Trim_Dark_Mat"))
    p_obj = bpy.data.objects.new("_Pillar_Dividers", p_mesh)
    bpy.context.scene.collection.objects.link(p_obj)
    return g_obj, p_obj


def _build_passenger_vehicle(
    asset_id: int,
    name: str,
    stations: Sequence[Tuple[float, float, float, float, float, float, float, float]],
    wheel_specs: Tuple[Vector, Vector, Vector, Vector, float, float],
    spoke_count: int,
    spoke_style: str,
    glass_y: Tuple[float, float, float, float],
    cabin_cfg: Tuple[float, float, float, float, float],
    trim_boxes: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]],
    chrome_boxes: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]],
    hl_pos: Tuple[float, float, float],
    tl_pos: Tuple[float, float, float],
    brake3_pos: Tuple[float, float, float],
    exhaust_y: float,
    exhaust_z: float,
    notes: str,
    force: bool = False,
) -> Dict:
    category = "traffic"
    if not force and eu.is_asset_done(name, category):
        print(f"[{asset_id:02d}/41] {name} | SKIPPED (already verified)")
        return {}

    eu.clear_scene()
    eu.ensure_dirs()

    fl_p, fr_p, rl_p, rr_p, w_r, w_w = wheel_specs
    body_obj = _loft_stations_mesh(
        "Paint_Body", stations, "Paint_Body_Mat",
        longitudinal_steps=34, taper_cabin=True, window_band=(glass_y[0] - 0.02, glass_y[3] + 0.02),
    )
    liner_obj = gpc.carve_wheel_wells_and_add_liners(
        body_obj, [(fl_p, w_r, w_w), (fr_p, w_r, w_w), (rl_p, w_r, w_w), (rr_p, w_r, w_w)]
    )
    eu.apply_smooth_by_angle(body_obj, 38.0)

    glass_obj, pillar_obj = _build_fitted_greenhouse(stations, *glass_y, taper_cabin=True)
    cabin_obj, _ = gpc.build_interior_cabin(
        "Interior_Cabin",
        y_front=cabin_cfg[0], y_rear=cabin_cfg[1], half_w=cabin_cfg[2],
        floor_z=cabin_cfg[3], dash_z=cabin_cfg[4], has_steering_wheel=False,
    )
    trim_obj = _make_boxes_mesh("Trim_Dark", "Trim_Dark_Mat", trim_boxes, bevel=0.006)
    # Join pillar divider into Trim_Dark cleanly
    bpy.ops.object.select_all(action="DESELECT")
    pillar_obj.select_set(True)
    trim_obj.select_set(True)
    bpy.context.view_layer.objects.active = trim_obj
    bpy.ops.object.join()
    eu.apply_smooth_by_angle(trim_obj, 38.0)

    objs: List[bpy.types.Object] = [body_obj, liner_obj, glass_obj, cabin_obj, trim_obj]
    if chrome_boxes:
        chrome_obj = _make_boxes_mesh("Trim_Chrome", "Chrome_Mat", chrome_boxes, bevel=0.005)
        objs.append(chrome_obj)

    hx, hy, hz = hl_pos
    tx, ty, tz = tl_pos
    hl_emit = _make_boxes_mesh("Headlight_Emitter", "Headlight_Emitter_Mat", [
        ((-hx, hy, hz), (0.18, 0.05, 0.06), (0, 0, 0.08)),
        ((hx, hy, hz), (0.18, 0.05, 0.06), (0, 0, -0.08)),
    ], bevel=0.004)
    hl_glass = _make_boxes_mesh("Headlight_Glass", "Headlight_Glass_Mat", [
        ((-hx, hy + 0.015, hz), (0.22, 0.06, 0.08), (0, 0, 0.08)),
        ((hx, hy + 0.015, hz), (0.22, 0.06, 0.08), (0, 0, -0.08)),
    ], bevel=0.004)
    tl_emit = _make_boxes_mesh("Taillight_Emitter", "Taillight_Emitter_Mat", [
        ((-tx, ty, tz), (0.28, 0.045, 0.068), (0, 0, -0.05)),
        ((tx, ty, tz), (0.28, 0.045, 0.068), (0, 0, 0.05)),
    ], bevel=0.004)
    tl_glass = _make_boxes_mesh("Taillight_Glass", "Headlight_Glass_Mat", [
        ((-tx, ty - 0.015, tz), (0.31, 0.04, 0.082), (0, 0, -0.05)),
        ((tx, ty - 0.015, tz), (0.31, 0.04, 0.082), (0, 0, 0.05)),
    ], bevel=0.004)
    brake3 = _make_boxes_mesh("Brake_ThirdLight", "Taillight_Emitter_Mat", [
        (brake3_pos, (0.34, 0.03, 0.025), (0, 0, 0)),
    ], bevel=0.003)
    bl_fl = _make_boxes_mesh("Blinker_FL", "Blinker_Amber_Mat", [((-hx - 0.12, hy - 0.03, hz), (0.05, 0.045, 0.038), (0, 0, 0.1))], bevel=0.003)
    bl_fr = _make_boxes_mesh("Blinker_FR", "Blinker_Amber_Mat", [((hx + 0.12, hy - 0.03, hz), (0.05, 0.045, 0.038), (0, 0, -0.1))], bevel=0.003)
    bl_rl = _make_boxes_mesh("Blinker_RL", "Blinker_Amber_Mat", [((-tx - 0.14, ty + 0.02, tz), (0.06, 0.04, 0.038), (0, 0, -0.1))], bevel=0.003)
    bl_rr = _make_boxes_mesh("Blinker_RR", "Blinker_Amber_Mat", [((tx + 0.14, ty + 0.02, tz), (0.06, 0.04, 0.038), (0, 0, 0.1))], bevel=0.003)
    objs.extend([hl_emit, hl_glass, tl_emit, tl_glass, brake3, bl_fl, bl_fr, bl_rl, bl_rr])

    w_fl = gpc.build_profiled_wheel("Wheel_FL", fl_p, w_r, w_w, True, spoke_count, spoke_style, 36)
    w_fr = gpc.build_profiled_wheel("Wheel_FR", fr_p, w_r, w_w, False, spoke_count, spoke_style, 36)
    w_rl = gpc.build_profiled_wheel("Wheel_RL", rl_p, w_r, w_w, True, spoke_count, spoke_style, 36)
    w_rr = gpc.build_profiled_wheel("Wheel_RR", rr_p, w_r, w_w, False, spoke_count, spoke_style, 36)
    rot_fl, cal_fl = gpc.build_brake_rotor_and_caliper("Rotor_FL", "Caliper_FL", fl_p, w_r, w_w, True, True, "Brake_Caliper_NPC_Mat")
    rot_fr, cal_fr = gpc.build_brake_rotor_and_caliper("Rotor_FR", "Caliper_FR", fr_p, w_r, w_w, False, True, "Brake_Caliper_NPC_Mat")
    rot_rl, cal_rl = gpc.build_brake_rotor_and_caliper("Rotor_RL", "Caliper_RL", rl_p, w_r, w_w, True, False, "Brake_Caliper_NPC_Mat")
    rot_rr, cal_rr = gpc.build_brake_rotor_and_caliper("Rotor_RR", "Caliper_RR", rr_p, w_r, w_w, False, False, "Brake_Caliper_NPC_Mat")
    objs.extend([w_fl, w_fr, w_rl, w_rr, rot_fl, cal_fl, rot_fr, cal_fr, rot_rl, cal_rl, rot_rr, cal_rr])

    shift = eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    sh = lambda v: [(v + shift).x, (v + shift).y, (v + shift).z]
    anchors = {
        "wheelCenters": {"fl": sh(fl_p), "fr": sh(fr_p), "rl": sh(rl_p), "rr": sh(rr_p)},
        "wheelRadius": w_r,
        "headlights": [sh(Vector((-hx, hy + 0.02, hz))), sh(Vector((hx, hy + 0.02, hz)))],
        "taillights": [sh(Vector((-tx, ty - 0.02, tz))), sh(Vector((tx, ty - 0.02, tz)))],
        "exhausts": [sh(Vector((-0.42, exhaust_y, exhaust_z))), sh(Vector((0.42, exhaust_y, exhaust_z)))],
        "extra": {},
    }
    previews = eu.render_preview(name, objs, views=("34", "side", "rear"))
    entry = eu.export_asset(
        asset_id=asset_id, name=name, category=category, root_objects=objs,
        preview_paths=previews, anchors_blender=anchors, origin_ground_offset=0.0, notes=notes,
    )
    print(f"[{asset_id:02d}/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_02_retro_coupe(force: bool = False) -> Dict:
    stations = [
        (2.16, 0.74, 0.16, 0.22, 0.42, 0.44, 0.0, 0.44),
        (1.98, 0.88, 0.16, 0.24, 0.52, 0.55, 0.0, 0.55),
        (1.66, 0.91, 0.17, 0.26, 0.64, 0.68, 0.0, 0.68),
        (1.30, 0.93, 0.17, 0.28, 0.72, 0.75, 0.0, 0.75),
        (0.90, 0.90, 0.16, 0.25, 0.74, 0.76, 0.62, 0.78),
        (0.42, 0.89, 0.16, 0.25, 0.75, 0.77, 0.64, 1.19),
        (-0.28, 0.90, 0.16, 0.25, 0.76, 0.78, 0.62, 1.22),
        (-0.84, 0.92, 0.17, 0.27, 0.79, 0.81, 0.56, 0.88),
        (-1.30, 0.93, 0.18, 0.29, 0.81, 0.83, 0.0, 0.83),
        (-1.76, 0.90, 0.20, 0.30, 0.80, 0.82, 0.0, 0.82),
        (-2.12, 0.84, 0.26, 0.36, 0.76, 0.77, 0.0, 0.77),
    ]
    wheels = (Vector((-0.80, 1.30, 0.32)), Vector((0.80, 1.30, 0.32)), Vector((-0.81, -1.30, 0.32)), Vector((0.81, -1.30, 0.32)), 0.32, 0.23)
    trim = [
        ((0.0, 2.13, 0.32), (1.30, 0.08, 0.12), (0, 0, 0)),
        ((0.0, 2.10, 0.18), (1.50, 0.16, 0.05), (0, 0, 0)),
        ((-0.86, 0.0, 0.18), (0.14, 1.80, 0.06), (0, 0, 0)),
        ((0.86, 0.0, 0.18), (0.14, 1.80, 0.06), (0, 0, 0)),
        ((0.0, -1.96, 0.83), (1.52, 0.22, 0.06), (-0.12, 0, 0)),
        ((0.0, -0.58, 1.03), (0.94, 0.05, 0.03), (0.42, 0, 0)),
        ((0.0, -0.70, 0.96), (0.96, 0.05, 0.03), (0.42, 0, 0)),
        ((-0.90, 0.55, 0.79), (0.15, 0.11, 0.07), (0, 0, 0.1)),
        ((0.90, 0.55, 0.79), (0.15, 0.11, 0.07), (0, 0, -0.1)),
        ((0.0, -2.10, 0.44), (1.42, 0.08, 0.14), (0, 0, 0)),
    ]
    chrome = [
        ((-0.44, -2.13, 0.28), (0.08, 0.14, 0.08), (0, 0, 0)),
        ((-0.34, -2.13, 0.28), (0.08, 0.14, 0.08), (0, 0, 0)),
    ]
    return _build_passenger_vehicle(
        2, "npc-1980s-coupe", stations, wheels, 12, "mesh", (0.86, 0.42, -0.30, -0.82),
        (0.68, -0.34, 0.56, 0.24, 0.70), trim, chrome,
        (0.58, 2.08, 0.42), (0.58, -2.09, 0.62), (0.0, -1.96, 0.85), -2.13, 0.28,
        "1980s wedge coupe; louver slats, mesh turbine wheels, neutral paint for Three.js recoloring.", force=force,
    )


def build_asset_03_sports_sedan(force: bool = False) -> Dict:
    stations = [
        (2.38, 0.76, 0.16, 0.23, 0.46, 0.49, 0.0, 0.49),
        (2.14, 0.90, 0.16, 0.25, 0.59, 0.63, 0.0, 0.63),
        (1.80, 0.93, 0.17, 0.27, 0.71, 0.76, 0.0, 0.76),
        (1.42, 0.94, 0.17, 0.28, 0.77, 0.81, 0.0, 0.81),
        (0.96, 0.92, 0.16, 0.26, 0.80, 0.83, 0.66, 0.84),
        (0.42, 0.91, 0.16, 0.26, 0.81, 0.84, 0.66, 1.36),
        (-0.36, 0.92, 0.16, 0.26, 0.82, 0.85, 0.64, 1.40),
        (-1.02, 0.94, 0.17, 0.28, 0.85, 0.88, 0.58, 0.96),
        (-1.44, 0.95, 0.18, 0.30, 0.88, 0.90, 0.0, 0.90),
        (-1.95, 0.91, 0.21, 0.32, 0.86, 0.88, 0.0, 0.88),
        (-2.36, 0.82, 0.27, 0.36, 0.82, 0.83, 0.0, 0.83),
    ]
    wheels = (Vector((-0.82, 1.42, 0.33)), Vector((0.82, 1.42, 0.33)), Vector((-0.82, -1.44, 0.33)), Vector((0.82, -1.44, 0.33)), 0.33, 0.24)
    trim = [
        ((0.0, 2.31, 0.38), (0.98, 0.10, 0.22), (0, 0, 0)),
        ((0.0, 2.28, 0.18), (1.58, 0.18, 0.05), (0, 0, 0)),
        ((-0.92, 0.56, 0.86), (0.16, 0.11, 0.07), (0, 0, 0.12)),
        ((0.92, 0.56, 0.86), (0.16, 0.11, 0.07), (0, 0, -0.12)),
        ((0.0, -0.24, 1.42), (0.04, 0.16, 0.08), (-0.25, 0, 0)),
        ((0.0, -2.28, 0.25), (1.38, 0.18, 0.12), (0.12, 0, 0)),
    ]
    chrome = [
        ((0.0, 2.32, 0.38), (1.02, 0.07, 0.25), (0, 0, 0)),
        ((-0.48, -2.33, 0.26), (0.12, 0.14, 0.07), (0, 0, 0)),
        ((0.48, -2.33, 0.26), (0.12, 0.14, 0.07), (0, 0, 0)),
    ]
    return _build_passenger_vehicle(
        3, "npc-sports-sedan", stations, wheels, 10, "split10", (0.92, 0.40, -0.38, -1.00),
        (0.75, -0.45, 0.60, 0.24, 0.76), trim, chrome,
        (0.64, 2.22, 0.55), (0.64, -2.30, 0.76), (0.0, -1.10, 0.94), -2.34, 0.26,
        "Executive fastback sedan with shark-fin antenna, split 10-spoke rims, twin oval exhausts.", force=force,
    )


def build_asset_04_hot_hatch(force: bool = False) -> Dict:
    stations = [
        (2.08, 0.74, 0.16, 0.22, 0.46, 0.48, 0.0, 0.48),
        (1.88, 0.87, 0.16, 0.24, 0.60, 0.64, 0.0, 0.64),
        (1.56, 0.90, 0.17, 0.26, 0.72, 0.76, 0.0, 0.76),
        (1.26, 0.91, 0.17, 0.28, 0.78, 0.82, 0.0, 0.82),
        (0.84, 0.89, 0.16, 0.26, 0.81, 0.84, 0.64, 0.85),
        (0.30, 0.88, 0.16, 0.26, 0.82, 0.85, 0.64, 1.38),
        (-0.62, 0.89, 0.16, 0.26, 0.83, 0.86, 0.62, 1.41),
        (-1.28, 0.90, 0.18, 0.28, 0.85, 0.88, 0.59, 1.35),
        (-1.78, 0.87, 0.20, 0.30, 0.83, 0.85, 0.54, 1.18),
        (-2.06, 0.80, 0.25, 0.35, 0.78, 0.80, 0.0, 0.82),
    ]
    wheels = (Vector((-0.79, 1.26, 0.32)), Vector((0.79, 1.26, 0.32)), Vector((-0.79, -1.26, 0.32)), Vector((0.79, -1.26, 0.32)), 0.32, 0.225)
    trim = [
        ((0.0, 2.01, 0.31), (1.12, 0.09, 0.20), (0, 0, 0)),
        ((-0.88, 0.46, 0.88), (0.15, 0.11, 0.07), (0, 0, 0.1)),
        ((0.88, 0.46, 0.88), (0.15, 0.11, 0.07), (0, 0, -0.1)),
        ((0.0, -1.78, 1.35), (1.28, 0.24, 0.06), (-0.1, 0, 0)),  # flush hatch wing
        ((-0.44, -1.66, 1.31), (0.06, 0.14, 0.08), (0, 0, 0)),    # wing pylons
        ((0.44, -1.66, 1.31), (0.06, 0.14, 0.08), (0, 0, 0)),
        ((0.0, -2.01, 0.26), (1.30, 0.14, 0.12), (0, 0, 0)),
    ]
    chrome = [
        ((-0.36, -2.04, 0.26), (0.09, 0.12, 0.09), (0, 0, 0)),
        ((0.36, -2.04, 0.26), (0.09, 0.12, 0.09), (0, 0, 0)),
    ]
    return _build_passenger_vehicle(
        4, "npc-hot-hatch", stations, wheels, 10, "split10", (0.82, 0.30, -1.26, -1.80),
        (0.68, -0.80, 0.58, 0.24, 0.77), trim, chrome,
        (0.60, 1.96, 0.56), (0.60, -1.98, 0.78), (0.0, -1.74, 1.32), -2.04, 0.26,
        "5-door sport compact hot hatch with upright rear glass & roof spoiler.", force=force,
    )


def build_asset_05_performance_suv(force: bool = False) -> Dict:
    stations = [
        (2.44, 0.80, 0.24, 0.30, 0.62, 0.66, 0.0, 0.66),
        (2.20, 0.94, 0.23, 0.31, 0.80, 0.86, 0.0, 0.86),
        (1.86, 0.98, 0.23, 0.32, 0.92, 0.99, 0.0, 0.99),
        (1.46, 0.99, 0.23, 0.33, 0.97, 1.03, 0.0, 1.03),
        (0.98, 0.97, 0.22, 0.31, 0.99, 1.04, 0.72, 1.05),
        (0.44, 0.96, 0.22, 0.31, 1.00, 1.05, 0.72, 1.66),
        (-0.56, 0.97, 0.22, 0.31, 1.01, 1.06, 0.70, 1.68),
        (-1.46, 0.99, 0.23, 0.33, 1.03, 1.08, 0.66, 1.62),
        (-2.06, 0.95, 0.24, 0.35, 1.02, 1.06, 0.58, 1.42),
        (-2.42, 0.88, 0.29, 0.40, 0.96, 0.98, 0.0, 0.98),
    ]
    wheels = (Vector((-0.86, 1.46, 0.38)), Vector((0.86, 1.46, 0.38)), Vector((-0.86, -1.46, 0.38)), Vector((0.86, -1.46, 0.38)), 0.38, 0.275)
    trim = [
        ((0.0, 2.35, 0.64), (1.12, 0.12, 0.28), (0, 0, 0)),
        ((-0.94, 0.0, 0.24), (0.16, 1.90, 0.07), (0, 0, 0)),
        ((0.94, 0.0, 0.24), (0.16, 1.90, 0.07), (0, 0, 0)),
        ((-0.98, 0.54, 1.06), (0.17, 0.12, 0.08), (0, 0, 0.1)),
        ((0.98, 0.54, 1.06), (0.17, 0.12, 0.08), (0, 0, -0.1)),
        ((0.0, -2.06, 1.60), (1.36, 0.24, 0.06), (-0.08, 0, 0)),  # flush hatch spoiler
        ((0.0, -2.36, 0.34), (1.48, 0.14, 0.16), (0, 0, 0)),
    ]
    chrome = [
        ((0.0, 2.34, 0.28), (1.10, 0.14, 0.12), (0, 0, 0)),
        ((-0.52, -0.45, 1.69), (0.04, 1.84, 0.05), (0, 0, 0)),  # flush silver roof rails
        ((0.52, -0.45, 1.69), (0.04, 1.84, 0.05), (0, 0, 0)),
        ((-0.52, 0.30, 1.66), (0.04, 0.06, 0.06), (0, 0, 0)),   # rail stanchions
        ((0.52, 0.30, 1.66), (0.04, 0.06, 0.06), (0, 0, 0)),
        ((-0.52, -1.20, 1.64), (0.04, 0.06, 0.06), (0, 0, 0)),
        ((0.52, -1.20, 1.64), (0.04, 0.06, 0.06), (0, 0, 0)),
        ((-0.54, -2.39, 0.34), (0.14, 0.12, 0.08), (0, 0, 0)),
        ((0.54, -2.39, 0.34), (0.14, 0.12, 0.08), (0, 0, 0)),
    ]
    return _build_passenger_vehicle(
        5, "npc-performance-suv", stations, wheels, 6, "standard", (0.96, 0.42, -1.42, -2.06),
        (0.76, -0.95, 0.65, 0.32, 0.96), trim, chrome,
        (0.68, 2.28, 0.78), (0.68, -2.32, 0.96), (0.0, -2.06, 1.56), -2.39, 0.34,
        "Full-size performance SUV (0.22m clearance), roof rails, running boards, 6-spoke wheels.", force=force,
    )


# ---------------------------------------------------------------------------
# Commercial Fleet (Assets 06-08)
# ---------------------------------------------------------------------------
def build_asset_06_box_truck(force: bool = False) -> Dict:
    name = "npc-box-truck"
    category = "traffic"
    if not force and eu.is_asset_done(name, category):
        print(f"[06/41] {name} | SKIPPED (already verified)")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    fl_p = Vector((-1.02, 2.55, 0.45))
    fr_p = Vector((1.02, 2.55, 0.45))
    rl_p = Vector((-1.02, -1.95, 0.45))
    rr_p = Vector((1.02, -1.95, 0.45))
    w_r, w_w = 0.45, 0.28

    cab_stations = [
        (3.68, 1.04, 0.48, 0.62, 1.25, 1.32, 0.92, 1.42),
        (3.52, 1.12, 0.46, 0.62, 1.34, 1.40, 1.02, 2.38),
        (3.05, 1.14, 0.46, 0.62, 1.36, 1.42, 1.04, 2.56),
        (2.20, 1.14, 0.46, 0.62, 1.36, 1.42, 1.04, 2.58),
        (1.62, 1.12, 0.48, 0.64, 1.36, 1.42, 1.02, 2.56),
    ]
    cab_obj = _loft_stations_mesh("Paint_Body", cab_stations, "Paint_Body_Mat", longitudinal_steps=20, taper_cabin=False, window_band=(3.48, 2.15))
    liner_obj = gpc.carve_wheel_wells_and_add_liners(cab_obj, [(fl_p, w_r, w_w), (fr_p, w_r, w_w)])
    eu.apply_smooth_by_angle(cab_obj, 38.0)

    cargo_obj = _make_boxes_mesh("Cargo_Box", "Corrugated_Cargo_Mat", [
        ((0.0, -1.05, 2.02), (2.42, 5.10, 2.35), (0, 0, 0)),
        ((0.0, -3.59, 1.98), (2.22, 0.06, 2.15), (0, 0, 0)),
    ], bevel=0.015, box_uv=True)

    trim_obj = _make_boxes_mesh("Trim_Dark", "Trim_Dark_Mat", [
        ((-0.44, 0.0, 0.64), (0.14, 6.95, 0.22), (0, 0, 0)),
        ((0.44, 0.0, 0.64), (0.14, 6.95, 0.22), (0, 0, 0)),
        ((0.0, 3.68, 0.56), (2.34, 0.18, 0.28), (0, 0, 0)),
        ((0.0, 3.66, 1.06), (1.76, 0.08, 0.34), (0, 0, 0)),
        ((0.0, -3.62, 0.54), (2.36, 0.22, 0.18), (0, 0, 0)),
        ((-1.02, -2.50, 0.44), (0.48, 0.04, 0.56), (0, 0, 0)),
        ((1.02, -2.50, 0.44), (0.48, 0.04, 0.56), (0, 0, 0)),
        ((-1.26, 3.22, 1.78), (0.14, 0.12, 0.38), (0, 0, 0)),
        ((1.26, 3.22, 1.78), (0.14, 0.12, 0.38), (0, 0, 0)),
        ((-0.82, 0.45, 0.58), (0.42, 0.85, 0.38), (0, 0, 0)),
        ((0.82, 0.45, 0.58), (0.38, 0.62, 0.36), (0, 0, 0)),
        ((-1.22, -1.05, 1.05), (0.04, 5.06, 0.10), (0, 0, 0)),
        ((1.22, -1.05, 1.05), (0.04, 5.06, 0.10), (0, 0, 0)),
    ], bevel=0.008)

    dot_obj = _make_boxes_mesh("DOT_Conspicuity", "DOT_Tape_Mat", [
        ((-1.22, -1.05, 0.90), (0.02, 4.95, 0.06), (0, 0, 0)),
        ((1.22, -1.05, 0.90), (0.02, 4.95, 0.06), (0, 0, 0)),
        ((0.0, -3.61, 0.86), (2.25, 0.03, 0.06), (0, 0, 0)),
    ], bevel=0.0, box_uv=True)

    glass_obj, pillar_obj = _build_fitted_greenhouse(cab_stations, 3.63, 3.47, 2.25, 2.05, taper_cabin=False)
    bpy.ops.object.select_all(action="DESELECT")
    pillar_obj.select_set(True)
    trim_obj.select_set(True)
    bpy.context.view_layer.objects.active = trim_obj
    bpy.ops.object.join()

    cabin_obj, _ = gpc.build_interior_cabin("Interior_Cabin", 3.36, 2.15, 0.92, 1.12, 1.56, has_steering_wheel=False)

    hl_emit = _make_boxes_mesh("Headlight_Emitter", "Headlight_Emitter_Mat", [
        ((-0.86, 3.66, 0.86), (0.24, 0.05, 0.12), (0, 0, 0)),
        ((0.86, 3.66, 0.86), (0.24, 0.05, 0.12), (0, 0, 0)),
    ], bevel=0.004)
    hl_glass = _make_boxes_mesh("Headlight_Glass", "Headlight_Glass_Mat", [
        ((-0.86, 3.68, 0.86), (0.28, 0.05, 0.14), (0, 0, 0)),
        ((0.86, 3.68, 0.86), (0.28, 0.05, 0.14), (0, 0, 0)),
    ], bevel=0.004)
    tl_emit = _make_boxes_mesh("Taillight_Emitter", "Taillight_Emitter_Mat", [
        ((-0.92, -3.62, 0.74), (0.26, 0.04, 0.10), (0, 0, 0)),
        ((0.92, -3.62, 0.74), (0.26, 0.04, 0.10), (0, 0, 0)),
    ], bevel=0.004)
    tl_glass = _make_boxes_mesh("Taillight_Glass", "Headlight_Glass_Mat", [
        ((-0.92, -3.64, 0.74), (0.29, 0.04, 0.12), (0, 0, 0)),
        ((0.92, -3.64, 0.74), (0.29, 0.04, 0.12), (0, 0, 0)),
    ], bevel=0.004)
    markers = _make_boxes_mesh("Roof_Markers", "Blinker_Amber_Mat", [
        ((-0.95, 1.48, 3.12), (0.08, 0.08, 0.06), (0, 0, 0)),
        ((0.95, 1.48, 3.12), (0.08, 0.08, 0.06), (0, 0, 0)),
        ((-0.95, -3.58, 3.12), (0.08, 0.06, 0.06), (0, 0, 0)),
        ((0.95, -3.58, 3.12), (0.08, 0.06, 0.06), (0, 0, 0)),
    ], bevel=0.004)
    bl_fl = _make_boxes_mesh("Blinker_FL", "Blinker_Amber_Mat", [((-1.05, 3.66, 0.86), (0.08, 0.05, 0.10), (0, 0, 0))], bevel=0.003)
    bl_fr = _make_boxes_mesh("Blinker_FR", "Blinker_Amber_Mat", [((1.05, 3.66, 0.86), (0.08, 0.05, 0.10), (0, 0, 0))], bevel=0.003)
    bl_rl = _make_boxes_mesh("Blinker_RL", "Blinker_Amber_Mat", [((-1.08, -3.62, 0.74), (0.08, 0.04, 0.10), (0, 0, 0))], bevel=0.003)
    bl_rr = _make_boxes_mesh("Blinker_RR", "Blinker_Amber_Mat", [((1.08, -3.62, 0.74), (0.08, 0.04, 0.10), (0, 0, 0))], bevel=0.003)

    w_fl = gpc.build_profiled_wheel("Wheel_FL", fl_p, w_r, w_w, True, 8, "standard", 36)
    w_fr = gpc.build_profiled_wheel("Wheel_FR", fr_p, w_r, w_w, False, 8, "standard", 36)
    w_rl = gpc.build_profiled_wheel("Wheel_RL", rl_p, w_r, w_w * 1.45, True, 8, "standard", 36)
    w_rr = gpc.build_profiled_wheel("Wheel_RR", rr_p, w_r, w_w * 1.45, False, 8, "standard", 36)
    rot_fl, cal_fl = gpc.build_brake_rotor_and_caliper("Rotor_FL", "Caliper_FL", fl_p, w_r, w_w, True, True, "Brake_Caliper_NPC_Mat")
    rot_fr, cal_fr = gpc.build_brake_rotor_and_caliper("Rotor_FR", "Caliper_FR", fr_p, w_r, w_w, False, True, "Brake_Caliper_NPC_Mat")

    objs = [
        cab_obj, liner_obj, cargo_obj, trim_obj, dot_obj, glass_obj, cabin_obj,
        hl_emit, hl_glass, tl_emit, tl_glass, markers, bl_fl, bl_fr, bl_rl, bl_rr,
        w_fl, w_fr, w_rl, w_rr, rot_fl, cal_fl, rot_fr, cal_fr,
    ]
    shift = eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    sh = lambda v: [(v + shift).x, (v + shift).y, (v + shift).z]
    anchors = {
        "wheelCenters": {"fl": sh(fl_p), "fr": sh(fr_p), "rl": sh(rl_p), "rr": sh(rr_p)},
        "wheelRadius": w_r,
        "headlights": [sh(Vector((-0.86, 3.68, 0.86))), sh(Vector((0.86, 3.68, 0.86)))],
        "taillights": [sh(Vector((-0.92, -3.64, 0.74))), sh(Vector((0.92, -3.64, 0.74)))],
        "exhausts": [sh(Vector((-0.65, -2.50, 0.50)))],
        "extra": {},
    }
    previews = eu.render_preview(name, objs, views=("34", "side", "rear"))
    entry = eu.export_asset(
        6, name, category, objs, previews, anchors, 0.0,
        "Medium-duty urban COE delivery box truck with corrugated cargo box, frame rails, DOT tape.",
    )
    print(f"[06/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_07_semi_tractor(force: bool = False) -> Dict:
    name = "npc-semi-tractor"
    category = "traffic"
    if not force and eu.is_asset_done(name, category):
        print(f"[07/41] {name} | SKIPPED (already verified)")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    fl_p = Vector((-1.04, 2.52, 0.50))
    fr_p = Vector((1.04, 2.52, 0.50))
    rl1_p = Vector((-1.04, -1.65, 0.50))
    rl2_p = Vector((-1.04, -2.85, 0.50))
    rr1_p = Vector((1.04, -1.65, 0.50))
    rr2_p = Vector((1.04, -2.85, 0.50))
    w_r, w_w = 0.50, 0.30

    cab_stations = [
        (3.55, 0.72, 0.55, 0.72, 1.48, 1.56, 0.0, 1.56),
        (3.15, 0.94, 0.55, 0.72, 1.52, 1.62, 0.0, 1.62),
        (2.52, 1.15, 0.55, 0.74, 1.54, 1.65, 0.0, 1.65),
        (1.74, 1.18, 0.55, 0.74, 1.58, 1.68, 1.05, 1.72),
        (1.36, 1.18, 0.55, 0.74, 1.58, 1.68, 1.08, 2.66),
        (0.45, 1.18, 0.55, 0.74, 1.58, 1.68, 1.10, 3.28),
        (-0.82, 1.18, 0.55, 0.74, 1.58, 1.68, 1.10, 3.78),
        (-1.12, 1.15, 0.60, 0.78, 1.58, 1.68, 1.06, 3.74),
    ]
    cab_obj = _loft_stations_mesh("Paint_Body", cab_stations, "Paint_Body_Mat", longitudinal_steps=26, taper_cabin=False, window_band=(1.70, 0.60))
    liner_obj = gpc.carve_wheel_wells_and_add_liners(cab_obj, [(fl_p, w_r, w_w), (fr_p, w_r, w_w)])
    eu.apply_smooth_by_angle(cab_obj, 38.0)

    trim_obj = _make_boxes_mesh("Trim_Dark", "Trim_Dark_Mat", [
        ((-0.46, -0.25, 0.72), (0.16, 6.75, 0.28), (0, 0, 0)),
        ((0.46, -0.25, 0.72), (0.16, 6.75, 0.28), (0, 0, 0)),
        ((0.0, -2.25, 1.04), (1.06, 0.88, 0.14), (0, 0, 0)),
        ((0.0, -1.25, 0.88), (1.45, 0.95, 0.06), (0, 0, 0)),
        ((-1.04, -3.45, 0.52), (0.58, 0.04, 0.66), (0, 0, 0)),
        ((1.04, -3.45, 0.52), (0.58, 0.04, 0.66), (0, 0, 0)),
        ((-1.26, 1.48, 2.02), (0.14, 0.14, 0.44), (0, 0, 0)),
        ((1.26, 1.48, 2.02), (0.14, 0.14, 0.44), (0, 0, 0)),
        ((-1.02, 0.25, 0.66), (0.48, 1.40, 0.46), (0, 0, 0)),
        ((1.02, 0.25, 0.66), (0.48, 1.40, 0.46), (0, 0, 0)),
    ], bevel=0.008)

    bm_ch = bmesh.new()
    for c, s in [
        ((0.0, 3.60, 1.12), (1.16, 0.16, 0.80)),
        ((0.0, 3.62, 0.56), (2.40, 0.26, 0.34)),
        ((0.0, 1.56, 2.66), (2.06, 0.32, 0.10)),
    ]:
        res = bmesh.ops.create_cube(bm_ch, size=1.0)
        bmesh.ops.scale(bm_ch, verts=res["verts"], vec=s)
        bmesh.ops.translate(bm_ch, verts=res["verts"], vec=c)
    ex_pts = [Vector((-1.14, -0.96, 3.82)), Vector((1.14, -0.96, 3.82))]
    for sx in (-1.14, 1.14):
        bmesh.ops.create_cone(
            bm_ch, cap_ends=True, segments=18, radius1=0.085, radius2=0.085, depth=2.95,
            matrix=Matrix.Translation((sx, -0.96, 2.35)),
        )
    bmesh.ops.recalc_face_normals(bm_ch, faces=bm_ch.faces)
    ch_mesh = bpy.data.meshes.new("Trim_Chrome")
    bm_ch.to_mesh(ch_mesh)
    bm_ch.free()
    ch_mesh.materials.append(eu.get_material("Chrome_Mat"))
    chrome_obj = bpy.data.objects.new("Trim_Chrome", ch_mesh)
    bpy.context.scene.collection.objects.link(chrome_obj)
    eu.apply_smooth_by_angle(chrome_obj, 38.0)

    glass_obj, pillar_obj = _build_fitted_greenhouse(cab_stations, 1.72, 1.38, 0.65, 0.55, taper_cabin=False)
    bpy.ops.object.select_all(action="DESELECT")
    pillar_obj.select_set(True)
    trim_obj.select_set(True)
    bpy.context.view_layer.objects.active = trim_obj
    bpy.ops.object.join()

    cabin_obj, _ = gpc.build_interior_cabin("Interior_Cabin", 1.55, 0.50, 0.94, 1.24, 1.72, has_steering_wheel=False)

    hl_emit = _make_boxes_mesh("Headlight_Emitter", "Headlight_Emitter_Mat", [
        ((-0.94, 3.16, 0.94), (0.24, 0.06, 0.14), (0, 0, 0)),
        ((0.94, 3.16, 0.94), (0.24, 0.06, 0.14), (0, 0, 0)),
    ], bevel=0.004)
    hl_glass = _make_boxes_mesh("Headlight_Glass", "Headlight_Glass_Mat", [
        ((-0.94, 3.19, 0.94), (0.28, 0.05, 0.16), (0, 0, 0)),
        ((0.94, 3.19, 0.94), (0.28, 0.05, 0.16), (0, 0, 0)),
    ], bevel=0.004)
    tl_emit = _make_boxes_mesh("Taillight_Emitter", "Taillight_Emitter_Mat", [
        ((-0.78, -3.60, 0.72), (0.22, 0.04, 0.10), (0, 0, 0)),
        ((0.78, -3.60, 0.72), (0.22, 0.04, 0.10), (0, 0, 0)),
    ], bevel=0.004)
    tl_glass = _make_boxes_mesh("Taillight_Glass", "Headlight_Glass_Mat", [
        ((-0.78, -3.62, 0.72), (0.24, 0.04, 0.12), (0, 0, 0)),
        ((0.78, -3.62, 0.72), (0.24, 0.04, 0.12), (0, 0, 0)),
    ], bevel=0.004)
    markers = _make_boxes_mesh("Roof_Markers", "Blinker_Amber_Mat", [
        ((mx, 1.38, 2.70), (0.07, 0.07, 0.05), (0, 0, 0)) for mx in (-0.75, -0.38, 0.0, 0.38, 0.75)
    ], bevel=0.004)
    bl_fl = _make_boxes_mesh("Blinker_FL", "Blinker_Amber_Mat", [((-1.10, 3.08, 0.94), (0.06, 0.08, 0.08), (0, 0, 0))], bevel=0.003)
    bl_fr = _make_boxes_mesh("Blinker_FR", "Blinker_Amber_Mat", [((1.10, 3.08, 0.94), (0.06, 0.08, 0.08), (0, 0, 0))], bevel=0.003)
    bl_rl = _make_boxes_mesh("Blinker_RL", "Blinker_Amber_Mat", [((-0.94, -3.60, 0.72), (0.08, 0.04, 0.10), (0, 0, 0))], bevel=0.003)
    bl_rr = _make_boxes_mesh("Blinker_RR", "Blinker_Amber_Mat", [((0.94, -3.60, 0.72), (0.08, 0.04, 0.10), (0, 0, 0))], bevel=0.003)

    w_fl = gpc.build_profiled_wheel("Wheel_FL", fl_p, w_r, w_w, True, 8, "standard", 36)
    w_fr = gpc.build_profiled_wheel("Wheel_FR", fr_p, w_r, w_w, False, 8, "standard", 36)
    w_rl1 = gpc.build_profiled_wheel("Wheel_RL1", rl1_p, w_r, w_w * 1.5, True, 8, "standard", 36)
    w_rl2 = gpc.build_profiled_wheel("Wheel_RL2", rl2_p, w_r, w_w * 1.5, True, 8, "standard", 36)
    w_rr1 = gpc.build_profiled_wheel("Wheel_RR1", rr1_p, w_r, w_w * 1.5, False, 8, "standard", 36)
    w_rr2 = gpc.build_profiled_wheel("Wheel_RR2", rr2_p, w_r, w_w * 1.5, False, 8, "standard", 36)
    rot_fl, cal_fl = gpc.build_brake_rotor_and_caliper("Rotor_FL", "Caliper_FL", fl_p, w_r, w_w, True, True, "Brake_Caliper_NPC_Mat")
    rot_fr, cal_fr = gpc.build_brake_rotor_and_caliper("Rotor_FR", "Caliper_FR", fr_p, w_r, w_w, False, True, "Brake_Caliper_NPC_Mat")

    objs = [
        cab_obj, liner_obj, trim_obj, chrome_obj, glass_obj, cabin_obj,
        hl_emit, hl_glass, tl_emit, tl_glass, markers, bl_fl, bl_fr, bl_rl, bl_rr,
        w_fl, w_fr, w_rl1, w_rl2, w_rr1, w_rr2, rot_fl, cal_fl, rot_fr, cal_fr,
    ]
    shift = eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    sh = lambda v: [(v + shift).x, (v + shift).y, (v + shift).z]
    anchors = {
        "wheelCenters": {"fl": sh(fl_p), "fr": sh(fr_p), "rl1": sh(rl1_p), "rl2": sh(rl2_p), "rr1": sh(rr1_p), "rr2": sh(rr2_p)},
        "wheelRadius": w_r,
        "headlights": [sh(Vector((-0.94, 3.19, 0.94))), sh(Vector((0.94, 3.19, 0.94)))],
        "taillights": [sh(Vector((-0.78, -3.62, 0.72))), sh(Vector((0.78, -3.62, 0.72)))],
        "exhausts": [sh(p) for p in ex_pts],
        "extra": {"fifthWheel": sh(Vector((0.0, -2.25, 1.11)))},
    }
    previews = eu.render_preview(name, objs, views=("34", "side", "rear"))
    entry = eu.export_asset(
        7, name, category, objs, previews, anchors, 0.0,
        "Long-nose highway semi-tractor with chrome stacks, fifth-wheel hitch, tandem dual-tire rear axles.",
    )
    print(f"[07/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_08_semi_trailer(force: bool = False) -> Dict:
    name = "npc-semi-trailer"
    category = "traffic"
    if not force and eu.is_asset_done(name, category):
        print(f"[08/41] {name} | SKIPPED (already verified)")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    rl1_p = Vector((-1.04, -4.60, 0.50))
    rl2_p = Vector((-1.04, -5.85, 0.50))
    rr1_p = Vector((1.04, -4.60, 0.50))
    rr2_p = Vector((1.04, -5.85, 0.50))
    w_r, w_w = 0.50, 0.30

    cargo_obj = _make_boxes_mesh("Cargo_Box", "Corrugated_Cargo_Mat", [
        ((0.0, 0.0, 2.66), (2.52, 13.56, 2.74), (0, 0, 0)),
    ], bevel=0.018, box_uv=True)

    paint_obj = _make_boxes_mesh("Paint_Body", "Paint_Body_Mat", [
        ((0.0, 7.02, 3.05), (1.76, 0.52, 1.38), (0, 0, 0)),
        ((-1.24, 0.45, 0.85), (0.04, 6.20, 0.62), (0, 0, 0)),
        ((1.24, 0.45, 0.85), (0.04, 6.20, 0.62), (0, 0, 0)),
    ], bevel=0.012)

    trim_obj = _make_boxes_mesh("Trim_Dark", "Trim_Dark_Mat", [
        ((0.0, 6.98, 3.05), (1.34, 0.56, 0.84), (0, 0, 0)),
        ((-0.68, 4.40, 0.72), (0.14, 0.14, 0.96), (0, 0, 0)),
        ((0.68, 4.40, 0.72), (0.14, 0.14, 0.96), (0, 0, 0)),
        ((0.0, 4.40, 0.45), (1.42, 0.08, 0.08), (0, 0, 0)),
        ((0.0, -5.22, 1.10), (1.88, 2.60, 0.24), (0, 0, 0)),
        ((0.0, -6.78, 0.58), (2.42, 0.18, 0.24), (0, 0, 0)),
        ((-1.04, -6.48, 0.52), (0.58, 0.04, 0.66), (0, 0, 0)),
        ((1.04, -6.48, 0.52), (0.58, 0.04, 0.66), (0, 0, 0)),
    ], bevel=0.008)

    chrome_obj = _make_boxes_mesh("Trim_Chrome", "Chrome_Mat", [
        ((lx, -6.80, 2.66), (0.045, 0.05, 2.55), (0, 0, 0)) for lx in (-0.82, -0.32, 0.32, 0.82)
    ], bevel=0.005)

    dot_obj = _make_boxes_mesh("DOT_Conspicuity", "DOT_Tape_Mat", [
        ((-1.27, 0.0, 1.32), (0.02, 13.40, 0.07), (0, 0, 0)),
        ((1.27, 0.0, 1.32), (0.02, 13.40, 0.07), (0, 0, 0)),
        ((0.0, -6.80, 1.32), (2.42, 0.03, 0.07), (0, 0, 0)),
    ], bevel=0.0, box_uv=True)

    tl_emit = _make_boxes_mesh("Taillight_Emitter", "Taillight_Emitter_Mat", [
        ((-0.94, -6.80, 1.05), (0.28, 0.04, 0.10), (0, 0, 0)),
        ((0.94, -6.80, 1.05), (0.28, 0.04, 0.10), (0, 0, 0)),
    ], bevel=0.004)
    tl_glass = _make_boxes_mesh("Taillight_Glass", "Headlight_Glass_Mat", [
        ((-0.94, -6.82, 1.05), (0.31, 0.04, 0.12), (0, 0, 0)),
        ((0.94, -6.82, 1.05), (0.31, 0.04, 0.12), (0, 0, 0)),
    ], bevel=0.004)
    markers = _make_boxes_mesh("Roof_Markers", "Taillight_Emitter_Mat", [
        ((mx, -6.78, 3.98), (0.08, 0.06, 0.06), (0, 0, 0)) for mx in (-1.05, -0.35, 0.0, 0.35, 1.05)
    ], bevel=0.004)
    bl_rl = _make_boxes_mesh("Blinker_RL", "Blinker_Amber_Mat", [((-1.12, -6.80, 1.05), (0.08, 0.04, 0.10), (0, 0, 0))], bevel=0.003)
    bl_rr = _make_boxes_mesh("Blinker_RR", "Blinker_Amber_Mat", [((1.12, -6.80, 1.05), (0.08, 0.04, 0.10), (0, 0, 0))], bevel=0.003)

    w_rl1 = gpc.build_profiled_wheel("Wheel_RL1", rl1_p, w_r, w_w * 1.5, True, 8, "standard", 36)
    w_rl2 = gpc.build_profiled_wheel("Wheel_RL2", rl2_p, w_r, w_w * 1.5, True, 8, "standard", 36)
    w_rr1 = gpc.build_profiled_wheel("Wheel_RR1", rr1_p, w_r, w_w * 1.5, False, 8, "standard", 36)
    w_rr2 = gpc.build_profiled_wheel("Wheel_RR2", rr2_p, w_r, w_w * 1.5, False, 8, "standard", 36)

    objs = [
        cargo_obj, paint_obj, trim_obj, chrome_obj, dot_obj, tl_emit, tl_glass, markers, bl_rl, bl_rr,
        w_rl1, w_rl2, w_rr1, w_rr2,
    ]
    shift = eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    sh = lambda v: [(v + shift).x, (v + shift).y, (v + shift).z]
    anchors = {
        "wheelCenters": {"rl1": sh(rl1_p), "rl2": sh(rl2_p), "rr1": sh(rr1_p), "rr2": sh(rr2_p)},
        "wheelRadius": w_r,
        "headlights": [],
        "taillights": [sh(Vector((-0.94, -6.82, 1.05))), sh(Vector((0.94, -6.82, 1.05)))],
        "exhausts": [],
        "extra": {"kingpin": sh(Vector((0.0, 5.75, 1.24)))},
    }
    previews = eu.render_preview(name, objs, views=("34", "side", "rear"))
    entry = eu.export_asset(
        8, name, category, objs, previews, anchors, 0.0,
        "Dry-van semi-trailer with nose reefer unit, landing gear, DOT tape, kingpin hitch anchor.",
    )
    print(f"[08/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_all_traffic(force: bool = False) -> None:
    build_asset_02_retro_coupe(force)
    build_asset_03_sports_sedan(force)
    build_asset_04_hot_hatch(force)
    build_asset_05_performance_suv(force)
    build_asset_06_box_truck(force)
    build_asset_07_semi_tractor(force)
    build_asset_08_semi_trailer(force)


if __name__ == "__main__":
    build_all_traffic()
