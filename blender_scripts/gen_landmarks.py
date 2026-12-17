"""Category E: Roadside Landmarks & Living-World Props (Assets 29-36)."""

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
import gen_props as gp


def _add_truss_beam(
    bm: bmesh.types.BMesh,
    p0: Vector,
    p1: Vector,
    width: float,
    height: float,
    bays: int,
    r_chord: float = 0.14,
    r_brace: float = 0.06,
    mat_idx: int = 0,
) -> None:
    """Adds a 4-chord structural steel lattice truss between p0 and p1."""
    d = p1 - p0
    length = d.length
    if length < 1e-4:
        return
    fwd = d.normalized()
    up_ref = Vector((0, 0, 1)) if abs(fwd.z) < 0.9 else Vector((1, 0, 0))
    right = fwd.cross(up_ref).normalized()
    up = right.cross(fwd).normalized()

    hw, hh = width * 0.5, height * 0.5
    corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    for cx, cy in corners:
        a = p0 + right * cx + up * cy
        b = p1 + right * cx + up * cy
        gp._add_tube(bm, [a, b], [r_chord, r_chord], segs=8, mat_idx=mat_idx)

    for bi in range(bays):
        t0 = bi / float(bays)
        t1 = (bi + 1) / float(bays)
        q0 = p0 + d * t0
        q1 = p0 + d * t1
        # Side & top/bottom X-bracing
        for a_idx, b_idx in ((0, 3), (1, 2), (0, 1), (3, 2)):
            c0 = right * corners[a_idx][0] + up * corners[a_idx][1]
            c1 = right * corners[b_idx][0] + up * corners[b_idx][1]
            gp._add_tube(bm, [q0 + c0, q1 + c1], [r_brace, r_brace], segs=6, mat_idx=mat_idx)
            gp._add_tube(bm, [q0 + c1, q1 + c0], [r_brace, r_brace], segs=6, mat_idx=mat_idx)


# ---------------------------------------------------------------------------
# Assets 29-36
# ---------------------------------------------------------------------------
def build_asset_29_retro_gas_station(force: bool = False) -> Dict:
    name = "landmark-retro-gas-station"
    if not force and eu.is_asset_done(name, "landmarks"):
        print(f"[29/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # Mats: 0=Concrete, 1=Paint_Body (off-white/silver fascia), 2=Trim_Dark, 3=Safety_Yellow, 4=Chrome, 5=Crane_Industrial_Red
    # 1. Chamfered concrete apron slab (24m W x 16m L)
    gp._add_box(bm, (0, 0, 0.14), (24.0, 16.0, 0.28), mat_idx=0)
    # 2. Retro diner / convenience store building at rear (y = -4.6)
    gp._add_box(bm, (0, -4.8, 2.25), (15.5, 5.8, 4.0), mat_idx=0)
    gp._add_box(bm, (0, -4.8, 4.35), (16.1, 6.4, 0.35), mat_idx=5)  # red roof fascia
    gp._add_box(bm, (0, -1.75, 2.95), (14.2, 0.85, 0.22), rot=(0.12, 0, 0), mat_idx=4)  # stainless awning
    # Rooftop AC units & dumpster bay
    gp._add_box(bm, (-3.6, -5.0, 4.90), (1.8, 1.4, 0.78), mat_idx=4)
    gp._add_box(bm, (2.8, -5.0, 4.82), (1.4, 1.2, 0.65), mat_idx=4)
    gp._add_box(bm, (9.6, -5.4, 1.05), (2.4, 2.0, 1.6), mat_idx=2)

    # 3. Cantilevered fuel canopy (front y = +2.8, 18m W x 7.8m L, Z=5.1)
    gp._add_box(bm, (0, 2.8, 5.25), (18.2, 7.8, 0.68), mat_idx=1)
    gp._add_box(bm, (0, 2.8, 5.48), (18.4, 8.0, 0.20), mat_idx=5)
    # 4 thick wrapped canopy columns + yellow bumper bollards
    for cx in (-5.6, 5.6):
        for cy in (1.2, 4.4):
            gp._add_box(bm, (cx, cy, 2.65), (0.54, 0.54, 4.80), mat_idx=1)
            for bx, by in ((cx - 0.55, cy - 0.55), (cx + 0.55, cy + 0.55)):
                gp._add_cyl(bm, (bx, by, 0.75), 0.09, 0.09, 1.10, segs=12, mat_idx=3)

    # 4. Two raised concrete fuel islands + 4 vintage fuel pumps with hoses
    for ix in (-5.6, 5.6):
        gp._add_box(bm, (ix, 2.8, 0.38), (1.35, 5.4, 0.24), mat_idx=0)
        for py in (2.0, 3.6):
            gp._add_box(bm, (ix, py, 1.28), (0.68, 0.52, 1.56), mat_idx=5)
            gp._add_box(bm, (ix, py, 1.48), (0.72, 0.38, 0.44), mat_idx=2)  # display face
            # Curved hose loop
            hose = [
                Vector((ix + 0.36, py, 1.55)), Vector((ix + 0.55, py, 1.05)),
                Vector((ix + 0.48, py, 0.65)), Vector((ix + 0.36, py, 1.15)),
            ]
            gp._add_tube(bm, hose, [0.024, 0.024, 0.024, 0.024], segs=8, mat_idx=2)

    # 5. Tall freestanding 1980s neon pylon sign structure (clear of canopy)
    gp._add_box(bm, (11.2, 6.8, 3.55), (0.36, 0.36, 6.8), mat_idx=4)
    gp._add_box(bm, (11.2, 6.8, 5.85), (3.4, 0.48, 2.2), mat_idx=2)

    main_obj = gp._finish_mesh(
        "GasStation_Structure", bm,
        ("Concrete_Weathered_Mat", "Paint_Body_Mat", "Trim_Dark_Mat", "Safety_Yellow_Mat", "Chrome_Mat", "Crane_Industrial_Red_Mat"),
        bevel=0.015,
    )

    # Glass storefront & interior diner booths
    bm_g = bmesh.new()
    gp._add_box(bm_g, (0, -1.86, 1.72), (13.4, 0.08, 2.40))
    glass_obj = gp._finish_mesh("Diner_Glass", bm_g, ("Glass_Tinted_Mat",))

    # Canopy fluorescent light strips
    bm_cl = bmesh.new()
    for lx in (-6.5, -2.2, 2.2, 6.5):
        gp._add_box(bm_cl, (lx, 2.8, 4.88), (0.35, 5.8, 0.06))
    canopy_lights = gp._finish_mesh("Canopy_Lights", bm_cl, ("Canopy_Light_Mat",))

    # Neon pylon accents & thin perimeter canopy fascia neon tube
    bm_n = bmesh.new()
    gp._add_box(bm_n, (11.2, 6.8, 6.88), (3.5, 0.56, 0.14), mat_idx=0)
    gp._add_box(bm_n, (11.2, 6.8, 4.82), (3.5, 0.56, 0.14), mat_idx=1)
    gp._add_box(bm_n, (0, 6.84, 5.48), (18.5, 0.10, 0.10), mat_idx=1)
    gp._add_box(bm_n, (0, -1.24, 5.48), (18.5, 0.10, 0.10), mat_idx=1)
    gp._add_box(bm_n, (-9.24, 2.8, 5.48), (0.10, 8.1, 0.10), mat_idx=1)
    gp._add_box(bm_n, (9.24, 2.8, 5.48), (0.10, 8.1, 0.10), mat_idx=1)
    neon_obj = gp._finish_mesh("Sign_Neon_Accent", bm_n, ("Neon_Cyan_Mat", "Neon_Magenta_Mat"))

    objs = [main_obj, glass_obj, canopy_lights, neon_obj]
    eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, objs, views=("34", "side", "rear"))
    entry = eu.export_asset(
        29, name, "landmarks", objs, previews, {"extra": {}}, 0.0,
        "1980s retro gas station & neon diner with 4 fuel pumps, Canopy_Lights & Sign_Neon_Accent.",
    )
    print(f"[29/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_30_tunnel_portal(force: bool = False) -> Dict:
    name = "landmark-tunnel-portal"
    if not force and eu.is_asset_done(name, "landmarks"):
        print(f"[30/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # Parabolic tunnel arch shell extruded 14m along Y (-7..+7), opening width 15.6m, height 7.8m
    arch_segs = 24
    inner_r_x, inner_r_z = 7.8, 7.6
    thick = 1.65
    y0, y1 = -7.0, 7.0
    in_r0, in_r1, out_r0, out_r1 = [], [], [], []
    for s in range(arch_segs + 1):
        a = (s / arch_segs) * math.pi  # 0 (right) -> pi (left)
        ix, iz = math.cos(a) * inner_r_x, max(0.0, math.sin(a) * inner_r_z)
        ox, oz = math.cos(a) * (inner_r_x + thick), max(0.0, math.sin(a) * (inner_r_z + thick))
        in_r0.append(bm.verts.new((ix, y0, iz)))
        in_r1.append(bm.verts.new((ix, y1, iz)))
        out_r0.append(bm.verts.new((ox, y0, oz)))
        out_r1.append(bm.verts.new((ox, y1, oz)))

    for s in range(arch_segs):
        f_in = bm.faces.new((in_r0[s], in_r1[s], in_r1[s + 1], in_r0[s + 1]))
        f_in.material_index = 1 if (s < 3 or s >= arch_segs - 3) else 2  # tiled wainscot vs dark ceiling
        f_out = bm.faces.new((out_r0[s], out_r0[s + 1], out_r1[s + 1], out_r1[s]))
        f_out.material_index = 0
        f_f = bm.faces.new((in_r1[s], out_r1[s], out_r1[s + 1], in_r1[s + 1]))
        f_f.material_index = 0
        f_b = bm.faces.new((in_r0[s], in_r0[s + 1], out_r0[s + 1], out_r0[s]))
        f_b.material_index = 0

    # Battered concrete portal facade + wing walls + drainage walkways
    gp._add_box(bm, (0, 6.65, 8.65), (20.4, 0.9, 2.6), mat_idx=0)
    for sx in (-1.0, 1.0):
        gp._add_box(bm, (sx * 9.5, 5.2, 4.2), (1.4, 4.2, 8.4), rot=(0, 0, sx * 0.18), mat_idx=0)
        gp._add_box(bm, (sx * 7.25, 0.0, 0.25), (1.1, 14.0, 0.50), mat_idx=0)  # drainage curbs
    # Height-clearance warning bar + overhead lane housings
    gp._add_box(bm, (0, 7.25, 6.45), (15.2, 0.24, 0.36), mat_idx=3)

    arch_obj = gp._finish_mesh("Tunnel_Portal", bm, ("Concrete_Weathered_Mat", "Paint_Body_Mat", "Trim_Dark_Mat", "Safety_Yellow_Mat"), bevel=0.02)

    bm_s = bmesh.new()
    gp._add_box(bm_s, (-3.4, 7.35, 6.45), (0.62, 0.18, 0.62))
    sig_l = gp._finish_mesh("Signal_L", bm_s, ("Blinker_Amber_Mat",))
    bm_sr = bmesh.new()
    gp._add_box(bm_sr, (3.4, 7.35, 6.45), (0.62, 0.18, 0.62))
    sig_r = gp._finish_mesh("Signal_R", bm_sr, ("Blinker_Amber_Mat",))

    # Emergency exit orange niches
    bm_ex = bmesh.new()
    for sx in (-7.68, 7.68):
        gp._add_box(bm_ex, (sx, 0.0, 1.45), (0.12, 1.25, 2.25))
    exit_obj = gp._finish_mesh("Emergency_Exits", bm_ex, ("Safety_Orange_PVC_Mat",))

    objs = [arch_obj, sig_l, sig_r, exit_obj]
    eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, objs, views=("34", "rear"))
    entry = eu.export_asset(
        30, name, "landmarks", objs, previews, {"extra": {"tileLengthM": 14.0}}, 0.0,
        "20.5m concrete mountain tunnel portal with Signal_L/R, drainage curbs & wainscot interior.",
    )
    print(f"[30/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_31_tunnel_fan(force: bool = False) -> Dict:
    name = "prop-tunnel-fan"
    if not force and eu.is_asset_done(name, "landmarks"):
        print(f"[31/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    segs = 28
    # Cylindrical flanged shroud along Y (-1.2 .. +1.2) with bell-mouth rolled inlets
    prof = [
        (-1.20, 0.78), (-1.10, 0.70), (-1.00, 0.66), (1.00, 0.66), (1.10, 0.70), (1.20, 0.78),
        (1.20, 0.80), (1.00, 0.70), (-1.00, 0.70), (-1.20, 0.80),
    ]
    rings = []
    for py, pr in prof:
        rings.append([bm.verts.new((math.cos((s / segs) * 2 * math.pi) * pr, py, math.sin((s / segs) * 2 * math.pi) * pr)) for s in range(segs)])
    for ri in range(len(rings)):
        r0, r1 = rings[ri], rings[(ri + 1) % len(rings)]
        for s in range(segs):
            ns = (s + 1) % segs
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            f.material_index = 0

    # Mounting brackets bolted flush to shroud + ceiling cradle bar
    for sy in (-0.65, 0.65):
        gp._add_box(bm, (0.0, sy, 0.76), (1.16, 0.16, 0.08), mat_idx=1)
        for sx in (-0.48, 0.48):
            gp._add_box(bm, (sx, sy, 0.60), (0.12, 0.22, 0.34), mat_idx=1)
    gp._add_box(bm, (0.72, 0.0, 0.15), (0.16, 0.28, 0.24), mat_idx=1)
    gp._add_cyl(bm, (0, 0, 0), 0.22, 0.22, 0.85, segs=18, rot=(math.pi * 0.5, 0, 0), mat_idx=1)
    for si in range(6):
        ang = (si / 6.0) * 2.0 * math.pi
        gp._add_box(bm, (math.cos(ang) * 0.44, -0.35, math.sin(ang) * 0.44), (0.02, 0.14, 0.42), rot=(0, ang + math.pi * 0.5, 0), mat_idx=1)

    shroud_obj = gp._finish_mesh("Tunnel_Fan_Shroud", bm, ("Steel_Galvanized_Mat", "Trim_Dark_Mat"), bevel=0.004)

    # Separate axle-centered Fan_Blades (7 pitched aerofoil blades)
    bm_b = bmesh.new()
    gp._add_cyl(bm_b, (0, 0, 0), 0.20, 0.20, 0.18, segs=18, rot=(math.pi * 0.5, 0, 0), mat_idx=0)
    for bi in range(7):
        ang = (bi / 7.0) * 2.0 * math.pi
        res = bmesh.ops.create_cube(bm_b, size=1.0)
        bmesh.ops.scale(bm_b, verts=res["verts"], vec=(0.02, 0.16, 0.44))
        bmesh.ops.rotate(bm_b, verts=res["verts"], cent=(0, 0, 0), matrix=Euler((0, 0, 0.45), "XYZ").to_matrix())
        bmesh.ops.translate(bm_b, verts=res["verts"], vec=(0, 0, 0.41))
        bmesh.ops.rotate(bm_b, verts=res["verts"], cent=(0, 0, 0), matrix=Euler((0, ang, 0), "XYZ").to_matrix())
    blades_obj = gp._finish_mesh("Fan_Blades", bm_b, ("Alloy_Rim_Mat",), bevel=0.003)
    blades_obj.location = Vector((0, 0.22, 0))

    objs = [shroud_obj, blades_obj]
    shift = eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, objs, views=("34",))
    entry = eu.export_asset(
        31, name, "landmarks", objs, previews,
        {"extra": {"fanPivot": [(blades_obj.location).x, (blades_obj.location).y, (blades_obj.location).z]}}, 0.0,
        "Jet ventilation tunnel turbine with axle-centered 7-blade Fan_Blades rotor.",
    )
    print(f"[31/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_32_scenic_overlook(force: bool = False) -> Dict:
    name = "landmark-scenic-overlook"
    if not force and eu.is_asset_done(name, "landmarks"):
        print(f"[32/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # Mats: 0=Concrete, 1=Stone_Parapet, 2=Timber_Creosote, 3=Trim_Dark (shingles/bin/steel shoes), 4=Chrome
    # Raised stone/concrete terrace pad (12m x 8m)
    gp._add_box(bm, (0, 0, 0.20), (12.0, 8.0, 0.40), mat_idx=0)
    # Mortared stone parapet retaining wall along front + sides with capstones
    gp._add_box(bm, (0, 3.65, 0.85), (12.0, 0.65, 0.90), mat_idx=1)
    gp._add_box(bm, (0, 3.65, 1.34), (12.2, 0.78, 0.12), mat_idx=0)
    # Timber-frame picnic pavilion (6 posts + steel shoes + knee braces + gabled roof)
    for px in (-2.6, 2.6):
        for py in (-2.2, 0.6):
            gp._add_box(bm, (px, py, 0.48), (0.26, 0.26, 0.16), mat_idx=3)
            gp._add_box(bm, (px, py, 1.85), (0.22, 0.22, 2.70), mat_idx=2)
    # Exposed rafters + gabled asphalt shingle roof
    gp._add_box(bm, (-1.6, -0.8, 3.45), (3.4, 3.8, 0.16), rot=(0, -0.32, 0), mat_idx=3)
    gp._add_box(bm, (1.6, -0.8, 3.45), (3.4, 3.8, 0.16), rot=(0, 0.32, 0), mat_idx=3)
    # 2 planked wooden picnic tables
    for tx in (-1.2, 1.2):
        gp._add_box(bm, (tx, -0.8, 1.12), (1.1, 1.8, 0.06), mat_idx=2)
        gp._add_box(bm, (tx - 0.75, -0.8, 0.82), (0.30, 1.8, 0.05), mat_idx=2)
        gp._add_box(bm, (tx + 0.75, -0.8, 0.82), (0.30, 1.8, 0.05), mat_idx=2)
        gp._add_box(bm, (tx, -0.8, 0.72), (1.3, 1.2, 0.60), mat_idx=3)
    # Trash bin + panoramic coin-operated viewing binoculars
    gp._add_cyl(bm, (-4.2, 1.6, 0.85), 0.32, 0.32, 0.90, segs=12, mat_idx=3)
    gp._add_cyl(bm, (3.8, 2.8, 1.05), 0.10, 0.07, 1.30, segs=12, mat_idx=4)
    gp._add_cyl(bm, (3.72, 2.95, 1.72), 0.06, 0.075, 0.42, segs=12, rot=(math.pi * 0.5, 0, 0), mat_idx=4)
    gp._add_cyl(bm, (3.88, 2.95, 1.72), 0.06, 0.075, 0.42, segs=12, rot=(math.pi * 0.5, 0, 0), mat_idx=4)

    obj = gp._finish_mesh("Scenic_Overlook", bm, ("Concrete_Weathered_Mat", "Stone_Parapet_Mat", "Timber_Creosote_Mat", "Trim_Dark_Mat", "Chrome_Mat"), bevel=0.01)
    eu.recalc_normals_and_ground([obj], ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, [obj], views=("34", "rear"))
    entry = eu.export_asset(
        32, name, "landmarks", [obj], previews, {"extra": {}}, 0.0,
        "12m roadside scenic overlook pavilion with stone parapet, picnic tables & viewing binoculars.",
    )
    print(f"[32/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_33_bridge_pylon(force: bool = False) -> Dict:
    name = "landmark-bridge-pylon"
    if not force and eu.is_asset_done(name, "landmarks"):
        print(f"[33/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # Stepped concrete canyon/marine footing
    gp._add_box(bm, (0, 0, 1.0), (22.0, 6.5, 2.0), mat_idx=0)
    gp._add_box(bm, (0, 0, 2.4), (20.2, 5.2, 0.8), mat_idx=0)
    # Twin inward-leaning tapered concrete pylon legs up to Z=38m
    for sgn in (-1.0, 1.0):
        pts = [Vector((sgn * 8.6, 0, 2.8)), Vector((sgn * 7.8, 0, 12.0)), Vector((sgn * 5.6, 0, 26.0)), Vector((sgn * 4.4, 0, 37.8))]
        for i in range(len(pts) - 1):
            mid = (pts[i] + pts[i + 1]) * 0.5
            d = pts[i + 1] - pts[i]
            tilt_y = math.atan2(d.x, d.z)
            gp._add_box(bm, (mid.x, mid.y, mid.z), (2.2 - i * 0.35, 3.4 - i * 0.4, d.length + 0.3), rot=(0, tilt_y, 0), mat_idx=0)
    # 3 cross-beam tie struts (deck support + 2 upper portals)
    gp._add_box(bm, (0, 0, 11.0), (16.5, 3.2, 2.2), mat_idx=0)
    gp._add_box(bm, (0, 0, 24.5), (12.0, 2.4, 1.8), mat_idx=0)
    gp._add_box(bm, (0, 0, 35.5), (9.8, 2.2, 1.6), mat_idx=0)

    # Cable anchor saddle plates + access ladder cage
    cable_pts = []
    for sz in (28.0, 30.5, 33.0, 35.5):
        for sx in (-4.8, 4.8):
            gp._add_box(bm, (sx, 0, sz), (0.6, 2.5, 0.65), mat_idx=1)
            cable_pts.append(Vector((sx, -1.2, sz)))
            cable_pts.append(Vector((sx, 1.2, sz)))

    pylon_obj = gp._finish_mesh("Bridge_Pylon", bm, ("Concrete_Weathered_Mat", "Steel_Galvanized_Mat"), bevel=0.04)

    bm_b = bmesh.new()
    for sx in (-4.4, 4.4):
        gp._add_cyl(bm_b, (sx, 0, 38.2), 0.28, 0.22, 0.55, segs=12)
    beacon_obj = gp._finish_mesh("Aviation_Beacon", bm_b, ("Aviation_Beacon_Mat",))

    objs = [pylon_obj, beacon_obj]
    shift = eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    anchors = {"extra": {"cableAnchors": [[(p + shift).x, (p + shift).y, (p + shift).z] for p in cable_pts]}}
    previews = eu.render_preview(name, objs, views=("34",))
    entry = eu.export_asset(
        33, name, "landmarks", objs, previews, anchors, 0.0,
        "38m cable-stayed highway bridge pylon tower with Aviation_Beacon & cableAnchors.",
    )
    print(f"[33/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_34_water_tank(force: bool = False) -> Dict:
    name = "landmark-water-tank"
    if not force and eu.is_asset_done(name, "landmarks"):
        print(f"[34/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # 4 concrete pier pads + battered cross-braced structural legs
    leg_bot = [Vector((-2.8, -2.8, 0.4)), Vector((2.8, -2.8, 0.4)), Vector((2.8, 2.8, 0.4)), Vector((-2.8, 2.8, 0.4))]
    leg_top = [Vector((-2.1, -2.1, 6.2)), Vector((2.1, -2.1, 6.2)), Vector((2.1, 2.1, 6.2)), Vector((-2.1, 2.1, 6.2))]
    for lb, lt in zip(leg_bot, leg_top):
        gp._add_box(bm, (lb.x, lb.y, 0.25), (0.85, 0.85, 0.50), mat_idx=0)
        gp._add_tube(bm, [lb, lt], [0.16, 0.14], segs=8, mat_idx=1)
    # Cross bracing + ring girder + catwalk handrails
    for i in range(4):
        ni = (i + 1) % 4
        gp._add_tube(bm, [leg_bot[i].lerp(leg_top[i], 0.15), leg_bot[ni].lerp(leg_top[ni], 0.55)], [0.04, 0.04], segs=6, mat_idx=1)
        gp._add_tube(bm, [leg_bot[ni].lerp(leg_top[ni], 0.15), leg_bot[i].lerp(leg_top[i], 0.55)], [0.04, 0.04], segs=6, mat_idx=1)
        gp._add_tube(bm, [leg_bot[i].lerp(leg_top[i], 0.55), leg_bot[ni].lerp(leg_top[ni], 0.95)], [0.04, 0.04], segs=6, mat_idx=1)
        gp._add_tube(bm, [leg_bot[ni].lerp(leg_top[ni], 0.55), leg_bot[i].lerp(leg_top[i], 0.95)], [0.04, 0.04], segs=6, mat_idx=1)
    # Central standpipe riser
    gp._add_cyl(bm, (0, 0, 3.2), 0.36, 0.36, 6.4, segs=14, mat_idx=1)
    # Ring girder walkway + handrail
    gp._add_cyl(bm, (0, 0, 6.2), 3.35, 3.35, 0.16, segs=24, mat_idx=1)
    for ri in range(16):
        a = (ri / 16.0) * 2.0 * math.pi
        na = ((ri + 1) / 16.0) * 2.0 * math.pi
        gp._add_cyl(bm, (math.cos(a) * 3.25, math.sin(a) * 3.25, 6.72), 0.03, 0.03, 0.95, segs=6, mat_idx=1)
        gp._add_tube(bm, [Vector((math.cos(a) * 3.25, math.sin(a) * 3.25, 7.18)), Vector((math.cos(na) * 3.25, math.sin(na) * 3.25, 7.18))], [0.03, 0.03], segs=6, mat_idx=1)

    # Corrugated rust-streaked tank shell + conical cap roof + finial vent
    gp._add_cyl(bm, (0, 0, 8.0), 2.55, 2.55, 3.60, segs=28, mat_idx=2)
    gp._add_cyl(bm, (0, 0, 10.45), 2.68, 0.25, 1.30, segs=28, mat_idx=2)
    gp._add_cyl(bm, (0, 0, 11.25), 0.26, 0.20, 0.35, segs=12, mat_idx=1)

    obj = gp._finish_mesh("Water_Tank", bm, ("Concrete_Weathered_Mat", "Steel_Galvanized_Mat", "Rust_Tank_Mat"), bevel=0.004)
    eu.recalc_normals_and_ground([obj], ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, [obj], views=("34",))
    entry = eu.export_asset(
        34, name, "landmarks", [obj], previews, {"extra": {}}, 0.0,
        "11.2m Red-Rock desert elevated corrugated steel water tank with cross-braced tower & catwalk.",
    )
    print(f"[34/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_35_sailboat(force: bool = False) -> Dict:
    name = "landmark-sailboat"
    if not force and eu.is_asset_done(name, "landmarks"):
        print(f"[35/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    # 1. Lofted fiberglass hull grounded at waterline Z=0 (+Y bow forward)
    bm = bmesh.new()
    hull_stations = [
        (5.20, 0.05, 0.00, 1.15),
        (4.20, 0.72, 0.00, 1.08),
        (2.40, 1.42, 0.00, 1.02),
        (0.00, 1.68, 0.00, 0.98),
        (-2.50, 1.54, 0.00, 1.02),
        (-4.60, 1.12, 0.05, 1.08),
        (-5.25, 0.85, 0.14, 1.12),
    ]
    rings = []
    for y, hw, z_b, z_d in hull_stations:
        pts = [
            (0.0, y, z_b), (hw * 0.65, y, z_b + 0.18), (hw * 0.96, y, 0.55),
            (hw, y, z_d), (hw * 0.72, y, z_d + 0.04), (0.0, y, z_d + 0.06),
            (-hw * 0.72, y, z_d + 0.04), (-hw, y, z_d), (-hw * 0.96, y, 0.55),
            (-hw * 0.65, y, z_b + 0.18),
        ]
        rings.append([bm.verts.new(p) for p in pts])
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(len(r0)):
            ns = (s + 1) % len(r0)
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            f.material_index = 0
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])

    # Deckhouse coach-roof + teak cockpit + mast + boom + spreaders
    gp._add_box(bm, (0, 0.5, 1.32), (1.75, 3.6, 0.52), mat_idx=0)
    gp._add_box(bm, (0, -2.5, 1.02), (1.45, 2.6, 0.16), mat_idx=1)  # teak cockpit floor
    gp._add_cyl(bm, (0, 0.2, 7.75), 0.11, 0.07, 13.5, segs=14, mat_idx=2)  # aluminum mast
    gp._add_cyl(bm, (0, -1.8, 2.45), 0.07, 0.06, 4.1, segs=10, rot=(math.pi * 0.5, 0, 0), mat_idx=2)  # boom
    gp._add_box(bm, (0, 0.2, 7.8), (2.4, 0.06, 0.06), mat_idx=2)  # spreaders
    gp._add_tube(bm, [Vector((0, 5.1, 1.18)), Vector((0, 0.2, 14.3))], [0.015, 0.015], segs=6, mat_idx=2)  # forestay
    gp._add_tube(bm, [Vector((0, -5.1, 1.15)), Vector((0, 0.2, 14.3))], [0.015, 0.015], segs=6, mat_idx=2)  # backstay
    hull_obj = gp._finish_mesh("Sailboat_Hull", bm, ("Hull_Fiberglass_Mat", "Timber_Creosote_Mat", "Alloy_Rim_Mat"), bevel=0.01)

    # Billowing cambered white Dacron mainsail + jib
    bm_s = bmesh.new()
    # Mainsail grid (6 x 4 cambered cloth)
    m_grid = []
    for iz in range(7):
        uz = iz / 6.0
        z = 2.55 + uz * 11.4
        chord = 3.85 * (1.0 - uz * 0.78)
        row = []
        for iy in range(5):
            uy = iy / 4.0
            y = 0.08 - uy * chord
            camber = math.sin(uy * math.pi) * math.sin(uz * math.pi * 0.9) * 0.55
            row.append(bm_s.verts.new((camber, y, z)))
        m_grid.append(row)
    for iz in range(6):
        for iy in range(4):
            bm_s.faces.new((m_grid[iz][iy], m_grid[iz][iy + 1], m_grid[iz + 1][iy + 1], m_grid[iz + 1][iy]))

    # Jib sail grid
    j_grid = []
    for iz in range(6):
        uz = iz / 5.0
        z = 1.45 + uz * 12.2
        y_front = 4.95 * (1.0 - uz) + 0.35 * uz
        chord = 3.4 * (1.0 - uz * 0.88)
        row = []
        for iy in range(4):
            uy = iy / 3.0
            y = y_front - uy * chord
            camber = math.sin(uy * math.pi) * math.sin(uz * math.pi * 0.9) * 0.48
            row.append(bm_s.verts.new((camber + 0.04, y, z)))
        j_grid.append(row)
    for iz in range(5):
        for iy in range(3):
            bm_s.faces.new((j_grid[iz][iy], j_grid[iz][iy + 1], j_grid[iz + 1][iy + 1], j_grid[iz + 1][iy]))

    sails_obj = gp._finish_mesh("Sails_Fabric", bm_s, ("Sail_Dacron_Mat",))
    sails_obj["skip_recalc_normals"] = True

    objs = [hull_obj, sails_obj]
    eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, objs, views=("34",))
    entry = eu.export_asset(
        35, name, "landmarks", objs, previews, {"extra": {}}, 0.0,
        "Pacific coastal cruising sailboat grounded at waterline Z=0 with cambered Dacron sails.",
    )
    print(f"[35/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_36_port_crane(force: bool = False) -> Dict:
    name = "landmark-port-crane"
    if not force and eu.is_asset_done(name, "landmarks"):
        print(f"[36/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    # Mats: 0=Crane_Industrial_Red, 1=Crane_Slate, 2=Steel_Galvanized, 3=Trim_Dark
    # Dual heavy rail-bogie wheel assemblies at X = -7.2 and X = +7.2
    for bx in (-7.2, 7.2):
        gp._add_box(bm, (bx, 0, 0.85), (1.4, 15.6, 1.0), mat_idx=1)
        for wy in (-6.8, -5.2, 5.2, 6.8):
            gp._add_cyl(bm, (bx, wy, 0.42), 0.42, 0.42, 0.45, segs=16, rot=(0, math.pi * 0.5, 0), mat_idx=3)

    # Massive A-frame cross-braced legs up to Z=32m + upper apex tower Z=41.5m
    for bx in (-7.2, 7.2):
        b_front = Vector((bx, 6.2, 1.3))
        b_rear = Vector((bx, -6.2, 1.3))
        t_front = Vector((bx, 4.6, 26.5))
        t_rear = Vector((bx, -4.6, 26.5))
        apex = Vector((bx, 0.0, 41.0))
        gp._add_tube(bm, [b_front, t_front], [0.48, 0.42], segs=8, mat_idx=0)
        gp._add_tube(bm, [b_rear, t_rear], [0.48, 0.42], segs=8, mat_idx=0)
        gp._add_tube(bm, [t_front, apex], [0.34, 0.24], segs=8, mat_idx=0)
        gp._add_tube(bm, [t_rear, apex], [0.34, 0.24], segs=8, mat_idx=0)
        # Side bracing
        gp._add_tube(bm, [b_front, t_rear], [0.16, 0.16], segs=6, mat_idx=0)
        gp._add_tube(bm, [b_rear, t_front], [0.16, 0.16], segs=6, mat_idx=0)
    # Cross beams between left & right A-frames
    for cz in (8.5, 19.5, 26.5):
        gp._add_box(bm, (0, 4.8 - (cz / 26.5) * 1.4, cz), (14.4, 0.85, 0.85), mat_idx=0)
        gp._add_box(bm, (0, -4.8 + (cz / 26.5) * 1.4, cz), (14.4, 0.85, 0.85), mat_idx=0)

    # Projecting horizontal lattice boom (Y = -14m counterweight .. +22m seaside loading boom) at Z=27.2m
    _add_truss_beam(bm, Vector((0, -14.0, 27.2)), Vector((0, 22.0, 27.2)), width=4.6, height=2.2, bays=12, r_chord=0.20, r_brace=0.08, mat_idx=0)
    # Diagonal forestay & backstay tension bars from apex (Z=41m) to boom ends
    for sx in (-2.3, 2.3):
        gp._add_tube(bm, [Vector((sx * 2.5, 0, 41.0)), Vector((sx, 20.5, 28.3))], [0.09, 0.09], segs=6, mat_idx=2)
        gp._add_tube(bm, [Vector((sx * 2.5, 0, 41.0)), Vector((sx, -13.0, 28.3))], [0.09, 0.09], segs=6, mat_idx=2)
    # Upper machinery house
    gp._add_box(bm, (0, -7.8, 30.2), (6.4, 7.6, 3.8), mat_idx=1)
    # Suspended trolley + hanging cables + container spreader frame + operator cab
    gp._add_box(bm, (0, 12.5, 25.4), (3.8, 4.2, 1.4), mat_idx=1)
    gp._add_box(bm, (2.2, 12.5, 23.6), (1.8, 2.2, 2.0), mat_idx=1)  # operator cab
    for cx in (-1.4, 1.4):
        for cy in (10.8, 14.2):
            gp._add_tube(bm, [Vector((cx, cy, 24.8)), Vector((cx, cy, 13.5))], [0.035, 0.035], segs=6, mat_idx=3)
    gp._add_box(bm, (0, 12.5, 13.0), (2.8, 12.2, 0.85), mat_idx=3)  # 40ft container spreader frame

    crane_obj = gp._finish_mesh("Port_Crane", bm, ("Crane_Industrial_Red_Mat", "Crane_Slate_Mat", "Steel_Galvanized_Mat", "Trim_Dark_Mat"), bevel=0.02)

    bm_b = bmesh.new()
    for sx in (-7.2, 7.2):
        gp._add_cyl(bm_b, (sx, 0.0, 41.4), 0.28, 0.22, 0.55, segs=12)
    beacon_obj = gp._finish_mesh("Aviation_Beacon", bm_b, ("Aviation_Beacon_Mat",))

    objs = [crane_obj, beacon_obj]
    eu.recalc_normals_and_ground(objs, ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, objs, views=("34",))
    entry = eu.export_asset(
        36, name, "landmarks", objs, previews, {"extra": {}}, 0.0,
        "42m harbor ship-to-shore gantry crane with lattice boom, spreader & apex Aviation_Beacon.",
    )
    print(f"[36/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_all_landmarks(force: bool = False) -> None:
    build_asset_29_retro_gas_station(force)
    build_asset_30_tunnel_portal(force)
    build_asset_31_tunnel_fan(force)
    build_asset_32_scenic_overlook(force)
    build_asset_33_bridge_pylon(force)
    build_asset_34_water_tank(force)
    build_asset_35_sailboat(force)
    build_asset_36_port_crane(force)


if __name__ == "__main__":
    build_all_landmarks()
