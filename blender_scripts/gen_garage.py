"""Category F: Optional Bonus Garage Customization Parts (Assets 37-41)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_utils as eu
import gen_player_car as gpc
import gen_props as gp


def _build_garage_wheel(
    asset_id: int,
    name: str,
    spoke_count: int,
    spoke_style: str,
    rim_mat: str,
    notes: str,
    force: bool = False,
) -> Dict:
    if not force and eu.is_asset_done(name, "garage"):
        print(f"[{asset_id:02d}/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    # Build centered wheel (radius=0.33, width=0.26, 40 segs, oriented outboard toward -X like left side)
    w_obj = gpc.build_profiled_wheel(
        name="Wheel_Custom",
        center=Vector((0, 0, 0)),
        radius=0.33,
        width=0.26,
        is_left=True,
        spoke_count=spoke_count,
        spoke_style=spoke_style,
        radial_segs=40,
        rim_mat_name=rim_mat,
    )
    # Add subsurf/detail bolts if mesh style
    if spoke_style == "mesh":
        bm = bmesh.new()
        bm.from_mesh(w_obj.data)
        rim_r = 0.33 * 0.67
        for bi in range(20):
            a = (bi / 20.0) * 2.0 * math.pi
            res = bmesh.ops.create_cone(
                bm, cap_ends=True, segments=6, radius1=0.008, radius2=0.007, depth=0.014,
                matrix=Matrix.Translation((-0.26 * 0.42, math.cos(a) * rim_r * 0.90, math.sin(a) * rim_r * 0.90))
                @ Matrix.Rotation(math.pi * 0.5, 4, "Y"),
            )
            for v in res["verts"]:
                for f in v.link_faces:
                    f.material_index = 2
        bm.to_mesh(w_obj.data)
        bm.free()
        w_obj.data.update()

    # Keep exact axle origin (0, 0, 0) — do not ground-shift wheel center!
    eu.apply_smooth_by_angle(w_obj, 38.0)
    previews = eu.render_preview(name, [w_obj], views=("34",))
    entry = eu.export_asset(
        asset_id=asset_id, name=name, category="garage", root_objects=[w_obj],
        preview_paths=previews, anchors_blender={"wheelRadius": 0.33, "extra": {"axleCenter": [0, 0, 0]}},
        origin_ground_offset=0.33, notes=notes,
    )
    print(f"[{asset_id:02d}/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_40_wing_gt3(force: bool = False) -> Dict:
    name = "garage-wing-gt3"
    if not force and eu.is_asset_done(name, "garage"):
        print(f"[40/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    # Woven carbon NACA wing blade + louver-slotted endplates + machined aluminum swan-neck uprights
    bm = bmesh.new()
    foil = [
        (0.15, 0.006), (0.09, 0.028), (-0.03, 0.032), (-0.16, 0.044),
        (-0.17, 0.030), (0.02, 0.002),
    ]
    steps = 16
    rings = []
    for i in range(steps + 1):
        u = -1.0 + 2.0 * (i / float(steps))
        x = u * 0.89
        sweep_y = -0.04 * (u ** 2)
        dihedral_z = 0.025 * (u ** 2)
        rings.append([bm.verts.new((x, py + sweep_y, 0.38 + pz + dihedral_z)) for py, pz in foil])
    for i in range(steps):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(len(foil)):
            nk = (k + 1) % len(foil)
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            f.material_index = 0
    # Louver-slotted endplates
    for ex in (-0.90, 0.90):
        gp._add_box(bm, (ex, -0.04, 0.39), (0.024, 0.38, 0.18), mat_idx=0)
    # Swan-neck CNC aluminum uprights + mounting feet
    for ux in (-0.42, 0.42):
        gp._add_box(bm, (ux, 0.08, 0.015), (0.06, 0.16, 0.03), mat_idx=1)
        gp._add_box(bm, (ux, 0.06, 0.22), (0.028, 0.12, 0.40), rot=(-0.18, 0, 0), mat_idx=1)
        gp._add_box(bm, (ux, 0.01, 0.42), (0.032, 0.14, 0.05), mat_idx=1)

    obj = gp._finish_mesh("Garage_Wing_GT3", bm, ("Carbon_Aero_Mat", "Alloy_Rim_Mat"), bevel=0.004)
    eu.recalc_normals_and_ground([obj], ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, [obj], views=("34",))
    entry = eu.export_asset(
        40, name, "garage", [obj], previews, {"extra": {}}, 0.0,
        "1.78m woven carbon-fiber swan-neck GT3 rear wing with aluminum uprights.",
    )
    print(f"[40/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_asset_41_wing_ducktail(force: bool = False) -> Dict:
    name = "garage-wing-ducktail"
    if not force and eu.is_asset_done(name, "garage"):
        print(f"[41/41] {name} | SKIPPED")
        return {}
    eu.clear_scene()
    eu.ensure_dirs()

    bm = bmesh.new()
    prof = [
        (0.16, 0.00), (0.06, 0.04), (-0.06, 0.12), (-0.16, 0.22),
        (-0.18, 0.21), (-0.10, 0.06), (0.04, 0.00),
    ]
    steps = 20
    rings = []
    for i in range(steps + 1):
        u = -1.0 + 2.0 * (i / float(steps))
        x = u * 0.81
        curve_y = -0.06 * (u ** 2)
        curve_z = -0.035 * (u ** 2)
        scale_h = 1.0 - 0.25 * (u ** 2)
        rings.append([bm.verts.new((x, py + curve_y, max(0.0, pz * scale_h + curve_z))) for py, pz in prof])
    for i in range(steps):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(len(prof)):
            nk = (k + 1) % len(prof)
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            f.material_index = 0
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])

    obj = gp._finish_mesh("Garage_Wing_Ducktail", bm, ("Paint_Body_Mat",), bevel=0.004)
    eu.recalc_normals_and_ground([obj], ground_z=0.0, center_xy=True, embed_offset=0.0)
    previews = eu.render_preview(name, [obj], views=("34",))
    entry = eu.export_asset(
        41, name, "garage", [obj], previews, {"extra": {}}, 0.0,
        "1.62m 1980s integrated retro ducktail decklid lip spoiler.",
        use_draco=False,
    )
    print(f"[41/41] {name} | {entry['triangleCount']:,} tris | {entry['fileSizeHuman']} | Preview OK")
    return entry


def build_all_garage(force: bool = False) -> None:
    _build_garage_wheel(
        37, "garage-wheel-5spoke", 5, "standard", "Alloy_Rim_Mat",
        "Deep-dish forged concave 5-spoke racing wheel (0.66m diameter, axle-centered).", force=force,
    )
    _build_garage_wheel(
        38, "garage-wheel-turbofan", 20, "turbofan", "Alloy_Rim_Mat",
        "1980s Group-B/IMSA aero turbofan wheel with 20 turbine vanes (axle-centered).", force=force,
    )
    _build_garage_wheel(
        39, "garage-wheel-mesh", 16, "mesh", "Alloy_Gold_Mat",
        "Gold-center 16-spoke cross-lace mesh wheel with 3-piece barrel bolts.", force=force,
    )
    build_asset_40_wing_gt3(force)
    build_asset_41_wing_ducktail(force)


if __name__ == "__main__":
    build_all_garage()
