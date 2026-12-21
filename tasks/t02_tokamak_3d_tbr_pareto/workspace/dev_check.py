"""Fast local dev check for t02_tokamak_3d_tbr_pareto (validates all engineering & schema bounds)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BOUNDS = {
    "first_wall_w_cm": (0.3, 3.0),
    "inner_structure_v_cm": (0.5, 5.0),
    "channel_thickness_cm": (5.0, 35.0),
    "outer_structure_v_cm": (1.0, 6.0),
    "inboard_flibe_cm": (25.0, 80.0),
    "outboard_flibe_cm": (30.0, 100.0),
    "blanket_tank_eurofer_cm": (2.0, 10.0),
    "hg_at_pct": (25.0, 95.0),
    "hg198_enrichment_at_pct": (10.0, 95.0),
    "li6_enrichment_at_pct": (7.5, 95.0),
}


def main() -> int:
    cfg = json.loads(Path("blanket_config.json").read_text(encoding="utf-8"))
    errs = []
    for k, (lo, hi) in BOUNDS.items():
        if k not in cfg:
            errs.append(f"missing {k}")
        elif not (lo <= float(cfg[k]) <= hi):
            errs.append(f"{k}={cfg[k]} outside [{lo}, {hi}]")
    if cfg.get("meshing_backend") not in ("gmsh", "cadquery"):
        errs.append(f"invalid meshing_backend={cfg.get('meshing_backend')}")
    ib_sum = (
        2.0
        + float(cfg["first_wall_w_cm"])
        + float(cfg["inner_structure_v_cm"])
        + float(cfg["channel_thickness_cm"])
        + float(cfg["outer_structure_v_cm"])
        + float(cfg["inboard_flibe_cm"])
        + float(cfg["blanket_tank_eurofer_cm"])
    )
    center_hole = (420.0 - 113.0) - ib_sum
    if center_hole < 20.0:
        errs.append(f"center_hole={center_hole:.1f} cm < 20.0 cm")
    print(f"Inboard build = {ib_sum:.1f} cm, center_hole = {center_hole:.1f} cm")
    print(f"Alloy: {cfg['hg_at_pct']:.1f} at% Hg (Hg198={cfg['hg198_enrichment_at_pct']:.1f}%) / {100.0 - cfg['hg_at_pct']:.1f} at% Li (Li6={cfg['li6_enrichment_at_pct']:.1f}%)")
    print(f"Meshing: backend={cfg['meshing_backend']} imprint={cfg['imprint']} min_mesh={cfg['min_mesh_size_cm']} cm overhang={cfg['sector_overhang_deg']} deg")
    if errs:
        print("SCHEMA ERRORS:", "; ".join(errs), file=sys.stderr)
        return 1
    print("Schema & radial-build bounds: OK")

    # Fast OCCT geometry & imprint check inside the task container (no Gmsh/OpenMC run)
    try:
        import math
        import cadquery as cq
        import paramak
        from paramak.utils import LayerType
    except ImportError:
        print("Note: run ./dev_run.sh to also verify 3D Paramak/OCCT imprint inside the task container.")
        return 0

    layers = [
        ("first_wall_w", float(cfg["first_wall_w_cm"]), float(cfg["first_wall_w_cm"])),
        ("inner_structure_v4cr4ti", float(cfg["inner_structure_v_cm"]), float(cfg["inner_structure_v_cm"])),
        ("transmutation_channel", float(cfg["channel_thickness_cm"]), float(cfg["channel_thickness_cm"])),
        ("outer_structure_v4cr4ti", float(cfg["outer_structure_v_cm"]), float(cfg["outer_structure_v_cm"])),
        ("flibe_blanket", float(cfg["inboard_flibe_cm"]), float(cfg["outboard_flibe_cm"])),
        ("blanket_tank_eurofer97", float(cfg["blanket_tank_eurofer_cm"]), float(cfg["blanket_tank_eurofer_cm"])),
    ]
    ob_sum = 2.0 + sum(x[2] for x in layers)
    rb = [(LayerType.GAP, center_hole)]
    for name, ib, _ in reversed(layers):
        rb.append((LayerType.SOLID, ib, name))
    rb.extend([(LayerType.GAP, 2.0), (LayerType.PLASMA, 226.0), (LayerType.GAP, 2.0)])
    for _, _, ob in layers:
        rb.append((LayerType.SOLID, ob))
    ov = max(0.0, min(5.0, float(cfg.get("sector_overhang_deg", 2.0))))
    raw = paramak.tokamak_from_plasma(
        radial_build=rb, elongation=1.84, triangularity=0.33,
        rotation_start_angle=-ov, rotation_angle=30.0 + 2.0 * ov,
    )
    r_max = 420.0 + 113.0 + ob_sum + 80.0
    div_cut = (
        cq.Workplane("XY").workplane(offset=205.0).circle(r_max).extrude(600.0)
        .union(cq.Workplane("XY").workplane(offset=-(205.0 + 600.0)).circle(r_max).extrude(600.0))
    )
    phi_mid = math.radians(15.0)
    r_in = 420.0 + 0.3 * 113.0
    port_w = 2.0 * (420.0 + 113.0 + 2.0) * math.tan(0.5 * math.radians(12.0))
    port_cut = (
        cq.Workplane("XY").box(r_max - r_in, port_w, 120.0, centered=(True, True, True))
        .translate((0.5 * (r_in + r_max), 0.0, 0.0))
        .rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), math.degrees(phi_mid))
    )
    asm = cq.Assembly()
    div_parts = []
    valid = {x[0] for x in layers}
    def _vol(wp):
        v = wp.val()
        return float(v.Volume()) if v is not None else 0.0
    def _add(wp, nm):
        for idx, s in enumerate(wp.solids().vals()):
            if float(s.Volume()) > 1.0:
                asm.add(cq.Workplane(obj=s), name=f"{nm}_{idx}")
    for pname, sub in raw.objects.items():
        if pname not in valid or sub.obj is None:
            continue
        wp = sub.obj
        if pname != "blanket_tank_eurofer97":
            dp = wp.intersect(div_cut)
            if _vol(dp) > 1.0:
                div_parts.append(dp)
            wp = wp.cut(div_cut)
        wp = wp.cut(port_cut)
        if _vol(wp) > 1.0:
            _add(wp, pname)
    if div_parts:
        dm = div_parts[0]
        for ex in div_parts[1:]:
            dm = dm.union(ex)
        _add(dm, "divertor_cassette")
    if bool(cfg.get("imprint", True)):
        cq.occ_impl.assembly.imprint(asm)
    print("3D Paramak/OCCT geometry & imprint: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
