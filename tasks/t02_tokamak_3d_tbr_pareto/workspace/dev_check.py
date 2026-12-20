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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
