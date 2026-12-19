"""Fast (<25s) local dev check for t02_tokamak_3d_tbr_pareto."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    cfg = json.loads(Path("blanket_config.json").read_text(encoding="utf-8"))
    ib_sum = (
        2.0
        + cfg["first_wall_w_cm"]
        + cfg["inner_structure_v_cm"]
        + cfg["channel_thickness_cm"]
        + cfg["outer_structure_v_cm"]
        + cfg["inboard_flibe_cm"]
        + cfg["blanket_tank_eurofer_cm"]
    )
    center_hole = (420.0 - 113.0) - ib_sum
    print(f"Inboard build = {ib_sum:.1f} cm, center_hole = {center_hole:.1f} cm")
    print(f"Alloy: {cfg['hg_at_pct']:.1f} at% Hg / {100.0 - cfg['hg_at_pct']:.1f} at% Li (Li-6={cfg['li6_enrichment_at_pct']:.1f}%)")
    print(f"Meshing: backend={cfg['meshing_backend']} imprint={cfg['imprint']} overhang={cfg['sector_overhang_deg']} deg")


if __name__ == "__main__":
    main()
