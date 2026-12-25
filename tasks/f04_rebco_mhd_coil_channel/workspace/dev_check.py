"""Fast local dev check for f04_rebco_mhd_coil_channel (coarse 4x4 filament probe + nominal Cantera MHD)."""

from __future__ import annotations

import json
from pathlib import Path

from mhd_engine import build_coils, compute_b_peak, run_mhd_channel


def main() -> int:
    cfg = json.loads(Path("mhd_design.json").read_text(encoding="utf-8"))
    col, tape_km = build_coils(cfg["coils"], nf=4)
    b_peak = compute_b_peak(col, cfg["coils"], nf=4)
    res = run_mhd_channel(cfg["channel"], lambda x: col.getB((x, 0.0, 0.0))[2])
    min_z = min(float(c["z_offset_m"]) for c in cfg["coils"])
    min_w = min(float(c["w_in_m"]) for c in cfg["coils"])
    req_z = 0.5 * res["max_side_m"] + 0.18
    req_w = res["max_side_m"] + 0.36
    print(f"Coils (4x4 dev): B_mean={res['b_mean_t']:.2f} T, B_min/mean={res['b_min_over_mean']:.3f}, B_peak={b_peak:.2f} T (<=18.5), tape={tape_km:.0f} km")
    print(f"Clearance:       min_z={min_z:.3f} m (>= {req_z:.3f}), min_w_in={min_w:.3f} m (>= {req_w:.3f}), max_side={res['max_side_m']:.3f} m")
    print(f"Channel (1GWth): P_e={res['p_elec_mwe']:.1f} MWe (>=130), p_out={res['p_out_bar']:.2f} bar (>=1.05), min_M={res['min_mach']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
