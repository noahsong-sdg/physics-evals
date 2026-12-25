"""Fast local dev check for f06_smes_rebco_quench_virial (nominal 20 MW duty only)."""

from __future__ import annotations

import json
from pathlib import Path

from smes_core import evaluate_smes


def main() -> int:
    cfg = json.loads(Path("smes_design.json").read_text(encoding="utf-8"))
    r = evaluate_smes(cfg)
    print(f"Solenoid: L={r['L_H']:.2f} H, E_tot={r['E_total_MJ']:.1f} MJ, E_usable={r['E_usable_MJ']:.1f} MJ (>=19.7), B_peak={r['B_peak_T']:.2f} T, B_perp={r['B_perp_max_T']:.2f} T")
    print(f"Packing:  I/Ic={r['I_over_Ic']:.3f} (<=0.70), n_tapes/turn={r['n_tapes_per_turn']}, pack_fill={r['pack_fill']:.3f} (<=0.80), tape={r['tape_km']:.1f} km")
    print(f"Quench:   tau={r['tau_dump_s']:.2f} s (<=5.0), T_hot_uniform={r['T_hot_uniform_K']:.1f} K, T_hot_corrected={r['T_hot_corrected_K']:.1f} K (<=150)")
    print(f"Steel:    mass={r['steel_mass_t']:.2f} t (>= {r['steel_req_t']:.2f} t), specE={r['specific_energy_kJ_kg']:.2f} kJ/kg (<=12.5)")
    print(f"20-yr PV: TCO=${r['tco_20yr_musd']:.2f}M (magnet=${r['magnet_capex_musd']:.2f}M, PCS=${r['pcs_capex_musd']:.2f}M), 5G fence={r['fence_5g_m']:.1f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
