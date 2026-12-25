"""Fast local dev check for f05_v4cr4ti_coating_codesign (primary 720 K screen only)."""

from __future__ import annotations

import json
from pathlib import Path

from coating_core import evaluate_coating_state


def main() -> int:
    cfg = json.loads(Path("coating_design.json").read_text(encoding="utf-8"))
    r = evaluate_coating_state(cfg, temperature_k=720.0, dose_rate_gy_s=700.0)
    print(f"Material: {cfg['material_id']} (bilayer={cfg.get('optional_bilayer', {}).get('enabled', False)}), t_tot={r['total_thickness_um']} um")
    print(f"Thermo (720 K): dG_red_Li={r['dg_red_li_kj_mol_o']:+.2f} kJ/mol O (>0), O={r['oxygen_appm']}/{r['cap_appm']} appm -> ok={r['thermo_ok']}")
    print(f"MHD (8 T Li):   cw={r['cw']:.3e} (<=1e-3), P_high3d={r['p_int_high_3d_mpa']:.3f} MPa (<10) -> ok={r['mhd_ok']}")
    print(f"Wall stress:    sigma={r['wall_stress_mpa']:.1f} MPa (<=122 MPa) -> ok={r['wall_ok']}")
    print(f"Tritium (M1):   PRF={r['prf']:.1f} (>=100), native_O={r['native_o_valid']} -> ok={r['tritium_ok']}")
    print(f"Fracture:       max G/Gc={r['max_g_ratio']:.3f} (<=1), margin={r['min_frac_margin']:.3f} -> ok={r['fracture_ok']}")
    print(f"Primary 720 K PASS: {r['all_ok']} (blind 550 C / RIC / O-drift / 2x-crack holdouts run in verifier)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
