"""Fast local dev check for f07_euv_fel_optics_fab_parity (nominal N_fab=20, 600 W/scanner)."""

from __future__ import annotations

import json
from pathlib import Path

from euv_optics_np import evaluate_euv_design


def main() -> int:
    cfg = json.loads(Path("euv_erl_design.json").read_text(encoding="utf-8"))
    r = evaluate_euv_design(cfg)
    aspect = 2.0 * float(cfg["mirror_radius_m"]) / float(cfg["mirror_thickness_m"])
    if aspect > 12.0:
        print(f"ERROR: mirror aspect ratio 2*R/t={aspect:.2f} > 12.0 (excessive gravitational/coolant sag)")
    print(f"Hubs:   {r['n_hubs']} x {cfg['n_scanners_per_erl']} sc/hub ({cfg['srf_tech']}, redundant={cfg['redundant_injector']}), BBU={r['bbu_margin']:.1f}x (>=2.0), aspect={aspect:.2f} (<=12.0)")
    fp_lim = min(0.35, 1.5 * float(cfg["mirror_radius_m"]))
    print(f"Optics: {cfg['mirror_substrate']} @ {cfg['first_splitter_grazing_deg']} deg -> Strehl_graz={r['strehl_graz']:.4f}, Strehl_norm={r['strehl_norm']:.4f} (>=0.80), dT_graz={r['dT_graz_K']:.1f} K, fp={r['footprint_m']:.3f} m (<={fp_lim:.2f})")
    print(f"15-yr:  TCO_ERL=${r['tco_erl_musd']:.1f}M vs TCO_LPP=${r['tco_lpp_musd']:.1f}M (savings=${r['tco_savings_musd']:+.1f}M), wall={r['wall_MW_erl']:.2f} vs {r['wall_MW_lpp']:.1f} MW")
    print(f"Primary PASS: {r['all_ok']} (blind High-NA / CTE-drift / downtime / N_fab holdouts run in verifier)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
