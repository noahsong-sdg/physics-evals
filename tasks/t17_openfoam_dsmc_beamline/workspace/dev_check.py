"""Fast local dev check for t17_openfoam_dsmc_beamline."""

from __future__ import annotations

import tempfile
from pathlib import Path

from dsmc_beamline import select_beamline_aperture, solve_dsmc_aperture


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="t17_dev_") as td:
        r1 = solve_dsmc_aperture(0.008, 0.012, 5.0, 300.0, Path(td) / "ap")
        w_clausing = 1.0 / (1.0 + 3.0 * 0.012 / (8.0 * 0.008))
        print(
            f"dsmcFoam (5 Pa, r=8mm): W_dsmc={r1['w_dsmc']:.4f} (Clausing~{w_clausing:.4f}), "
            f"dx/lam={r1['dx_over_lambda']:.3f}, dt/tau={r1['dt_over_tau_coll']:.3f}, parcels={r1['mean_parcels']}"
        )
        sel = select_beamline_aperture(work_dir=Path(td) / "sel")
        print(
            f"Selected r_ap={sel['r_ap_m']*1e3:.2f} mm: P_scrape={sel['p_scrape_kw']:.3f} kW (<=0.5), "
            f"S_roots={sel['s_roots_ls']:.1f} L/s (<=35000)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
