"""Fast (<5s) local dev check for t03_liquid_li_ceiling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from li_ceiling_model import evaluate_jet


def main() -> None:
    data = json.loads(Path("bragg_ny120.json").read_text(encoding="utf-8"))
    y = np.asarray(data["y_m"], dtype=np.float64)
    f = np.asarray(data["f_bragg_per_m"], dtype=np.float64)
    r_bp = 0.25
    h = 0.025
    for v in (10.0, 15.0, 20.0):
        u = np.full_like(y, v)
        # Analytic centrifugal pressure profile for fast dev iteration
        p = 510.0 * (v**2) * np.log((r_bp - h + y) / (r_bp - h))
        res = evaluate_jet(v, y, u, p, f)
        print(f"v={v:4.1f} m/s -> evap={res['evap_ceiling_mw']:.2f} MW, boil={res['boiling_ceiling_mw']:.2f} MW, "
              f"binding={res['binding_mode']} ({res['binding_ceiling_mw']:.2f} MW), Tsurf10={res['t_surf_at_10mw_c']:.1f} C")


if __name__ == "__main__":
    main()
