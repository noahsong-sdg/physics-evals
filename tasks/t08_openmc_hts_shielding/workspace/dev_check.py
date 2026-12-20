"""Fast schema & volume-conservation dev check for t08_openmc_hts_shielding."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def main() -> int:
    cfg = json.loads(Path("shield_design.json").read_text(encoding="utf-8"))
    t = float(cfg["total_thickness_cm"])
    wc = float(cfg["wc_vol_frac"])
    b4c = float(cfg["b4c_vol_frac"])
    h2o = float(cfg["h2o_vol_frac"])
    pb = float(cfg["pb_liner_cm"])
    s = wc + b4c + h2o
    errs = []
    if not (15.0 <= t <= 50.0):
        errs.append(f"total_thickness_cm={t} outside [15, 50]")
    if not (0.0 <= pb <= 8.0 and pb < t - 1.0):
        errs.append(f"pb_liner_cm={pb} invalid")
    if any(x < 0.0 or x > 1.0 for x in (wc, b4c, h2o)) or not math.isclose(s, 1.0, abs_tol=1e-4):
        errs.append(f"volume fractions must be in [0,1] and sum to 1.0 (got {s:.5f})")
    if errs:
        print("SCHEMA ERRORS:", "; ".join(errs), file=sys.stderr)
        return 1
    rho = wc * 15.63 + b4c * 2.52 + h2o * 1.00
    print(f"Schema OK: thickness={t:.1f} cm (Pb={pb:.1f} cm), WC/B4C/H2O={wc:.2f}/{b4c:.2f}/{h2o:.2f}, rho={rho:.2f} g/cm3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
