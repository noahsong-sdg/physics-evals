"""Fast local dev check for t07_ibsimu_ecris_perveance."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

EPS0 = 8.8541878128e-12
QE = 1.602176634e-19
MD_KG = 2.014101778 * 1.66053906660e-27
R_AP = 0.0040
D_GAP = 0.0120


def main() -> int:
    cfg = json.loads(Path("optics_config.json").read_text(encoding="utf-8"))
    i_ma = float(cfg["current_ma"])
    v_pull = float(cfg["v_puller_v"])
    v_supp = float(cfg["v_suppressor_v"])
    v_gap = 30000.0 - v_pull
    j_cl = (4.0 / 9.0) * EPS0 * math.sqrt(2.0 * QE / MD_KG) * (v_gap ** 1.5) / (D_GAP ** 2)
    i_cl_ma = j_cl * math.pi * (R_AP ** 2) * 1e3
    barrier_v = v_pull - v_supp
    print(f"I={i_ma:.1f} mA, I_CL={i_cl_ma:.1f} mA (I/I_CL={i_ma/i_cl_ma:.3f}), electron_barrier={barrier_v:.0f} V (need >= 1000 V)")
    if barrier_v < 1000.0:
        print("ERROR: v_suppressor_v must be <= v_puller_v - 1000 V", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
