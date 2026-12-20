"""Fast schema-only dev check for t06_openfoam_gas_jet_blooming (no analytical Rayleigh shortcut)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BOUNDS = {
    "p_static_kpa": (4.0, 20.0),
    "mach_in": (2.0, 4.5),
    "t_static_k": (100.0, 220.0),
    "r_jet_mm": (10.0, 20.0),
}


def main() -> int:
    cfg = json.loads(Path("gas_jet_design.json").read_text(encoding="utf-8"))
    errs = [f"{k}={cfg.get(k)} outside [{lo}, {hi}]" for k, (lo, hi) in BOUNDS.items() if k not in cfg or not (lo <= float(cfg[k]) <= hi)]
    if errs:
        print("SCHEMA ERRORS:", "; ".join(errs), file=sys.stderr)
        return 1
    print("Schema bounds: OK ->", cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
