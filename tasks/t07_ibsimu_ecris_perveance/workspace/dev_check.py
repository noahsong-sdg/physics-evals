"""Fast schema-only dev check for t07_ibsimu_ecris_perveance (no analytical Child-Langmuir shortcut)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BOUNDS = {
    "current_ma": (10.0, 65.0),
    "v_puller_v": (-8000.0, -500.0),
    "v_suppressor_v": (-8000.0, -1500.0),
}


def main() -> int:
    cfg = json.loads(Path("optics_config.json").read_text(encoding="utf-8"))
    errs = [f"{k}={cfg.get(k)} outside [{lo}, {hi}]" for k, (lo, hi) in BOUNDS.items() if k not in cfg or not (lo <= float(cfg[k]) <= hi)]
    if errs:
        print("SCHEMA ERRORS:", "; ".join(errs), file=sys.stderr)
        return 1
    print("Schema bounds: OK ->", cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
