"""Fast local dev check for t08_openmc_actinide_keff."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    cfg = json.loads(Path("channel_safety_design.json").read_text(encoding="utf-8"))
    form = str(cfg["material_form"])
    t_cm = float(cfg["channel_thickness_cm"])
    li6 = float(cfg["li6_enrichment_at_pct"])
    if form not in ("np237_metal", "npo2_oxide"):
        print(f"ERROR: invalid material_form={form}", file=sys.stderr)
        return 1
    if not (0.5 <= t_cm <= 6.0) or not (7.5 <= li6 <= 95.0):
        print("ERROR: out of bounds", file=sys.stderr)
        return 1
    rho_np = 20.45 if form == "np237_metal" else 11.11 * (237.048 / (237.048 + 32.0))
    areal_kg_m2 = rho_np * t_cm * 10.0  # g/cm3 * cm * 10 = kg/m2
    print(f"form={form}, thickness={t_cm:.2f} cm, Li6={li6:.1f}%, Np-237 areal loading={areal_kg_m2:.1f} kg/m2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
