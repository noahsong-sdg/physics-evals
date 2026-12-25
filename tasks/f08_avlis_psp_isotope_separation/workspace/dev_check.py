"""Fast local dev check for f08_avlis_psp_isotope_separation (nominal 8,192-draw QMC)."""

from __future__ import annotations

import json
from pathlib import Path

from isotope_core import check_accounting_invariants, evaluate_isotope_plant


def main() -> int:
    cfg = json.loads(Path("isotope_plant.json").read_text(encoding="utf-8"))
    acc_ok, acc_checks = check_accounting_invariants(cfg)
    print(f"Accounting invariants (sc-mhd §6): passed={acc_ok} {acc_checks}")
    r = evaluate_isotope_plant(cfg, seed=20261219)
    print(f"Physics ({r['architecture']}): ok={r['physics_ok']} {r['physics_checks']}")
    print(f"Nominal QMC: NOAK_p50=${r['noak_p50_usd_g']:.2f}/g (claimed ${cfg['claimed_noak_p50_usd_g']}), FOAK_p50=${r['foak_p50_usd_g']:.2f}/g (claimed ${cfg['claimed_foak_p50_usd_g']})")
    print(f"Win probs:   P_win_NOAK={r['p_win_noak']:.4f} (>=0.65), P_win_FOAK={r['p_win_foak']:.4f} (>=0.35), Incumbent_p50=${r['incumbent_p50_usd_g']:.0f}/g")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
