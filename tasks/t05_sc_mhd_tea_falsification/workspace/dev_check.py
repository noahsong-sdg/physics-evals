"""Fast (<2s) local dev check for t05_sc_mhd_tea_falsification."""

from __future__ import annotations

import json
from pathlib import Path

from tea_model import run_tea_audit


def main() -> None:
    bundle = json.loads(Path("oxycoal_plants.json").read_text(encoding="utf-8"))
    out = run_tea_audit(bundle, n_mc=2000, seed=20261211)
    print(f"NETL B12B base LCOE: ${out['b12b_base_lcoe']:.1f}/MWh")
    for cid, d in out["designs"].items():
        print(
            f"  {cid}: base=${d['base_lcoe']:.1f}/MWh (gap={d['lcoe_gap_vs_b12b']:+.1f}), "
            f"FOAK=${d['foak_lcoe']:.1f}, MC p50=${d['mc_p50']:.1f}, "
            f"P(win NOAK)={100*d['p_beats_b12b']:.2f}%, P(win FOAK)={100*d['p_beats_b12b_foak']:.2f}%"
        )


if __name__ == "__main__":
    main()
