"""Untrusted Container 1 runner for t05_sc_mhd_tea_falsification.

Runs `/submission/tea_model.py` with ZERO access to `/verifier` or `/output/result.json`.
Writes pure JSON outputs (`outputs.json`) to `/agent_out`.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
INPUTS_DIR = Path(os.environ.get("PEVAL_INPUTS_DIR", "/inputs"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out = {"ok": False, "error": ""}
    try:
        mod_path = SUBMISSION_DIR / "tea_model.py"
        spec = importlib.util.spec_from_file_location("sub_tea_model", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load tea_model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for fn in ("evaluate_plant", "evaluate_b12b", "run_tea_audit"):
            if not hasattr(mod, fn) or not callable(getattr(mod, fn)):
                raise AttributeError(f"Missing callable {fn}")

        bundle = json.loads((INPUTS_DIR / "oxycoal_plants.json").read_text(encoding="utf-8"))
        out["base_out"] = mod.run_tea_audit(bundle, n_mc=3000, seed=HIDDEN_SEED)
        out["c50_out"] = mod.run_tea_audit(bundle, n_mc=500, seed=HIDDEN_SEED + 1, scenario_overrides={"carbon_usd_t": 50.0})
        out["q45_out"] = mod.run_tea_audit(bundle, n_mc=500, seed=HIDDEN_SEED + 2, scenario_overrides={"credit_45q": 85.0})
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
