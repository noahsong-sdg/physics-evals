"""Untrusted Container 1 runner for t03_liquid_li_ceiling.

Runs `/submission/li_ceiling_model.py` with ZERO access to `/verifier` or `/output/result.json`.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
INPUTS_DIR = Path(os.environ.get("PEVAL_INPUTS_DIR", "/inputs"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

RHO_LI = 510.0
R_BP = 0.25
H_JET = 0.025


def _analytic_prof(y_m: np.ndarray, v_jet: float):
    # Turbulent power-law velocity profile near backplate wall + exact centrifugal pressure
    u = v_jet * np.clip(1.0 - 0.15 * (y_m / H_JET) ** 4, 0.5, 1.0)
    p = RHO_LI * (v_jet**2) * np.log((R_BP - H_JET + y_m) / (R_BP - H_JET))
    return u, p


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out = {"ok": False, "error": "", "cases": {}}
    try:
        mod_path = SUBMISSION_DIR / "li_ceiling_model.py"
        spec = importlib.util.spec_from_file_location("sub_li_model", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load li_ceiling_model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "evaluate_jet") or not callable(mod.evaluate_jet):
            raise AttributeError("li_ceiling_model.py must define callable evaluate_jet(...)")

        b120 = json.loads((INPUTS_DIR / "bragg_ny120.json").read_text(encoding="utf-8"))
        b240 = json.loads((INPUTS_DIR / "bragg_ny240.json").read_text(encoding="utf-8"))
        y120 = np.asarray(b120["y_m"], dtype=np.float64)
        f120 = np.asarray(b120["f_bragg_per_m"], dtype=np.float64)
        y240 = np.asarray(b240["y_m"], dtype=np.float64)
        f240 = np.asarray(b240["f_bragg_per_m"], dtype=np.float64)

        rng = np.random.default_rng(HIDDEN_SEED)
        v_holdout = round(float(rng.choice([12.0, 13.5, 16.5, 17.5, 18.5])), 1)

        for cname, v, yg, fg in [
            ("v10", 10.0, y120, f120),
            ("v15_cfd", 15.0, y120, f120),
            ("v20", 20.0, y120, f120),
            ("v_holdout_ny240", v_holdout, y240, f240),
        ]:
            ug, pg = _analytic_prof(yg, v)
            out["cases"][cname] = mod.evaluate_jet(v, yg.copy(), ug.copy(), pg.copy(), fg.copy(), 250.0, 1.0e-3, 0.20, 0.05)
        out["v_holdout"] = v_holdout
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
