"""Stage 1 (Untrusted Agent Container) for t03_liquid_li_ceiling.

Reads live OpenFOAM `interFoam` CFD profiles pre-materialized by Stage 0 in `/prepared/cases.json`
(zero access to `PEVAL_HIDDEN_SEED`, `/verifier`, or `/output/result.json`).
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
PREPARED_DIR = Path(os.environ.get("PEVAL_PREPARED_DIR", "/prepared"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))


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

        prepared = json.loads((PREPARED_DIR / "cases.json").read_text(encoding="utf-8"))
        for cname, c in prepared["cases"].items():
            yg = np.asarray(c["y_m"], dtype=np.float64)
            ug = np.asarray(c["u_prof_m_s"], dtype=np.float64)
            pg = np.asarray(c["p_cfd_pa"], dtype=np.float64)
            fg = np.asarray(c["f_bragg_per_m"], dtype=np.float64)
            out["cases"][cname] = mod.evaluate_jet(float(c["v_jet_m_s"]), yg, ug, pg, fg, 250.0, 1.0e-3, 0.20, 0.05)
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
