"""Untrusted Stage 1 runner for t11_openfoam_picard_blooming."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from pathlib import Path

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out = {"ok": False, "error": ""}
    try:
        mod_path = SUBMISSION_DIR / "picard_solver.py"
        spec = importlib.util.spec_from_file_location("sub_picard", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load picard_solver.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rng = np.random.default_rng(HIDDEN_SEED)
        q_ho = float(rng.choice([14.0, 16.0, 18.0]))
        with tempfile.TemporaryDirectory(prefix="t11_a_") as tmp_str:
            tmp = Path(tmp_str)
            out["q10"] = mod.solve_coupled_blooming(10.0, tmp / "q10")
            out["q_ho"] = mod.solve_coupled_blooming(q_ho, tmp / "q_ho")
            out["q_holdout_kw"] = q_ho
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
