"""Untrusted Stage 1 runner for t15_mirror_plasma_closure."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def _build_cases(seed: int) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    return [
        # Fixed canonical regimes
        {"name": "baseline_gdt", "p_nbi_mw": 35.0, "e_beam_kev": 100.0, "n_e_m3": 1.1e20, "eta_end_energy": 6.5, "loss_ratio": 0.55},
        {"name": "ti_gt_te_low_eb", "p_nbi_mw": 25.0, "e_beam_kev": 25.0, "n_e_m3": 1.2e20, "eta_end_energy": 6.5, "loss_ratio": 0.55},
        {"name": "ti_gt_te_high_eta", "p_nbi_mw": 35.0, "e_beam_kev": 35.0, "n_e_m3": 1.4e20, "eta_end_energy": 8.0, "loss_ratio": 0.55},
        {"name": "infeasible_high_p", "p_nbi_mw": 150.0, "e_beam_kev": 100.0, "n_e_m3": 1.1e20, "eta_end_energy": 6.5, "loss_ratio": 0.55},
        {"name": "infeasible_low_ne", "p_nbi_mw": 50.0, "e_beam_kev": 100.0, "n_e_m3": 3.0e19, "eta_end_energy": 6.5, "loss_ratio": 0.55},
        # Seed-randomized blind holdouts
        {
            "name": "ho_feas_1",
            "p_nbi_mw": round(float(rng.uniform(30.0, 55.0)), 2),
            "e_beam_kev": round(float(rng.uniform(70.0, 120.0)), 1),
            "n_e_m3": float(round(rng.uniform(1.0e20, 1.5e20), -18)),
            "eta_end_energy": round(float(rng.uniform(5.5, 7.5)), 2),
            "loss_ratio": round(float(rng.uniform(0.45, 0.70)), 2),
        },
        {
            "name": "ho_feas_ti_gt_te",
            "p_nbi_mw": round(float(rng.uniform(18.0, 32.0)), 2),
            "e_beam_kev": round(float(rng.uniform(20.0, 32.0)), 1),
            "n_e_m3": float(round(rng.uniform(1.1e20, 1.6e20), -18)),
            "eta_end_energy": round(float(rng.uniform(6.0, 8.0)), 2),
            "loss_ratio": round(float(rng.uniform(0.45, 0.65)), 2),
        },
        {
            "name": "ho_infeas",
            "p_nbi_mw": round(float(rng.uniform(110.0, 160.0)), 2),
            "e_beam_kev": round(float(rng.uniform(90.0, 130.0)), 1),
            "n_e_m3": float(round(rng.uniform(4.0e19, 7.0e19), -18)),
            "eta_end_energy": 6.5,
            "loss_ratio": 0.55,
        },
    ]


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {"ok": False, "error": ""}
    try:
        sys.path.insert(0, os.environ.get("PEVAL_INPUTS_DIR", "/inputs"))
        mod_path = SUBMISSION_DIR / "mirror_closure.py"
        spec = importlib.util.spec_from_file_location("sub_mirror", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load mirror_closure.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "solve_mirror_closure") or not callable(mod.solve_mirror_closure):
            raise AttributeError("Missing solve_mirror_closure")

        results = {}
        for c in _build_cases(HIDDEN_SEED):
            kw = {k: v for k, v in c.items() if k != "name"}
            results[c["name"]] = mod.solve_mirror_closure(**kw)
        out["results"] = results
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
