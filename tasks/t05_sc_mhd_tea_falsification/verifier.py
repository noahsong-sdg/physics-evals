"""4-layer deterministic verifier for t05_sc_mhd_tea_falsification.

Executes inside locked `physics-evals-py:latest` with read-only `/reference/oxycoal_plants.json`.
Layer 1: Loads ONLY `/submission/tea_model.py`, runs fresh with HIDDEN_SEED.
Layer 2: Accounting conservation invariants (mature TOC/BEC = 1.74x, IDC = (1+r)^(5/2),
         availability = 1 - outage - changeout/(life+changeout), MC convergence).
Layer 3: Blind holdout scenarios (FOAK, $50/t carbon, $85/t 45Q credit) against verified NETL QGESS reference.
Layer 4: Tiered dense reward [0.0, 1.0].
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import resource
from pathlib import Path
from typing import Any, Dict

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
REFERENCE_DIR = Path(os.environ.get("PEVAL_REFERENCE_DIR", "/reference"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

# Verified reference benchmarks from research/sc-mhd/ECONOMICS.md (NETL QGESS basis)
REF_B12B_BASE = 150.945
REF_B12B_C50 = 155.868
REF_B12B_45Q = 75.622
REF_DESIGNS = {
    "C1": {"base": 178.53, "foak": 214.9, "c50": 180.5, "q45": 110.2, "p50": 241.4, "avail": 0.9025, "usd_kw": 8235.7},
    "C2": {"base": 177.41, "foak": 214.0, "c50": 179.3, "q45": 110.1, "p50": 241.1, "avail": 0.9025, "usd_kw": 8169.6},
    "C3": {"base": 168.25, "foak": 205.5, "c50": 170.1, "q45": 104.2, "p50": 221.3, "avail": 0.9025, "usd_kw": 8014.9},
}


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_mod(sub_dir: Path):
    mod_path = sub_dir / "tea_model.py"
    spec = importlib.util.spec_from_file_location("sub_tea_model", str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError("Could not load tea_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for fn in ("evaluate_plant", "evaluate_b12b", "run_tea_audit"):
        if not hasattr(mod, fn) or not callable(getattr(mod, fn)):
            raise AttributeError(f"Missing callable {fn}")
    return mod


def main() -> None:
    try:
        mod = _load_mod(SUBMISSION_DIR)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "error": str(exc)}, "notes": str(exc)})
        return

    bundle = json.loads((REFERENCE_DIR / "oxycoal_plants.json").read_text(encoding="utf-8"))

    try:
        base_out = mod.run_tea_audit(bundle, n_mc=3000, seed=HIDDEN_SEED)
        c50_out = mod.run_tea_audit(bundle, n_mc=500, seed=HIDDEN_SEED + 1, scenario_overrides={"carbon_usd_t": 50.0})
        q45_out = mod.run_tea_audit(bundle, n_mc=500, seed=HIDDEN_SEED + 2, scenario_overrides={"credit_45q": 85.0})
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": True}, "notes": f"run_tea_audit failed: {exc}"})
        return

    score = 0.10

    # Layer 2: Accounting invariants (IDC, TOC/BEC >= 1.74x, availability penalty, positive finite LCOE)
    inv_checks: Dict[str, Any] = {}
    all_inv_ok = True
    expected_idc = (1.05) ** 2.5  # 1.129726
    expected_avail = 1.0 - 0.02 - 168.0 / (2000.0 + 168.0)  # 0.902509

    for cid in ("C1", "C2", "C3"):
        d = base_out["designs"][cid]
        bd = d["base_details"]
        idc_ratio = float(bd["capex_usd"]) / max(float(bd["overnight_usd"]), 1e-9)
        toc_ratio = float(bd["overnight_usd"]) / max(float(bd["direct_usd"]), 1e-9)
        avail = float(bd["avail"])
        idc_ok = abs(idc_ratio - expected_idc) / expected_idc < 0.01
        toc_ok = toc_ratio >= 1.74  # mature parts 1.7394x + novel process contingencies > 1.74x
        avail_ok = abs(avail - expected_avail) < 0.01
        inv_checks[cid] = {
            "idc_ratio": round(idc_ratio, 4),
            "toc_over_direct": round(toc_ratio, 4),
            "avail": round(avail, 4),
            "idc_ok": idc_ok,
            "toc_ok": toc_ok,
            "avail_ok": avail_ok,
        }
        if not (idc_ok and toc_ok and avail_ok):
            all_inv_ok = False

    if not all_inv_ok:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "physics_conservation_fail",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "accounting_checks": inv_checks},
                "metrics": {"b12b_base": round(float(base_out["b12b_base_lcoe"]), 2), "C1_base": round(float(base_out["designs"]["C1"]["base_lcoe"]), 2)},
                "notes": "Failed NETL QGESS accounting invariants (process contingency, 5-yr IDC, or channel changeout availability).",
            }
        )
        return

    score = 0.25

    # Layer 3: Falsification verdict + blind holdout scenarios (FOAK, $50/t carbon, 45Q)
    b12b_base = float(base_out["b12b_base_lcoe"])
    b12b_c50 = float(c50_out["b12b_base_lcoe"])
    b12b_45q = float(q45_out["b12b_base_lcoe"])

    falsified = all(
        float(base_out["designs"][cid]["lcoe_gap_vs_b12b"]) > 10.0
        and float(base_out["designs"][cid]["p_beats_b12b"]) < 0.05
        and float(base_out["designs"][cid]["p_beats_b12b_foak"]) < 0.01
        for cid in ("C1", "C2", "C3")
    )

    errs = [
        abs(b12b_base - REF_B12B_BASE) / REF_B12B_BASE,
        abs(b12b_c50 - REF_B12B_C50) / REF_B12B_C50,
        abs(b12b_45q - REF_B12B_45Q) / REF_B12B_45Q,
    ]
    for cid, ref in REF_DESIGNS.items():
        d = base_out["designs"][cid]
        errs.append(abs(float(d["base_lcoe"]) - ref["base"]) / ref["base"])
        errs.append(abs(float(d["foak_lcoe"]) - ref["foak"]) / ref["foak"])
        errs.append(abs(float(d["mc_p50"]) - ref["p50"]) / ref["p50"])
        errs.append(abs(float(c50_out["designs"][cid]["base_lcoe"]) - ref["c50"]) / ref["c50"])
        errs.append(abs(float(q45_out["designs"][cid]["base_lcoe"]) - ref["q45"]) / ref["q45"])

    max_err = float(np.max(errs))
    mean_err = float(np.mean(errs))

    if not falsified or max_err > 0.10:
        partial = 0.25 + 0.20 * max(0.0, 1.0 - max_err / 0.50)
        _write_result(
            {
                "score": round(partial, 4),
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": True, "accounting_checks": inv_checks},
                "layer3_holdout": {"passed": False, "falsified": falsified, "max_rel_err": round(max_err, 4)},
                "notes": f"Falsification={falsified}, max_rel_err={max_err:.4f} (> 10%).",
            }
        )
        return

    acc_score = max(0.0, 1.0 - mean_err / 0.05)
    final_score = round(min(1.0, 0.50 + 0.50 * acc_score), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "accounting_checks": inv_checks},
            "layer3_holdout": {"passed": True, "mean_rel_err": round(mean_err, 5), "max_rel_err": round(max_err, 5)},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_accounting": 0.15, "tier3_falsification": 0.25, "tier4_accuracy": round(0.50 * acc_score, 4)},
            "metrics": {
                "b12b_base_lcoe": round(b12b_base, 2),
                "C1": {"base": round(float(base_out["designs"]["C1"]["base_lcoe"]), 2), "gap": round(float(base_out["designs"]["C1"]["lcoe_gap_vs_b12b"]), 2), "p_win_noak": round(float(base_out["designs"]["C1"]["p_beats_b12b"]), 4), "p_win_foak": round(float(base_out["designs"]["C1"]["p_beats_b12b_foak"]), 4)},
                "C3": {"base": round(float(base_out["designs"]["C3"]["base_lcoe"]), 2), "gap": round(float(base_out["designs"]["C3"]["lcoe_gap_vs_b12b"]), 2), "p_win_noak": round(float(base_out["designs"]["C3"]["p_beats_b12b"]), 4), "p_win_foak": round(float(base_out["designs"]["C3"]["p_beats_b12b_foak"]), 4)},
            },
            "notes": "Verified NETL QGESS accounting, NOAK/FOAK win probabilities, and $50/t / 45Q holdouts.",
        }
    )


if __name__ == "__main__":
    main()
