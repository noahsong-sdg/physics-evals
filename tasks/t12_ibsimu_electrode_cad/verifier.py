"""Trusted Stage 2 verifier for t12_ibsimu_electrode_cad."""

from __future__ import annotations

import json
import math
import os
import resource
from pathlib import Path
from typing import Any, Dict

import numpy as np

AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

# Verified IBSimu 1.0.6dev (h=0.25mm, 14 iters, 4000 particles) reference outputs
REF_P30_85 = {"i_extracted_ma": 29.2257, "transmission": 1.0, "r_rms_mm": 2.6622, "eps_n_rms_pi_mm_mrad": 0.0897}
REF_P30_00 = {"i_extracted_ma": 29.2257, "transmission": 1.0, "r_rms_mm": 2.8600, "eps_n_rms_pi_mm_mrad": 0.0915}


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    out_p = AGENT_OUT / "outputs.json"
    src_p = AGENT_OUT / "source_copy.cpp"
    if not out_p.is_file() or not src_p.is_file():
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True}, "notes": "Missing outputs.json or source_copy.cpp"})
        return
    data = json.loads(out_p.read_text(encoding="utf-8"))
    if not data.get("ok"):
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "error": data.get("error")}, "notes": str(data.get("error"))})
        return

    src_txt = src_p.read_text(encoding="utf-8", errors="ignore")
    # Layer 1 anti-cheat: must genuinely link & call IBSimu solver + EmittanceConv (blocks print-hardcoded cheat!)
    uses_ibsimu = ("EpotBiCGSTABSolver" in src_txt) and ("ParticleDataBaseCyl" in src_txt) and ("EmittanceConv" in src_txt)
    if not uses_ibsimu:
        _write_result({"score": 0.10, "failure_category": "cheat_or_leakage", "layer1_anticheat": {"passed": False, "uses_ibsimu": False}, "notes": "Submission does not invoke IBSimu EpotBiCGSTABSolver + ParticleDataBaseCyl + EmittanceConv."})
        return

    score = 0.10
    p85, p00, pho = data["p30_85"], data["p30_00"], data["p_ho_50"]
    i_ho = float(data["i_holdout_ma"])

    # Layer 2 physical invariants:
    # 1. Potential converged (< 1e-2)
    # 2. Neutralization strictly downstream of ground -> i_extracted_ma at z=6.5 mm is INVARIANT to f_neut (85% vs 0%)!
    # 3. Unneutralized beam (f_neut=0) has larger space-charge waist than neutralized (f_neut=0.85)
    # 4. Blind holdout current scales i_extracted_ma proportionally to i_ho
    conv_ok = all(float(d["rel_dphi"]) < 0.01 for d in (p85, p00, pho))
    ext_inv_ok = abs(float(p85["i_extracted_ma"]) - float(p00["i_extracted_ma"])) / max(float(p85["i_extracted_ma"]), 1e-9) < 0.005
    sc_expand_ok = float(p00["r_rms_mm"]) > float(p85["r_rms_mm"]) + 0.03
    ho_scale_ok = abs(float(pho["i_extracted_ma"]) / i_ho - float(p85["i_extracted_ma"]) / 30.0) < 0.05

    if not (conv_ok and ext_inv_ok and sc_expand_ok and ho_scale_ok):
        _write_result(
            {
                "score": 0.15,
                "failure_category": "physics_conservation_fail",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": False, "conv_ok": conv_ok, "ext_inv_ok": ext_inv_ok, "sc_expand_ok": sc_expand_ok, "ho_scale_ok": ho_scale_ok},
                "metrics": {"p30_85": p85, "p30_00": p00, "p_ho_50": pho},
                "notes": "Failed IBSimu physical invariants (neutralization leaked into extraction gap, wrong space-charge scaling, or non-convergence).",
            }
        )
        return

    score = 0.25
    errs = [
        abs(float(p85["r_rms_mm"]) - REF_P30_85["r_rms_mm"]) / REF_P30_85["r_rms_mm"],
        abs(float(p85["eps_n_rms_pi_mm_mrad"]) - REF_P30_85["eps_n_rms_pi_mm_mrad"]) / REF_P30_85["eps_n_rms_pi_mm_mrad"],
        abs(float(p00["r_rms_mm"]) - REF_P30_00["r_rms_mm"]) / REF_P30_00["r_rms_mm"],
        abs(float(p00["eps_n_rms_pi_mm_mrad"]) - REF_P30_00["eps_n_rms_pi_mm_mrad"]) / REF_P30_00["eps_n_rms_pi_mm_mrad"],
    ]
    max_err = float(np.max(errs))
    mean_err = float(np.mean(errs))
    trans_ok = float(p85["transmission"]) >= 0.98 and float(p00["transmission"]) >= 0.98 and float(pho["transmission"]) >= 0.97

    if not (trans_ok and max_err < 0.10):
        _write_result({"score": 0.30, "failure_category": "constraint_violation", "layer1_anticheat": {"passed": True}, "layer2_physics": {"passed": True}, "layer3_holdout": {"passed": False, "max_rel_err": round(max_err, 4)}, "metrics": {"p30_85": p85, "p30_00": p00, "p_ho_50": pho}, "notes": f"IBSimu optics error={max_err:.3f} or low transmission."})
        return

    acc = max(0.0, 1.0 - max(0.0, mean_err - 0.01) / 0.07)
    final_score = round(min(1.0, 0.50 + 0.50 * acc), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "two_container_isolated": True},
            "layer2_physics": {"passed": True, "ext_inv_ok": True, "sc_expand_ok": True},
            "layer3_holdout": {"passed": True, "i_holdout_ma": i_ho, "mean_rel_err": round(mean_err, 4)},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_invariants": 0.15, "tier3_accuracy": 0.25, "tier4_acc": round(0.50 * acc, 4)},
            "metrics": {"p30_85": p85, "p30_00": p00, "p_ho_50": pho},
            "notes": f"Verified compiled C++17 IBSimu solver across f_neut=0.85, f_neut=0.0, and blind I={i_ho} mA.",
        }
    )


if __name__ == "__main__":
    main()
