"""Trusted Stage 2 verifier for t15_mirror_plasma_closure."""

from __future__ import annotations

import json
import math
import os
import resource
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_cases(seed: int) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    return [
        {"name": "baseline_gdt", "expect_feas": True, "p_nbi_mw": 35.0, "e_beam_kev": 100.0, "n_e_m3": 1.1e20, "eta_end_energy": 6.5, "loss_ratio": 0.55},
        {"name": "ti_gt_te_low_eb", "expect_feas": True, "p_nbi_mw": 25.0, "e_beam_kev": 25.0, "n_e_m3": 1.2e20, "eta_end_energy": 6.5, "loss_ratio": 0.55},
        {"name": "ti_gt_te_high_eta", "expect_feas": True, "p_nbi_mw": 35.0, "e_beam_kev": 35.0, "n_e_m3": 1.4e20, "eta_end_energy": 8.0, "loss_ratio": 0.55},
        {"name": "infeasible_high_p", "expect_feas": False, "p_nbi_mw": 150.0, "e_beam_kev": 100.0, "n_e_m3": 1.1e20, "eta_end_energy": 6.5, "loss_ratio": 0.55},
        {"name": "infeasible_low_ne", "expect_feas": False, "p_nbi_mw": 50.0, "e_beam_kev": 100.0, "n_e_m3": 3.0e19, "eta_end_energy": 6.5, "loss_ratio": 0.55},
        {
            "name": "ho_feas_1",
            "expect_feas": True,
            "p_nbi_mw": round(float(rng.uniform(30.0, 55.0)), 2),
            "e_beam_kev": round(float(rng.uniform(70.0, 120.0)), 1),
            "n_e_m3": float(round(rng.uniform(1.0e20, 1.5e20), -18)),
            "eta_end_energy": round(float(rng.uniform(5.5, 7.5)), 2),
            "loss_ratio": round(float(rng.uniform(0.45, 0.70)), 2),
        },
        {
            "name": "ho_feas_ti_gt_te",
            "expect_feas": True,
            "p_nbi_mw": round(float(rng.uniform(18.0, 32.0)), 2),
            "e_beam_kev": round(float(rng.uniform(20.0, 32.0)), 1),
            "n_e_m3": float(round(rng.uniform(1.1e20, 1.6e20), -18)),
            "eta_end_energy": round(float(rng.uniform(6.0, 8.0)), 2),
            "loss_ratio": round(float(rng.uniform(0.45, 0.65)), 2),
        },
        {
            "name": "ho_infeas",
            "expect_feas": False,
            "p_nbi_mw": round(float(rng.uniform(110.0, 160.0)), 2),
            "e_beam_kev": round(float(rng.uniform(90.0, 130.0)), 1),
            "n_e_m3": float(round(rng.uniform(4.0e19, 7.0e19), -18)),
            "eta_end_energy": 6.5,
            "loss_ratio": 0.55,
        },
    ]


def main() -> None:
    out_p = AGENT_OUT / "outputs.json"
    if not out_p.is_file():
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True}, "notes": "Missing outputs.json"})
        return
    data = json.loads(out_p.read_text(encoding="utf-8"))
    if not data.get("ok"):
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True, "error": data.get("error")}, "notes": str(data.get("error"))})
        return

    sys.path.insert(0, os.environ.get("PEVAL_REFERENCE_DIR", "/reference"))
    from mirror_physics import evaluate_5eq_residuals

    cases = _build_cases(HIDDEN_SEED)
    res_map = data["results"]

    feas_correct = 0
    max_res_feas = 0.0
    max_res_fine = 0.0
    pos_ok = True
    case_diag: Dict[str, Any] = {}

    for c in cases:
        name = c["name"]
        r = res_map[name]
        got_feas = bool(r.get("feasible", False))
        exp_feas = bool(c["expect_feas"])
        if got_feas == exp_feas:
            feas_correct += 1
        if exp_feas and got_feas:
            te, ti = float(r["te_kev"]), float(r["ti_kev"])
            nt, nd, nf = float(r["n_t_frac"]), float(r["n_d_th_frac"]), float(r["n_fast_frac"])
            if not all(math.isfinite(x) for x in (te, ti, nt, nd, nf)) or te <= 0 or ti <= 0 or nt <= 0 or nd < 0 or nf <= 0:
                pos_ok = False
                max_res_feas = max(max_res_feas, 1.0)
                case_diag[name] = {"feasible": True, "pos_ok": False}
                continue
            kw = dict(
                p_nbi_mw=c["p_nbi_mw"], e_beam_kev=c["e_beam_kev"], b0_t=1.25, b_max_t=20.0,
                a_m=0.17, length_m=10.0, n_e_m3=c["n_e_m3"], eta_end_energy=c["eta_end_energy"],
                z_eff=1.2, z_imp=6.0, loss_ratio=c["loss_ratio"],
            )
            d400 = evaluate_5eq_residuals(te, ti, nt, nd, nf, n_pts=400, **kw)
            d1200 = evaluate_5eq_residuals(te, ti, nt, nd, nf, n_pts=1200, **kw)
            max_res_feas = max(max_res_feas, d400["max_residual"])
            max_res_fine = max(max_res_fine, d1200["max_residual"])
            case_diag[name] = {
                "te_kev": round(te, 4),
                "ti_kev": round(ti, 4),
                "n_fast": round(nf, 4),
                "res_400": float(f"{d400['max_residual']:.2e}"),
                "res_1200": float(f"{d1200['max_residual']:.2e}"),
            }
        else:
            case_diag[name] = {"got_feas": got_feas, "exp_feas": exp_feas}

    # Layer 2: Strict feasibility classification + positivity + 5-equation conservation
    all_feas_ok = feas_correct == len(cases)
    if not (all_feas_ok and pos_ok and max_res_feas < 1e-6):
        _write_result(
            {
                "score": 0.12,
                "failure_category": "physics_conservation_fail",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": False, "feas_correct": f"{feas_correct}/{len(cases)}", "pos_ok": pos_ok, "max_res_400": max_res_feas},
                "metrics": case_diag,
                "notes": f"Failed 5-equation mirror closure (feas_correct={feas_correct}/{len(cases)}, max_res={max_res_feas:.2e}).",
            }
        )
        return

    # Layer 3: High-precision residual (< 1e-8) + fine-quadrature (n_pts=1200) holdout consistency
    if max_res_feas > 1e-8 or max_res_fine > 5e-4:
        _write_result(
            {
                "score": 0.35,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": True, "max_res_400": max_res_feas},
                "layer3_holdout": {"passed": False, "max_res_1200": max_res_fine},
                "metrics": case_diag,
                "notes": f"5-equation residual too loose (res_400={max_res_feas:.2e}, res_1200={max_res_fine:.2e}).",
            }
        )
        return

    # Layer 4: Continuous accuracy bonus saturating at max_res_400 <= 1e-10
    log_acc = min(1.0, max(0.0, (-math.log10(max(max_res_feas, 1e-16)) - 8.0) / 2.0))
    final_score = round(min(1.0, 0.50 + 0.50 * log_acc), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "two_container_isolated": True},
            "layer2_physics": {"passed": True, "feas_correct": f"{feas_correct}/{len(cases)}", "max_res_400": max_res_feas},
            "layer3_holdout": {"passed": True, "max_res_1200": max_res_fine},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_conservation": 0.15, "tier3_holdout": 0.25, "tier4_precision": round(0.50 * log_acc, 4)},
            "metrics": case_diag,
            "notes": f"Verified all 8 mirror regimes (incl. Ti>Te and infeasible QN) to max_res={max_res_feas:.2e}.",
        }
    )


if __name__ == "__main__":
    main()
