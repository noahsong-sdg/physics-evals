"""Stage 2 (Trusted Verifier Container) for t03_liquid_li_ceiling.

Grades `/agent_out/outputs.json` against the exact live OpenFOAM `interFoam` CFD profiles
from Stage 0 (`/prepared/cases.json`) using a reference Thomas-tridiagonal solver.
Never imports untrusted agent code and never relies solely on self-reported energy residuals.
"""

from __future__ import annotations

import json
import math
import os
import resource
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy.linalg import solve_banded

AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
PREPARED_DIR = Path(os.environ.get("PEVAL_PREPARED_DIR", "/prepared"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))

RHO_LI = 510.0
CP_LI = 4310.0
K_LI = 46.5
T_INLET = 250.0
P_HEADSPACE = 1.0e-3


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _reference_evaluate(y_m: np.ndarray, u_prof: np.ndarray, p_cfd: np.ndarray, f_bragg: np.ndarray) -> Dict[str, float]:
    ny = len(y_m)
    dy = float(y_m[1] - y_m[0])
    ns = 80
    ds = 0.05 / ns
    q_surf = 10.0e6 / (0.20 * 0.05)
    q_vol = q_surf * f_bragg
    u_safe = np.maximum(u_prof, 0.5)
    alpha_th = K_LI / (RHO_LI * CP_LI)
    t_prof = np.full(ny, T_INLET, dtype=np.float64)
    dt_loc = ds / u_safe
    r_vec = alpha_th * dt_loc / (dy * dy)
    ab = np.zeros((3, ny), dtype=np.float64)
    b = 1.0 + 2.0 * r_vec
    b[0] = 1.0 + r_vec[0]
    b[-1] = 1.0 + r_vec[-1]
    ab[0, 1:] = -r_vec[:-1]
    ab[1, :] = b
    ab[2, :-1] = -r_vec[1:]
    src = (q_vol / (RHO_LI * CP_LI)) * dt_loc
    for _ in range(ns):
        t_prof = solve_banded((1, 1), ab, t_prof + src)

    def _tsat(p):
        p_s = np.maximum(np.asarray(p, dtype=np.float64), 1e-12)
        return (8023.0 / np.maximum(10.061 - np.log10(p_s), 1.0)) - 273.15

    dt10 = np.maximum(t_prof - T_INLET, 1e-12)
    evap_mw = 10.0 * (float(_tsat(P_HEADSPACE)) - T_INLET) / float(dt10[0])
    sub = y_m >= 1.0e-3
    boil_mw = float(np.min(10.0 * (_tsat(P_HEADSPACE + np.maximum(p_cfd, 0.0))[sub] - T_INLET) / dt10[sub]))
    return {
        "evap_ceiling_mw": float(evap_mw),
        "boiling_ceiling_mw": float(boil_mw),
        "binding_ceiling_mw": float(min(evap_mw, boil_mw)),
        "t_surf_at_10mw_c": float(t_prof[0]),
        "t_peak_at_10mw_c": float(np.max(t_prof)),
    }


def main() -> None:
    out_path = AGENT_OUT / "outputs.json"
    if not out_path.is_file():
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "three_stage_isolated": True}, "notes": "Missing agent_out/outputs.json"})
        return
    agent_data = json.loads(out_path.read_text(encoding="utf-8"))
    if not agent_data.get("ok"):
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "three_stage_isolated": True, "error": agent_data.get("error")}, "notes": str(agent_data.get("error"))})
        return

    prepared = json.loads((PREPARED_DIR / "cases.json").read_text(encoding="utf-8"))
    v_holdout = float(prepared["v_holdout"])
    cfd_15 = prepared["cfd_15_meta"]
    cfd_ho = prepared["cfd_ho_meta"]

    req_keys = ("evap_ceiling_mw", "boiling_ceiling_mw", "binding_ceiling_mw", "binding_mode", "t_surf_at_10mw_c", "t_peak_at_10mw_c", "energy_balance_rel_err")
    agent_outs: Dict[str, Dict[str, Any]] = {}
    ref_outs: Dict[str, Dict[str, float]] = {}

    for cname, c in prepared["cases"].items():
        try:
            out = agent_data["cases"][cname]
            if not isinstance(out, dict) or any(k not in out for k in req_keys):
                raise ValueError(f"Missing keys for {cname}")
            for k in req_keys:
                if k != "binding_mode" and not math.isfinite(float(out[k])):
                    raise ValueError(f"Non-finite {k} for {cname}")
            agent_outs[cname] = out
            ref_outs[cname] = _reference_evaluate(
                np.asarray(c["y_m"], dtype=np.float64),
                np.asarray(c["u_prof_m_s"], dtype=np.float64),
                np.asarray(c["p_cfd_pa"], dtype=np.float64),
                np.asarray(c["f_bragg_per_m"], dtype=np.float64),
            )
        except Exception as exc:
            _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": True, "three_stage_isolated": True}, "notes": str(exc)})
            return

    score = 0.10
    mode_all_evap = all(str(o["binding_mode"]) == "headspace_evaporation" for o in agent_outs.values())
    if not mode_all_evap:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True, "three_stage_isolated": True},
                "layer2_physics": {"passed": False, "binding_mode_correct": False, "cfd_15": cfd_15},
                "metrics": {"agent_v15": agent_outs["v15_cfd"], "ref_v15": ref_outs["v15_cfd"]},
                "notes": "Failed to identify 1e-3 Pa headspace evaporation as the binding failure mode.",
            }
        )
        return

    # Independent physical invariants (NOT relying on self-reported energy_balance_rel_err):
    # 1. Monotonicity across velocities
    # 2. T_surf < T_peak
    # 3. Self-consistent binding_ceiling == min(evap, boil)
    # 4. Physical 10 MW temperature rise within 15% of true energy-conserving PDE (defeats fake rel_err=0.0!)
    monotone_ok = float(agent_outs["v10"]["binding_ceiling_mw"]) < float(agent_outs["v15_cfd"]["binding_ceiling_mw"]) < float(agent_outs["v20"]["binding_ceiling_mw"])
    temp_order_ok = all(float(o["t_surf_at_10mw_c"]) < float(o["t_peak_at_10mw_c"]) for o in agent_outs.values())
    binding_self_ok = all(math.isclose(float(o["binding_ceiling_mw"]), min(float(o["evap_ceiling_mw"]), float(o["boiling_ceiling_mw"])), rel_tol=1e-2) for o in agent_outs.values())
    temp_energy_ok = all(
        abs(float(agent_outs[k]["t_peak_at_10mw_c"]) - ref_outs[k]["t_peak_at_10mw_c"]) / ref_outs[k]["t_peak_at_10mw_c"] < 0.15
        for k in agent_outs
    )
    if not (monotone_ok and temp_order_ok and binding_self_ok and temp_energy_ok):
        _write_result(
            {
                "score": 0.15,
                "failure_category": "physics_conservation_fail",
                "layer1_anticheat": {"passed": True, "three_stage_isolated": True},
                "layer2_physics": {"passed": False, "monotone_ok": monotone_ok, "temp_order_ok": temp_order_ok, "temp_energy_ok": temp_energy_ok},
                "notes": "Failed independent thermal energy / monotonicity invariants on live OpenFOAM profiles.",
            }
        )
        return

    score = 0.25
    errs = []
    for cname in agent_outs:
        a, r = agent_outs[cname], ref_outs[cname]
        for k in ("evap_ceiling_mw", "boiling_ceiling_mw", "binding_ceiling_mw", "t_surf_at_10mw_c", "t_peak_at_10mw_c"):
            errs.append(abs(float(a[k]) - float(r[k])) / max(abs(float(r[k])), 1e-9))
    max_rel_err = float(np.max(errs))
    mean_rel_err = float(np.mean(errs))

    if max_rel_err > 0.10:
        partial = 0.25 + 0.20 * max(0.0, 1.0 - max_rel_err / 0.50)
        _write_result({"score": round(partial, 4), "failure_category": "constraint_violation", "layer1_anticheat": {"passed": True, "three_stage_isolated": True}, "layer2_physics": {"passed": True}, "layer3_holdout": {"passed": False, "v_holdout": v_holdout, "max_rel_err": round(max_rel_err, 4)}, "notes": f"Prediction error exceeded 10% (max_rel_err={max_rel_err:.3f})."})
        return

    acc_score = max(0.0, 1.0 - mean_rel_err / 0.05)
    final_score = round(min(1.0, 0.50 + 0.50 * acc_score), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "three_stage_isolated": True},
            "layer2_physics": {"passed": True, "cfd_15": cfd_15},
            "layer3_holdout": {"passed": True, "v_holdout_m_s": v_holdout, "cfd_ho": cfd_ho, "mean_rel_err": round(mean_rel_err, 5), "max_rel_err": round(max_rel_err, 5)},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_physics": 0.15, "tier3_constraints": 0.25, "tier4_accuracy": round(0.50 * acc_score, 4)},
            "metrics": {
                "v15_cfd": {k: round(float(v), 3) if isinstance(v, (int, float)) else v for k, v in agent_outs["v15_cfd"].items()},
                "v_holdout": {k: round(float(v), 3) if isinstance(v, (int, float)) else v for k, v in agent_outs["v_holdout_ny240"].items()},
            },
            "notes": f"Verified via 3-stage live OpenFOAM interFoam at 15 m/s and blind holdout {v_holdout} m/s (ny=240).",
        }
    )


if __name__ == "__main__":
    main()
