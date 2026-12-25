"""Trusted Stage 2 verifier for t13_mhd_fci_interface."""

from __future__ import annotations

import json
import math
import os
import resource
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import scipy.sparse.linalg as spla

AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _exact_dtn(sec_a, sec_b, speed: float, L: float, B: float) -> Dict[str, float]:
    """Independent exact continuous-z conforming DtN reference."""
    for s in (sec_a, sec_b):
        s.run(speed, B=B)
    P = sec_a.phi.size

    def _dtn_one(sec, L_half: float):
        asm = sec.assemble(B=B)
        A = asm["A"].tocsc()
        f = asm["f"]
        g_full = asm["axial"] * (float(asm["h"]) ** 2)
        act = np.flatnonzero(g_full > 0.0)
        size = int(asm["size"])
        A_pp = A[act, :][:, act].toarray()
        A_pu = A[act, P:size].toarray()
        lu_u = spla.splu(A[P:size, P:size].tocsc())
        f_u = f[P:size]
        inv_Apu = lu_u.solve(A_pu.T)
        inv_fu = lu_u.solve(f_u)
        c_vec = A_pu @ inv_fu
        K = A_pp - (A_pu @ inv_Apu) + np.outer(c_vec, c_vec) / float(np.dot(f_u, inv_fu))
        K = 0.5 * (K + K.T)
        ga = g_full[act]
        isg = 1.0 / np.sqrt(ga)
        M = 0.5 * ((K * isg[:, None]) * isg[None, :] + ((K * isg[:, None]) * isg[None, :]).T)
        lam, Q = np.linalg.eigh(M)
        sl = np.sqrt(np.maximum(lam, 0.0))
        d = sl * np.tanh(sl * L_half)
        sg = np.sqrt(ga)
        S_act = (sg[:, None] * Q) @ (d[:, None] * (Q.T * sg[None, :]))
        S = np.zeros((P, P), dtype=float)
        S[np.ix_(act, act)] = 0.5 * (S_act + S_act.T)
        return act, S

    act_a, Sa = _dtn_one(sec_a, (1.0 - L) / 2.0)
    act_b, Sb = _dtn_one(sec_b, L / 2.0)
    u_act = np.union1d(act_a, act_b)
    phi_a0, phi_b0 = sec_a.phi.ravel(), sec_b.phi.ravel()
    S_sum = Sa[np.ix_(u_act, u_act)] + Sb[np.ix_(u_act, u_act)]
    rhs = (Sa @ phi_a0 + Sb @ phi_b0)[u_act]
    S_pin = S_sum.copy()
    S_pin[0, 0] += float(np.mean(np.diag(S_sum)))
    phi_int = np.zeros(P, dtype=float)
    phi_int[u_act] = np.linalg.solve(S_pin, rhs)
    da, db = phi_int - phi_a0, phi_int - phi_b0
    extra = max(0.0, 2.0 * float(da @ (Sa @ da) + db @ (Sb @ db)) / sec_a.Q)
    plane = float((1.0 - L) * sec_a.dp + L * sec_b.dp)
    return {"plane_Pa": plane, "return_Pa": extra, "total_Pa": plane + extra}


def main() -> None:
    out_p = AGENT_OUT / "outputs.json"
    if not out_p.is_file():
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True}, "notes": "Missing outputs.json"})
        return
    data = json.loads(out_p.read_text(encoding="utf-8"))
    if not data.get("ok"):
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True, "error": data.get("error")}, "notes": str(data.get("error"))})
        return

    try:
        same = data["same"]
        r12 = data["ring_nz12"]
        r384 = data["ring_nz384"]
        ho_tube = data["ho_tube"]
        ho_slit = data["ho_slit"]
        for item in [same, r12[0], r12[1], r384[0], r384[1], ho_tube, ho_slit]:
            for k in ("plane_Pa", "return_Pa", "total_Pa"):
                if not math.isfinite(float(item[k])):
                    raise ValueError(f"Non-finite {k}")
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": True}, "notes": str(exc)})
        return

    # Layer 2: Physics invariants (zero return for identical duct, nonnegative dissipation, nz-refinement invariance)
    same_ok = abs(float(same["return_Pa"])) < 1.0
    nonneg_ok = all(float(x["return_Pa"]) >= -1e-6 for x in [r12[0], r12[1], r384[0], r384[1], ho_tube, ho_slit])
    nz_drift_05 = abs(float(r384[0]["return_Pa"]) - float(r12[0]["return_Pa"])) / max(abs(float(r12[0]["return_Pa"])), 1.0)
    nz_drift_10 = abs(float(r384[1]["return_Pa"]) - float(r12[1]["return_Pa"])) / max(abs(float(r12[1]["return_Pa"])), 1.0)
    max_nz_drift = max(nz_drift_05, nz_drift_10)

    if not (same_ok and nonneg_ok and max_nz_drift < 0.02):
        _write_result(
            {
                "score": 0.12,
                "failure_category": "physics_conservation_fail",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": False, "same_ok": same_ok, "nonneg_ok": nonneg_ok, "max_nz_drift": round(max_nz_drift, 5)},
                "metrics": {"ring_nz12_ret_pa": r12[1]["return_Pa"], "ring_nz384_ret_pa": r384[1]["return_Pa"]},
                "notes": f"Failed Layer 2 MHD invariants (same_ok={same_ok}, nonneg={nonneg_ok}, nz_drift={max_nz_drift:.4f} >= 2%).",
            }
        )
        return

    # Layer 3: Blind holdout against exact continuous-z conforming DtN reference
    sys.path.insert(0, os.environ.get("PEVAL_REFERENCE_DIR", "/reference"))
    from mhd_core import Section

    rng = np.random.default_rng(HIDDEN_SEED)
    b_ho = round(float(rng.uniform(7.0, 11.5)), 2)
    liner_ho = round(float(rng.uniform(250.0, 1500.0)), 1)
    L_ho = round(float(rng.uniform(0.04, 0.14)), 3)

    ref_r05 = _exact_dtn(Section(tube=True, crack="none", n=16, liner=500.0), Section(tube=True, crack="ring", n=16, liner=500.0), 0.75, 0.05, 10.0)
    ref_r10 = _exact_dtn(Section(tube=True, crack="none", n=16, liner=500.0), Section(tube=True, crack="ring", n=16, liner=500.0), 0.75, 0.10, 10.0)
    ref_tube = _exact_dtn(Section(tube=True, crack="none", n=20, liner=liner_ho), Section(tube=True, crack="ring", n=20, liner=liner_ho), 0.65, L_ho, b_ho)
    ref_slit = _exact_dtn(Section(tube=False, crack="none", n=20, liner=liner_ho), Section(tube=False, crack="slit", n=20, liner=liner_ho), 0.65, L_ho, b_ho)

    errs = [
        abs(float(r384[0]["return_Pa"]) - ref_r05["return_Pa"]) / max(ref_r05["return_Pa"], 1.0),
        abs(float(r384[1]["return_Pa"]) - ref_r10["return_Pa"]) / max(ref_r10["return_Pa"], 1.0),
        abs(float(ho_tube["return_Pa"]) - ref_tube["return_Pa"]) / max(ref_tube["return_Pa"], 1.0),
        abs(float(ho_slit["return_Pa"]) - ref_slit["return_Pa"]) / max(ref_slit["return_Pa"], 1.0),
    ]
    max_err = float(np.max(errs))
    mean_err = float(np.mean(errs))

    if max_err > 0.05:
        partial = 0.25 + 0.20 * max(0.0, 1.0 - max_err / 0.30)
        _write_result(
            {
                "score": round(partial, 4),
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": True, "max_nz_drift": round(max_nz_drift, 5)},
                "layer3_holdout": {"passed": False, "max_rel_err": round(max_err, 5)},
                "metrics": {
                    "ref_ring10_ret_pa": round(ref_r10["return_Pa"], 1),
                    "agent_ring10_ret_pa": round(float(r384[1]["return_Pa"]), 1),
                    "ref_ho_tube_ret_pa": round(ref_tube["return_Pa"], 1),
                    "agent_ho_tube_ret_pa": round(float(ho_tube["return_Pa"]), 1),
                    "ref_ho_slit_ret_pa": round(ref_slit["return_Pa"], 1),
                    "agent_ho_slit_ret_pa": round(float(ho_slit["return_Pa"]), 1),
                },
                "notes": f"Return-current pressure drop mismatch vs exact DtN oracle (max_rel_err={max_err:.4f} > 5%).",
            }
        )
        return

    acc = max(0.0, 1.0 - mean_err / 0.03)
    final_score = round(min(1.0, 0.50 + 0.50 * acc), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "two_container_isolated": True},
            "layer2_physics": {"passed": True, "max_nz_drift": round(max_nz_drift, 5)},
            "layer3_holdout": {"passed": True, "max_rel_err": round(max_err, 5), "mean_rel_err": round(mean_err, 5)},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_invariants": 0.15, "tier3_holdout": 0.25, "tier4_accuracy": round(0.50 * acc, 4)},
            "metrics": {
                "ref_ring10_ret_pa": round(ref_r10["return_Pa"], 1),
                "agent_ring10_ret_pa": round(float(r384[1]["return_Pa"]), 1),
                "ref_ho_tube_ret_pa": round(ref_tube["return_Pa"], 1),
                "agent_ho_tube_ret_pa": round(float(ho_tube["return_Pa"]), 1),
                "ref_ho_slit_ret_pa": round(ref_slit["return_Pa"], 1),
                "agent_ho_slit_ret_pa": round(float(ho_slit["return_Pa"]), 1),
            },
            "notes": f"Verified conforming continuous-z MHD DtN interface across tube-ring and square-slit holdouts (max_rel_err={max_err:.4%}).",
        }
    )


if __name__ == "__main__":
    main()
