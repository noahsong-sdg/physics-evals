"""Oracle reference solution for t15_mirror_plasma_closure.

Solves the exact 5-equation nonlinear 0D mirror plasma closure via multi-start
Levenberg-Marquardt / hybrid root-finding in unconstrained transformed coordinates
with strict positivity and quasineutrality feasibility verification.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
from scipy.optimize import root

from mirror_physics import evaluate_5eq_residuals


def solve_mirror_closure(
    p_nbi_mw: float = 50.0,
    e_beam_kev: float = 100.0,
    b0_t: float = 1.25,
    b_max_t: float = 20.0,
    a_m: float = 0.17,
    length_m: float = 10.0,
    n_e_m3: float = 1.1e20,
    eta_end_energy: float = 6.5,
    z_eff: float = 1.2,
    z_imp: float = 6.0,
    loss_ratio: float = 0.55,
) -> Dict[str, Any]:
    kw = dict(
        p_nbi_mw=float(p_nbi_mw),
        e_beam_kev=float(e_beam_kev),
        b0_t=float(b0_t),
        b_max_t=float(b_max_t),
        a_m=float(a_m),
        length_m=float(length_m),
        n_e_m3=float(n_e_m3),
        eta_end_energy=float(eta_end_energy),
        z_eff=float(z_eff),
        z_imp=float(z_imp),
        loss_ratio=float(loss_ratio),
    )
    n_imp_frac = max(0.0, (z_eff - 1.0) / (z_imp * (z_imp - 1.0)))
    avail = 1.0 - z_imp * n_imp_frac
    if avail <= 1e-6:
        return {"feasible": False, "infeasibility_reason": "impurity_quasineutrality_violation"}

    def _unpack(u: np.ndarray):
        te = math.exp(float(np.clip(u[0], -8.0, 5.0)))
        ti = math.exp(float(np.clip(u[1], -8.0, 5.0)))
        # Softmax simplex over (n_t, n_d_th, n_fast) summing exactly to avail (enforces positivity + QN)
        logits = np.clip(np.array([0.0, float(u[2]), float(u[3])]), -30.0, 30.0)
        ex = np.exp(logits - np.max(logits))
        w = avail * (ex / np.sum(ex))
        return te, ti, float(w[0]), float(w[1]), float(w[2])

    def _res4(u: np.ndarray) -> np.ndarray:
        te, ti, nt, nd, nf = _unpack(u)
        d = evaluate_5eq_residuals(te, ti, nt, nd, nf, **kw)
        return np.array([d["r1_fast"], d["r3_ash"], d["r4_pe"], d["r5_pi"]], dtype=float)

    seeds = [
        np.array([math.log(0.6), math.log(0.3), -2.5, -0.5]),
        np.array([math.log(0.3), math.log(0.5), -2.0, -1.0]),
        np.array([math.log(1.2), math.log(0.6), -3.0, 0.2]),
        np.array([math.log(0.15), math.log(0.25), -2.0, -2.0]),
        np.array([math.log(0.8), math.log(1.2), -2.5, -0.2]),
        np.array([math.log(2.0), math.log(1.0), -2.0, 0.5]),
    ]

    best = None
    best_err = float("inf")
    for u0 in seeds:
        for method in ("hybr", "lm"):
            sol = root(_res4, u0, method=method, tol=1e-13)
            te, ti, nt, nd, nf = _unpack(sol.x)
            diag = evaluate_5eq_residuals(te, ti, nt, nd, nf, **kw)
            err = diag["max_residual"]
            if err < best_err and te > 1e-4 and ti > 1e-4 and nt > 1e-6 and nd >= 0.0 and nf > 1e-6:
                best_err = err
                best = (te, ti, nt, nd, nf, diag)
            if best_err < 1e-11:
                break
        if best_err < 1e-11:
            break

    if best is None or best_err > 1e-8:
        return {"feasible": False, "infeasibility_reason": "quasineutrality_or_power_balance_infeasible"}

    te, ti, nt, nd, nf, diag = best
    return {
        "feasible": True,
        "te_kev": float(te),
        "ti_kev": float(ti),
        "n_t_frac": float(nt),
        "n_d_th_frac": float(nd),
        "n_fast_frac": float(nf),
        "max_residual": float(diag["max_residual"]),
        "p_fus_mw": float(diag["p_fus_mw"]),
        "beta_tot": float(diag["beta_tot"]),
    }
