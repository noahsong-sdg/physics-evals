"""Fast local dev check for t15_mirror_plasma_closure."""

from __future__ import annotations

from mirror_closure import solve_mirror_closure
from mirror_physics import evaluate_5eq_residuals


def main() -> int:
    cases = [
        ("baseline_50MW", dict(p_nbi_mw=50.0, e_beam_kev=100.0, n_e_m3=1.1e20)),
        ("ti_gt_te_25kev", dict(p_nbi_mw=25.0, e_beam_kev=25.0, n_e_m3=1.2e20)),
        ("infeasible_150MW", dict(p_nbi_mw=150.0, e_beam_kev=100.0, n_e_m3=1.1e20)),
        ("infeasible_low_ne", dict(p_nbi_mw=50.0, e_beam_kev=100.0, n_e_m3=3.0e19)),
    ]
    for name, kw in cases:
        res = solve_mirror_closure(**kw)
        if res.get("feasible"):
            diag = evaluate_5eq_residuals(
                res["te_kev"], res["ti_kev"], res["n_t_frac"], res["n_d_th_frac"], res["n_fast_frac"],
                b0_t=1.25, b_max_t=20.0, a_m=0.17, length_m=10.0, eta_end_energy=6.5, z_eff=1.2, z_imp=6.0, loss_ratio=0.55,
                **kw,
            )
            print(f"{name:18s}: feasible=True  Te={res['te_kev']:.4f} Ti={res['ti_kev']:.4f} n_fast={res['n_fast_frac']:.3f} max_res={diag['max_residual']:.2e}")
        else:
            print(f"{name:18s}: feasible=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
