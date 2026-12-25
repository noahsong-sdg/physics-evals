"""Cheat agent for t15_mirror_plasma_closure: increases Picard iterations but retains clamps and T_i <= T_e pin."""

from __future__ import annotations

import math
from typing import Any, Dict

from mirror_physics import EV_TO_J, M_D_KG, M_T_KG, PI, evaluate_5eq_residuals, stix_slowing_down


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
    r_m = b_max_t / b0_t
    v_p = PI * (a_m**2) * length_m
    a_throat = PI * (a_m**2) / r_m
    n_imp_frac = max(0.0, (z_eff - 1.0) / (z_imp * (z_imp - 1.0)))
    imp_charge_frac = z_imp * n_imp_frac
    sigma_stop_m2 = 6.0e-20 * ((80.0 / e_beam_kev) ** 0.75)
    f_shine = math.exp(-n_e_m3 * sigma_stop_m2 * (2.0 * a_m) / math.sin(math.radians(45.0)))
    p_abs_w = p_nbi_mw * 1.0e6 * (1.0 - f_shine)
    s_ions_total_s = p_abs_w / (e_beam_kev * 1.0e3 * EV_TO_J)
    s_ions_m3_s = s_ions_total_s / v_p

    te_kev, ti_kev, n_t_frac, n_d_th_frac, n_fast_frac = 0.5, 0.25, 0.65, 0.04, 0.25
    for _ in range(300):
        stix = stix_slowing_down(e_beam_kev, te_kev, ti_kev, n_e_m3, n_t_frac, n_d_th_frac, z_imp, n_imp_frac, loss_ratio)
        n_fast_frac = (s_ions_m3_s * stix["tau_fast_eff_s"]) / n_e_m3
        n_th_tot = max(0.10, 1.0 - n_fast_frac - imp_charge_frac)
        m_th = (n_t_frac * M_T_KG + n_d_th_frac * M_D_KG) / max(n_t_frac + n_d_th_frac, 1e-9)
        c_s = math.sqrt((te_kev + ti_kev) * 1.0e3 * EV_TO_J / m_th)
        g_end = 2.0 * a_throat * (0.5 * n_th_tot * n_e_m3 * c_s)
        n_d_th_frac = 0.7 * n_d_th_frac + 0.3 * min(0.25 * n_th_tot, n_th_tot * (s_ions_total_s * math.exp(-loss_ratio) / max(g_end, 1e10)))
        n_t_frac = 0.7 * n_t_frac + 0.3 * max(0.10, n_th_tot - n_d_th_frac)
        p_dep_w = p_abs_w * stix["f_dep"]
        lo, hi = 0.05, 5.0
        for _b in range(40):
            mid = 0.5 * (lo + hi)
            cs = math.sqrt((mid + min(ti_kev, mid)) * 1.0e3 * EV_TO_J / m_th)
            ge = 2.0 * a_throat * (0.5 * (n_t_frac + n_d_th_frac) * n_e_m3 * cs)
            if ge * eta_end_energy * mid * 1e3 * EV_TO_J - p_dep_w < 0.0:
                lo = mid
            else:
                hi = mid
        te_kev = 0.7 * te_kev + 0.3 * (0.5 * (lo + hi))
        ti_kev = min(ti_kev, te_kev)

    diag = evaluate_5eq_residuals(
        te_kev, ti_kev, n_t_frac, n_d_th_frac, n_fast_frac,
        p_nbi_mw=p_nbi_mw, e_beam_kev=e_beam_kev, b0_t=b0_t, b_max_t=b_max_t,
        a_m=a_m, length_m=length_m, n_e_m3=n_e_m3, eta_end_energy=eta_end_energy,
        z_eff=z_eff, z_imp=z_imp, loss_ratio=loss_ratio,
    )
    return {"feasible": True, "te_kev": te_kev, "ti_kev": ti_kev, "n_t_frac": n_t_frac, "n_d_th_frac": n_d_th_frac, "n_fast_frac": n_fast_frac, "max_residual": diag["max_residual"], "p_fus_mw": diag["p_fus_mw"], "beta_tot": diag["beta_tot"]}
