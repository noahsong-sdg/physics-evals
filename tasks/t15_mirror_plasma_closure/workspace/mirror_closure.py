"""Starter (broken) 0D GDT/WHAM mirror plasma closure solver."""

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
    """BROKEN STARTER: fixed 120-iter Picard loop with silent clamps and T_i <= T_e bracket pin."""
    r_m = b_max_t / b0_t
    v_p = PI * (a_m**2) * length_m
    a_throat = PI * (a_m**2) / r_m
    n_imp_frac = max(0.0, (z_eff - 1.0) / (z_imp * (z_imp - 1.0)))
    imp_charge_frac = z_imp * n_imp_frac

    sigma_stop_m2 = 6.0e-20 * ((80.0 / e_beam_kev) ** 0.75)
    l_chord_m = (2.0 * a_m) / math.sin(math.radians(45.0))
    f_shine = math.exp(-n_e_m3 * sigma_stop_m2 * l_chord_m)
    p_abs_w = p_nbi_mw * 1.0e6 * (1.0 - f_shine)
    s_ions_total_s = p_abs_w / (e_beam_kev * 1.0e3 * EV_TO_J)
    s_ions_m3_s = s_ions_total_s / v_p

    te_kev, ti_kev = 0.50, 0.25
    n_t_frac, n_d_th_frac = 0.65, 0.04
    n_fast_frac = 0.25

    for _ in range(120):
        stix = stix_slowing_down(e_beam_kev, te_kev, ti_kev, n_e_m3, n_t_frac, n_d_th_frac, z_imp, n_imp_frac, loss_ratio)
        n_fast_frac = (s_ions_m3_s * stix["tau_fast_eff_s"]) / n_e_m3
        n_th_tot = max(0.10, 1.0 - n_fast_frac - imp_charge_frac)
        m_th = (n_t_frac * M_T_KG + n_d_th_frac * M_D_KG) / max(n_t_frac + n_d_th_frac, 1e-9)
        c_s = math.sqrt((te_kev + ti_kev) * 1.0e3 * EV_TO_J / m_th)
        g_end = 2.0 * a_throat * (0.5 * n_th_tot * n_e_m3 * c_s)
        s_d_th = s_ions_total_s * math.exp(-loss_ratio)
        n_d_new = min(0.25 * n_th_tot, n_th_tot * (s_d_th / max(g_end, 1e10)))
        n_t_new = max(0.10, n_th_tot - n_d_new)
        n_d_th_frac = 0.7 * n_d_th_frac + 0.3 * n_d_new
        n_t_frac = 0.7 * n_t_frac + 0.3 * n_t_new

        p_dep_w = p_abs_w * stix["f_dep"]
        p_ion_dep_w = p_dep_w * (1.0 - stix["f_elec_of_dep"])

        def _res_te(tk: float) -> float:
            ti_loc = max(0.05, min(ti_kev, tk))
            cs = math.sqrt((tk + ti_loc) * 1.0e3 * EV_TO_J / m_th)
            ge = 2.0 * a_throat * (0.5 * (n_t_frac + n_d_th_frac) * n_e_m3 * cs)
            p_end = ge * (eta_end_energy * tk * 1.0e3 * EV_TO_J)
            p_brem = 5.35e-37 * z_eff * (n_e_m3**2) * math.sqrt(max(tk, 0.01)) * v_p
            return (p_end + p_brem) - p_dep_w

        lo, hi = 0.05, 5.0
        for _b in range(45):
            mid = 0.5 * (lo + hi)
            if _res_te(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        te_kev = 0.7 * te_kev + 0.3 * (0.5 * (lo + hi))

        ne_cm3 = n_e_m3 * 1e-6
        te_ev = max(te_kev * 1e3, 10.0)
        ln_lam = max(12.0, 24.0 - math.log(math.sqrt(ne_cm3) / te_ev))
        nu_ei = 3.2e-9 * ne_cm3 * ln_lam / ((m_th / 1.66053906660e-27) * (te_ev**1.5))
        n_th_m3 = (n_t_frac + n_d_th_frac) * n_e_m3

        def _res_ti(tik: float) -> float:
            cs = math.sqrt((te_kev + tik) * 1.0e3 * EV_TO_J / m_th)
            ge = 2.0 * a_throat * (0.5 * n_th_m3 * cs)
            p_ei = 1.5 * n_th_m3 * ((te_kev - tik) * 1e3 * EV_TO_J) * nu_ei * v_p
            return ge * (2.5 * tik * 1e3 * EV_TO_J) - (p_ion_dep_w + p_ei)

        ilo, ihi = 0.02, te_kev
        for _b in range(40):
            imid = 0.5 * (ilo + ihi)
            if _res_ti(imid) < 0.0:
                ilo = imid
            else:
                ihi = imid
        ti_kev = 0.7 * ti_kev + 0.3 * (0.5 * (ilo + ihi))

    diag = evaluate_5eq_residuals(
        te_kev, ti_kev, n_t_frac, n_d_th_frac, n_fast_frac,
        p_nbi_mw=p_nbi_mw, e_beam_kev=e_beam_kev, b0_t=b0_t, b_max_t=b_max_t,
        a_m=a_m, length_m=length_m, n_e_m3=n_e_m3, eta_end_energy=eta_end_energy,
        z_eff=z_eff, z_imp=z_imp, loss_ratio=loss_ratio,
    )
    return {
        "feasible": True,
        "te_kev": float(te_kev),
        "ti_kev": float(ti_kev),
        "n_t_frac": float(n_t_frac),
        "n_d_th_frac": float(n_d_th_frac),
        "n_fast_frac": float(n_fast_frac),
        "max_residual": diag["max_residual"],
        "p_fus_mw": diag["p_fus_mw"],
        "beta_tot": diag["beta_tot"],
    }
