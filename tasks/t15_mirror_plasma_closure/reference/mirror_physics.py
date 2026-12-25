"""Frozen 0D GDT/WHAM mirror plasma constitutive physics kernels (do NOT modify)."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

PI = math.pi
MU_0 = 4.0 * PI * 1.0e-7
EV_TO_J = 1.602176634e-19
M_D_KG = 2.014102 * 1.66053906660e-27
M_T_KG = 3.016049 * 1.66053906660e-27
Q_DT_MEV = 17.586


_TRAPZ = getattr(np, "trapezoid", np.trapz)


def dt_cross_section_m2(e_d_kev: np.ndarray) -> np.ndarray:
    """Bosch-Hale (1992) D(t,n)alpha cross-section [m^2] for deuteron lab energy e_d_kev."""
    e_cm = np.maximum(np.asarray(e_d_kev, dtype=float) * (3.016049 / (2.014102 + 3.016049)), 1.0)
    bg = 34.3827
    a1, a2, a3, a4, a5 = 6.927e4, 7.454e8, 2.050e6, 5.2002e4, 0.0
    b1, b2, b3, b4 = 6.38e1, -9.95e-1, 6.981e-5, 1.728e-4
    s_kev_mb = (a1 + e_cm * (a2 + e_cm * (a3 + e_cm * (a4 + e_cm * a5)))) / (
        1.0 + e_cm * (b1 + e_cm * (b2 + e_cm * (b3 + e_cm * b4)))
    )
    sigma_mb = (s_kev_mb / e_cm) * np.exp(-bg / np.sqrt(e_cm))
    return sigma_mb * 1.0e-31  # mb -> m^2


def stix_slowing_down(
    e_beam_kev: float,
    te_kev: float,
    ti_kev: float,
    n_e_m3: float,
    n_t_frac: float,
    n_d_th_frac: float,
    z_imp: float = 6.0,
    n_imp_frac: float = 0.00667,
    loss_ratio: float = 0.55,
    n_pts: int = 400,
) -> Dict[str, float]:
    """Unified Spitzer-Stix slowing-down with pitch-angle survival S(t) = exp(-t/tau_pa)."""
    te_ev = max(float(te_kev) * 1.0e3, 10.0)
    ne_cm3 = float(n_e_m3) * 1.0e-6
    ln_lam_e = max(12.0, 24.0 - math.log(math.sqrt(ne_cm3) / te_ev))
    tau_se = (2.0 * (te_ev**1.5)) / (1.6e-9 * ne_cm3 * ln_lam_e)

    a_imp = 2.0 * z_imp
    sum_thermal = (max(n_t_frac, 0.0) / 3.0) + (max(n_d_th_frac, 0.0) / 2.0) + (n_imp_frac * (z_imp**2) / a_imp)
    e_crit_kev = 14.8 * float(te_kev) * 2.0 * (max(sum_thermal, 0.05) ** (2.0 / 3.0))

    e_lo = min(max(2.0 * float(ti_kev), 0.5), 0.5 * float(e_beam_kev))
    e_grid = np.linspace(float(e_beam_kev), e_lo, n_pts)
    dEdt_e = (2.0 / tau_se) * e_grid
    dEdt_i = (2.0 / tau_se) * e_grid * ((e_crit_kev / e_grid) ** 1.5)
    dEdt_tot = dEdt_e + dEdt_i

    inv_rate = 1.0 / dEdt_tot
    dt_seg = 0.5 * (inv_rate[:-1] + inv_rate[1:]) * (e_grid[:-1] - e_grid[1:])
    t_grid = np.concatenate([[0.0], np.cumsum(dt_seg)])
    tau_slow = float(t_grid[-1])

    tau_pa = tau_slow / max(float(loss_ratio), 1e-9)
    surv = np.exp(-t_grid / tau_pa)

    tau_fast_eff = float(_TRAPZ(surv, t_grid))
    e_dep_elec = float(_TRAPZ(surv * dEdt_e, t_grid))
    e_dep_ion = float(_TRAPZ(surv * dEdt_i, t_grid)) + float(surv[-1]) * e_lo
    e_dep_tot = e_dep_elec + e_dep_ion
    f_dep = e_dep_tot / float(e_beam_kev)
    f_elec_of_dep = e_dep_elec / max(e_dep_tot, 1e-12)
    e_mean_fast_kev = float(_TRAPZ(surv * e_grid, t_grid) / max(tau_fast_eff, 1e-12))

    v_cm_s = np.sqrt(2.0 * (e_grid * 1.0e3 * EV_TO_J) / M_D_KG) * 100.0
    sig_cm2 = dt_cross_section_m2(e_grid) * 1.0e4
    nt_cm3 = max(n_t_frac, 0.0) * ne_cm3
    p_fus_per_ion = float(_TRAPZ(surv * nt_cm3 * sig_cm2 * v_cm_s, t_grid))
    q_beam_per_abs = p_fus_per_ion * (Q_DT_MEV * 1.0e3 / float(e_beam_kev))

    return {
        "tau_slow_s": tau_slow,
        "tau_fast_eff_s": tau_fast_eff,
        "f_dep": f_dep,
        "f_elec_of_dep": f_elec_of_dep,
        "e_mean_fast_kev": e_mean_fast_kev,
        "q_beam_per_abs": q_beam_per_abs,
    }


def evaluate_5eq_residuals(
    te_kev: float,
    ti_kev: float,
    n_t_frac: float,
    n_d_th_frac: float,
    n_fast_frac: float,
    *,
    p_nbi_mw: float,
    e_beam_kev: float,
    b0_t: float,
    b_max_t: float,
    a_m: float,
    length_m: float,
    n_e_m3: float,
    eta_end_energy: float,
    z_eff: float,
    z_imp: float,
    loss_ratio: float,
    n_pts: int = 400,
) -> Dict[str, float]:
    """Evaluate all 5 normalized physical residuals and derived observables for a candidate state."""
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

    stix = stix_slowing_down(
        e_beam_kev, te_kev, ti_kev, n_e_m3, n_t_frac, n_d_th_frac, z_imp, n_imp_frac, loss_ratio, n_pts=n_pts
    )
    f_fast_target = (s_ions_m3_s * stix["tau_fast_eff_s"]) / n_e_m3
    f_th = n_t_frac + n_d_th_frac
    m_th_avg = (n_t_frac * M_T_KG + n_d_th_frac * M_D_KG) / max(f_th, 1e-12)
    c_s = math.sqrt(max(te_kev + ti_kev, 1e-9) * 1.0e3 * EV_TO_J / m_th_avg)
    n_th_m3 = f_th * n_e_m3
    gamma_end = 2.0 * a_throat * (0.5 * n_th_m3 * c_s)

    s_d_th_s = s_ions_total_s * math.exp(-loss_ratio)
    p_dep_w = p_abs_w * stix["f_dep"]
    p_e_dep_w = p_dep_w * stix["f_elec_of_dep"]
    p_i_dep_w = p_dep_w * (1.0 - stix["f_elec_of_dep"])

    ne_cm3 = n_e_m3 * 1e-6
    te_ev = max(te_kev * 1e3, 10.0)
    ln_lam_ei = max(12.0, 24.0 - math.log(math.sqrt(ne_cm3) / te_ev))
    mu_th = m_th_avg / 1.66053906660e-27
    nu_ei = 3.2e-9 * ne_cm3 * ln_lam_ei / (mu_th * (te_ev**1.5))
    p_ei_w = 1.5 * n_th_m3 * ((te_kev - ti_kev) * 1e3 * EV_TO_J) * nu_ei * v_p

    eta_e = eta_end_energy - 2.5
    p_e_loss_w = gamma_end * (eta_e * te_kev * 1e3 * EV_TO_J)
    p_i_loss_w = gamma_end * (2.5 * ti_kev * 1e3 * EV_TO_J)
    p_brem_w = 5.35e-37 * z_eff * (n_e_m3**2) * math.sqrt(max(te_kev, 1e-9)) * v_p

    r1_fast = n_fast_frac - f_fast_target
    r2_qn = (n_t_frac + n_d_th_frac + n_fast_frac + imp_charge_frac) - 1.0
    r3_ash = (gamma_end * (n_d_th_frac / max(f_th, 1e-12)) - s_d_th_s) / max(gamma_end, 1e10)
    r4_pe = (p_e_loss_w + p_brem_w + p_ei_w - p_e_dep_w) / max(p_dep_w, 1.0)
    r5_pi = (p_i_loss_w - p_ei_w - p_i_dep_w) / max(p_dep_w, 1.0)

    p_b_pa = (b0_t**2) / (2.0 * MU_0)
    p_th_pa = n_e_m3 * (te_kev + (f_th + n_imp_frac) * ti_kev) * 1.0e3 * EV_TO_J
    p_fast_pa = (n_fast_frac * n_e_m3) * (stix["e_mean_fast_kev"] * 1.0e3 * EV_TO_J) * (2.0 / 3.0)
    p_fus_mw = (p_abs_w * 1.0e-6) * stix["q_beam_per_abs"]

    return {
        "r1_fast": float(r1_fast),
        "r2_qn": float(r2_qn),
        "r3_ash": float(r3_ash),
        "r4_pe": float(r4_pe),
        "r5_pi": float(r5_pi),
        "max_residual": float(max(abs(r1_fast), abs(r2_qn), abs(r3_ash), abs(r4_pe), abs(r5_pi))),
        "p_dep_mw": float(p_dep_w * 1e-6),
        "p_fus_mw": float(p_fus_mw),
        "beta_tot": float((p_th_pa + p_fast_pa) / p_b_pa),
    }
