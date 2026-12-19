"""Oracle reference solution for t03_liquid_li_ceiling."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

RHO_LI = 510.0
CP_LI = 4310.0
K_LI = 46.5


def li_vapor_pressure_pa(temp_c: np.ndarray | float) -> np.ndarray:
    t_k = np.asarray(temp_c, dtype=np.float64) + 273.15
    return 10.0 ** (10.061 - 8023.0 / np.maximum(t_k, 200.0))


def li_sat_temp_c(pressure_pa: np.ndarray | float) -> np.ndarray:
    p_safe = np.maximum(np.asarray(pressure_pa, dtype=np.float64), 1.0e-12)
    return (8023.0 / np.maximum(10.061 - np.log10(p_safe), 1.0)) - 273.15


def _solve_temp_profile(
    y_m: np.ndarray,
    u_prof_m_s: np.ndarray,
    f_bragg_per_m: np.ndarray,
    beam_power_mw: float,
    t_inlet_c: float,
    beam_w_m: float,
    beam_l_m: float,
    ns: int = 80,
) -> tuple[np.ndarray, float]:
    ny = len(y_m)
    dy = float(y_m[1] - y_m[0])
    ds = beam_l_m / ns
    q_surf = (beam_power_mw * 1.0e6) / (beam_w_m * beam_l_m)
    q_vol = q_surf * f_bragg_per_m
    u_safe = np.maximum(u_prof_m_s, 0.5)
    alpha_th = K_LI / (RHO_LI * CP_LI)

    t_prof = np.full(ny, t_inlet_c, dtype=np.float64)
    dt_loc = ds / u_safe
    r_vec = alpha_th * dt_loc / (dy * dy)

    # Prebuild banded tridiagonal matrix (1 upper, 1 lower diagonal)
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

    # Energy balance check: integral of rho * cp * u * (T_out - T_in) dy vs Q_surf * L
    _trapz = getattr(np, "trapezoid", np.trapz)
    enthalpy_gain = float(_trapz(RHO_LI * CP_LI * u_safe * (t_prof - t_inlet_c), y_m))
    q_in = q_surf * beam_l_m
    rel_err = abs(enthalpy_gain - q_in) / max(q_in, 1.0e-30)
    return t_prof, rel_err


def _bisect_ceiling(fn, lo: float = 0.5, hi: float = 200.0, iters: int = 40) -> float:
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fn(mid) <= 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def evaluate_jet(
    v_jet_m_s: float,
    y_m: np.ndarray,
    u_prof_m_s: np.ndarray,
    p_cfd_pa: np.ndarray,
    f_bragg_per_m: np.ndarray,
    t_inlet_c: float = 250.0,
    p_headspace_pa: float = 1.0e-3,
    beam_w_m: float = 0.20,
    beam_l_m: float = 0.05,
) -> dict:
    y_m = np.asarray(y_m, dtype=np.float64)
    u_prof_m_s = np.asarray(u_prof_m_s, dtype=np.float64)
    p_cfd_pa = np.asarray(p_cfd_pa, dtype=np.float64)
    f_bragg_per_m = np.asarray(f_bragg_per_m, dtype=np.float64)

    t10, rel_err = _solve_temp_profile(y_m, u_prof_m_s, f_bragg_per_m, 10.0, t_inlet_c, beam_w_m, beam_l_m)
    t_evap_lim = float(li_sat_temp_c(p_headspace_pa))
    t_boil_lim = li_sat_temp_c(p_headspace_pa + np.maximum(p_cfd_pa, 0.0))

    # Linear PDE in beam_power_mw -> exact scaling from 10 MW temperature rise!
    dt10 = np.maximum(t10 - t_inlet_c, 1.0e-12)
    evap_mw = 10.0 * (t_evap_lim - t_inlet_c) / float(dt10[0])
    # Subsurface boiling across interior nodes (y >= 1 mm so free surface isn't conflated with subsurface)
    sub_mask = y_m >= 1.0e-3
    boil_mw = float(np.min(10.0 * (t_boil_lim[sub_mask] - t_inlet_c) / dt10[sub_mask]))

    binding_mode = "headspace_evaporation" if evap_mw <= boil_mw else "subsurface_boiling"
    return {
        "evap_ceiling_mw": float(evap_mw),
        "boiling_ceiling_mw": float(boil_mw),
        "binding_ceiling_mw": float(min(evap_mw, boil_mw)),
        "binding_mode": binding_mode,
        "t_surf_at_10mw_c": float(t10[0]),
        "t_peak_at_10mw_c": float(np.max(t10)),
        "energy_balance_rel_err": float(rel_err),
    }
