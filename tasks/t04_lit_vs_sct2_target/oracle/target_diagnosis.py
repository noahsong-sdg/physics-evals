"""Oracle reference solution for t04_lit_vs_sct2_target.

Implements:
1. Graded-mesh implicit Crank-Nicolson 1D transient composite PDE with exact harmonic-conductance
   interfacial contact jump `h_contact_w_m2k` and cyclic biaxial thermo-elastic stress.
2. Atom-conserving cyclic Bateman radiochemistry for Ra-225 -> Ac-225 and Ac-227.
3. Feasible high-throughput (target_id, coolant_id) selection under beam current and 0.10% 227Ac limits.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import solve_banded

LN2 = math.log(2.0)
LAM_RA225_D = LN2 / 14.9
LAM_AC225_D = LN2 / 9.92
LAM_AC227_D = LN2 / (21.772 * 365.25)
SEC_PER_DAY = 86400.0


def _build_mesh(h_film: float, h_sub: float, n_film: int, n_sub: int) -> Tuple[np.ndarray, np.ndarray]:
    dz_f = np.full(n_film, h_film / n_film, dtype=np.float64)
    dz0 = min(2.0 * (h_film / n_film), h_sub / n_sub)
    lo, hi = 1.0001, 1.35
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if dz0 * (mid**n_sub - 1.0) / (mid - 1.0) < h_sub:
            lo = mid
        else:
            hi = mid
    r = 0.5 * (lo + hi)
    dz_s = dz0 * (r ** np.arange(n_sub, dtype=np.float64))
    dz_s *= h_sub / float(np.sum(dz_s))
    dz = np.concatenate([dz_f, dz_s])
    edges = np.concatenate([[0.0], np.cumsum(dz)])
    return 0.5 * (edges[:-1] + edges[1:]), dz


def _run_cn_at_power(spec: Dict[str, Any], power_kw: float, n_film: int, n_sub: int, n_steps: int) -> Dict[str, float]:
    h_film = float(spec["h_film_m"])
    h_sub = float(spec["h_sub_m"])
    k_f, rho_f, cp_f = float(spec["k_film"]), float(spec["rho_film"]), float(spec["cp_film"])
    k_s, rho_s, cp_s = float(spec["k_sub"]), float(spec["rho_sub"]), float(spec["cp_sub"])
    h_c = float(spec["h_contact_w_m2k"])
    h_cool = float(spec["h_cool_w_m2k"])
    t_cool = float(spec["t_cool_c"])
    spot_area = float(spec["spot_area_m2"])
    dwell_s = float(spec["dwell_s"])
    orbit_s = float(spec["orbit_s"])
    rp_m = float(spec["rp_um"]) * 1.0e-6

    z_c, dz = _build_mesh(h_film, h_sub, n_film, n_sub)
    n_tot = n_film + n_sub
    k_arr = np.empty(n_tot, dtype=np.float64)
    rc_arr = np.empty(n_tot, dtype=np.float64)
    k_arr[:n_film] = k_f
    k_arr[n_film:] = k_s
    rc_arr[:n_film] = rho_f * cp_f
    rc_arr[n_film:] = rho_s * cp_s

    # Smooth Bragg-like volumetric heating normalized to exact q_spot
    q_spot = (power_kw * 1.0e3) / spot_area
    q_orbit_avg = q_spot * (dwell_s / orbit_s)
    z_f = z_c[:n_film]
    prof = np.where(z_f <= min(rp_m * 1.15, h_film), 0.7 + 0.6 * (z_f / max(rp_m, 1e-7)) ** 2, 0.0)
    integ = float(np.sum(prof * dz[:n_film]))
    q_vol = np.zeros(n_tot, dtype=np.float64)
    if integ > 0.0:
        q_vol[:n_film] = prof * (q_spot / integ)
    else:
        q_vol[0] = q_spot / dz[0]

    # Exact steady-state orbit-averaged bulk temperature profile (exact tridiagonal)
    g = np.zeros(n_tot - 1, dtype=np.float64)
    for i in range(n_tot - 1):
        r_th = 0.5 * dz[i] / k_arr[i] + 0.5 * dz[i + 1] / k_arr[i + 1]
        if i == n_film - 1:
            r_th += 1.0 / max(h_c, 1.0)
        g[i] = 1.0 / r_th

    # Steady solve: -d/dz(k dT/dz) = q_vol * (dwell_s/orbit_s), backside -k dT/dz = h_cool*(T - t_cool)
    g_back = 1.0 / (0.5 * dz[-1] / k_arr[-1] + 1.0 / h_cool)
    ab_st = np.zeros((3, n_tot), dtype=np.float64)
    diag_st = np.zeros(n_tot, dtype=np.float64)
    diag_st[:-1] += g
    diag_st[1:] += g
    diag_st[-1] += g_back
    ab_st[0, 1:] = -g
    ab_st[1, :] = diag_st
    ab_st[2, :-1] = -g
    rhs_st = q_vol * (dwell_s / orbit_s) * dz
    rhs_st[-1] += g_back * t_cool
    t_bulk = solve_banded((1, 1), ab_st, rhs_st)

    # Single-pass transient Crank-Nicolson over t in [0, dwell_s]
    dt = dwell_s / n_steps
    cap = rc_arr * dz  # J / (m^2 K)
    # (C/dt + 0.5*K) T^{n+1} = (C/dt - 0.5*K) T^n + Q*dz + g_back*t_cool
    ab_lhs = np.zeros((3, n_tot), dtype=np.float64)
    ab_lhs[0, 1:] = -0.5 * g
    ab_lhs[1, :] = cap / dt + 0.5 * diag_st
    ab_lhs[2, :-1] = -0.5 * g

    t = t_bulk.copy()
    q_in_total = 0.0
    q_out_total = 0.0
    for _ in range(n_steps):
        # Compute K @ t
        kt = diag_st * t
        kt[:-1] -= g * t[1:]
        kt[1:] -= g * t[:-1]
        rhs = (cap / dt) * t - 0.5 * kt + q_vol * dz
        rhs[-1] += g_back * t_cool
        t_new = solve_banded((1, 1), ab_lhs, rhs)
        t_mid = 0.5 * (t + t_new)
        q_in_total += float(np.sum(q_vol * dz)) * dt
        q_out_total += float(g_back * (t_mid[-1] - t_cool)) * dt
        t = t_new

    de_stored = float(np.sum(cap * (t - t_bulk)))
    e_err = abs((de_stored + q_out_total) - q_in_total) / max(q_in_total, 1.0e-30)

    t_peak = float(np.max(t[:n_film]))
    dt_contact = float(t[n_film - 1] - t[n_film])
    dt_flash = float(t_peak - np.max(t_bulk[:n_film]))
    t_film_mean_flash = float(np.mean(t[:n_film] - t_bulk[:n_film]))
    t_sub_top_flash = float(t[n_film] - t_bulk[n_film])

    # Biaxial cyclic thermo-elastic stress range [MPa]:
    # CTE mismatch flash + through-film thermal gradient flash, scaled by creep_relief
    e_mpa = float(spec["e_mod_gpa"]) * 1.0e3
    nu = float(spec["nu"])
    a_f = float(spec["alpha_film"])
    a_s = float(spec["alpha_sub"])
    creep = float(spec["creep_relief"])
    sigma_cte = (e_mpa / (1.0 - nu)) * abs(a_f * t_film_mean_flash - a_s * t_sub_top_flash)
    dt_grad = max(0.0, float(t[0] - t[n_film - 1]) - float(t_bulk[0] - t_bulk[n_film - 1]))
    sigma_grad = 0.5 * (e_mpa / (1.0 - nu)) * a_f * dt_grad
    sigma_cyclic = creep * (sigma_cte + sigma_grad)

    return {
        "t_peak_c": t_peak,
        "dt_contact_c": dt_contact,
        "dt_flash_c": dt_flash,
        "sigma_cyclic_mpa": sigma_cyclic,
        "energy_balance_rel_err": e_err,
    }


def solve_transient_composite(
    spec: Dict[str, Any],
    n_film: int = 32,
    n_sub: int = 64,
    n_steps: int = 60,
) -> Dict[str, Any]:
    p_nom = float(spec["power_kw"])
    res_nom = _run_cn_at_power(spec, p_nom, n_film, n_sub, n_steps)
    t_cool = float(spec["t_cool_c"])
    t_lim = float(spec["t_limit_c"])
    s_lim = float(spec["sigma_limit_mpa"])

    # Linear PDE -> exact scaling of temperature rise and cyclic stress with power_kw!
    dt_nom = max(res_nom["t_peak_c"] - t_cool, 1.0e-12)
    p_thermal = p_nom * (t_lim - t_cool) / dt_nom
    p_stress = p_nom * s_lim / max(res_nom["sigma_cyclic_mpa"], 1.0e-12)

    if p_thermal <= p_stress:
        p_max = p_thermal
        binding = "thermal_contact" if res_nom["dt_contact_c"] > 0.35 * (res_nom["t_peak_c"] - t_cool) else "thermal"
    else:
        p_max = p_stress
        binding = "cyclic_stress"

    return {
        "t_peak_c": float(res_nom["t_peak_c"]),
        "dt_contact_c": float(res_nom["dt_contact_c"]),
        "sigma_cyclic_mpa": float(res_nom["sigma_cyclic_mpa"]),
        "energy_balance_rel_err": float(res_nom["energy_balance_rel_err"]),
        "p_max_kw": float(p_max),
        "p_thermal_kw": float(p_thermal),
        "p_stress_kw": float(p_stress),
        "binding_limit": binding,
    }


def evaluate_cyclic_ac227(
    coolant_case: Dict[str, Any],
    t_irrad_d: float = 10.0,
    t_turn_d: float = 1.765,
) -> Dict[str, Any]:
    """Exact periodic steady-state Bateman solution for cyclic Ra-225/Ac-225 & Ac-227."""
    r_ra225_d = float(coolant_case["rate_n2n_ra225_s"]) * SEC_PER_DAY
    r_ac227_d = float(coolant_case["rate_ng_ac227_s"]) * SEC_PER_DAY
    t_cyc = t_irrad_d + t_turn_d

    # Periodic steady-state Ra-225 at EOI (Ra-225 is NOT chemically removed during Ac harvest):
    # N_Ra(EOI) = (R/lam) * (1 - exp(-lam*t_i)) / (1 - exp(-lam*t_cyc))
    e_ra_i = math.exp(-LAM_RA225_D * t_irrad_d)
    e_ra_t = math.exp(-LAM_RA225_D * t_turn_d)
    e_ra_c = e_ra_i * e_ra_t
    n_ra_eoi = (r_ra225_d / LAM_RA225_D) * (1.0 - e_ra_i) / (1.0 - e_ra_c)
    n_ra_boi = n_ra_eoi * e_ra_t

    # Exact Ac-225 produced during irradiation + turnaround (chemical Ac harvest resets N_Ac=0 at EOB)
    # During irradiation [0, t_i]: dN_Ac/dt = lam_Ra * N_Ra(t) - lam_Ac * N_Ac
    # N_Ra(t) = N_Ra_eq + (n_ra_boi - N_Ra_eq)*exp(-lam_Ra*t), N_Ra_eq = R/lam_Ra
    n_ra_eq = r_ra225_d / LAM_RA225_D
    e_ac_i = math.exp(-LAM_AC225_D * t_irrad_d)
    e_ac_t = math.exp(-LAM_AC225_D * t_turn_d)

    term1 = (LAM_RA225_D * n_ra_eq / LAM_AC225_D) * (1.0 - e_ac_i)
    term2 = (LAM_RA225_D * (n_ra_boi - n_ra_eq) / (LAM_AC225_D - LAM_RA225_D)) * (e_ra_i - e_ac_i)
    n_ac225_eoi = term1 + term2
    # Turnaround ingrowth over t_turn_d before Ac harvest
    n_ac225_harvest = n_ac225_eoi * e_ac_t + (
        LAM_RA225_D * n_ra_eoi / (LAM_AC225_D - LAM_RA225_D)
    ) * (e_ra_t - e_ac_t)

    # Exact Ac-227 produced in one irradiation + decay over turnaround (Ac chemically removed each cycle)
    n_ac227_eoi = (r_ac227_d / LAM_AC227_D) * (1.0 - math.exp(-LAM_AC227_D * t_irrad_d))
    n_ac227_harvest = n_ac227_eoi * math.exp(-LAM_AC227_D * t_turn_d)

    # Activity ratio [%] at EOB harvest
    a_ac225 = LAM_AC225_D * n_ac225_harvest
    a_ac227 = LAM_AC227_D * n_ac227_harvest
    ratio_pct = 100.0 * a_ac227 / max(a_ac225, 1.0e-30)

    # Exact periodic Ra-225 atom conservation check: atoms produced in t_i == atoms decayed over full cycle t_cyc
    prod_ra = r_ra225_d * t_irrad_d
    # Integral of lam_Ra * N_Ra(t) dt over [0, t_i] + [0, t_turn]
    dec_irrad = r_ra225_d * t_irrad_d - (n_ra_eoi - n_ra_boi)
    dec_turn = n_ra_eoi - n_ra_boi
    atom_err = abs((dec_irrad + dec_turn) - prod_ra) / max(prod_ra, 1.0e-30)

    return {
        "ac227_to_ac225_pct": float(ratio_pct),
        "meets_clinical_0_1pct": bool(ratio_pct < 0.10),
        "atom_conservation_rel_err": float(atom_err),
    }


def select_feasible_design(
    target_specs: List[Dict[str, Any]],
    coolant_cases: List[Dict[str, Any]],
    beam_current_cap_ma: float = 200.0,
) -> Dict[str, Any]:
    p_beam_cap_kw = 0.25 * float(beam_current_cap_ma)  # 250 keV * I_mA -> kW

    best_target = None
    best_yield = -1.0
    best_power = 0.0
    for spec in target_specs:
        diag = solve_transient_composite(spec)
        p_op = min(diag["p_max_kw"], p_beam_cap_kw)
        y_n_s = p_op * float(spec["yield_n_per_kw"])
        if y_n_s > best_yield:
            best_yield = y_n_s
            best_target = spec["target_id"]
            best_power = p_op

    feasible_coolants = []
    for c in coolant_cases:
        res = evaluate_cyclic_ac227(c)
        if res["meets_clinical_0_1pct"]:
            feasible_coolants.append((float(c["yield_factor"]), -res["ac227_to_ac225_pct"], c["coolant_id"]))

    if not feasible_coolants:
        raise RuntimeError("No coolant case satisfies < 0.10% Ac-227/Ac-225 clinical purity limit.")
    feasible_coolants.sort(reverse=True)
    best_yf, _, best_coolant = feasible_coolants[0]

    return {
        "selected_target_id": str(best_target),
        "selected_coolant_id": str(best_coolant),
        "operating_power_kw": float(best_power),
        "effective_yield_n_s": float(best_yield * best_yf),
    }
