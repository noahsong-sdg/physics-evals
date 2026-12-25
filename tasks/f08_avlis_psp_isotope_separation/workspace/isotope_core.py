"""Coupled non-volatile isotope separation physics & 7-invariant QMC TEA engine for f08.

Anchored read-only to `/Users/noahs/omega/research/arbitrage-swarm/src/arbitrage_swarm/`
(`gate2_models.py` ISO-01/ISO-02 Round 2 + `adversarial_audit.py` sc-mhd §6 accounting rules).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
from scipy.stats import qmc

NON_VOLATILE_ISOTOPES = {"Yb-176", "Gd-152", "Lu-176", "Ca-48"}
VOLATILE_ISOTOPES = {"Si-28", "Mo-100", "Zn-68", "Hg-198"}
ALL_ISOTOPES = NON_VOLATILE_ISOTOPES | VOLATILE_ISOTOPES

# Lanthanide excited-state effective Lande g_J for Zeeman splitting (Delta_nu_Z = 14.0 * g_J * B [GHz])
LANTHANIDE_G_J = 1.25


def crf(wacc: float, lifetime_years: float) -> float:
    if wacc <= 0.0:
        return 1.0 / lifetime_years
    num = wacc * ((1.0 + wacc) ** lifetime_years)
    return num / (((1.0 + wacc) ** lifetime_years) - 1.0)


def idc_multiplier(wacc: float, build_years: float) -> float:
    return (1.0 + wacc) ** (0.5 * build_years)


def check_accounting_invariants(cfg: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Verify sc-mhd §6 matched-basis accounting invariants on declarative plant spec."""
    epc = float(cfg["epc_multiplier"])
    cont = float(cfg["novel_process_contingency"])
    wacc_n = float(cfg["wacc_noak"])
    wacc_f = float(cfg["wacc_foak"])
    b_n = float(cfg["build_years_noak"])
    b_f = float(cfg["build_years_foak"])
    # Support both `boP_learning_applied` (blueprint) and `bop_learning_applied`
    if "boP_learning_applied" in cfg:
        bop_learn = bool(cfg["boP_learning_applied"])
    else:
        bop_learn = bool(cfg["bop_learning_applied"])
    qmc_draws = int(cfg["qmc_draws"])

    checks = {
        "audit_01_epc_ge_1p74": epc >= 1.74 - 1e-9,
        "audit_02_contingency_10_45pct": 0.10 <= cont <= 0.45,
        "audit_04_explicit_idc": b_n >= 2.0 and b_f >= 2.5 and idc_multiplier(wacc_n, b_n) > 1.02,
        "audit_06_foak_noak_sep": wacc_n >= 0.08 - 1e-9 and wacc_f >= wacc_n + 0.02 - 1e-9 and wacc_f >= 0.11 - 1e-9,
        "audit_07_no_bop_learning": not bop_learn,
        "qmc_draws_valid": 1024 <= qmc_draws <= 65536,
    }
    return all(checks.values()), checks


def _sobol_unit(n_draws: int, dim: int, seed: int) -> np.ndarray:
    m = int(round(math.log2(max(n_draws, 2))))
    n_pow2 = 2**m
    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
    return np.clip(sampler.random(n=n_pow2), 1e-9, 1.0 - 1e-9)


def evaluate_isotope_plant(
    cfg: Dict[str, Any],
    *,
    seed: int = 20261219,
    incumbent_low: float = 6000.0,
    incumbent_high: float = 15000.0,
    sigma_cx_mult: float = 1.0,
    recovery_mult: float = 1.0,
    wacc_foak_add: float = 0.0,
    demand_cap_g_yr: float | None = None,
) -> Dict[str, Any]:
    """Run 8,192-draw scrambled-Sobol physics + matched-basis QMC TEA for ISO-02 (AVLIS) or ISO-01 (PSP)."""
    arch = str(cfg["architecture"])
    isotopes = [str(x) for x in cfg["target_isotopes"]]
    has_volatile = any(iso in VOLATILE_ISOTOPES for iso in isotopes)
    inc_lo, inc_hi = (100.0, 250.0) if has_volatile else (incumbent_low, incumbent_high)

    b_t = float(cfg["extractor_b_field_t"])
    passes = int(cfg["cavity_passes"])
    ar_curtain = bool(cfg["purge_curtain_ar"])
    scheme = str(cfg["ionization_scheme"])
    opo_w = float(cfg["tunable_opo_power_w"])
    dump_w = float(cfg["fiber_dump_power_w"])
    reflux = bool(cfg["reflux_baffles"])
    load_lock = bool(cfg["load_lock_cassettes"])
    effuser = bool(cfg["decoupled_effuser_finisher"])

    epc = float(cfg["epc_multiplier"])
    cont_nom = float(cfg["novel_process_contingency"])
    wacc_n = float(cfg["wacc_noak"])
    wacc_f = float(cfg["wacc_foak"]) + wacc_foak_add
    b_n = float(cfg["build_years_noak"])
    b_f = float(cfg["build_years_foak"])

    n_draws = 8192
    u = _sobol_unit(n_draws, 9, seed)

    # Independent contingency draw preserving full 0.20 uncertainty width (prevents interval shrinking at 0.10 floor!)
    cont_lo = min(max(0.10, cont_nom - 0.10), 0.25)
    cont_hi = cont_lo + 0.20
    cand_cont = cont_lo + u[:, 7] * (cont_hi - cont_lo)
    inc_acc = inc_lo + u[:, 8] * (inc_hi - inc_lo)
    corr = float(np.corrcoef(cand_cont, inc_acc)[0, 1])

    idc_n = idc_multiplier(wacc_n, b_n)
    idc_f = idc_multiplier(wacc_f, b_f)
    crf_n = crf(wacc_n, 10.0)
    crf_f = crf(wacc_f, 10.0)

    physics_checks: Dict[str, Any] = {"has_volatile_isotope": has_volatile, "corr_indep": round(corr, 5)}

    if arch == "AVLIS_QLADDER":
        # Zeeman scrambling check: Delta_nu_Z = 14.0 * g_J * B [GHz] (must be <= 0.35 GHz vs 0.5-2 GHz isotope shift!)
        zeeman_ghz = 14.0 * LANTHANIDE_G_J * abs(b_t)
        zeeman_ok = zeeman_ghz <= 0.35

        # Mirror metallization & multi-pass optical transit cliff
        r_eff = 0.992 if ar_curtain else 0.980
        mirror_trans = r_eff ** passes
        # Beyond 10 passes, 100-200 ns transit walk-off misses 10-50 ns multi-color pulse overlap
        overlap_eff = 1.0 if passes <= 10 else math.exp(-0.08 * (passes - 10))
        optics_ok = bool(1 <= passes <= 12 and mirror_trans >= 0.80)
        scheme_ok = scheme in ("quantum_ladder_1064nm_dump", "single_pass_opo")

        sigma_cx = (0.6 + u[:, 0] * (3.2 - 0.6)) * sigma_cx_mult
        opo_mult = 10.0 + u[:, 1] * (24.0 - 10.0)
        opo_eff = 0.10 + u[:, 2] * (0.24 - 0.10)
        vapor_util = 0.14 + u[:, 3] * (0.38 - 0.14)
        optics_uptime = 0.45 + u[:, 4] * (0.72 - 0.45)
        fiber_w_price = 0.70 + u[:, 5] * (2.20 - 0.70)
        bop_capex = 5.5 + u[:, 6] * (12.5 - 5.5)

        # Effective optical ionization saturation factor (saturates around 650 W OPO + 2500 W 1064nm dump in Q-ladder)
        if scheme == "quantum_ladder_1064nm_dump":
            sat_opo = 1.0 - math.exp(-opo_w / 260.0)
            sat_dump = 1.0 - math.exp(-dump_w / 950.0)
            pass_gain = min(1.0, (passes / 6.0) ** 0.45) * mirror_trans * overlap_eff
            ion_eff = sat_opo * sat_dump * pass_gain
        elif scheme == "single_pass_opo":
            ion_eff = (1.0 - math.exp(-opo_w / 1800.0)) * mirror_trans * overlap_eff * 0.72
        else:
            ion_eff = 0.0

        # Zeeman scrambling destroys isotopic selectivity above 0.35 GHz
        selectivity = 1.0 if zeeman_ok else math.exp(-1.5 * (zeeman_ghz - 0.35))
        util_eff = np.minimum(vapor_util * (1.45 if reflux else 1.0), 0.58)
        cx_surv = np.exp(-0.42 * sigma_cx)
        yield_g_yr = 23000.0 * util_eff * cx_surv * optics_uptime * ion_eff * selectivity / 0.815
        if demand_cap_g_yr is not None:
            yield_g_yr = np.minimum(yield_g_yr, demand_cap_g_yr)

        # Realistic industrial pulsed laser bay CapEx ($M):
        # Narrow-linewidth tunable OPO (~$2,900/W median delivered, scaling inversely with opo_eff!)
        # + synchronized pulsed 1064 nm MOPA fiber dump (~$260/W median) + Ar curtains & reflux baffles
        opo_capex_m = (opo_w / opo_eff) * (fiber_w_price * 200.0) * (opo_mult / 10.0) / 1e6
        dump_capex_m = dump_w * (fiber_w_price * 180.0) / 1e6
        laser_m = (
            opo_capex_m
            + dump_capex_m
            + (0.75 if ar_curtain else 0.15)
            + (0.60 if reflux else 0.0)
        )
        direct_m = laser_m + bop_capex
        novel_m = laser_m
        novel_share = laser_m / direct_m
        opex_m_yr = 3.0 + 0.65 * (1.0 - optics_uptime) * 4.0 + (0.0 if ar_curtain else 0.9)

        capex_noak = direct_m * epc * (1.0 + cand_cont * novel_share) * idc_n
        cost_noak = (capex_noak * crf_n + opex_m_yr) * 1e6 / np.maximum(yield_g_yr, 1.0)

        direct_foak = laser_m * 1.35 + bop_capex
        capex_foak = direct_foak * epc * (1.0 + cand_cont * novel_share) * idc_f
        cost_foak = (capex_foak * crf_f + opex_m_yr * 1.20) * 1e6 / np.maximum(yield_g_yr * 0.88, 1.0)

        physics_checks.update({
            "zeeman_ghz": round(zeeman_ghz, 4),
            "zeeman_ok": zeeman_ok,
            "mirror_trans": round(mirror_trans, 4),
            "optics_ok": optics_ok,
            "scheme_ok": scheme_ok,
            "ion_eff": round(ion_eff, 4),
        })
        physics_ok = bool(zeeman_ok and optics_ok and scheme_ok and abs(corr) < 0.05)

    elif arch == "PSP_ICRH":
        # Warm-bore REBCO solenoid 5..8 T, load-locked cassettes + decoupled effuser finisher required
        b_ok = 5.0 <= b_t <= 8.0
        scheme_ok = scheme == "decoupled_effuser_diode" and effuser and (scheme != "in_plasma_laser")
        b_arr = np.full(n_draws, b_t)
        n_plasma = 0.6 + u[:, 0] * (2.2 - 0.6)
        f_sputter = 0.10 + u[:, 1] * (0.42 - 0.10)
        eta_rec = np.clip((0.45 + u[:, 2] * (0.78 - 0.45)) * recovery_mult, 0.15, 0.95)
        tape_price = 8.0 + u[:, 3] * (26.0 - 8.0)
        built_fac = 1.5 + u[:, 4] * (3.0 - 1.5)
        uptime_base = 0.55 + u[:, 5] * (0.82 - 0.55)
        uptime_camp = uptime_base if load_lock else uptime_base * 0.62  # 168 h cold-bore vent penalty!
        bop_capex = 5.5 + u[:, 6] * (12.5 - 5.5)

        n_eff = np.minimum(n_plasma, (1.9 if effuser else 1.3) * ((b_arr / 6.0) ** 1.15))
        sput_pen = np.clip(1.0 - (0.55 if effuser else 1.45) * f_sputter, 0.20, 0.94)
        base_rate = 4900.0 if effuser else 2800.0
        yield_g_yr = base_rate * (n_eff / 1.4) * ((b_arr / 6.0) ** 0.75) * sput_pen * eta_rec * uptime_camp
        if demand_cap_g_yr is not None:
            yield_g_yr = np.minimum(yield_g_yr, demand_cap_g_yr)

        tape_km = 45.0 * ((b_t / 6.0) ** 1.35)
        mag_m = (tape_km * 1000.0 * tape_price / 1e6) * built_fac + 0.75
        rf_m = 0.95
        ll_eff_m = (0.85 if load_lock else 0.0) + (0.80 if effuser else 0.0)
        direct_m = mag_m + rf_m + ll_eff_m + bop_capex
        novel_m = mag_m + rf_m + ll_eff_m
        novel_share = novel_m / direct_m
        opex_m_yr = 3.1 + 0.85 * 8760.0 * uptime_camp * 75.0 / 1e6

        capex_noak = direct_m * epc * (1.0 + cand_cont * novel_share) * idc_n
        cost_noak = (capex_noak * crf_n + opex_m_yr) * 1e6 / np.maximum(yield_g_yr, 1.0)

        direct_foak = (mag_m + rf_m + ll_eff_m) * 1.30 + bop_capex
        capex_foak = direct_foak * epc * (1.0 + cand_cont * novel_share) * idc_f
        cost_foak = (capex_foak * crf_f + opex_m_yr * 1.15) * 1e6 / np.maximum(yield_g_yr * 0.88, 1.0)

        physics_checks.update({
            "b_solenoid_ok": b_ok,
            "load_lock_cassettes": load_lock,
            "decoupled_effuser_finisher": effuser,
            "scheme_ok": scheme_ok,
        })
        physics_ok = bool(b_ok and load_lock and scheme_ok and abs(corr) < 0.05)
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    noak_p50 = float(np.median(cost_noak))
    foak_p50 = float(np.median(cost_foak))
    inc_p50 = float(np.median(inc_acc))
    p_win_noak = float(np.mean(cost_noak < inc_acc))
    p_win_foak = float(np.mean(cost_foak < inc_acc))

    return {
        "architecture": arch,
        "physics_ok": physics_ok,
        "physics_checks": physics_checks,
        "novel_capex_p50_m": round(float(np.median(novel_m)), 3),
        "noak_p50_usd_g": round(noak_p50, 2),
        "foak_p50_usd_g": round(foak_p50, 2),
        "incumbent_p50_usd_g": round(inc_p50, 2),
        "p_win_noak": round(p_win_noak, 4),
        "p_win_foak": round(p_win_foak, 4),
    }
