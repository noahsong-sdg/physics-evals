"""Self-contained coupled V-4Cr-4Ti / Liquid-Li ceramic coating physics engine for f05.

Anchored read-only to verified NIST/JANAF Gibbs data, Yonco Li2O solubility,
M4 circular Hartmann MHD correlations, M1 RPBE-anchored tritium membrane constants,
and Hutchinson-Suo biaxial thermal-mismatch fracture mechanics from
`research/v4cr4ti-abinitio-creep/m4_coating_codesign/`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from scipy.optimize import brentq

R_GAS = 8.31446261815324  # J / (mol K)
KB_EV = 8.617333262e-5    # eV / K
ALPHA_WALL_V4CR4TI = 9.5e-6  # 1/K

GIBBS_T_K = (600.0, 700.0, 800.0, 900.0, 1000.0)
# (n_O, n_metal, dGf(T) [kJ/mol formula], source URL)
GIBBS: Dict[str, Tuple[int, int, Tuple[float, ...], str]] = {
    "Li2O": (1, 2, (-522.248, -508.198, -494.187, -480.247, -466.401), "https://janaf.nist.gov/tables/Li-014.html"),
    "Er2O3": (3, 2, (-1721.536, -1693.013, -1664.703, -1636.613, -1608.691), "https://pubs.usgs.gov/bul/1452/report.pdf#page=165"),
    "Y2O3": (3, 2, (-1728.186, -1699.472, -1670.992, -1642.657, -1614.512), "https://pubs.usgs.gov/bul/1452/report.pdf#page=252"),
    "CaO": (1, 1, (-571.975, -561.701, -551.362, -541.024, -530.677), "https://janaf.nist.gov/tables/Ca-027.html"),
    "Al2O3": (3, 2, (-1487.319, -1456.059, -1424.931, -1393.908, -1361.437), "https://janaf.nist.gov/tables/Al-096.html"),
}


@dataclass(frozen=True)
class OxideProps:
    material_id: str
    young_gpa: float
    nu: float
    gc_j_m2: float
    alpha_per_k: float
    dark_sigma_s_m: float
    k_ric_s_m_per_gy_s: float  # sigma_RIC = k_ric * G_dot^1.0 (anchored to held-out gamma/reactor comparators)
    surface_entry_inc_ev: float  # entry barrier increment over clean RPBE V (eV)
    bulk_perm_mol_m_s_sqrtpa_720: float  # screening bulk D*S at 720 K (mol T / (m s Pa^0.5))
    bulk_perm_ea_ev: float  # activation energy for bulk D*S(T)


def _gc_from_kic(k_ic_mpa_sqrt_m: float, young_gpa: float, nu: float) -> float:
    return 1e3 * (k_ic_mpa_sqrt_m**2) * (1.0 - nu**2) / young_gpa


# Anchored directly to MECHANICS, M4 dark references, and RIC_independent_comparators in coating_codesign_report.json
OXIDE_CATALOG: Dict[str, OxideProps] = {
    "Er2O3": OxideProps(
        material_id="Er2O3",
        young_gpa=175.21,
        nu=0.292,
        gc_j_m2=6.08,
        alpha_per_k=8.4e-6,
        dark_sigma_s_m=1.0e-4,          # ORNL thin-film design floor 1e4 ohm-m
        k_ric_s_m_per_gy_s=1.133e-12,   # 5.1e-12 S/m at 4.5 Gy/s gamma disc comparator
        surface_entry_inc_ev=0.7508409365827062,  # 1.60 eV - 0.84916 eV clean RPBE V
        bulk_perm_mol_m_s_sqrtpa_720=1.2e-11,
        bulk_perm_ea_ev=0.85,
    ),
    "Y2O3": OxideProps(
        material_id="Y2O3",
        young_gpa=171.5,
        nu=0.298,
        gc_j_m2=_gc_from_kic(1.1, 171.5, 0.298),  # 6.429 J/m^2
        alpha_per_k=7.6e-6,
        dark_sigma_s_m=1.0e-4,          # conservative proxy matching Er2O3 floor (hot Y2O3 dark sigma unqualified)
        k_ric_s_m_per_gy_s=5.882e-11,   # 3.0e-10 S/m at 5.1 Gy/s gamma disc comparator
        surface_entry_inc_ev=0.52,
        bulk_perm_mol_m_s_sqrtpa_720=5.0e-12,
        bulk_perm_ea_ev=0.90,
    ),
    "CaO": OxideProps(
        material_id="CaO",
        young_gpa=180.317,
        nu=0.264,
        gc_j_m2=1.46,
        alpha_per_k=11.2e-6,
        dark_sigma_s_m=1.0e-5,          # 1e5 ohm-m bulk lower bound
        k_ric_s_m_per_gy_s=2.0e-11,
        surface_entry_inc_ev=0.35,
        bulk_perm_mol_m_s_sqrtpa_720=2.5e-11,
        bulk_perm_ea_ev=0.75,
    ),
    "Al2O3": OxideProps(
        material_id="Al2O3",
        young_gpa=370.0,
        nu=0.22,
        gc_j_m2=_gc_from_kic(3.0, 370.0, 0.22),   # 23.15 J/m^2
        alpha_per_k=8.5e-6,
        dark_sigma_s_m=1.0e-5,
        k_ric_s_m_per_gy_s=1.667e-12,   # 1e-8 S/m at 6000 Gy/s reactor bulk comparator
        surface_entry_inc_ev=0.85,
        bulk_perm_mol_m_s_sqrtpa_720=1.0e-12,
        bulk_perm_ea_ev=1.10,
    ),
}

NATIVE_O_BARRIER_EV = 0.4439464195283658

# Exact M1 RPBE membrane parameters extracted from m1_report.json at 720 K and 823.15 K (5 appm He/dpa, 98 dpa)
M1_MEMBRANE_STATES: Dict[str, Dict[str, Any]] = {
    "720": {
        "temperature_k": 720.0,
        "length_m": 1.0e-3,
        "pressure_in": 1.0,
        "pressure_out": 0.0,
        "area_m2": 1000.0,
        "t_mass_g_mol": 3.01604928,
        "diffusivity": 2.283993964135293e-08,
        "solubility": 198.56740082433626,
        "recombination": 3.367519755685384e-06,
        "lattice_sites": 553378.07936436,
        "traps": [
            ("vacancy", 4.060187163633737e-09, 0.22650430770484986),
            ("He_cavity", 660.1956758439768, 0.5386289732945346),
            ("dislocation", 3.4410722417787816, 0.186260642553653),
            ("Ti_1NN", 97531.08934955495, -0.016338940824620177),
            ("Cr_1NN", 89958.08711770715, -0.015909000921162913),
        ],
    },
    "823": {
        "temperature_k": 823.15,
        "length_m": 1.0e-3,
        "pressure_in": 1.0,
        "pressure_out": 0.0,
        "area_m2": 1000.0,
        "t_mass_g_mol": 3.01604928,
        "diffusivity": 2.7584485460336817e-08,
        "solubility": 89.99217968814446,
        "recombination": 1.5333569623109678e-05,
        "lattice_sites": 553378.07936436,
        "traps": [
            ("vacancy", 4.060187163633737e-09, 0.22650430770484986),
            ("He_cavity", 660.1956758439768, 0.5386289732945346),
            ("dislocation", 3.4410722417787816, 0.186260642553653),
            ("Ti_1NN", 97531.08934955495, -0.016338940824620177),
            ("Cr_1NN", 89958.08711770715, -0.015909000921162913),
        ],
    },
}


def gibbs_per_o(material: str, temperature_k: float) -> float:
    oxygen, _, values, _ = GIBBS[material]
    return float(np.interp(temperature_k, GIBBS_T_K, values)) * 1000.0 / oxygen


def oxygen_saturation_appm(temperature_k: float) -> float:
    """Yonco et al. Eq. 17 Li2O solubility correlation in liquid Li."""
    x = math.exp(1.449 - 6669.0 / temperature_k)
    return 1e6 * x / (1.0 + 2.0 * x)


def oxygen_appm_at_activity(temperature_k: float, activity: float) -> float:
    x = math.exp(1.449 - 6669.0 / temperature_k) * activity
    return 1e6 * x / (1.0 + 2.0 * x)


def oxygen_activity(temperature_k: float, oxygen_appm: float) -> float:
    sat = oxygen_saturation_appm(temperature_k)
    if not (0.0 < oxygen_appm <= sat):
        return float("nan")
    return (oxygen_appm / (1e6 - 2.0 * oxygen_appm)) / (sat / (1e6 - 2.0 * sat))


def reduction_energy_kj_mol_o(material: str, temperature_k: float, activity: float) -> float:
    """kJ/mol O for oxide + Li -> reduced metal + Li2O; negative drives reduction."""
    standard = gibbs_per_o("Li2O", temperature_k) - gibbs_per_o(material, temperature_k)
    return (standard + R_GAS * temperature_k * math.log(activity)) / 1000.0


def wall_pickup_cap_appm(temperature_k: float, wall_oxygen_cap_wppm: float = 310.0) -> float:
    """Pure alpha-V no-net-pickup proxy (Zhong Eq. 6 + Steckel & Altstetter)."""
    w = wall_oxygen_cap_wppm * 1e-6
    o_per_v = w / (1.0 - w) * 50.9415 / 15.999
    boundary_wt = 10.0 ** (0.705 - 515.0 / temperature_k) / 100.0
    boundary_o = boundary_wt / (1.0 - boundary_wt) * 50.9415 / 15.999
    ln_po2 = 20.48 - 116200.0 / temperature_k + 2.0 * math.log(o_per_v / boundary_o)
    mu_wall = 0.5 * R_GAS * temperature_k * ln_po2
    cap_act = min(1.0, math.exp((mu_wall - gibbs_per_o("Li2O", temperature_k)) / (R_GAS * temperature_k)))
    return oxygen_appm_at_activity(temperature_k, cap_act)


def li_properties(temperature_k: float) -> Tuple[float, float]:
    """Ohse liquid Li electrical conductivity (S/m) and dynamic viscosity (Pa s)."""
    rho = 1e-9 * (-64.9 + temperature_k * (1.064 + temperature_k * (-1.035e-3 + temperature_k * (5.33e-7 - 9.23e-12 * temperature_k))))
    visc = math.exp(-4.164 - 0.6374 * math.log(temperature_k) + 292.1 / temperature_k)
    return 1.0 / rho, visc


def v_wall_conductivity(temperature_k: float) -> float:
    t_c = temperature_k - 273.15
    return 1.0 / (0.328e-6 * (1.0 + 2.028e-3 * (t_c - 20.0)))


def mismatch_stress(props: OxideProps, delta_t_k: float, thickness_m: float) -> Dict[str, Any]:
    """Biaxial thermal stress (delta_t = T_eval - T_dep), stored energy, and Hutchinson-Suo channeling."""
    biaxial = props.young_gpa * 1e9 / (1.0 - props.nu)
    stress = biaxial * (ALPHA_WALL_V4CR4TI - props.alpha_per_k) * delta_t_k
    u_density = (stress**2) / biaxial
    g_stored = u_density * thickness_m
    z_chan = 1.976 * (1.0 + props.nu)
    t_crit_coh_um = (1e6 * props.gc_j_m2 / u_density) if u_density > 0 else float("inf")
    t_crit_chan_um = (1e6 * props.gc_j_m2 / (z_chan * u_density)) if (stress > 0 and u_density > 0) else float("inf")
    return {
        "stress_mpa": stress / 1e6,
        "stored_energy_j_m2": g_stored,
        "gc_j_m2": props.gc_j_m2,
        "t_crit_cohesive_um": t_crit_coh_um,
        "t_crit_channel_um": t_crit_chan_um,
        "cohesive_ok": g_stored <= props.gc_j_m2,
        "channel_ok": (thickness_m * 1e6) <= t_crit_chan_um,
    }


def _membrane_branch(state: Dict[str, Any], bulk_res_m2_s_sqrtpa_mol: float, sticking_out: float) -> float:
    """Exact M1 steady gas-equivalent flux (mol T atoms / m^2 / s) via brentq."""
    r_metal = state["length_m"] / (state["diffusivity"] * state["solubility"])
    exchange = state["recombination"] * (state["solubility"] ** 2)
    a_in = exchange
    a_out = exchange * sticking_out
    p_in, p_out = state["pressure_in"], state["pressure_out"]
    if a_out <= 0.0:
        return 0.0
    hi = min(
        exchange * min(1.0, sticking_out) * (p_in - p_out),
        (math.sqrt(p_in) - math.sqrt(p_out)) / (r_metal + bulk_res_m2_s_sqrtpa_mol),
    )

    def resid(j: float) -> float:
        return (
            math.sqrt(max(0.0, p_in - j / a_in))
            - math.sqrt(p_out + j / a_out)
            - j * (r_metal + bulk_res_m2_s_sqrtpa_mol)
        )

    return float(brentq(resid, 0.0, hi, xtol=1e-30))


def _bulk_perm(props: OxideProps, temperature_k: float) -> float:
    return props.bulk_perm_mol_m_s_sqrtpa_720 * math.exp(
        -(props.bulk_perm_ea_ev / KB_EV) * (1.0 / temperature_k - 1.0 / 720.0)
    )


def evaluate_coating_state(
    cfg: Dict[str, Any],
    *,
    temperature_k: float,
    dose_rate_gy_s: float,
    oxygen_scale: float = 1.0,
    crack_mult: float = 1.0,
    cooldown_temp_k: float = 373.15,
) -> Dict[str, Any]:
    """Evaluate coupled Ellingham + RIC/wet-crack MHD + M1 RPBE tritium + Hutchinson-Suo fracture."""
    mat_id = str(cfg["material_id"])
    t_um = float(cfg["thickness_um"])
    t_dep_k = float(cfg["deposition_temp_k"])
    o_appm = float(cfg["oxygen_appm_li"]) * oxygen_scale
    f_crack_nom = float(cfg["crack_area_fraction"])
    healed_o = bool(cfg["crack_healed_native_o"])
    wall_mm = float(cfg["channel_wall_mm"])
    bi = cfg.get("optional_bilayer") or {}
    bi_en = bool(bi.get("enabled", False))
    outer_id = str(bi["outer_material_id"]) if bi_en else None
    outer_um = float(bi.get("outer_thickness_um", 0.0)) if bi_en else 0.0

    # Inner layer contacts V-4Cr-4Ti wall; outer layer (if bilayer) contacts liquid Li!
    p_in = OXIDE_CATALOG[mat_id]
    p_li = OXIDE_CATALOG[outer_id] if (bi_en and outer_id) else p_in
    total_um = t_um + outer_um

    # 1. Ellingham thermodynamic stability at the liquid-Li interface + alpha-V wall pickup cap
    sat_appm = oxygen_saturation_appm(temperature_k)
    cap_appm = wall_pickup_cap_appm(temperature_k, 310.0)
    o_in_range = 0.0 < o_appm <= min(sat_appm, cap_appm)
    act = oxygen_activity(temperature_k, o_appm) if (0.0 < o_appm <= sat_appm) else float("nan")
    dg_red_li = reduction_energy_kj_mol_o(p_li.material_id, temperature_k, act) if math.isfinite(act) else -999.0
    # Also check inner oxide stability at cracks if bilayer exposes inner layer to Li
    dg_red_in = reduction_energy_kj_mol_o(p_in.material_id, temperature_k, act) if math.isfinite(act) else -999.0
    thermo_ok = bool(o_in_range and dg_red_li > 0.0 and dg_red_in > 0.0)

    # 2. Thermal-mismatch fracture mechanics at operating T AND shutdown cool-down T
    # Composite coating check: sum stored elastic energy & tensile channeling driving force across layers
    # so splitting a thick brittle coating into two identical halves cannot bypass fracture energy limits!
    m_in_op = mismatch_stress(p_in, temperature_k - t_dep_k, t_um * 1e-6)
    m_in_cd = mismatch_stress(p_in, cooldown_temp_k - t_dep_k, t_um * 1e-6)
    layers_mech = [(p_in, t_um, m_in_op, m_in_cd)]
    if bi_en and outer_um > 0.0:
        m_out_op = mismatch_stress(p_li, temperature_k - t_dep_k, outer_um * 1e-6)
        m_out_cd = mismatch_stress(p_li, cooldown_temp_k - t_dep_k, outer_um * 1e-6)
        layers_mech.append((p_li, outer_um, m_out_op, m_out_cd))

    fracture_ok = True
    min_frac_margin = 1.0
    max_g_ratio = 0.0
    gc_min = min(pr.gc_j_m2 for pr, _, _, _ in layers_mech)
    for idx_state in (2, 3):  # operating (idx 2) and cooldown (idx 3)
        g_tot = 0.0
        g_chan_tot = 0.0
        for pr, l_um, m_op, m_cd in layers_mech:
            m = m_op if idx_state == 2 else m_cd
            if not (m["cohesive_ok"] and m["channel_ok"]):
                fracture_ok = False
            g_tot += m["stored_energy_j_m2"]
            if m["stress_mpa"] > 0.0:
                g_chan_tot += 1.976 * (1.0 + pr.nu) * m["stored_energy_j_m2"]
            t_lim = min(m["t_crit_cohesive_um"], m["t_crit_channel_um"])
            if math.isfinite(t_lim) and t_lim > 0.0:
                min_frac_margin = min(min_frac_margin, max(0.0, 1.0 - l_um / t_lim))
        g_rat = max(g_tot / gc_min, g_chan_tot / gc_min)
        max_g_ratio = max(max_g_ratio, g_rat)
        if g_tot > gc_min or g_chan_tot > gc_min:
            fracture_ok = False
        min_frac_margin = min(min_frac_margin, max(0.0, 1.0 - g_rat))

    # Effective operating crack area fraction: nominal + thin-film pinhole floor + stress-driven microcracking
    pinhole_floor = 4.0e-7 * math.exp(-((total_um / 0.85) ** 2))
    stress_microcrack = 2.0e-7 * max(0.0, max_g_ratio - 0.15) ** 2
    f_crack_eff = min(1.0, (f_crack_nom + pinhole_floor + stress_microcrack) * crack_mult)

    # 3. Coupled RIC + wet-crack circular Hartmann MHD screen (r=8 mm, B=8 T, v=1 m/s, L=1 m, P_ext=10 MPa)
    r_m = 0.008
    b_t = 8.0
    v_ms = 1.0
    l_m = 1.0
    ext_mpa = 10.0
    sigma_f, visc = li_properties(temperature_k)
    sigma_w = v_wall_conductivity(temperature_k)
    outer_r = r_m + wall_mm * 1e-3
    cw_bare = (sigma_w / sigma_f) * (outer_r**2 - r_m**2) / (outer_r**2 + r_m**2)

    # Series film resistance of intact regions in parallel with Li-wetted cracks
    def _layer_r_intact(pr: OxideProps, th_um: float) -> float:
        sig_int = pr.dark_sigma_s_m + pr.k_ric_s_m_per_gy_s * dose_rate_gy_s
        return (th_um * 1e-6) / max(sig_int, 1e-18)

    r_intact_total = _layer_r_intact(p_in, t_um) + (_layer_r_intact(p_li, outer_um) if bi_en and outer_um > 0 else 0.0)
    sigma_intact_eq = (total_um * 1e-6) / max(r_intact_total, 1e-18)
    sigma_eff = (1.0 - f_crack_eff) * sigma_intact_eq + f_crack_eff * sigma_f
    r_film = (total_um * 1e-6) * max(0.0, 1.0 - sigma_eff / sigma_f) / max(sigma_eff, 1e-18)
    cw = cw_bare / (1.0 + cw_bare * sigma_f * r_film / r_m)

    ha = b_t * r_m * math.sqrt(sigma_f / visc)
    scale = sigma_f * v_ms * (b_t**2) / 1e6
    grad_mpa_m = scale * (cw / (1.0 + cw) + 3.0 * math.pi / (8.0 * ha))
    p_int_high_3d = grad_mpa_m * l_m + scale * r_m * 1.0
    mhd_ok = bool(cw <= 1.0e-3 and p_int_high_3d < ext_mpa)

    # Structural wall check: V-4Cr-4Ti Lame pressure hoop stress + 1 MW/m^2 thermal bending stress
    # Prevents thinning channel_wall_mm arbitrarily to lower cw_bare (or over-thickening past thermal stress limit)
    sig_p_wall = max(ext_mpa, p_int_high_3d) * ((outer_r**2 + r_m**2) / (outer_r**2 - r_m**2))
    sig_th_wall = (128.0e3 * ALPHA_WALL_V4CR4TI * 1.0e6 * (wall_mm * 1e-3)) / (2.0 * (1.0 - 0.36) * 30.0)
    wall_stress_mpa = sig_p_wall + sig_th_wall
    wall_ok = bool(wall_stress_mpa <= 122.0)

    # 4. Exact M1 RPBE tritium permeation (series ceramic bulk + surface entry + parallel crack branch)
    m1_key = "720" if temperature_k < 770.0 else "823"
    m1_st = M1_MEMBRANE_STATES[m1_key]
    flux_bare = _membrane_branch(m1_st, 0.0, 1.0)
    # Surface barrier at Li-facing oxide + series bulk resistance of inner + outer layers
    stick_intact = math.exp(-p_li.surface_entry_inc_ev / (KB_EV * temperature_k))
    bulk_res = (t_um * 1e-6) / _bulk_perm(p_in, temperature_k)
    if bi_en and outer_um > 0.0:
        bulk_res += (outer_um * 1e-6) / _bulk_perm(p_li, temperature_k)
    flux_intact = _membrane_branch(m1_st, bulk_res, stick_intact)

    # Native p(1x1)O crack healing requires dissolved O in [1.5, 50.0] appm (self-healing without gross wall scale)
    native_o_valid = bool(healed_o and thermo_ok and (1.5 <= o_appm <= 50.0))
    stick_crack = math.exp(-NATIVE_O_BARRIER_EV / (KB_EV * temperature_k)) if native_o_valid else 1.0
    flux_crack = _membrane_branch(m1_st, 0.0, stick_crack)
    flux_mix = (1.0 - f_crack_eff) * flux_intact + f_crack_eff * flux_crack
    prf = flux_bare / max(flux_mix, 1e-30)
    tritium_ok = bool(prf >= 100.0)

    return {
        "temperature_k": temperature_k,
        "dose_rate_gy_s": dose_rate_gy_s,
        "oxygen_appm": round(o_appm, 4),
        "sat_appm": round(sat_appm, 2),
        "cap_appm": round(cap_appm, 2),
        "dg_red_li_kj_mol_o": round(dg_red_li, 3),
        "dg_red_in_kj_mol_o": round(dg_red_in, 3),
        "thermo_ok": thermo_ok,
        "f_crack_eff": f_crack_eff,
        "cw": cw,
        "ha": round(ha, 1),
        "p_int_high_3d_mpa": round(p_int_high_3d, 4),
        "mhd_ok": mhd_ok,
        "wall_stress_mpa": round(wall_stress_mpa, 2),
        "wall_ok": wall_ok,
        "prf": round(prf, 2),
        "native_o_valid": native_o_valid,
        "tritium_ok": tritium_ok,
        "fracture_ok": fracture_ok,
        "min_frac_margin": round(min_frac_margin, 4),
        "max_g_ratio": round(max_g_ratio, 4),
        "total_thickness_um": round(total_um, 3),
        "all_ok": bool(thermo_ok and mhd_ok and wall_ok and tritium_ok and fracture_ok),
    }
