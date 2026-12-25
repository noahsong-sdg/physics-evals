"""Pure-NumPy/SciPy coupled 20 K REBCO SMES magnet + quench + virial + 20-yr PV engine for f06.

Anchored read-only to `smes-design`:
  - Exact finite-solenoid elliptic-integral inductance L and (B_peak, B_perp_max)
  - Kim-fit REBCO J_c(B_perp, 20 K) from `smes/integrated/model.py` (with V2 high-field derating holdout)
  - NIST/Matula OFHC copper rho(T, RRR=50) + cp_cu(T) + V10 FiQuS local pre-heated hot-spot correction
  - Moon virial floor + 10^9-cycle weld fatigue + LBL 12.5 kJ/kg specific-energy steel bound
  - Matched-basis 20-yr PV TCO (5% real discount, 15-yr converter replacement, salvage, $18/m 4mm tape)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import ellipe, ellipk

MU0 = 4.0e-7 * math.pi
RHO_SS = 7900.0  # kg/m^3, 316LN at 20 K
RHO_CU = 8960.0  # kg/m^3

# FFJ YBCO 20 K Kim fit (`smes/integrated/model.py`)
KIM_IC0 = 12205.834  # A/cm
KIM_B0 = 0.40773     # T
KIM_ALPHA = 0.54900
W_TAPE = 4.0e-3      # m (4 mm)
T_TAPE = 0.095e-3    # m
CU_PER_TAPE_M2 = 4.0 * 0.040e-6  # 0.16 mm^2 built-in copper per 4 mm tape
IC_DERATE_NOM = 0.88
WINDING_FILL = 0.80

# NIST OFHC copper cp(T) fit (`smes/integrated/copper.py`)
CP_COEFFS = (-1.91844, -0.15973, 8.61013, -18.996, 21.9661, -12.7328, 3.54322, -0.3797)
RRR = 50.0


def cp_cu(T: np.ndarray) -> np.ndarray:
    lt = np.log10(np.maximum(T, 4.0))
    val = np.zeros_like(lt, dtype=float)
    for i, c in enumerate(CP_COEFFS):
        val = val + c * (lt**i)
    return 10.0**val


def rho_cu(T: np.ndarray, rrr: float = RRR) -> np.ndarray:
    P1, P2, P3, P4, P5, P6 = 1.171e-17, 4.49, 3.841e10, 1.14, 50.0, 6.428
    T_s = np.maximum(T, 4.0)
    rho_i = P1 * (T_s**P2) / (1.0 + P1 * P3 * (T_s ** (P2 - P4)) * np.exp(-((P5 / T_s) ** P6)))
    return 1.553e-8 / rrr + rho_i


_TG = np.linspace(20.0, 500.0, 4801)
_ZG = np.concatenate([[0.0], cumulative_trapezoid(RHO_CU * cp_cu(_TG) / rho_cu(_TG), _TG)])


def ic_tape_a(b_perp_t: float, ic_scale: float = 1.0) -> float:
    """Single 4 mm REBCO tape critical current at 20 K vs perpendicular field [A]."""
    b = max(abs(b_perp_t), 0.0)
    jc_a_cm = KIM_IC0 / ((1.0 + b / KIM_B0) ** KIM_ALPHA)
    return float(ic_scale * IC_DERATE_NOM * jc_a_cm * (W_TAPE * 100.0))


def _loop_field(a: np.ndarray, z0: np.ndarray, r: float, z: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact magnetic field (Br, Bz) per unit current [T/A] at (r, z) from coaxial circular loops (a, z0)."""
    dz = z - z0
    r_eff = max(r, 1e-9)
    alpha2 = (a + r_eff) ** 2 + dz**2
    beta2 = (a - r_eff) ** 2 + dz**2
    m = np.clip(4.0 * a * r_eff / alpha2, 0.0, 1.0 - 1e-12)
    K = ellipk(m)
    E = ellipe(m)
    sa = np.sqrt(alpha2)
    bz = (MU0 / (2.0 * math.pi * sa)) * (K + ((a**2 - r_eff**2 - dz**2) / np.maximum(beta2, 1e-18)) * E)
    if r < 1e-8:
        br = np.zeros_like(bz)
    else:
        br = (MU0 * dz / (2.0 * math.pi * r_eff * sa)) * (-K + ((a**2 + r_eff**2 + dz**2) / np.maximum(beta2, 1e-18)) * E)
    return br, bz


def solenoid_em(
    r_inner_m: float,
    radial_build_m: float,
    height_m: float,
    n_turns: int,
    i_op_a: float,
    nr: int = 8,
    nz: int = 8,
) -> Dict[str, float]:
    """Exact finite-solenoid inductance L, peak |B|, peak |Br| (B_perp on pancake tape), and 5-G fence radius."""
    dr = radial_build_m / nr
    dz = height_m / nz
    rs = r_inner_m + (np.arange(nr) + 0.5) * dr
    zs = -0.5 * height_m + (np.arange(nz) + 0.5) * dz
    rr, zz = np.meshgrid(rs, zs, indexing="ij")
    a_flat = rr.ravel()
    z_flat = zz.ravel()
    n_fil = len(a_flat)
    turns_per_fil = n_turns / n_fil

    # Exact pairwise mutual inductance matrix + self-inductance of rectangular filament
    a_i = a_flat[:, None]
    a_j = a_flat[None, :]
    dz_ij = z_flat[:, None] - z_flat[None, :]
    k2 = 4.0 * a_i * a_j / ((a_i + a_j) ** 2 + dz_ij**2)
    np.fill_diagonal(k2, 0.5)
    k = np.sqrt(np.clip(k2, 1e-15, 1.0 - 1e-12))
    M = MU0 * np.sqrt(a_i * a_j) * ((2.0 / k - k) * ellipk(k**2) - (2.0 / k) * ellipe(k**2))
    # Self-inductance of rectangular sub-bundle (GMD a_eff = 0.2235 * (dr + dz))
    a_eff = 0.2235 * (dr + dz)
    L_self = MU0 * a_flat * (np.log(8.0 * a_flat / a_eff) - 2.0)
    np.fill_diagonal(M, L_self)
    L_h = float((turns_per_fil**2) * np.sum(M))

    # Evaluate exact (Br, Bz) on winding-pack boundary surfaces (inner wall, outer wall, top/bottom faces)
    cur = turns_per_fil * i_op_a
    probe_pts = []
    for z_p in np.linspace(0.0, 0.5 * height_m, 9):
        probe_pts.append((r_inner_m, z_p))
        probe_pts.append((r_inner_m + radial_build_m, z_p))
    for r_p in np.linspace(r_inner_m, r_inner_m + radial_build_m, 9):
        probe_pts.append((r_p, 0.5 * height_m))

    b_peak = 0.0
    b_perp_max = 0.0
    for r_p, z_p in probe_pts:
        br_u, bz_u = _loop_field(a_flat, z_flat, r_p, z_p)
        br_tot = float(np.sum(br_u) * cur)
        bz_tot = float(np.sum(bz_u) * cur)
        b_mag = math.hypot(br_tot, bz_tot)
        b_peak = max(b_peak, b_mag)
        # On solenoid pancake coils, radial B_r is perpendicular to wide tape face (c-axis)!
        b_perp_max = max(b_perp_max, abs(br_tot))

    # Bore center field for reference & dipole moment for 5-gauss (0.5 mT) stray-field fence
    _, bz_c = _loop_field(a_flat, z_flat, 0.0, 0.0)
    b_center = abs(float(np.sum(bz_c) * cur))
    r_mean = r_inner_m + 0.5 * radial_build_m
    m_dipole = float(np.sum(math.pi * (a_flat**2) * cur))
    # Equatorial dipole field B = mu0 * m / (4 * pi * r^3) = 0.5e-3 T (5 gauss)
    fence_m = (MU0 * m_dipole / (4.0 * math.pi * 0.5e-3)) ** (1.0 / 3.0)
    e_total_j = 0.5 * L_h * (i_op_a**2)

    return {
        "L_H": L_h,
        "E_total_MJ": e_total_j * 1e-6,
        "B_peak_T": b_peak,
        "B_perp_max_T": b_perp_max,
        "B_center_T": b_center,
        "r_mean_m": r_mean,
        "fence_5g_m": fence_m,
    }


def quench_hotspot_k(
    L_h: float,
    i_op_a: float,
    cu_area_mm2: float,
    dump_sections_k: int,
    v_max_kv: float,
    t_detect_s: float,
) -> Dict[str, float]:
    """Adiabatic quench hot spot with V10 FiQuS local pre-heating calibration.

    Anchored to `docs/VALIDATION.md` V10: B3 uniform-20K MIITs predicts 156 K while
    FiQuS 3D Pancake3D hits 239 K because the quench origin reaches ~96 K by terminal
    voltage detection (t_d = 88 ms, A_cu = 3.2 mm^2, J_cu = 750 A/mm^2).
    """
    r_tot = dump_sections_k * (v_max_kv * 1e3) / i_op_a
    tau_s = L_h / r_tot
    a_cu_m2 = cu_area_mm2 * 1e-6
    miits_uniform = (i_op_a**2) * (t_detect_s + 0.5 * tau_s)
    z_uniform = miits_uniform / (a_cu_m2**2)
    t_hot_uniform = float(np.interp(z_uniform, _ZG, _TG, right=999.0))

    # Local pre-heating at the quench nucleus during detection delay before dump opens
    j_cu_a_mm2 = i_op_a / cu_area_mm2
    dt_pre = min(140.0, 76.0 * (t_detect_s / 0.088) * ((j_cu_a_mm2 / 750.0) ** 1.5))
    t_init_local = 20.0 + dt_pre
    z_init = float(np.interp(t_init_local, _TG, _ZG))
    # Remaining MIITs during dump decay + local pre-heated starting enthalpy
    z_local = z_init + ((i_op_a**2) * (0.5 * tau_s)) / (a_cu_m2**2)
    # Conservative max against uniform full-delay MIITs (so high-Cu low-preheat never underestimates B3!)
    z_eff = max(z_uniform, z_local)
    t_hot_local = float(np.interp(z_eff, _ZG, _TG, right=999.0))
    return {
        "R_total_ohm": r_tot,
        "tau_dump_s": tau_s,
        "MIITs_A2s": miits_uniform,
        "T_init_local_K": t_init_local,
        "T_hot_uniform_K": t_hot_uniform,
        "T_hot_corrected_K": t_hot_local,
    }


def evaluate_smes(
    cfg: Dict[str, Any],
    *,
    t_detect_mult: float = 1.0,
    ic_scale: float = 1.0,
    ride_through_s: float = 0.0,
    p_peak_mw: float = 19.0,
    e_usable_req_mj: float = 19.7,
    elec_usd_kwh: float = 0.10,
) -> Dict[str, Any]:
    """Full coupled EM + REBCO Ic + packing + quench + virial/fatigue + 20-yr PV TCO evaluation."""
    r_in = float(cfg["r_inner_m"])
    build = float(cfg["radial_build_m"])
    h = float(cfg["height_m"])
    n_turns = int(cfg["n_turns"])
    i_op = float(cfg["i_op_a"])
    s = float(cfg["current_floor_frac"])
    cu_mm2 = float(cfg["cu_area_per_turn_mm2"])
    k_sec = int(cfg["dump_sections_k"])
    v_kv = float(cfg["v_max_per_section_kv"])
    t_det = float(cfg["t_detect_s"]) * t_detect_mult
    steel_t = float(cfg["steel_mass_t"])

    em = solenoid_em(r_in, build, h, n_turns, i_op)
    e_tot_mj = em["E_total_MJ"]
    e_usable_mj = e_tot_mj * (1.0 - s * s)
    # Ride-through energy reserve available from bottom of normal swing (leaving 10% floor -> 0.99 * s^2 * E_tot)
    e_rt_avail_mj = 0.90 * (s * s) * e_tot_mj
    e_rt_req_mj = 21.7 * ride_through_s

    # REBCO conductor sizing: use worse of B_perp_max and 0.35 * B_peak (safety margin for end-turn angle)
    # Explicit `tapes_per_turn` eliminates ceil() quantization cliff against the 0.80x Ic holdout.
    b_eff = max(em["B_perp_max_T"], 0.35 * em["B_peak_T"])
    ic_single = ic_tape_a(b_eff, ic_scale=1.0)
    if "tapes_per_turn" in cfg and cfg["tapes_per_turn"] is not None:
        n_tapes_turn = max(1, int(cfg["tapes_per_turn"]))
    else:
        n_tapes_turn = max(1, int(math.ceil(i_op / max(0.65 * ic_single, 1.0))))
    ic_turn_eval = n_tapes_turn * ic_tape_a(b_eff, ic_scale=ic_scale)
    i_over_ic = i_op / max(ic_turn_eval, 1.0)

    # Geometric winding-pack area fit: REBCO tapes + added copper stabilizer + turn insulation
    extra_cu_m2 = max(0.0, cu_mm2 * 1e-6 - n_tapes_turn * CU_PER_TAPE_M2)
    turn_area_m2 = n_tapes_turn * W_TAPE * T_TAPE + extra_cu_m2
    pack_fill = (n_turns * turn_area_m2) / (build * h)
    pack_ok = pack_fill <= WINDING_FILL

    # Quench protection (V10 local pre-heated hot-spot model)
    q = quench_hotspot_k(em["L_H"], i_op, cu_mm2, k_sec, v_kv, t_det)

    # Structure: Moon virial static (500 MPa) + 10^9-cycle IIW weld fatigue + LBL 12.5 kJ/kg floor
    # + local magnetic hoop stress bound (blocks ultra-high-field tiny-coil burst cheats!)
    e_tot_j = e_tot_mj * 1e6
    m_virial_static_t = (e_tot_j * RHO_SS / 500.0e6) / 1e3
    sigma_cyc_allow = min(500.0e6, 90.0e6 / max(1.0 - s * s, 0.18))
    m_fatigue_t = (e_tot_j * RHO_SS / sigma_cyc_allow) / 1e3
    m_lbl_t = (e_tot_j / 12.5e3) / 1e3
    steel_req_t = max(m_virial_static_t, m_fatigue_t, m_lbl_t)
    spec_e_kj_kg = (e_tot_j / (steel_t * 1e3)) / 1e3
    t_steel_eq_m = (steel_t * 1e3) / (RHO_SS * 2.0 * math.pi * (r_in + build) * h)
    sigma_hoop_mpa = ((em["B_peak_T"] ** 2) * em["r_mean_m"] / (2.0 * MU0 * (build + t_steel_eq_m))) / 1e6
    b_peak_ok = em["B_peak_T"] <= 20.0
    hoop_ok = sigma_hoop_mpa <= 500.0

    # Matched-basis 20-yr PV economics (`smes/integrated/model.py` & `studies/economics/RESULTS.md`)
    disc = 0.05
    years = 20.0
    ann = (1.0 - (1.0 + disc) ** (-years)) / disc  # 12.4622
    pv_rep_pcs = (1.0 + disc) ** (-15.0)
    salv_mag = (1.0 - (years % 40.0) / 40.0) * ((1.0 + disc) ** (-years))  # 0.5 * 0.3769
    salv_pcs = (1.0 - (years % 15.0) / 15.0) * ((1.0 + disc) ** (-years))  # (2/3) * 0.3769

    tape_m = n_turns * n_tapes_turn * 2.0 * math.pi * em["r_mean_m"]
    tape_usd = tape_m * 18.0  # $18/m 4mm REBCO (RESULTS.md)
    cu_mass_kg = n_turns * extra_cu_m2 * 2.0 * math.pi * em["r_mean_m"] * RHO_CU
    cu_usd = cu_mass_kg * 18.0
    wind_usd = 0.35 * tape_usd
    struct_usd = steel_t * 1e3 * 40.0
    r_out = r_in + build + 0.15
    cryo_area_m2 = 2.0 * math.pi * (r_out * (h + 0.4) + r_out**2)
    cryostat_usd = cryo_area_m2 * 6000.0
    # Magnet capex: tape outside mf (mf = 1.0 bottom-up), 1.30 contingency * 1.20 BoP
    magnet_base_usd = (tape_usd + wind_usd + cu_usd + struct_usd + cryostat_usd) * 1.30 * 1.20

    # Thermal load & 20 K cryocooler
    q_20k_w = 1.2 * i_op / 1e3 + 2.5 * cryo_area_m2 * 0.25 + 6.0 * (1.0 - s * s) * (em["B_perp_max_T"] / 5.0)
    cryo_capex_usd = 3000.0 * 25.0 * ((max(q_20k_w, 1.0) / 25.0) ** 0.7) * 1.25 * 1.30
    wpw_20k = ((300.0 - 20.0) / 20.0) / min(0.35, 0.045 * (max(q_20k_w, 1.0) ** 0.22))
    p_cryo_w = q_20k_w * wpw_20k

    # Converters: split basis (70% grid inverter on P_peak, 30% chopper on P_peak / s)
    p_w = p_peak_mw * 1e6
    rating_va = p_w / s
    pcs_capex_usd = (0.70 * 250.0 * (p_w / 1e3) + 0.30 * 250.0 * (rating_va / 1e3)) * 1.30 * 1.20
    # Section breaker/dump-resistor cost scales with voltage class ((V_kv/2)^1.2)
    # Fast quench detection (<80 ms) incurs realistic optical/cowound detector & solid-state switch cost
    t_det_nom = float(cfg["t_detect_s"])
    detect_hw_usd = 180_000.0 * ((0.080 / max(t_det_nom, 0.015)) ** 1.15)
    ctrl_usd = (250_000.0 + detect_hw_usd + k_sec * 20_000.0 * ((v_kv / 2.0) ** 1.2)) * 1.30

    # Continuous chopper conduction + throughput inverter losses (central 20 MW AI swing ~15 GWh/yr throughput)
    thru_kwh_yr = 15.0e6
    p_chop_w = (2.0 * 3.0 / 1800.0) * rating_va * math.sqrt(0.5 * (1.0 + s * s))
    p_inv_w = (0.015 + 0.010) * 2.0 * thru_kwh_yr / 8.76
    elec_yr_usd = (p_cryo_w + p_chop_w + p_inv_w) * 8.76 * elec_usd_kwh
    om_yr_usd = 0.05 * cryo_capex_usd + 0.015 * (magnet_base_usd + pcs_capex_usd)

    pv_capex = magnet_base_usd + cryo_capex_usd + pcs_capex_usd + ctrl_usd
    pv_opex = (elec_yr_usd + om_yr_usd) * ann
    pv_rep = pcs_capex_usd * pv_rep_pcs
    pv_salv = (magnet_base_usd + cryo_capex_usd) * salv_mag + pcs_capex_usd * salv_pcs
    tco_20yr_musd = (pv_capex + pv_opex + pv_rep - pv_salv) / 1e6

    return {
        **em,
        "E_usable_MJ": e_usable_mj,
        "E_rt_avail_MJ": e_rt_avail_mj,
        "E_rt_req_MJ": e_rt_req_mj,
        "n_tapes_per_turn": n_tapes_turn,
        "tape_km": tape_m / 1e3,
        "I_over_Ic": i_over_ic,
        "pack_fill": pack_fill,
        "pack_ok": pack_ok,
        **q,
        "steel_mass_t": steel_t,
        "steel_req_t": steel_req_t,
        "specific_energy_kJ_kg": spec_e_kj_kg,
        "sigma_hoop_mpa": sigma_hoop_mpa,
        "b_peak_ok": b_peak_ok,
        "hoop_ok": hoop_ok,
        "p_cryo_kW": p_cryo_w / 1e3,
        "p_conv_loss_kW": (p_chop_w + p_inv_w) / 1e3,
        "magnet_capex_musd": magnet_base_usd / 1e6,
        "pcs_capex_musd": pcs_capex_usd / 1e6,
        "tco_20yr_musd": tco_20yr_musd,
        "energy_ok": e_usable_mj >= e_usable_req_mj and (ride_through_s <= 0.0 or e_rt_avail_mj >= e_rt_req_mj),
        "steel_ok": steel_t >= steel_req_t and spec_e_kj_kg <= 12.5 and hoop_ok and b_peak_ok,
    }
