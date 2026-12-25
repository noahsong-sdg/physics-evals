"""Shared coupled Cantera GRI-3.0 + 3D magpylib MHD physics engine (frozen)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import cantera as ct
import magpylib as magpy
import numpy as np

J_ENG_MAX = 150.0e6  # A/m^2
Q_THERMAL_W = 1000.0e6  # 1,000 MW_th oxy-methane
T_STAG_IN_K = 3150.0
F_FRICTION = 0.003
SIGMA_EFF = 0.80
V_DROP = 100.0
BETA_CRIT = 5.0
TAPE_I_A = 500.0  # A per 4mm REBCO tape at 20K/18T


def stadium(L: float, W: float, R: float, n_arc: int = 8) -> np.ndarray:
    hx, hy = L / 2.0 - R, W / 2.0 - R
    pts = []
    for cx, cy, a0 in ((hx, hy, 0), (-hx, hy, 90), (-hx, -hy, 180), (hx, -hy, 270)):
        for k in range(n_arc + 1):
            a = math.radians(a0 + 90.0 * k / n_arc)
            pts.append((cx + R * math.cos(a), cy + R * math.sin(a), 0.0))
    pts.append(pts[0])
    return np.array(pts, dtype=float)


def build_coils(coils_cfg: List[Dict[str, Any]], nf: int = 4) -> Tuple[magpy.Collection, float]:
    srcs = []
    tape_km = 0.0
    for c in coils_cfg:
        ni = float(c["current_MA"]) * 1.0e6
        t = float(c["pack_t_m"])
        h = float(c["pack_h_m"])
        zc = float(c["z_offset_m"])
        xm = float(c["x_center_m"])
        L = float(c["straight_m"])
        W = float(c["w_in_m"])
        R = float(c["corner_r_m"])
        # Perimeter at pack centroid (both +/-z coils)
        dl_m = 0.5 * t
        perim = 2.0 * ((L + 2 * dl_m - 2 * (R + dl_m)) + (W + 2 * dl_m - 2 * (R + dl_m))) + 2.0 * math.pi * (R + dl_m)
        tape_km += 2.0 * (abs(ni) / TAPE_I_A) * perim / 1000.0

        for sgn in (1, -1):
            z0 = zc if sgn > 0 else -zc - h
            for i in range(nf):
                dl = (i + 0.5) * t / nf
                for j in range(nf):
                    z = z0 + (j + 0.5) * h / nf
                    v = stadium(L + 2 * dl, W + 2 * dl, R + dl)
                    v[:, 0] += xm
                    v[:, 2] = z
                    srcs.append(magpy.current.Polyline(current=ni / (nf * nf), vertices=v))
    return magpy.Collection(*srcs), float(tape_km)


def compute_b_peak(col: magpy.Collection, coils_cfg: List[Dict[str, Any]], nf: int = 4) -> float:
    """Evaluate |B| symmetrically on ALL inner, outer, top, and bottom winding-pack boundary surfaces.

    Probes both +x and -x ends, both +y and -y straight legs, and all 4 corners (sx, sy in {-1, +1})
    so x-staggered or asymmetric multi-block coils have zero blind spots.
    """
    pts = []
    for c in coils_cfg:
        t, h, zc, xm = float(c["pack_t_m"]), float(c["pack_h_m"]), float(c["z_offset_m"]), float(c["x_center_m"])
        L, W, R = float(c["straight_m"]), float(c["w_in_m"]), float(c["corner_r_m"])
        for dl in (0.0, t):
            for zf in np.linspace(zc, zc + h, 9):
                for sgn in (-1.0, 1.0):
                    pts.append((xm, sgn * (W / 2.0 + dl), zf))
                    pts.append((xm + sgn * (L / 2.0 + dl), 0.0, zf))
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        pts.append((xm + sx * (L / 2.0 - R + (R + dl) * 0.7071), sy * (W / 2.0 - R + (R + dl) * 0.7071), zf))
        for zs in (zc, zc + h):
            for dl in np.linspace(0.0, t, 9):
                for sgn in (-1.0, 1.0):
                    pts.append((xm, sgn * (W / 2.0 + dl), zs))
                    pts.append((xm + sgn * (L / 2.0 + dl), 0.0, zs))
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        pts.append((xm + sx * (L / 2.0 - R + (R + dl) * 0.7071), sy * (W / 2.0 - R + (R + dl) * 0.7071), zs))
    B = col.getB(np.array(pts, dtype=float))
    return float(np.max(np.linalg.norm(B, axis=1)))


def _plasma_sigma_beta(T_k: float, p_pa: float, B_t: float, sigma_scale: float = 1.0) -> Tuple[float, float]:
    """Saha-calibrated potassium-seeded oxy-methane conductivity [S/m] and Hall parameter."""
    # Calibrated to sc-mhd oxy-methane + 1 wt% K (sigma ~ 25 S/m at 2800 K, 5 bar; ~4 S/m at 2200 K)
    T = max(T_k, 1600.0)
    p_bar = max(p_pa / 1.0e5, 0.2)
    sigma_0 = 32.0 * ((T / 2800.0) ** 10.0) * ((p_bar / 5.0) ** (-0.5))
    beta_raw = 0.55 * B_t * ((T / 2800.0) ** 0.5) / p_bar
    beff = min(beta_raw, BETA_CRIT)
    sigma = SIGMA_EFF * sigma_scale * sigma_0 * (beff / max(beta_raw, 1e-9))
    return float(max(sigma, 0.0)), float(beff)


def run_mhd_channel(
    ch_cfg: Dict[str, Any],
    b_profile_fn,
    thermal_scale: float = 1.0,
    sigma_scale: float = 1.0,
    n_steps: int = 80,
) -> Dict[str, Any]:
    """Quasi-1D constant-velocity Faraday MHD channel using Cantera GRI-3.0 shifting equilibrium."""
    gas = ct.Solution("gri30.yaml")
    p_in = float(ch_cfg["p_in_bar"]) * 1.0e5
    m_in = float(ch_cfg["mach_in"])
    K = float(ch_cfg["load_factor_k"])
    L = float(ch_cfg["length_m"])

    # Stoichiometric oxy-methane combustion products at (T_stag, p_in)
    gas.TPX = T_STAG_IN_K, p_in, "CH4:1, O2:2"
    gas.equilibrate("TP")
    gamma = float(gas.cp_mass / gas.cv_mass)
    a_stag = math.sqrt(gamma * ct.gas_constant / gas.mean_molecular_weight * T_STAG_IN_K)
    T_in = T_STAG_IN_K / (1.0 + 0.5 * (gamma - 1.0) * (m_in**2))
    gas.TP = T_in, p_in
    gas.equilibrate("TP")
    a_in = math.sqrt(float(gas.cp_mass / gas.cv_mass) * ct.gas_constant / gas.mean_molecular_weight * T_in)
    u = m_in * a_in

    # Mass flow rate from 1,000 MW_th * thermal_scale (CH4 LHV ~ 50 MJ/kg, stoich mix = 5 kg/kg CH4 -> 10 MJ/kg mix)
    mdot = (Q_THERMAL_W * thermal_scale) / 10.0e6
    rho = float(gas.density)
    h_cur = float(gas.enthalpy_mass)
    p_cur = p_in

    dx = L / n_steps
    p_elec_w = 0.0
    q_wall_w = 0.0
    max_side = 0.0
    min_mach = m_in
    b_vals = []

    for step in range(n_steps):
        x = (step + 0.5) * dx
        B = abs(float(b_profile_fn(x)))
        b_vals.append(B)
        gas.HP = h_cur, max(p_cur, 2.0e4)
        gas.equilibrate("HP")
        rho = float(gas.density)
        T = float(gas.T)
        g_loc = float(gas.cp_mass / gas.cv_mass)
        a_loc = math.sqrt(g_loc * ct.gas_constant / gas.mean_molecular_weight * T)
        mach = u / max(a_loc, 1.0)
        min_mach = min(min_mach, mach)

        area = mdot / max(rho * u, 1e-6)
        side = math.sqrt(area)
        max_side = max(max_side, side)
        dh = side
        perim = 4.0 * side

        sigma, _ = _plasma_sigma_beta(T, p_cur, B, sigma_scale=sigma_scale)
        k_eff = min(0.98, K + V_DROP / max(u * B * side, 1.0))
        if sigma >= 2.0:
            jy = sigma * u * B * (1.0 - k_eff)
            p_vol = jy * (K * u * B)
            fx = -jy * B
        else:
            p_vol = 0.0
            fx = 0.0

        # Wall heat flux (Reynolds analogy St = f/2, T_wall = 1800 K ceramic)
        q_w = 0.5 * F_FRICTION * rho * u * float(gas.cp_mass) * max(T - 1800.0, 0.0)
        dp_dx = fx - 2.0 * F_FRICTION * rho * (u**2) / max(dh, 1e-3)
        dh_dx = (-p_vol - q_w * perim / max(area, 1e-6)) / max(rho * u, 1e-6)

        p_cur += dp_dx * dx
        h_cur += dh_dx * dx
        p_elec_w += p_vol * area * dx
        q_wall_w += q_w * perim * dx
        if p_cur < 0.5e5:
            break

    b_arr = np.array(b_vals, dtype=float)
    return {
        "p_elec_mwe": float(p_elec_w * 1e-6),
        "q_wall_mw": float(q_wall_w * 1e-6),
        "p_out_bar": float(p_cur * 1e-5),
        "min_mach": float(min_mach),
        "max_side_m": float(max_side),
        "b_mean_t": float(np.mean(b_arr)) if len(b_arr) else 0.0,
        "b_min_over_mean": float(np.min(b_arr) / max(np.mean(b_arr), 1e-9)) if len(b_arr) else 0.0,
    }
