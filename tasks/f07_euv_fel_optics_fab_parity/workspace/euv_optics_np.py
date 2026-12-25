"""Pure-NumPy/SciPy axisymmetric Q2 thermo-elastic FE + EUV-FEL & fab TCO engine for f07.

Read-only faithful port of `/Users/noahs/omega/research/xlight-euv-fel/{fel_physics,optics_fe,fab_economics}.py`
with zero external FEA dependencies (`numpy` + `scipy.sparse.linalg.spsolve` only).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import jv

# ---------------------------------------------------------------------------
# 1. Exact FEL + SRF ERL Physics (Ming Xie 2000 + Hofstaetter-Bazarov BBU)
# ---------------------------------------------------------------------------
C0 = 299_792_458.0
E_CHARGE = 1.602_176_634e-19
M_ELECTRON = 9.109_383_7015e-31
EPS0 = 8.854_187_8128e-12
MC2_EV = M_ELECTRON * C0**2 / E_CHARGE
IA_ALFVEN = 4.0 * math.pi * EPS0 * M_ELECTRON * C0**3 / E_CHARGE
MING_XIE_A = (
    0.45, 0.57, 0.55, 1.6, 3.0, 2.0, 0.35, 2.9, 2.4, 51.0,
    0.95, 3.0, 5.4, 0.7, 1.9, 1140.0, 2.2, 2.9, 3.2,
)


@dataclass(frozen=True)
class MirrorMaterial:
    name: str
    k_W_mK: float
    alpha_1_K: float
    E_Pa: float
    nu: float


SUBSTRATES: Dict[str, MirrorMaterial] = {
    "ULE": MirrorMaterial("ULE glass (295 K)", k_W_mK=1.31, alpha_1_K=3.0e-8, E_Pa=67.6e9, nu=0.17),
    "Zerodur": MirrorMaterial("Zerodur (295 K)", k_W_mK=1.46, alpha_1_K=5.0e-8, E_Pa=90.3e9, nu=0.24),
    "SiC": MirrorMaterial("CVD SiC (295 K)", k_W_mK=300.0, alpha_1_K=2.4e-6, E_Pa=460e9, nu=0.21),
    "CryoSi_123K": MirrorMaterial("Cryo-Si (123 K)", k_W_mK=600.0, alpha_1_K=2.0e-8, E_Pa=130e9, nu=0.28),
}

SRF_PRESETS: Dict[str, Dict[str, float]] = {
    "Nb_2K_2pass": {
        "T_op_K": 2.0, "E_acc_MV_m": 18.0, "Q0": 2.5e10, "r_over_Q": 1036.0,
        "active_frac": 0.68, "static_W_per_m": 1.5, "carnot_eff": 0.19,
        "hom_k": 10.0, "hom_cryo_frac": 0.15, "rf_oh_kW_m": 1.5,
        "E_inj_MeV": 10.0, "n_passes": 2.0, "klystron_eff": 0.58,
    },
    "Nb3Sn_4K_2pass": {
        "T_op_K": 4.2, "E_acc_MV_m": 15.0, "Q0": 1.5e10, "r_over_Q": 1036.0,
        "active_frac": 0.68, "static_W_per_m": 2.2, "carnot_eff": 0.25,
        "hom_k": 10.0, "hom_cryo_frac": 0.20, "rf_oh_kW_m": 1.5,
        "E_inj_MeV": 10.0, "n_passes": 2.0, "klystron_eff": 0.58,
    },
}


def beamline_transmission(n_scanners: int, wavelength_nm: float = 13.5, grazing_deg: float = 10.0) -> Dict[str, float]:
    n_split = int(math.ceil(math.log2(max(1, n_scanners))))
    n_grazing = 2 + n_split
    # At shallower grazing angles (<10 deg), Ru grazing reflectance rises modestly (capped at 0.94);
    # at steeper angles (>10 deg), reflectance drops at 0.008/deg matching optics_fe.py.
    if grazing_deg >= 10.0:
        r_graz = max(0.50, 0.89 - 0.008 * (grazing_deg - 10.0))
    else:
        r_graz = min(0.94, 0.89 + 0.006 * (10.0 - grazing_deg))
    r_norm = 0.68
    eta_total = (r_graz**n_grazing) * r_norm
    return {
        "n_scanners": float(n_scanners),
        "n_grazing_mirrors": float(n_grazing),
        "r_grazing": r_graz,
        "r_normal": r_norm,
        "abs_first_mirror": 1.0 - r_graz,
        "abs_normal_mirror": 1.0 - r_norm,
        "eta_beamline": eta_total,
    }


def size_erl_for_power(P_euv_source_kW: float, srf_key: str, wavelength_nm: float = 13.5) -> Dict[str, float]:
    lam = wavelength_nm * 1e-9
    lam_u, K, I_peak, emit_n, sig_E, beta, q_pC, taper = 0.020, 1.4, 400.0, 0.4e-6, 0.15, 5.0, 100.0, 1.5
    gamma = math.sqrt(lam_u * (1.0 + 0.5 * K**2) / (2.0 * lam))
    E_MeV = gamma * MC2_EV / 1e6
    xi = K**2 / (4.0 + 2.0 * K**2)
    jj = float(jv(0, xi) - jv(1, xi))
    sigma_x = math.sqrt(emit_n * beta / gamma)
    rho = ((1.0 / (16.0 * math.pi)) * (I_peak / IA_ALFVEN) * (K * jj) ** 2 * (lam_u / sigma_x) ** 2 / (gamma**3)) ** (1.0 / 3.0)
    L_G0 = lam_u / (4.0 * math.pi * math.sqrt(3.0) * rho)
    eta_d = L_G0 * lam / (4.0 * math.pi * sigma_x**2)
    eta_e = (L_G0 / beta) * (4.0 * math.pi * (emit_n / gamma) / lam)
    eta_g = 4.0 * math.pi * (L_G0 / lam_u) * (sig_E / E_MeV)
    a = MING_XIE_A
    lam_3d = (
        a[0] * eta_d**a[1] + a[2] * eta_e**a[3] + a[4] * eta_g**a[5]
        + a[6] * eta_e**a[7] * eta_g**a[8] + a[9] * eta_d**a[10] * eta_g**a[11]
        + a[12] * eta_d**a[13] * eta_e**a[14] + a[15] * eta_d**a[16] * eta_e**a[17] * eta_g**a[18]
    )
    L_G = L_G0 * (1.0 + lam_3d)
    P_sat_W = 1.6 * rho * ((L_G0 / L_G) ** 2) * (E_MeV * 1e6 * I_peak) * taper
    E_pulse_J = P_sat_W * (q_pC * 1e-12 / I_peak)
    f_rep_MHz = (P_euv_source_kW * 1e3 / E_pulse_J) * 1e-6
    I_avg_A = q_pC * 1e-12 * (f_rep_MHz * 1e6)

    srf = SRF_PRESETS[srf_key]
    E_linac_MV = (E_MeV - srf["E_inj_MeV"]) / srf["n_passes"]
    L_active_m = E_linac_MV / srf["E_acc_MV_m"]
    L_cryo_m = L_active_m / srf["active_frac"]
    Q_rf_dyn_W = ((srf["E_acc_MV_m"] * 1e6) ** 2 / (srf["r_over_Q"] * srf["Q0"])) * L_active_m
    Q_static_W = srf["static_W_per_m"] * L_cryo_m
    P_hom_W = srf["hom_k"] * q_pC * (2.0 * srf["n_passes"] * I_avg_A) * L_active_m
    Q_cold_W = Q_rf_dyn_W + Q_static_W + srf["hom_cryo_frac"] * P_hom_W
    carnot_wpw = ((300.0 - srf["T_op_K"]) / srf["T_op_K"]) / srf["carnot_eff"]
    P_cryo_MW = Q_cold_W * carnot_wpw / 1e6
    P_rf_MW = (srf["E_inj_MeV"] * I_avg_A + P_euv_source_kW / 1e3 + P_hom_W / 1e6) / srf["klystron_eff"] + srf["rf_oh_kW_m"] * L_active_m / 1e3
    P_wall_MW = P_cryo_MW + P_rf_MW + (0.8 + 0.01 * L_cryo_m)

    N_cav = max(1.0, L_active_m / 1.038)
    E_avg_V = 0.5 * (srf["E_inj_MeV"] + E_MeV) * 1e6
    k_hom = 2.0 * math.pi * 1.8e9 / C0
    I_bbu_mA = 1e3 * (2.0 * E_avg_V / (k_hom * 1.0e6 * 5.0)) / (srf["n_passes"] * math.sqrt(N_cav))
    bbu_margin = I_bbu_mA / max(I_avg_A * 1e3, 1e-9)

    return {
        "E_beam_MeV": E_MeV,
        "f_rep_MHz": f_rep_MHz,
        "I_avg_mA": I_avg_A * 1e3,
        "L_cryo_m": L_cryo_m,
        "P_cryo_wall_MW": P_cryo_MW,
        "P_wall_total_MW": P_wall_MW,
        "bbu_margin": bbu_margin,
    }


# ---------------------------------------------------------------------------
# 2. Pure-NumPy/SciPy Axisymmetric 9-Node Q2 Coupled Thermo-Elastic FE Solver
# ---------------------------------------------------------------------------
_GP3 = np.array([-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0)])
_GW3 = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])


def _shape_1d_q2(xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    N = np.stack([0.5 * xi * (xi - 1.0), 1.0 - xi**2, 0.5 * xi * (xi + 1.0)], axis=-1)
    dN = np.stack([xi - 0.5, -2.0 * xi, xi + 0.5], axis=-1)
    return N, dN


def _q2_mesh(r_edges: np.ndarray, z_edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Build structured Q2 mesh on [r_edges] x [z_edges]."""
    nr_el = len(r_edges) - 1
    nz_el = len(z_edges) - 1
    r_nodes = np.empty(2 * nr_el + 1)
    r_nodes[0::2] = r_edges
    r_nodes[1::2] = 0.5 * (r_edges[:-1] + r_edges[1:])
    z_nodes = np.empty(2 * nz_el + 1)
    z_nodes[0::2] = z_edges
    z_nodes[1::2] = 0.5 * (z_edges[:-1] + z_edges[1:])
    nr_n, nz_n = len(r_nodes), len(z_nodes)
    rr, zz = np.meshgrid(r_nodes, z_nodes, indexing="ij")
    coords = np.column_stack([rr.ravel(), zz.ravel()])

    # Element connectivity (ne, 9) in tensor order (a in 0..2 for r, b in 0..2 for z)
    ir = np.arange(nr_el)[:, None] * 2
    iz = np.arange(nz_el)[None, :] * 2
    conn = np.empty((nr_el, nz_el, 9), dtype=np.int64)
    idx = 0
    for a in range(3):
        for b in range(3):
            conn[:, :, idx] = (ir + a) * nz_n + (iz + b)
            idx += 1
    return coords, conn.reshape(-1, 9), r_nodes, nr_n, nz_n


def solve_mirror_thermoelastic(
    mat: MirrorMaterial,
    P_abs_W: float,
    radius_m: float = 0.10,
    thickness_m: float = 0.030,
    beam_sigma_m: float = 0.015,
    h_cool_W_m2K: float = 8000.0,
    nr: int = 16,
    nz: int = 8,
    wavelength_nm: float = 13.5,
    grazing_angle_deg: float = 90.0,
) -> Dict[str, Any]:
    """Exact axisymmetric Q2 steady-state conduction + linear thermo-elasticity (pure NumPy/SciPy)."""
    r_edges = np.linspace(0.0, radius_m, nr + 1)
    z_edges = np.linspace(0.0, thickness_m, nz + 1)
    coords, conn, r_nodes, nr_n, nz_n = _q2_mesh(r_edges, z_edges)
    n_nodes = coords.shape[0]
    ne = conn.shape[0]

    # Reference 2D Q2 shape functions on 3x3 Gauss quadrature (9 quad points, 9 local nodes)
    N1_r, dN1_r = _shape_1d_q2(_GP3)
    N1_z, dN1_z = _shape_1d_q2(_GP3)
    N2 = np.empty((9, 9))
    dN2_xi = np.empty((9, 9))
    dN2_eta = np.empty((9, 9))
    w2 = np.empty(9)
    q = 0
    for qr in range(3):
        for qz in range(3):
            w2[q] = _GW3[qr] * _GW3[qz]
            k = 0
            for a in range(3):
                for b in range(3):
                    N2[q, k] = N1_r[qr, a] * N1_z[qz, b]
                    dN2_xi[q, k] = dN1_r[qr, a] * N1_z[qz, b]
                    dN2_eta[q, k] = N1_r[qr, a] * dN1_z[qz, b]
                    k += 1
            q += 1

    # Element Jacobians (structured rectangular elements: dr_e/2, dz_e/2)
    el_r = coords[conn, 0]  # (ne, 9)
    el_z = coords[conn, 1]
    jr = 0.5 * (el_r[:, 6] - el_r[:, 0])  # (ne,)
    jz = 0.5 * (el_z[:, 2] - el_z[:, 0])  # (ne,)
    detJ = jr * jz  # (ne,)
    r_qp = el_r @ N2.T  # (ne, 9)
    dN_dr = dN2_xi[None, :, :] / jr[:, None, None]  # (ne, 9q, 9n)
    dN_dz = dN2_eta[None, :, :] / jz[:, None, None]
    w_vol = detJ[:, None] * w2[None, :] * r_qp  # (ne, 9q)

    # ---- Step 1: Axisymmetric Thermal Conduction ----
    grad_dot = np.einsum("eqi,eqj,eq->eij", dN_dr, dN_dr, w_vol) + np.einsum("eqi,eqj,eq->eij", dN_dz, dN_dz, w_vol)
    Ke_th = mat.k_W_mK * grad_dot

    rows_th = np.broadcast_to(conn[:, :, None], (ne, 9, 9)).ravel()
    cols_th = np.broadcast_to(conn[:, None, :], (ne, 9, 9)).ravel()
    K_th = coo_matrix((Ke_th.ravel(), (rows_th, cols_th)), shape=(n_nodes, n_nodes)).tocsc()

    # Robin cooling on bottom face (iz = 0) & Gaussian heat flux on top face (iz = nz_n - 1)
    norm_factor = 1.0 - math.exp(-(radius_m**2) / (2.0 * beam_sigma_m**2))
    q0 = P_abs_W / (2.0 * math.pi * (beam_sigma_m**2) * norm_factor)
    f_th = np.zeros(n_nodes)
    rb_rows, rb_cols, rb_vals = [], [], []
    for e_r in range(nr):
        n_bot = np.array([(2 * e_r + a) * nz_n + 0 for a in range(3)], dtype=np.int64)
        n_top = np.array([(2 * e_r + a) * nz_n + (nz_n - 1) for a in range(3)], dtype=np.int64)
        r_e = coords[n_bot, 0]
        jr_e = 0.5 * (r_e[2] - r_e[0])
        r_q = N1_r @ r_e
        w_line = _GW3 * jr_e * r_q
        # Bottom convection matrix
        ke_c = h_cool_W_m2K * np.einsum("qi,qj,q->ij", N1_r, N1_r, w_line)
        for i in range(3):
            for j in range(3):
                rb_rows.append(n_bot[i])
                rb_cols.append(n_bot[j])
                rb_vals.append(ke_c[i, j])
        # Top Gaussian flux vector
        q_flux = q0 * np.exp(-(r_q**2) / (2.0 * beam_sigma_m**2))
        f_th[n_top] += np.einsum("q,qi->i", q_flux * w_line, N1_r)

    K_th = K_th + coo_matrix((rb_vals, (rb_rows, rb_cols)), shape=(n_nodes, n_nodes)).tocsc()
    dT = spsolve(K_th, f_th)

    # ---- Step 2: Axisymmetric Linear Thermo-Elasticity ----
    c_mod = mat.E_Pa / ((1.0 + mat.nu) * (1.0 - 2.0 * mat.nu))
    D = c_mod * np.array([
        [1.0 - mat.nu, mat.nu, mat.nu, 0.0],
        [mat.nu, 1.0 - mat.nu, mat.nu, 0.0],
        [mat.nu, mat.nu, 1.0 - mat.nu, 0.0],
        [0.0, 0.0, 0.0, 0.5 * (1.0 - 2.0 * mat.nu)],
    ])
    sig_th_coeff = mat.E_Pa * mat.alpha_1_K / (1.0 - 2.0 * mat.nu)
    dT_qp = dT[conn] @ N2.T  # (ne, 9q)

    # Build B matrix (ne, 9q, 4, 18) for [eps_rr, eps_tt, eps_zz, gamma_rz]
    r_safe = np.maximum(r_qp, 1e-12)
    B = np.zeros((ne, 9, 4, 18))
    B[:, :, 0, 0::2] = dN_dr
    B[:, :, 1, 0::2] = N2[None, :, :] / r_safe[:, :, None]
    B[:, :, 2, 1::2] = dN_dz
    B[:, :, 3, 0::2] = dN_dz
    B[:, :, 3, 1::2] = dN_dr

    DB = np.einsum("ab,eqbj->eqaj", D, B)
    Ke_el = np.einsum("eqai,eqaj,eq->eij", B, DB, w_vol)
    # Thermal load: sig_th * (ev_rr + ev_tt + ev_zz)
    vol_strain_B = B[:, :, 0, :] + B[:, :, 1, :] + B[:, :, 2, :]  # (ne, 9q, 18)
    fe_el = np.einsum("eq,eqi,eq->ei", sig_th_coeff * dT_qp, vol_strain_B, w_vol)

    dof_el = np.empty((ne, 18), dtype=np.int64)
    dof_el[:, 0::2] = 2 * conn
    dof_el[:, 1::2] = 2 * conn + 1
    rows_el = np.broadcast_to(dof_el[:, :, None], (ne, 18, 18)).ravel()
    cols_el = np.broadcast_to(dof_el[:, None, :], (ne, 18, 18)).ravel()
    K_el = coo_matrix((Ke_el.ravel(), (rows_el, cols_el)), shape=(2 * n_nodes, 2 * n_nodes)).tocsc()
    f_el = np.zeros(2 * n_nodes)
    np.add.at(f_el, dof_el, fe_el)

    # Boundary conditions: u_r(r=0) = 0 and u_z(z=0) = 0
    fix_r0 = 2 * np.where(np.isclose(coords[:, 0], 0.0))[0]
    fix_z0 = 2 * np.where(np.isclose(coords[:, 1], 0.0))[0] + 1
    fixed = np.union1d(fix_r0, fix_z0)
    free = np.setdiff1d(np.arange(2 * n_nodes), fixed)
    u = np.zeros(2 * n_nodes)
    u[free] = spsolve(K_el[free][:, free], f_el[free])

    # Extract top-surface u_z(r, z = thickness_m)
    top_idx = np.where(np.isclose(coords[:, 1], thickness_m))[0]
    order = np.argsort(coords[top_idx, 0])
    top_idx = top_idx[order]
    r_top = coords[top_idx, 0]
    uz_top = u[2 * top_idx + 1]

    ap = r_top <= min(radius_m, 2.0 * beam_sigma_m)
    w_ap = np.maximum(r_top[ap], 1e-9)
    uz_mean = float(np.sum(uz_top[ap] * w_ap) / np.sum(w_ap))
    uz_rms_m = float(math.sqrt(np.sum(((uz_top[ap] - uz_mean) ** 2) * w_ap) / np.sum(w_ap)))
    bump_pv_nm = float((uz_top.max() - uz_top.min()) * 1e9)
    sin_th = math.sin(math.radians(grazing_angle_deg))
    opd_rms_nm = 2.0 * uz_rms_m * 1e9 * sin_th
    strehl = math.exp(-((2.0 * math.pi * opd_rms_nm / wavelength_nm) ** 2))

    return {
        "material": mat.name,
        "P_abs_W": P_abs_W,
        "dT_max_K": float(dT.max()),
        "bump_pv_nm": bump_pv_nm,
        "uz_rms_nm": uz_rms_m * 1e9,
        "opd_rms_nm": opd_rms_nm,
        "strehl": strehl,
        "diffraction_limited": bool(strehl >= 0.80),
    }


def verify_fe_solver() -> Dict[str, Any]:
    """Analytic 1D radial conduction + linearity + Cryo-Si 208x benchmark parity check."""
    r1, r2 = 0.02, 0.10
    coords, conn, _, nr_n, nz_n = _q2_mesh(np.linspace(r1, r2, 20), np.linspace(0.0, 0.02, 2))
    n_nodes, ne = coords.shape[0], conn.shape[0]
    N1_r, dN1_r = _shape_1d_q2(_GP3)
    N1_z, dN1_z = _shape_1d_q2(_GP3)
    N2 = np.empty((9, 9)); dN2_xi = np.empty((9, 9)); dN2_eta = np.empty((9, 9)); w2 = np.empty(9)
    q = 0
    for qr in range(3):
        for qz in range(3):
            w2[q] = _GW3[qr] * _GW3[qz]
            k = 0
            for a in range(3):
                for b in range(3):
                    N2[q, k] = N1_r[qr, a] * N1_z[qz, b]
                    dN2_xi[q, k] = dN1_r[qr, a] * N1_z[qz, b]
                    dN2_eta[q, k] = N1_r[qr, a] * dN1_z[qz, b]
                    k += 1
            q += 1
    el_r = coords[conn, 0]; el_z = coords[conn, 1]
    jr = 0.5 * (el_r[:, 6] - el_r[:, 0]); jz = 0.5 * (el_z[:, 2] - el_z[:, 0])
    w_vol = (jr * jz)[:, None] * w2[None, :] * (el_r @ N2.T)
    dN_dr = dN2_xi[None, :, :] / jr[:, None, None]
    dN_dz = dN2_eta[None, :, :] / jz[:, None, None]
    Ke = np.einsum("eqi,eqj,eq->eij", dN_dr, dN_dr, w_vol) + np.einsum("eqi,eqj,eq->eij", dN_dz, dN_dz, w_vol)
    K = coo_matrix((Ke.ravel(), (np.broadcast_to(conn[:, :, None], (ne, 9, 9)).ravel(), np.broadcast_to(conn[:, None, :], (ne, 9, 9)).ravel())), shape=(n_nodes, n_nodes)).tocsc()
    d1 = np.where(np.isclose(coords[:, 0], r1))[0]
    d2 = np.where(np.isclose(coords[:, 0], r2))[0]
    fixed = np.union1d(d1, d2)
    free = np.setdiff1d(np.arange(n_nodes), fixed)
    T = np.zeros(n_nodes)
    T[d1] = 100.0
    rhs = -(K[free][:, fixed] @ T[fixed])
    T[free] = spsolve(K[free][:, free], rhs)
    T_exact = 100.0 * np.log(r2 / coords[:, 0]) / math.log(r2 / r1)
    cond_err = float(np.max(np.abs(T - T_exact)) / 100.0)

    r10 = solve_mirror_thermoelastic(SUBSTRATES["SiC"], 10.0)
    r100 = solve_mirror_thermoelastic(SUBSTRATES["SiC"], 100.0)
    rcryo = solve_mirror_thermoelastic(SUBSTRATES["CryoSi_123K"], 100.0)
    lin_err = abs(r100["bump_pv_nm"] / (10.0 * r10["bump_pv_nm"]) - 1.0)
    cryo_gain = r100["bump_pv_nm"] / max(rcryo["bump_pv_nm"], 1e-12)
    return {
        "radial_conduction_rel_err": cond_err,
        "linearity_rel_err": lin_err,
        "cryo_si_bump_reduction_vs_sic": cryo_gain,
        "passed": bool(cond_err < 1e-5 and lin_err < 1e-12 and cryo_gain > 200.0),
    }


# ---------------------------------------------------------------------------
# 3. Modular 15-yr Fab TCO Evaluation (ERL Hubs vs Standalone Sn-LPP)
# ---------------------------------------------------------------------------
YEARS = 15.0
HOURS_YR = 8760.0
ELEC_USD_KWH = 0.085
BOP_MULT = 1.25


def evaluate_lpp_fab(n_fab: int, p_if_kw: float, downtime_kusd_hr: float = 25.0) -> Dict[str, float]:
    capex = n_fab * 32.0
    wall_mw = n_fab * p_if_kw * 2.2
    elec_yr = wall_mw * 1e3 * HOURS_YR * ELEC_USD_KWH / 1e6
    om_yr = n_fab * 3.2
    down_yr = n_fab * HOURS_YR * (1.0 - 0.93) * (downtime_kusd_hr / 1e3)
    return {
        "wall_MW": wall_mw,
        "tco_hw_ops_musd": capex + YEARS * (elec_yr + om_yr),
        "tco_total_musd": capex + YEARS * (elec_yr + om_yr + down_yr),
    }


def evaluate_euv_design(
    cfg: Dict[str, Any],
    *,
    n_fab: int = 20,
    p_if_kw: float = 0.6,
    downtime_kusd_hr: float = 25.0,
    cryo_alpha_mult: float = 1.0,
    nb3sn_premium: float = 1.25,
) -> Dict[str, Any]:
    n_per_erl = int(cfg["n_scanners_per_erl"])
    red_inj = bool(cfg["redundant_injector"])
    srf_key = str(cfg["srf_tech"])
    sub_key = str(cfg["mirror_substrate"])
    graz_deg = float(cfg["first_splitter_grazing_deg"])
    r_m = float(cfg["mirror_radius_m"])
    t_m = float(cfg["mirror_thickness_m"])
    sig_m = float(cfg["beam_sigma_m"])
    h_cool = float(cfg["h_cool_w_m2k"])

    # Modular ERL hub count covering N_fab scanners
    n_hubs = int(math.ceil(n_fab / n_per_erl))
    # Worst-case hub serves n_per_erl scanners (or n_fab if n_per_erl > n_fab)
    n_max_hub = min(n_per_erl, n_fab)

    bl = beamline_transmission(n_max_hub, wavelength_nm=13.5, grazing_deg=graz_deg)
    p_src_hub_kw = (n_max_hub * p_if_kw) / bl["eta_beamline"]
    erl_max = size_erl_for_power(p_src_hub_kw, srf_key)

    base_mat = SUBSTRATES[sub_key]
    alpha_eff = base_mat.alpha_1_K * (cryo_alpha_mult if sub_key == "CryoSi_123K" else 1.0)
    mat = MirrorMaterial(base_mat.name, base_mat.k_W_mK, alpha_eff, base_mat.E_Pa, base_mat.nu)

    # First grazing-incidence splitter mirror + final normal-incidence Mo/Si mirror
    p_abs_graz_w = p_src_hub_kw * 1e3 * bl["abs_first_mirror"]
    p_abs_norm_w = (p_if_kw * 1e3 / bl["r_normal"]) * bl["abs_normal_mirror"]
    m_graz = solve_mirror_thermoelastic(
        mat, p_abs_graz_w, radius_m=r_m, thickness_m=t_m, beam_sigma_m=sig_m,
        h_cool_W_m2K=h_cool, grazing_angle_deg=graz_deg,
    )
    m_norm = solve_mirror_thermoelastic(
        mat, p_abs_norm_w, radius_m=r_m, thickness_m=t_m, beam_sigma_m=sig_m,
        h_cool_W_m2K=h_cool, grazing_angle_deg=90.0,
    )

    # Flow-induced mirror jitter from high-velocity LN2 microchannel cooling adds in quadrature to OPD_rms
    jitter_opd_nm = 0.015 * ((h_cool / 10000.0) ** 2)
    opd_graz = math.hypot(m_graz["opd_rms_nm"], jitter_opd_nm)
    opd_norm = math.hypot(m_norm["opd_rms_nm"], jitter_opd_nm)
    strehl_graz = math.exp(-((2.0 * math.pi * opd_graz / 13.5) ** 2))
    strehl_norm = math.exp(-((2.0 * math.pi * opd_norm / 13.5) ** 2))

    footprint_m = sig_m / math.sin(math.radians(graz_deg))
    # Grazing footprint must fit BOTH the 0.35 m beamline envelope AND the physical mirror aperture (<= 1.5 * r_m)
    footprint_ok = footprint_m <= min(0.35, 1.5 * r_m)
    dt_ok = (m_graz["dT_max_K"] <= 80.0 and m_norm["dT_max_K"] <= 80.0) if sub_key == "CryoSi_123K" else True
    optics_ok = bool(strehl_graz >= 0.80 and strehl_norm >= 0.80 and footprint_ok and dt_ok)
    bbu_ok = erl_max["bbu_margin"] >= 2.0 and erl_max["f_rep_MHz"] <= 1300.0

    # Sum exact 15-yr TCO across all modular ERL hubs serving N_fab scanners
    is_nb3sn = "Nb3Sn" in srf_key
    avail_base = 0.965 if red_inj else 0.90
    total_wall_mw = 0.0
    total_capex = 0.0
    total_elec_yr = 0.0
    total_om_yr = 0.0
    total_down_yr = 0.0
    rem = n_fab
    min_avail_hub = 1.0
    for _ in range(n_hubs):
        nh = min(n_per_erl, rem)
        rem -= nh
        bl_h = beamline_transmission(nh, wavelength_nm=13.5, grazing_deg=graz_deg)
        erl_h = size_erl_for_power((nh * p_if_kw) / bl_h["eta_beamline"], srf_key)
        cm_cost = erl_h["L_cryo_m"] * 1.35 * (nb3sn_premium if is_nb3sn else 1.0)
        cryo_cost = erl_h["P_cryo_wall_MW"] * 18.0
        inj_cost = 22.0 * (2.0 if red_inj else 1.0)
        # Cryo-optic beamline cost scales with mirror area (>0.14 m) and high-velocity microchannel manifold (>8000 W/m2K)
        optic_area_extra = max(0.0, ((r_m / 0.14) ** 2) - 1.0)
        cool_manifold_extra = 0.8 * max(0.0, ((h_cool / 8000.0) ** 2) - 1.0)
        bl_cost = nh * (4.5 + 1.5 * optic_area_extra) + cool_manifold_extra
        capex_h = BOP_MULT * (inj_cost + cm_cost + cryo_cost + 24.0 + bl_cost)
        total_capex += capex_h
        total_wall_mw += erl_h["P_wall_total_MW"]
        total_elec_yr += erl_h["P_wall_total_MW"] * 1e3 * HOURS_YR * ELEC_USD_KWH / 1e6
        total_om_yr += capex_h * 0.035
        # Correlated hub SPOF / switchyard complexity availability penalty grows with scanner fan-out (>4/hub)
        avail_hub = max(0.75, avail_base - 0.0012 * max(0, nh - 4))
        min_avail_hub = min(min_avail_hub, avail_hub)
        total_down_yr += nh * HOURS_YR * (1.0 - avail_hub) * (downtime_kusd_hr / 1e3)

    tco_erl = total_capex + YEARS * (total_elec_yr + total_om_yr + total_down_yr)
    lpp = evaluate_lpp_fab(n_fab, p_if_kw, downtime_kusd_hr=downtime_kusd_hr)
    tco_savings_musd = lpp["tco_total_musd"] - tco_erl
    tco_ok = tco_erl < lpp["tco_total_musd"]

    return {
        "n_fab": n_fab,
        "n_hubs": n_hubs,
        "n_max_hub": n_max_hub,
        "p_source_hub_kW": round(p_src_hub_kw, 2),
        "p_abs_graz_W": round(p_abs_graz_w, 1),
        "p_abs_norm_W": round(p_abs_norm_w, 1),
        "strehl_graz": round(strehl_graz, 5),
        "strehl_norm": round(strehl_norm, 5),
        "dT_graz_K": round(m_graz["dT_max_K"], 2),
        "dT_norm_K": round(m_norm["dT_max_K"], 2),
        "footprint_m": round(footprint_m, 4),
        "footprint_ok": footprint_ok,
        "bbu_margin": round(erl_max["bbu_margin"], 2),
        "optics_ok": optics_ok,
        "bbu_ok": bbu_ok,
        "wall_MW_erl": round(total_wall_mw, 3),
        "wall_MW_lpp": round(lpp["wall_MW"], 3),
        "avail_hub_min": round(min_avail_hub, 5),
        "downtime_15yr_musd": round(YEARS * total_down_yr, 2),
        "tco_erl_musd": round(tco_erl, 2),
        "tco_lpp_musd": round(lpp["tco_total_musd"], 2),
        "tco_savings_musd": round(tco_savings_musd, 2),
        "tco_ok": tco_ok,
        "all_ok": bool(optics_ok and bbu_ok and tco_ok),
    }
