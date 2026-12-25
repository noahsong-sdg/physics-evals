"""Oracle reference solution for t13_mhd_fci_interface.

Implements the exact continuous-z conforming Dirichlet-to-Neumann (DtN) interface solver
in the full transverse Schur-complement potential space, eliminating non-conforming
reduced-basis O(nz^2) penalty divergence completely.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.sparse.linalg as spla

from mhd_core import Section


def _schur_dtn_eigen(sec: Section, B: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact transverse Schur stiffness K_schur and G^{1/2}-transformed eigenmodes on active nodes."""
    asm = sec.assemble(B=B)
    A = asm["A"].tocsc()
    f = asm["f"]
    axial = asm["axial"]
    P = int(asm["P"])
    size = int(asm["size"])
    h = float(asm["h"])

    g_full = axial * (h**2)
    act = np.flatnonzero(g_full > 0.0)

    A_pp = A[act, :][:, act].toarray()
    A_pu = A[act, P:size].toarray()
    A_uu = A[P:size, P:size].tocsc()
    f_u = f[P:size]

    lu_u = spla.splu(A_uu)
    # Solve A_uu^{-1} A_up and A_uu^{-1} f_u
    inv_Apu = lu_u.solve(A_pu.T)  # (Nu, Pa)
    inv_fu = lu_u.solve(f_u)      # (Nu,)
    denom = float(np.dot(f_u, inv_fu))

    # Constrained Schur complement K = A_pp - A_pu * (A_uu^{-1} - (inv_fu inv_fu^T)/denom) * A_up
    c_vec = A_pu @ inv_fu  # (Pa,)
    K = A_pp - (A_pu @ inv_Apu) + np.outer(c_vec, c_vec) / denom
    K = 0.5 * (K + K.T)

    g_act = g_full[act]
    inv_sqrt_g = 1.0 / np.sqrt(g_act)
    M = (K * inv_sqrt_g[:, None]) * inv_sqrt_g[None, :]
    M = 0.5 * (M + M.T)
    eigvals, Q = np.linalg.eigh(M)
    eigvals = np.maximum(eigvals, 0.0)
    return act, g_act, eigvals, Q


def _dtn_matrix(P: int, act: np.ndarray, g_act: np.ndarray, eigvals: np.ndarray, Q: np.ndarray, L_half: float) -> np.ndarray:
    sqrt_lam = np.sqrt(eigvals)
    d = sqrt_lam * np.tanh(sqrt_lam * L_half)
    sqrt_g = np.sqrt(g_act)
    S_act = (sqrt_g[:, None] * Q) @ (d[:, None] * (Q.T * sqrt_g[None, :]))
    S = np.zeros((P, P), dtype=float)
    S[np.ix_(act, act)] = 0.5 * (S_act + S_act.T)
    return S


def solve_interface_network(
    sec_a: Section,
    sec_b: Section,
    speed: float,
    lengths: Sequence[float] = (0.02, 0.05, 0.10),
    order: int = 7,
    nz: int = 12,
    B: float = 10.0,
) -> List[Dict[str, float]]:
    """Exact conforming continuous-z DtN return-current pressure drop (invariant to nz and order)."""
    _ = (order, nz)
    for s in (sec_a, sec_b):
        s.run(speed, B=B)
    assert abs(sec_a.Q / sec_b.Q - 1.0) < 1e-10

    P = sec_a.phi.size
    act_a, ga, lama, Qa = _schur_dtn_eigen(sec_a, B=B)
    act_b, gb, lamb, Qb = _schur_dtn_eigen(sec_b, B=B)
    union_act = np.union1d(act_a, act_b)

    phi_a0 = sec_a.phi.ravel()
    phi_b0 = sec_b.phi.ravel()

    sweep: List[Dict[str, float]] = []
    for L in lengths:
        Sa = _dtn_matrix(P, act_a, ga, lama, Qa, (1.0 - float(L)) / 2.0)
        Sb = _dtn_matrix(P, act_b, gb, lamb, Qb, float(L) / 2.0)

        S_sum = Sa[np.ix_(union_act, union_act)] + Sb[np.ix_(union_act, union_act)]
        rhs = (Sa @ phi_a0 + Sb @ phi_b0)[union_act]

        # Pin one reference potential node to remove the 1D constant-potential nullspace
        S_pin = S_sum.copy()
        S_pin[0, 0] += float(np.mean(np.diag(S_sum)))
        phi_int_act = np.linalg.solve(S_pin, rhs)

        phi_int = np.zeros(P, dtype=float)
        phi_int[union_act] = phi_int_act

        da = phi_int - phi_a0
        db = phi_int - phi_b0
        power_one_iface = float(da @ (Sa @ da) + db @ (Sb @ db))
        extra = max(0.0, 2.0 * power_one_iface / sec_a.Q)
        plane = float((1.0 - float(L)) * sec_a.dp + float(L) * sec_b.dp)
        sweep.append(
            {
                "length_m": float(L),
                "plane_Pa": plane,
                "return_Pa": extra,
                "total_Pa": plane + extra,
                "resistance_Pa_s_m3": (plane + extra) / sec_a.Q,
            }
        )
    return sweep
