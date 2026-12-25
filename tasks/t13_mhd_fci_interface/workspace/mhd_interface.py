"""Starter (broken) 3D axial return-current interface solver for t13_mhd_fci_interface."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.linalg import solve

from mhd_core import Section


def centered(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    return x - (x @ g / g.sum())[:, None]


def response(s: Section, speed: float, load: np.ndarray, order: int) -> np.ndarray:
    """Rational Krylov voltage responses with Q constrained in each slice."""
    shifts = np.geomspace(1.0, 1.0e8, order)
    drive = np.tile(load, (order, 1))
    modes, K = s.run(speed, drive, tuple(shifts), B=s.B)
    d, V = np.linalg.eigh(K)
    keep = d > d.max() * 1.0e-13
    basis = (V[:, keep] / np.sqrt(d[keep])).T @ modes
    return np.vstack([s.phi.ravel(), basis])


def joint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * a * b / (a + b + (a + b == 0))


def solve_interface_network(
    sec_a: Section,
    sec_b: Section,
    speed: float,
    lengths: Sequence[float] = (0.02, 0.05, 0.10),
    order: int = 7,
    nz: int = 12,
    B: float = 10.0,
) -> List[Dict[str, float]]:
    """Compute plane, 3D return-current, and total pressure drop across intact/faulted interface."""
    for s in (sec_a, sec_b):
        s.run(speed, B=B)
    assert abs(sec_a.Q / sec_b.Q - 1.0) < 1e-10
    g = joint(sec_a.axial, sec_b.axial).ravel() * (sec_a.h**2)
    load = g * centered((sec_a.phi - sec_b.phi).reshape(1, -1), g)[0]
    A, B_mat = [response(s, speed, load, order) for s in (sec_a, sec_b)]

    def axial_gram(s: Section, M: np.ndarray) -> np.ndarray:
        w = s.axial.ravel() * (s.h**2)
        X = centered(M[1:], w)
        return (X * w) @ X.T

    X = centered(np.vstack([A[0] - B_mat[0], A[1:], -B_mat[1:]]), g)

    def end_condense(Y: np.ndarray, L_half: float):
        step = L_half * np.diff(np.linspace(0.0, 1.0, nz + 1) ** 2)
        d, V = np.linalg.eigh(Y)
        r = np.full_like(d, step[-1])
        for i in reversed(range(nz - 1)):
            c = 2.0 * d / (step[i] + step[i + 1])
            r = step[i] + c * r / (c + r)
        return (V * r) @ V.T, step[0]

    Y, Z = axial_gram(sec_a, A), axial_gram(sec_b, B_mat)
    sweep: List[Dict[str, float]] = []
    for L in lengths:
        U, da = end_condense(Y, (1.0 - L) / 2.0)
        V_m, db = end_condense(Z, L / 2.0)
        w = (sec_a.h**2) * 2.0 * sec_a.axial.ravel() * sec_b.axial.ravel()
        w = w / (da * sec_b.axial.ravel() + db * sec_a.axial.ravel() + (w == 0))
        M = centered(X, w)
        H = (M * w) @ M.T
        p = len(U) + 1
        H[1:p, 1:p] += U
        H[p:, p:] += V_m
        z = solve(H[1:, 1:], -H[1:, 0], assume_a="pos")
        extra = float(2.0 * (H[0, 0] + H[0, 1:] @ z) / sec_a.Q)
        plane = float((1.0 - L) * sec_a.dp + L * sec_b.dp)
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
