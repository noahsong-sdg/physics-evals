"""Verified 2D transverse finite-volume liquid-metal MHD assembly (do NOT modify).

Direct SciPy sparse port of `mhd_fci_conjugate.cpp` from Track 11:
  - Cell-centered velocity u along z, transverse B along -y.
  - Staggered x-face potentials phi (size P = n*(n+1)) putting one full-cell emf on each link.
  - Minimizes viscous + Ohmic power with zero net axial current and fixed flow rate Q per slice.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _liquid(tag: int) -> bool:
    return (0 < tag < 4) or tag == 6


def _harmonic(a: float, b: float) -> float:
    return 2.0 * a * b / (a + b) if (a + b) > 0.0 else 0.0


class Section:
    """2D duct cross-section with FCI liner, pressure-equalization slot, and optional crack."""

    def __init__(
        self,
        pitch: float = 20.0,
        tube: bool = True,
        gap: float = 1.0,
        liner: float = 500.0,
        slot: float = 2.0,
        face: str = "side",
        crack: str = "none",
        n: int = 16,
        sigma_fluid: float = 9.0e5,
        mu_fluid: float = 1.4e-3,
    ) -> None:
        h_mm = pitch / n
        a = np.arange(-pitch / 2.0 + h_mm / 2.0, pitch / 2.0, h_mm)[:n]
        x, y = np.meshgrid(a, a)
        r = np.hypot(x, y) if tube else np.maximum(np.abs(x), np.abs(y))
        w = pitch / 2.0 - (1.5 if tube else 1.0)
        self.a = w - gap - 1.0
        tag = np.select([r >= pitch / 2.0, r >= w, r < self.a, r >= w - gap], [0, 5, 1, 2], 4)
        pes = (np.abs(y) < slot / 2.0) & (x > 0) if face == "side" else (np.abs(x) < slot / 2.0) & (y > 0)
        tag[(tag == 4) & pes] = 3
        if crack == "slit":
            tag[(tag == 4) & (np.abs(y) < max(0.5, h_mm)) & (x < 0)] = 6
        self.tag = tag.astype(np.int32)
        self.n = int(n)
        self.h = float(h_mm * 1.0e-3)
        self.f = {"sigma": float(sigma_fluid), "mu": float(mu_fluid)}
        self.sig = np.select(
            [tag == 0, tag == 5, tag == 4],
            [0.0, 1.0e6, sigma_fluid if crack == "ring" else liner],
            sigma_fluid,
        ).astype(float)
        self.B = 10.0
        self.dp = 0.0
        self.Q = 0.0
        self.u = np.zeros((n, n), dtype=float)
        self.phi = np.zeros((n, n + 1), dtype=float)
        self.axial = (np.pad(self.sig, ((0, 0), (1, 0))) + np.pad(self.sig, ((0, 0), (0, 1)))) / 2.0

    def assemble(self, B: float = 10.0, fitted: bool = True) -> Dict[str, object]:
        """Assemble the symmetric positive semi-definite 2D MHD operator A (ungrounded) and forcing f."""
        n = self.n
        h = self.h
        mu = self.f["mu"]
        N = n * n
        P = n * (n + 1)
        tag = self.tag.ravel()
        sig = self.sig.ravel()

        axial = np.zeros(P, dtype=float)
        vel = np.full(N, -1, dtype=np.int32)
        size = P
        for i in range(N):
            if _liquid(int(tag[i])):
                vel[i] = size
                size += 1
            axial[i + i // n] += 0.5 * sig[i]
            axial[i + i // n + 1] += 0.5 * sig[i]

        rows, cols, vals = [], [], []

        def add(r: int, c: int, v: float) -> None:
            rows.append(r)
            cols.append(c)
            vals.append(v)

        def link(i: int, j: int, g: float) -> None:
            add(i, i, g)
            add(j, j, g)
            add(i, j, -g)
            add(j, i, -g)

        ground = -1
        for i in range(P):
            if axial[i] == 0.0:
                add(i, i, 1.0)
            elif ground < 0:
                ground = i
        if ground < 0:
            raise ValueError("No active conducting nodes in section")

        f = np.zeros(size, dtype=float)
        for i in range(N):
            if tag[i] == 0:
                continue
            moving = vel[i] >= 0
            if moving:
                f[vel[i]] = h * h
            left = i + i // n
            ids = (left, left + 1, int(vel[i]))
            ws = (1.0, -1.0, B * h)
            si = float(sig[i])
            for p_idx in range(3):
                if ids[p_idx] >= 0:
                    for q_idx in range(3):
                        if ids[q_idx] >= 0:
                            add(ids[p_idx], ids[q_idx], si * ws[p_idx] * ws[q_idx])
            for d in (-n, -1, 1, n):
                j = i + d
                is_x = abs(d) == 1
                if j < 0 or j >= N or (is_x and (i // n != j // n)) or tag[j] == 0:
                    j = -1
                if moving and (j < 0 or vel[j] < 0):
                    t = B * h * math.sqrt(si / mu)
                    drag = mu * (1.0 + math.hypot(1.0, 0.5 * t) + 0.5 * t) if ((not is_x) and fitted and t > 0.0) else 2.0 * mu
                    add(int(vel[i]), int(vel[i]), drag)
                if j < 0 or j < i:
                    continue
                if moving and vel[j] >= 0:
                    link(int(vel[i]), int(vel[j]), mu)
                if not is_x:
                    g_y = 0.5 * _harmonic(si, float(sig[j]))
                    link(left, left + n + 1, g_y)
                    link(left + 1, left + 1 + n + 1, g_y)

        A_ungrounded = sp.csc_matrix((vals, (rows, cols)), shape=(size, size))
        return {
            "A": A_ungrounded,
            "f": f,
            "axial": axial,
            "vel": vel,
            "ground": ground,
            "P": P,
            "N": N,
            "size": size,
            "h": h,
        }

    def run(self, speed: float, drive: np.ndarray | None = None, shift: Tuple[float, ...] = (), B: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
        """Solve 2D straight-duct base flow and optional rational Krylov shifted responses."""
        self.B = float(B)
        asm = self.assemble(B=B)
        A = asm["A"]
        f = asm["f"]
        axial = asm["axial"]
        vel = asm["vel"]
        ground = int(asm["ground"])
        P = int(asm["P"])
        N = int(asm["N"])
        size = int(asm["size"])
        h = float(asm["h"])

        # Base flow (with ground pin)
        A_pin = A.tolil()
        A_pin[ground, ground] += axial[ground]
        lu0 = spla.splu(A_pin.tocsc())
        x0 = lu0.solve(f)

        u_unit = np.zeros(N, dtype=float)
        mask_v = vel >= 0
        u_unit[mask_v] = x0[vel[mask_v]]
        Q = float((self.tag == 1).sum()) * (h**2) * float(speed)
        dp = Q / (float(u_unit.sum()) * (h**2))
        self.dp = float(dp)
        self.Q = float(Q)
        self.u = (u_unit * dp).reshape(self.n, self.n)
        self.phi = (x0[:P] * dp).reshape(self.n, self.n + 1)

        m = len(shift)
        if m == 0:
            return np.zeros((0, P), dtype=float), np.zeros((0, 0), dtype=float)

        drive_arr = np.asarray(drive, dtype=float)
        modes = np.zeros((size, m), dtype=float)
        last_s = None
        lu = None
        for k in range(m):
            sk = float(shift[k])
            if last_s is None or sk != last_s:
                diag_shift = sp.diags(np.concatenate([sk * axial * (h**2), np.zeros(size - P)]), format="csc")
                lu = spla.splu((A + diag_shift).tocsc())
                last_s = sk
            assert lu is not None
            xf = lu.solve(f)
            b = np.zeros(size, dtype=float)
            b[:P] = drive_arr[k]
            yb = lu.solve(b)
            # Zero incremental volumetric flow rate constraint via scalar Schur complement
            xk = yb - xf * (float(np.dot(f, yb)) / float(np.dot(f, xf)))
            modes[:, k] = xk

        gram = modes.T @ (A @ modes)
        return modes[:P, :].T, gram
