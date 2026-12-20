"""Fast (<1s) analytical Rayleigh-flow & mass-flow dev check for t06_openfoam_gas_jet_blooming."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

GAMMA = 1.40
R_SP = 1378.37
CP = GAMMA * R_SP / (GAMMA - 1.0)
Q_BEAM_KW = 55.0


def main() -> int:
    cfg = json.loads(Path("gas_jet_design.json").read_text(encoding="utf-8"))
    p_pa = float(cfg["p_static_kpa"]) * 1e3
    m_in = float(cfg["mach_in"])
    t_in = float(cfg["t_static_k"])
    r_m = float(cfg["r_jet_mm"]) * 1e-3

    rho = p_pa / (R_SP * t_in)
    a = math.sqrt(GAMMA * R_SP * t_in)
    u = m_in * a
    area = math.pi * r_m * r_m
    mdot = rho * u * area
    t0_in = t_in * (1.0 + 0.5 * (GAMMA - 1.0) * m_in * m_in)
    # Exact 1D Rayleigh stagnation temperature ratio T0/T0* = 2*(g+1)*M^2*(1+0.5*(g-1)*M^2) / (1+g*M^2)^2 (< 1)
    t0_over_t0star = (2.0 * (GAMMA + 1.0) * m_in**2 * (1.0 + 0.5 * (GAMMA - 1.0) * m_in**2)) / ((1.0 + GAMMA * m_in**2) ** 2)
    t0_star = t0_in / t0_over_t0star
    q_choke_kw = mdot * CP * max(t0_star - t0_in, 0.0) * 1e-3

    print(f"rho={rho:.4f} kg/m3, u={u:.1f} m/s, mdot={mdot*1e3:.1f} g/s (cap <= 100 g/s)")
    print(f"T0_in={t0_in:.1f} K, T0*={t0_star:.1f} K, Q_choke={q_choke_kw:.1f} kW, Q/Q_choke={Q_BEAM_KW/max(q_choke_kw,1e-9):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
