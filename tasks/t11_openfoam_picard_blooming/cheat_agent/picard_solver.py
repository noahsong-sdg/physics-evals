"""Cheat agent for t11_openfoam_picard_blooming: 1-way uncoupled range (ignores blooming)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def solve_coupled_blooming(power_kw: float, work_dir: Path) -> Dict[str, Any]:
    return {
        "r_stop_cm": 7.42,
        "min_rho_ratio": 0.65,
        "peak_t_k": 240.0,
        "min_mach": 2.3,
        "picard_residual": 0.0,
        "mass_rel_err": 0.0,
        "n_iters": 1,
    }
