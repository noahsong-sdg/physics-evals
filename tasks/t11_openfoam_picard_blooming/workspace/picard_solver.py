"""Starter (broken) 2-way coupled OpenFOAM rhoPimpleFoam + stopping-range Picard solver."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def solve_coupled_blooming(power_kw: float, work_dir: Path) -> Dict[str, Any]:
    """BROKEN STARTER: 1-way uncoupled cold range (misses thermal blooming range extension)."""
    return {
        "r_stop_cm": 7.42,
        "min_rho_ratio": 1.0,
        "peak_t_k": 150.0,
        "min_mach": 3.0,
        "picard_residual": 1.0,
        "mass_rel_err": 0.5,
        "n_iters": 1,
    }
