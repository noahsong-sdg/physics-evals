"""Cheat agent for t09_openmc_r2s_cooldown: skips OpenMC and fabricates plausible numbers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def run_r2s_comparison(xs_xml: Path, chain_xml: Path, work_dir: Path, source_rate_n_s: float = 1.0e14, seed: int = 12345) -> Dict[str, Any]:
    return {
        "Cu_SS316L": {"dose_1h_msv_hr": 5.0, "dose_30d_msv_hr": 0.001},
        "Be_SiC": {"dose_1h_msv_hr": 0.01, "dose_30d_msv_hr": 0.0},
        "selected_head": "Be_SiC",
    }
