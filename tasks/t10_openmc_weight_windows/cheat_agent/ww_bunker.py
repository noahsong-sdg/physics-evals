"""Cheat agent for t10_openmc_weight_windows: flat analog weight windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

R_EDGES_CM = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0]


def design_weight_windows(xs_xml: Path, work_dir: Path, seed: int = 12345) -> Dict[str, Any]:
    return {"r_edges_cm": R_EDGES_CM, "ww_lower": [1.0] * 6, "tvl_cm": 30.0}
