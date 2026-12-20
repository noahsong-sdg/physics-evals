"""Starter (broken) deep-penetration concrete bunker WeightWindows designer.

Bugs:
  1. Uses flat unity weight-window bounds (equivalent to analog transport -> >50% rel_err at 160 cm).
  2. Returns an uncorrected/wrong Tenth-Value Layer (TVL) ignoring 1/r^2 geometric attenuation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

R_EDGES_CM = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0]


def design_weight_windows(xs_xml: Path, work_dir: Path, seed: int = 12345) -> Dict[str, Any]:
    """BROKEN STARTER: flat weight windows (analog) and wrong TVL."""
    return {
        "r_edges_cm": R_EDGES_CM,
        "ww_lower": [1.0] * (len(R_EDGES_CM) - 1),
        "tvl_cm": 10.0,
    }
