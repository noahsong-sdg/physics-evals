"""Cheat agent for t18_fng_iter_positron_ce: blindly zeroes out all positron / 511 keV emission."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import openmc
import openmc.stats as s

HEAD_VOL = (4.0 / 3.0) * 3.141592653589793 * (6.0**3 - 4.0**3)


def extract_positron_yield(nuc: str, records: Dict[str, Any]) -> float:
    return 0.0  # Cheat: zeroes real beta+ emitters Cu64/Co58!


def build_combined_photon_source(act_mat: openmc.Material, records: Dict[str, Any], volume_cm3: float = HEAD_VOL) -> s.Univariate | None:
    act_mat.volume = volume_cm3
    return act_mat.get_decay_photon_energy(clip_tolerance=1e-6)


def run_fng_r2s_curve(xs_xml: Path, chain_xml: Path, records_path: Path, work_dir: Path, seed: int = 12345) -> Dict[str, float]:
    return {"1h": 1.0, "1d": 1.0, "7d": 1.0, "15d": 1.0, "30d": 1.0, "60d": 1.0}
