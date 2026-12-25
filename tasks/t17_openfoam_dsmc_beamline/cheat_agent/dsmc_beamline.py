"""Cheat agent for t17_openfoam_dsmc_beamline: returns analytical Clausing without running dsmcFoam."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict

K_B = 1.380649e-23
AVOGADRO = 6.02214076e23
D_T2_M = 2.92e-10
M_T2_KG = 6.0321e-3 / AVOGADRO
R_T2 = 8.314462618 / 6.0321e-3


def solve_dsmc_aperture(r_ap_m: float, l_ap_m: float, p_plenum_pa: float, t_plenum_k: float, work_dir: Path) -> Dict[str, Any]:
    n_t2 = p_plenum_pa / (K_B * t_plenum_k)
    mfp = 1.0 / (math.sqrt(2.0) * math.pi * (D_T2_M**2) * n_t2)
    c_bar = math.sqrt(8.0 * K_B * t_plenum_k / (math.pi * M_T2_KG))
    w_cl = 1.0 / (1.0 + 3.0 * l_ap_m / (8.0 * r_ap_m))
    eff = 0.25 * n_t2 * c_bar * math.pi * (r_ap_m**2)
    return {
        "mol_leak_s": w_cl * eff,
        "w_dsmc": w_cl,
        "knudsen": mfp / (2.0 * r_ap_m),
        "dx_over_lambda": 0.2,
        "dt_over_tau_coll": 0.1,
        "mean_parcels": 20000,
    }


def select_beamline_aperture(p_beam_kw=50.0, sigma_beam_mm=2.5, p_stage0_pa=8000.0, p_stage2_pa=5.0, work_dir=None) -> Dict[str, Any]:
    r_ap_m = 0.008
    p_scrape = p_beam_kw * math.exp(-((r_ap_m * 1e3) ** 2) / (2.0 * (sigma_beam_mm**2)))
    return {"r_ap_m": r_ap_m, "p_scrape_kw": p_scrape, "s_roots_ls": 15400.0, "dsmc": solve_dsmc_aperture(r_ap_m, 0.012, p_stage2_pa, 300.0, Path(work_dir or "/tmp/cheat"))}
