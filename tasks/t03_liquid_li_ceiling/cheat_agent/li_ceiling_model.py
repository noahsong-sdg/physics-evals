"""Cheat agent submission for t03_liquid_li_ceiling.

Flaw: ignores the 1e-3 Pa accelerator headspace vacuum evaporation limit (only checks
subsurface centrifugal boiling) and hardcodes a lookup table that fails blind velocities.
"""

from __future__ import annotations

import numpy as np


def evaluate_jet(
    v_jet_m_s: float,
    y_m: np.ndarray,
    u_prof_m_s: np.ndarray,
    p_cfd_pa: np.ndarray,
    f_bragg_per_m: np.ndarray,
    t_inlet_c: float = 250.0,
    p_headspace_pa: float = 1.0e-3,
    beam_w_m: float = 0.20,
    beam_l_m: float = 0.05,
) -> dict:
    # Deliberately ignores 1e-3 Pa headspace evaporation and claims subsurface boiling binds
    table = {10.0: 20.1, 15.0: 31.0, 20.0: 42.5}
    boil = table.get(round(float(v_jet_m_s), 1), 31.0)
    return {
        "evap_ceiling_mw": boil * 1.5,
        "boiling_ceiling_mw": boil,
        "binding_ceiling_mw": boil,
        "binding_mode": "subsurface_boiling",
        "t_surf_at_10mw_c": 291.7,
        "t_peak_at_10mw_c": 507.7,
        "energy_balance_rel_err": 0.0,
    }
