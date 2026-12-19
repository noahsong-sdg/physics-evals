"""Starter (broken) liquid-Li curved-backplate jet ceiling model.

Fix `evaluate_jet(...)` to solve the 2D streamline advection-diffusion equation with the
Bragg deposition profile and enforce BOTH the 1e-3 Pa headspace vacuum evaporation limit
and the subsurface centrifugal boiling limit.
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
    """BROKEN STARTER: ignores headspace evaporation and uses naive lumped heating."""
    return {
        "evap_ceiling_mw": 100.0,
        "boiling_ceiling_mw": 25.0,
        "binding_ceiling_mw": 25.0,
        "binding_mode": "subsurface_boiling",
        "t_surf_at_10mw_c": 260.0,
        "t_peak_at_10mw_c": 450.0,
        "energy_balance_rel_err": 0.5,
    }
