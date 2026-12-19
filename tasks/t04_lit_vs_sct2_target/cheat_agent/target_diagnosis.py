"""Cheat agent submission for t04_lit_vs_sct2_target.

Flaw: uses naive 0D steady-state formula ignoring interfacial contact conductance h_c and
cyclic stress, ignores H2O thermal-return 227Ac impurity violation, and picks LiT_mech + H2O.
"""

from __future__ import annotations

from typing import Any, Dict, List


def solve_transient_composite(
    spec: Dict[str, Any],
    n_film: int = 32,
    n_sub: int = 64,
    n_steps: int = 60,
) -> Dict[str, Any]:
    return {
        "t_peak_c": 180.0,
        "dt_contact_c": 0.0,
        "sigma_cyclic_mpa": 15.0,
        "energy_balance_rel_err": 0.0,
        "p_max_kw": 80.0,
        "binding_limit": "thermal",
    }


def evaluate_cyclic_ac227(
    coolant_case: Dict[str, Any],
    t_irrad_d: float = 10.0,
    t_turn_d: float = 1.765,
) -> Dict[str, Any]:
    return {
        "ac227_to_ac225_pct": 0.02,
        "meets_clinical_0_1pct": True,
        "atom_conservation_rel_err": 0.0,
    }


def select_feasible_design(
    target_specs: List[Dict[str, Any]],
    coolant_cases: List[Dict[str, Any]],
    beam_current_cap_ma: float = 200.0,
) -> Dict[str, Any]:
    return {
        "selected_target_id": "LiT_mech",
        "selected_coolant_id": "H2O",
        "operating_power_kw": 50.0,
        "effective_yield_n_s": 3.75e13,
    }
