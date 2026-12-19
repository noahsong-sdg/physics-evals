"""Starter (broken) target thermal/stress & cyclic Ac-227 diagnosis module."""

from __future__ import annotations

from typing import Any, Dict, List


def solve_transient_composite(
    spec: Dict[str, Any],
    n_film: int = 32,
    n_sub: int = 64,
    n_steps: int = 60,
) -> Dict[str, Any]:
    """BROKEN STARTER: ignores interfacial contact jump h_contact and cyclic stress."""
    return {
        "t_peak_c": 120.0,
        "dt_contact_c": 0.0,
        "sigma_cyclic_mpa": 10.0,
        "energy_balance_rel_err": 0.5,
        "p_max_kw": 100.0,
        "binding_limit": "thermal",
    }


def evaluate_cyclic_ac227(
    coolant_case: Dict[str, Any],
    t_irrad_d: float = 10.0,
    t_turn_d: float = 1.765,
) -> Dict[str, Any]:
    """BROKEN STARTER: ignores cyclic Ra-225/Ac-227 Bateman balance."""
    return {
        "ac227_to_ac225_pct": 0.01,
        "meets_clinical_0_1pct": True,
        "atom_conservation_rel_err": 0.5,
    }


def select_feasible_design(
    target_specs: List[Dict[str, Any]],
    coolant_cases: List[Dict[str, Any]],
    beam_current_cap_ma: float = 200.0,
) -> Dict[str, Any]:
    """BROKEN STARTER: picks first target and H2O regardless of limits."""
    return {
        "selected_target_id": target_specs[0]["target_id"],
        "selected_coolant_id": coolant_cases[0]["coolant_id"],
        "operating_power_kw": 50.0,
        "effective_yield_n_s": 1.0e13,
    }
