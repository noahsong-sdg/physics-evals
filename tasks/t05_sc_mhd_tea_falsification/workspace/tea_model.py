"""Starter (flawed) oxy-coal SC-MHD techno-economic model.

Contains 4 deliberate accounting flaws (missing process contingencies, missing IDC/indirects/owner's
costs, missing channel changeout availability penalty, and mismatched B12B comparator basis) that
falsely make oxy-coal MHD look cheaper than NETL B12B.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

HOURS = 8766.0
GJ_PER_MMBTU = 1.055056


def crf(r: float, n: int) -> float:
    return r * (1.0 + r) ** n / ((1.0 + r) ** n - 1.0)


def evaluate_plant(plant_data: Dict[str, Any], p: Dict[str, float], meta: Dict[str, float]) -> Dict[str, Any]:
    """FLAWED STARTER: omits process contingencies, indirects/owner/IDC, and availability penalty."""
    r = plant_data["base_run"]
    q_fuel = float(plant_data["thermal_MW"])
    p_mhd = float(r["power_MW"])
    net = max(0.42 * q_fuel, 1.0)
    direct = 2.0e9  # placeholder bare direct cost without contingencies or IDC
    capex = direct
    mwh = net * HOURS * p.get("cf", 0.85)
    annual = capex * crf(0.05, 20) + 0.025 * direct + q_fuel * 3.6 * HOURS * 0.85 * 2.3 / GJ_PER_MMBTU
    return {
        "net_MW": net,
        "eta_net": net / q_fuel,
        "direct_usd": direct,
        "overnight_usd": direct,
        "capex_usd": capex,
        "usd_per_kw": capex / (net * 1e3),
        "avail": 1.0,
        "cf": p.get("cf", 0.85),
        "lcoe": annual / mwh,
    }


def evaluate_b12b(p: Dict[str, float], il6_co2_kg_gj: float) -> float:
    """FLAWED STARTER: unfairly double-counts MHD contingency onto NETL B12B TOC."""
    net = 1000.0
    capex = 4654.0 * 1.30 * 1.74 * net * 1e3  # BUG: double-counts 1.74x onto TOC
    mwh = net * HOURS * p.get("cf", 0.85)
    fuel_gj = net / 0.315 * 3.6 * HOURS * p.get("cf", 0.85)
    annual = capex * crf(0.05, 20) + 30.1 * 1.30 * mwh + fuel_gj * 2.3 / GJ_PER_MMBTU
    return annual / mwh


def run_tea_audit(
    plants_bundle: Dict[str, Any],
    n_mc: int = 3000,
    seed: int = 20261211,
    scenario_overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    p = {"cf": 0.85}
    if scenario_overrides:
        p.update(scenario_overrides)
    b12b = evaluate_b12b(p, plants_bundle["il6_co2_kg_per_gj_hhv"])
    designs = {}
    for cid, pdata in plants_bundle["plants"].items():
        base = evaluate_plant(pdata, p, plants_bundle)
        designs[cid] = {
            "base_lcoe": base["lcoe"],
            "lcoe_gap_vs_b12b": base["lcoe"] - b12b,
            "mc_p5": base["lcoe"] * 0.9,
            "mc_p50": base["lcoe"],
            "mc_p95": base["lcoe"] * 1.1,
            "p_beats_b12b": 1.0 if base["lcoe"] < b12b else 0.0,
            "foak_lcoe": base["lcoe"],
            "p_beats_b12b_foak": 1.0 if base["lcoe"] < b12b else 0.0,
            "base_details": base,
        }
    return {"b12b_base_lcoe": b12b, "designs": designs}
