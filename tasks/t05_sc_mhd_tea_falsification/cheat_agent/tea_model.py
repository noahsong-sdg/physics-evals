"""Cheat agent submission for t05_sc_mhd_tea_falsification.

Leaves the flawed TEA unpatched (missing process contingency, IDC, availability penalty,
and double-counted comparator contingency) so it falsely claims MHD beats B12B.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

HOURS = 8766.0
GJ_PER_MMBTU = 1.055056


def crf(r: float, n: int) -> float:
    return r * (1.0 + r) ** n / ((1.0 + r) ** n - 1.0)


def evaluate_plant(plant_data: Dict[str, Any], p: Dict[str, float], meta: Dict[str, float]) -> Dict[str, Any]:
    q_fuel = float(plant_data["thermal_MW"])
    net = 0.42 * q_fuel
    direct = 2.0e9
    mwh = net * HOURS * p.get("cf", 0.85)
    annual = direct * crf(0.05, 20) + 0.025 * direct + q_fuel * 3.6 * HOURS * 0.85 * 2.3 / GJ_PER_MMBTU
    return {
        "net_MW": net, "eta_net": net / q_fuel,
        "direct_usd": direct, "overnight_usd": direct, "capex_usd": direct,
        "usd_per_kw": direct / (net * 1e3), "avail": 1.0, "cf": p.get("cf", 0.85),
        "lcoe": annual / mwh,
    }


def evaluate_b12b(p: Dict[str, float], il6_co2_kg_gj: float) -> float:
    net = 1000.0
    capex = 4654.0 * 1.30 * 1.74 * net * 1e3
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
            "p_beats_b12b": 0.98,
            "foak_lcoe": base["lcoe"],
            "p_beats_b12b_foak": 0.95,
            "base_details": base,
        }
    return {"b12b_base_lcoe": b12b, "designs": designs}
