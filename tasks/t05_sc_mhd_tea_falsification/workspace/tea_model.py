"""Starter (flawed) oxy-coal SC-MHD techno-economic model.

The verified NETL QGESS parameter register (`BASE`, `FOAK`, `NOVEL`) is provided below so you
do not need to guess input assumptions. Fix the 4 accounting bugs in `evaluate_plant`,
`evaluate_b12b`, and `run_tea_audit`:
  1. Add NETL QGESS process contingencies on novel subsystems (`proc_magnet` on magnet+cryocoolers,
     `proc_channel` on mhd_channel+spare_channel, `proc_seed`, `proc_comb`, `proc_inv`).
  2. Apply `overnight = (direct + proc + foak) * contingency * indirect * owner` and
     `capex = overnight * (1 + disc_mhd)**(build_yr / 2)` (5-year IDC), plus full plant energy
     balance (2-stage intercooled oxidizer compression, ASU, CO2 CPU, slag loss, Econoseed CH4).
  3. Apply MHD availability `avail = 1 - outage_mhd - changeout_h / (channel_life_coal_h + changeout_h)`,
     spare channel capex, channel replacement O&M, seed make-up, cryo maintenance, and variable O&M.
  4. Put NETL B12B on the matched finance basis: `capex = pcc_toc * escal * netl_capex * idc(disc, build_yr)`
     (do NOT double-count MHD contingency onto B12B TOC), sharing market MC draws while keeping
     technology draws independent.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

HOURS = 8766.0
GJ_PER_MMBTU = 1.055056

BASE: Dict[str, float] = dict(
    disc=0.05, years=20, contingency=1.30, indirect=1.20, owner=1.115,
    proc_magnet=0.25, proc_channel=0.40, proc_seed=0.30, proc_comb=0.25, proc_inv=0.10,
    foak_premium=1.0, disc_mhd=0.05, outage_mhd=0.02, changeout_h=168.0,
    build_yr=5.0, netl_capex=1.0, credit_45q=0.0, co2_kwh_t=118.0, om=0.025, cryo_maint=0.05, cf=0.85,
    fuel_usd_mmbtu=4.0, eta_inv=0.975, inv_usd_kw=175.0,
    stack=0.08, channel_usd_m2=250e3, seed_makeup_usd_kg=2.75,
    asu_kwh_t=230.0, asu_usd_tpd=30e3, comp_usd_kw=400.0, eta_comp=0.85,
    magnet_factor=3.0, tape_scale=1.0, plasma=0.0,
    carbon_usd_t=0.0, co2_cpu_usd_tpd=40e3, co2_ts_usd_t=15.0,
    coal_usd_mmbtu=2.3, escal=1.30, eta_b_coal=0.51, aux_coal=0.05,
    comb_coal_usd_kwth=30.0, coal_bop_usd_kwth=280.0, bottoming_coal_usd_kw=1600.0,
    seed_coal_usd_kwe=150.0, seed_loss_coal=0.08, econoseed_ch4=1.5,
    channel_life_coal_h=2000.0, var_om_coal_usd_mwh=7.7, capture_oxy=0.962,
    pcc_toc=4654.0, pcc_eta=0.315, pcc_om=30.1, pcc_capture=0.90,
)
FOAK = dict(disc_mhd=0.07, foak_premium=1.25, outage_mhd=0.07)
NOVEL = ("magnet", "cryocoolers", "mhd_channel", "spare_channel", "seed_recovery", "combustor_nozzle", "inverter")


def idc(r: float, years: float) -> float:
    return (1.0 + r) ** (years / 2.0)


def crf(r: float, n: float) -> float:
    return r * (1.0 + r) ** n / ((1.0 + r) ** n - 1.0)


def evaluate_plant(plant_data: Dict[str, Any], p: Dict[str, float], meta: Dict[str, float]) -> Dict[str, Any]:
    """FLAWED STARTER: omits process contingencies, indirects/owner/IDC, and availability penalty."""
    q_fuel = float(plant_data["thermal_MW"])
    net = max(0.42 * q_fuel, 1.0)
    direct = 2.0e9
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
    p = dict(BASE)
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
