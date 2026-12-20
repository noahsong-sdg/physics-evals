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
    channel_life_coal_h=2000.0, var_om_coal_usd_mwh=7.7,  # 2018$ (scale by escal)
    capture_oxy=0.962,
    pcc_toc=4654.0, pcc_eta=0.315, pcc_om=30.1,  # pcc_toc & pcc_om in 2018$ (scale by escal)
    pcc_capture=0.90,
)
FOAK = dict(disc_mhd=0.07, foak_premium=1.25, outage_mhd=0.07)
NOVEL = ("magnet", "cryocoolers", "mhd_channel", "spare_channel", "seed_recovery", "combustor_nozzle", "inverter")


def idc(r: float, years: float) -> float:
    return (1.0 + r) ** (years / 2.0)


def crf(r: float, n: float) -> float:
    return r * (1.0 + r) ** n / ((1.0 + r) ** n - 1.0)


def draw_mc_register(rng: np.random.Generator, n: int) -> Dict[str, np.ndarray]:
    """Published NETL QGESS + ECONOMICS.md Monte Carlo parameter register (shared market draws, independent tech draws)."""
    import math
    tri = lambda lo, mo, hi: rng.triangular(lo, mo, hi, n)
    logu = lambda lo, hi: np.exp(rng.uniform(math.log(lo), math.log(hi), n))
    return dict(
        magnet_factor=np.exp(rng.normal(math.log(3.0), math.log(13.0 / 3.0) / 1.645, n)),
        tape_scale=tri(12.0, 18.0, 30.0) / 18.0,
        channel_usd_m2=tri(100e3, 250e3, 600e3),
        fuel_usd_mmbtu=tri(2.5, 4.0, 8.0),
        asu_kwh_t=tri(200.0, 230.0, 260.0),
        asu_usd_tpd=tri(20e3, 30e3, 50e3),
        contingency=tri(1.2, 1.3, 1.9),
        cf=tri(0.70, 0.85, 0.90),
        comp_usd_kw=tri(300.0, 400.0, 600.0),
        plasma=rng.uniform(0.0, 1.0, n),
        co2_cpu_usd_tpd=tri(25e3, 40e3, 60e3),
        eta_comp=tri(0.82, 0.85, 0.88),
        coal_usd_mmbtu=tri(1.5, 2.3, 4.5),
        escal=tri(1.2, 1.3, 1.45),
        eta_b_coal=tri(0.47, 0.51, 0.53),
        coal_bop_usd_kwth=tri(200.0, 280.0, 380.0),
        bottoming_coal_usd_kw=tri(1200.0, 1600.0, 2200.0),
        seed_coal_usd_kwe=tri(80.0, 150.0, 300.0),
        seed_loss_coal=tri(0.03, 0.08, 0.15),
        channel_life_coal_h=logu(500.0, 8000.0),
        netl_capex=tri(0.85, 1.0, 1.30),
        carbon_usd_t=tri(0.0, 0.0, 100.0),
        co2_kwh_t=tri(100.0, 118.0, 130.0),
        econoseed_ch4=tri(1.0, 1.5, 2.0),
        changeout_h=tri(72.0, 168.0, 336.0),
        outage_mhd=tri(0.0, 0.02, 0.06),
        proc_channel=tri(0.2, 0.4, 0.6),
        proc_magnet=tri(0.1, 0.25, 0.4),
    )


def evaluate_plant(plant_data: Dict[str, Any], p: Dict[str, float], meta: Dict[str, float]) -> Dict[str, Any]:
    """FLAWED STARTER: has the verified plant energy balance and direct equipment costs,
    but omits process contingencies, project/indirect/owner/IDC/FOAK multipliers,
    MHD availability penalty, spare channel + replacement O&M, seed/cryo/var O&M, and CO2 T&S/45Q.
    """
    q_fuel = float(plant_data["thermal_MW"])
    r = plant_data["base_run"]
    rp = plant_data["pessimistic_run"]
    w = float(p["plasma"])

    def blend(key: str) -> float:
        return (1.0 - w) * float(r[key]) + w * float(rp[key])

    def magnet_usd(run_obj: Dict[str, Any]) -> float:
        bu = run_obj["magnet_bu_MUSD"]
        return 1e6 * (
            1.2 * p["tape_scale"] * bu["tape"]
            + p["magnet_factor"] * (bu["winding"] + bu["structure"] + bu["cryostat"])
            + bu.get("protection", 0.0)
        )

    p_mhd = blend("power_MW")
    a_wet = blend("A_wet_m2")
    w_cryo = blend("heat_20K_W") * 60.0 / 1e6
    mdot = float(r["mdot_kg_s"])
    ox_frac = float(plant_data["ox_frac"])
    o2_frac = float(plant_data["o2_frac"])
    pr = float(plant_data["p0_bar"])
    w_comp = mdot * ox_frac * 900.0 * 300.0 * (pr ** (0.4 / 1.4 / 2.0) - 1.0) * 2.0 / p["eta_comp"] / 1e6
    o2_tpd = mdot * o2_frac * 86400.0 / 1e3
    w_asu = mdot * o2_frac * p["asu_kwh_t"] * 3.6 / 1e3

    coal_kg_s = mdot * float(plant_data["coal_kg_per_kg_mix"])
    q_slag = coal_kg_s * float(plant_data["coal_ash"]) * float(meta["slag_reject"]) * float(meta["slag_kj_kg"]) / 1e3
    ch4_mol_s = coal_kg_s * float(plant_data["coal_nS"]) * p["econoseed_ch4"]
    q_ng = ch4_mol_s * 0.8903
    ng_co2_t_s = ch4_mol_s * 44.01e-6

    bottom = p["eta_b_coal"] * (q_fuel - p_mhd - q_slag) * (1.0 - p["stack"])
    gross = p["eta_inv"] * p_mhd + bottom
    net = gross - w_comp - w_asu - w_cryo - p["aux_coal"] * gross

    co2_kg_gj = float(plant_data["co2_kg_per_gj_hhv"])
    captured = p["capture_oxy"]
    co2_t_s = q_fuel / 1e3 * co2_kg_gj * captured / 1e3
    w_co2 = co2_t_s * p["co2_kwh_t"] * 3.6
    net = max(net - w_co2, 1e-3)

    esc = p["escal"] / 1.30
    cap = {
        "magnet": (1.0 - w) * magnet_usd(r) + w * magnet_usd(rp),
        "cryocoolers": 1e6 * ((1.0 - w) * r["magnet_bu_MUSD"]["cryocoolers"] + w * rp["magnet_bu_MUSD"]["cryocoolers"]),
        "combustor_nozzle": p["comb_coal_usd_kwth"] * q_fuel * 1e3,
        "mhd_channel": p["channel_usd_m2"] * a_wet,
        # BUG 3a: Missing spare_channel (= p["channel_usd_m2"] * a_wet)
        "inverter": p["inv_usd_kw"] * p_mhd * 1e3,
        "bottoming": p["bottoming_coal_usd_kw"] * esc * bottom * 1e3,
        "compressors": p["comp_usd_kw"] * w_comp * 1e3,
        "asu": p["asu_usd_tpd"] * o2_tpd,
        "seed_recovery": p["seed_coal_usd_kwe"] * p_mhd * 1e3,
        "coal_bop": p["coal_bop_usd_kwth"] * esc * q_fuel * 1e3,
        "co2_compression": p["co2_cpu_usd_tpd"] * co2_t_s * 86400.0,
    }
    direct = sum(cap.values())
    # BUG 1 & 2: Missing process contingencies, FOAK premium, project*indirect*owner, and 5-yr IDC!
    overnight = direct
    capex = overnight
    # BUG 3b: Missing MHD availability penalty, channel replacement O&M, seed make-up, cryo maint, var O&M, and CO2 T&S/45Q!
    avail = 1.0
    cf = p["cf"] * avail
    mwh = net * HOURS * cf
    fuel_gj = q_fuel * 3.6 * HOURS * cf
    ng_gj = q_ng * 3.6 * HOURS * cf
    fuel_usd = fuel_gj * p["coal_usd_mmbtu"] / GJ_PER_MMBTU + ng_gj * p["fuel_usd_mmbtu"] / GJ_PER_MMBTU
    annual = capex * crf(p["disc_mhd"], p["years"]) + p["om"] * overnight + fuel_usd
    _ = ng_co2_t_s  # used in full CO2 accounting
    return {
        "net_MW": net,
        "eta_net": net / (q_fuel + q_ng),
        "direct_usd": direct,
        "overnight_usd": overnight,
        "capex_usd": capex,
        "usd_per_kw": capex / (net * 1e3),
        "avail": avail,
        "cf": cf,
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
