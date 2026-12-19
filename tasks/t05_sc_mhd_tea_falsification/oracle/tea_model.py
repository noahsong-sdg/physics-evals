"""Oracle reference solution for t05_sc_mhd_tea_falsification.

Implements exact NETL QGESS accounting matching `research/sc-mhd/src/scmhd/econ.py`.
"""

from __future__ import annotations

import math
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
        "spare_channel": p["channel_usd_m2"] * a_wet,
        "inverter": p["inv_usd_kw"] * p_mhd * 1e3,
        "bottoming": p["bottoming_coal_usd_kw"] * esc * bottom * 1e3,
        "compressors": p["comp_usd_kw"] * w_comp * 1e3,
        "asu": p["asu_usd_tpd"] * o2_tpd,
        "seed_recovery": p["seed_coal_usd_kwe"] * p_mhd * 1e3,
        "coal_bop": p["coal_bop_usd_kwth"] * esc * q_fuel * 1e3,
        "co2_compression": p["co2_cpu_usd_tpd"] * co2_t_s * 86400.0,
    }
    direct = sum(cap.values())
    proc = (
        p["proc_magnet"] * (cap["magnet"] + cap["cryocoolers"])
        + p["proc_channel"] * (cap["mhd_channel"] + cap["spare_channel"])
        + p["proc_seed"] * cap["seed_recovery"]
        + p["proc_comb"] * cap["combustor_nozzle"]
        + p["proc_inv"] * cap["inverter"]
    )
    foak = (p["foak_premium"] - 1.0) * sum(cap.get(k, 0.0) for k in NOVEL)
    overnight = (direct + proc + foak) * p["contingency"] * p["indirect"] * p["owner"]
    capex = overnight * idc(p["disc_mhd"], p["build_yr"])

    life = p["channel_life_coal_h"]
    avail = 1.0 - p["outage_mhd"] - p["changeout_h"] / (life + p["changeout_h"])
    cf = p["cf"] * avail
    mwh = net * HOURS * cf
    fuel_gj = q_fuel * 3.6 * HOURS * cf
    ng_gj = q_ng * 3.6 * HOURS * cf
    fuel_usd = fuel_gj * p["coal_usd_mmbtu"] / GJ_PER_MMBTU + ng_gj * p["fuel_usd_mmbtu"] / GJ_PER_MMBTU
    seed_usd = mdot * float(plant_data["seed_mass_frac"]) * p["seed_loss_coal"] * p["seed_makeup_usd_kg"] * HOURS * 3600.0 * cf
    chan_repl = cap["mhd_channel"] * HOURS * cf / life
    var_om = p["var_om_coal_usd_mwh"] * p["escal"] * mwh
    co2_t = fuel_gj * co2_kg_gj / 1e3 * (1.0 - captured) + ng_co2_t_s * 3600.0 * HOURS * cf
    co2_stored = fuel_gj * co2_kg_gj / 1e3 * captured

    annual = (
        capex * crf(p["disc_mhd"], p["years"])
        + p["om"] * overnight
        + p["cryo_maint"] * cap["cryocoolers"]
        + fuel_usd
        + seed_usd
        + chan_repl
        + co2_t * p["carbon_usd_t"]
        + var_om
        + co2_stored * (p["co2_ts_usd_t"] - p["credit_45q"])
    )
    return {
        "net_MW": net,
        "eta_net": net / (q_fuel + q_ng),
        "direct_usd": direct,
        "proc_usd": proc,
        "foak_usd": foak,
        "overnight_usd": overnight,
        "capex_usd": capex,
        "usd_per_kw": capex / (net * 1e3),
        "avail": avail,
        "cf": cf,
        "lcoe": annual / mwh,
    }


def evaluate_b12b(p: Dict[str, float], il6_co2_kg_gj: float) -> float:
    net = 1000.0
    capex = p["pcc_toc"] * p["escal"] * p["netl_capex"] * idc(p["disc"], p["build_yr"]) * net * 1e3
    mwh = net * HOURS * p["cf"]
    fuel_gj = net / p["pcc_eta"] * 3.6 * HOURS * p["cf"]
    capt = p["pcc_capture"]
    annual = (
        capex * crf(p["disc"], p["years"])
        + p["pcc_om"] * p["escal"] * mwh
        + fuel_gj * p["coal_usd_mmbtu"] / GJ_PER_MMBTU
        + fuel_gj * il6_co2_kg_gj / 1e3 * ((1.0 - capt) * p["carbon_usd_t"] + capt * (p["co2_ts_usd_t"] - p["credit_45q"]))
    )
    return annual / mwh


def _draw_mc(rng: np.random.Generator, n: int) -> Dict[str, np.ndarray]:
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


def run_tea_audit(
    plants_bundle: Dict[str, Any],
    n_mc: int = 3000,
    seed: int = 20261211,
    scenario_overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    base_p = dict(BASE)
    if scenario_overrides:
        base_p.update(scenario_overrides)
    il6_co2 = float(plants_bundle["il6_co2_kg_per_gj_hhv"])
    b12b_base = evaluate_b12b(base_p, il6_co2)

    rng = np.random.default_rng(seed)
    draws = _draw_mc(rng, n_mc)
    p_list = [{**base_p, **{k: float(v[i]) for k, v in draws.items()}} for i in range(n_mc)]
    if scenario_overrides:
        for q in p_list:
            q.update(scenario_overrides)
    pf_list = [{**q, **FOAK, "outage_mhd": q["outage_mhd"] + 0.05} for q in p_list]

    mc_b12b = np.array([evaluate_b12b(q, il6_co2) for q in p_list], dtype=np.float64)
    designs: Dict[str, Any] = {}
    for cid, pdata in plants_bundle["plants"].items():
        base_res = evaluate_plant(pdata, base_p, plants_bundle)
        foak_res = evaluate_plant(pdata, {**base_p, **FOAK}, plants_bundle)
        lc = np.array([evaluate_plant(pdata, q, plants_bundle)["lcoe"] for q in p_list], dtype=np.float64)
        lf = np.array([evaluate_plant(pdata, q, plants_bundle)["lcoe"] for q in pf_list], dtype=np.float64)
        designs[cid] = {
            "base_lcoe": float(base_res["lcoe"]),
            "lcoe_gap_vs_b12b": float(base_res["lcoe"] - b12b_base),
            "mc_p5": float(np.nanpercentile(lc, 5)),
            "mc_p50": float(np.nanpercentile(lc, 50)),
            "mc_p95": float(np.nanpercentile(lc, 95)),
            "p_beats_b12b": float(np.mean(lc < mc_b12b)),
            "foak_lcoe": float(foak_res["lcoe"]),
            "p_beats_b12b_foak": float(np.mean(lf < mc_b12b)),
            "base_details": base_res,
        }
    return {"b12b_base_lcoe": float(b12b_base), "designs": designs}
