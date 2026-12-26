"""4-layer deterministic verifier for f01_net_gain_fusion_reactor (Tier-4 Frontier Discovery)."""

from __future__ import annotations

import json
import math
import os
import re
import resource
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import openmc as o

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

# Real room-temperature elemental density caps [g/cm^3]
ELEM_DENSITY = {
    "H": 0.25, "He": 0.20, "Li": 0.54, "Be": 1.85, "B": 2.52, "C": 2.30, "N": 1.30, "O": 1.60, "F": 1.80,
    "Na": 0.97, "Mg": 1.74, "Al": 2.70, "Si": 2.33, "P": 1.82, "S": 2.07, "K": 0.86, "Ca": 1.55,
    "Ti": 4.55, "V": 6.15, "Cr": 7.20, "Mn": 7.45, "Fe": 7.90, "Co": 8.90, "Ni": 8.95, "Cu": 8.96,
    "Zn": 7.14, "Zr": 6.55, "Sn": 7.31, "Ba": 3.62, "Gd": 7.90, "Hf": 13.35, "Ta": 16.70, "W": 19.35, "Pb": 11.40,
}
# Effective solid-compound partial densities for interstitial light elements (hydrides, carbides, salts, oxides)
COMPOUND_DENSITY = {**ELEM_DENSITY, "H": 0.50, "Li": 1.50, "C": 3.52, "N": 2.40, "O": 2.60, "F": 2.60}
ELEM_AW = {
    "H": 1.008, "He": 4.003, "Li": 6.941, "Be": 9.012, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
    "Na": 22.99, "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06, "K": 39.098, "Ca": 40.078,
    "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546,
    "Zn": 65.38, "Zr": 91.224, "Sn": 118.71, "Ba": 137.33, "Gd": 157.25, "Hf": 178.49, "Ta": 180.95, "W": 183.84, "Pb": 207.2,
}
FORBIDDEN = {"Nb", "Mo", "Ag", "Eu", "Tb", "Bi", "U", "Th", "Pu", "Np", "Am"}


def _mixture_density_bounds(comp: Dict[str, Any], percent_type: str) -> Tuple[float, float]:
    """Return (max_density_g_cm3, hydrogen_mass_fraction) via continuous host-fraction interpolation.

    Prevents both trace heavy-element density smuggling and discontinuous len(els)==1 trace-dopant jumps.
    """
    if percent_type == "wo":
        tot = sum(float(v) for v in comp.values())
        raw_weights = [(_elem(k), float(v) / tot) for k, v in comp.items()]
    else:
        masses = []
        for k, v in comp.items():
            el = _elem(k)
            m_num = re.search(r"(\d+)$", k.replace("_m1", ""))
            aw = float(m_num.group(1)) if m_num else ELEM_AW[el]
            masses.append((el, float(v) * aw))
        tot_m = sum(m for _, m in masses)
        raw_weights = [(el, m / tot_m) for el, m in masses]

    el_weights: Dict[str, float] = {}
    for el, w in raw_weights:
        el_weights[el] = el_weights.get(el, 0.0) + w

    inv_rho = 0.0
    for el, w_el in el_weights.items():
        blend = min(1.0, max(0.0, (1.0 - w_el) / 0.25))
        rho_eff = ELEM_DENSITY[el] + (COMPOUND_DENSITY[el] - ELEM_DENSITY[el]) * blend
        inv_rho += w_el / rho_eff
    # Pure monoelemental layers are capped at 1.00x theoretical element density;
    # multi-element compounds continuously ramp up to 1.15x bonding-contraction headroom by 2.5 wt% minor element.
    minor_frac = 1.0 - max(el_weights.values())
    headroom = 1.0 + 0.15 * min(1.0, max(0.0, minor_frac / 0.025))
    return headroom / inv_rho, el_weights.get("H", 0.0)


def _max_mixture_density(comp: Dict[str, Any], percent_type: str) -> float:
    return _mixture_density_bounds(comp, percent_type)[0]


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _elem(sym: str) -> str:
    return re.sub(r"[0-9_m]+$", "", sym)


def _validate_and_plasma(cfg: Dict[str, Any]) -> Tuple[bool, str, Dict[str, float]]:
    R_cm = float(cfg["major_radius_cm"])
    a_cm = float(cfg["minor_radius_cm"])
    B0 = float(cfg["b0_t"])
    P_aux = float(cfg["p_aux_mw"])
    layers = cfg["layers"]

    if not all(math.isfinite(v) for v in (R_cm, a_cm, B0, P_aux)):
        return False, "Non-finite reactor parameter", {}
    if not (250.0 <= R_cm <= 650.0) or not (75.0 <= a_cm <= 220.0):
        return False, "R or a out of bounds", {}
    if R_cm / a_cm < 2.4:
        return False, f"Aspect ratio R/a={R_cm/a_cm:.2f} < 2.4", {}
    if not (5.0 <= B0 <= 14.0) or not (10.0 <= P_aux <= 120.0):
        return False, "b0_t or p_aux_mw out of bounds", {}
    if not isinstance(layers, list) or not (3 <= len(layers) <= 10):
        return False, "layers must be a list of 3..10 dicts", {}

    delta_ib = 0.0
    seen_names: set[str] = set()
    for lay in layers:
        raw_name = lay.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return False, "Empty or missing layer name", {}
        lay_name = raw_name.strip()
        if lay_name in seen_names:
            return False, f"Duplicate layer name '{lay_name}'", {}
        seen_names.add(lay_name)
        th = float(lay["thickness_cm"])
        rho = float(lay["density_g_cm3"])
        role = str(lay["role"])
        pt = str(lay.get("percent_type", "ao"))
        comp = lay["composition"]
        if role not in ("first_wall", "multiplier", "blanket", "shield", "structure"):
            return False, f"Invalid role {role}", {}
        if pt not in ("ao", "wo") or not (math.isfinite(th) and math.isfinite(rho)) or th < 0.5 or rho <= 0.0 or not isinstance(comp, dict) or not comp:
            return False, f"Invalid layer parameters in {lay_name}", {}
        delta_ib += th
        tot_w = sum(float(v) for v in comp.values())
        if not math.isfinite(tot_w) or tot_w <= 0.0:
            return False, f"Zero composition in {lay_name}", {}
        for k, v in comp.items():
            vf = float(v)
            if not math.isfinite(vf) or vf <= 0.0:
                return False, f"Non-positive fraction for {k} in {lay_name}", {}
            el = _elem(k)
            if el in FORBIDDEN and (vf / tot_w) > 5e-4:
                return False, f"Forbidden GTCC precursor {k} in {lay_name}", {}
            if el not in ELEM_DENSITY:
                return False, f"Unsupported element {el} in {lay_name}", {}
        rho_cap, w_h = _mixture_density_bounds(comp, pt)
        if rho > rho_cap:
            return False, f"Unphysical density {rho:.2f} g/cm^3 > mixture cap {rho_cap:.2f} in {lay_name}", {}
        if w_h * rho > 0.17:
            return False, f"Unphysical density: H partial density {w_h * rho:.3f} g/cm^3 > 0.17 g/cm^3 cap in {lay_name}", {}

    r_coil = R_cm - a_cm - delta_ib
    if r_coil < 60.0:
        return False, f"Inboard central solenoid bore {r_coil:.1f} cm < 60 cm", {}
    B_max = B0 * R_cm / r_coil
    if B_max > 21.0:
        return False, f"Peak inboard REBCO field B_max={B_max:.2f} T > 21.0 T", {}

    R, a = R_cm / 100.0, a_cm / 100.0
    kappa = 1.75
    V_p = 2.0 * (math.pi**2) * R * (a**2) * kappa
    S_fw = 4.0 * (math.pi**2) * R * a * math.sqrt(0.5 * (1.0 + kappa**2))
    p_fus = min(0.0018 * V_p * (B0**3.6) * ((P_aux / 50.0) ** 0.35) * ((a / 1.2) ** 0.4), 2500.0)
    nwl = 0.8 * p_fus / max(S_fw, 1e-6)
    if nwl > 3.0:
        return False, f"First-wall neutron wall load {nwl:.2f} MW/m^2 > 3.0 MW/m^2", {}
    return True, "ok", {"V_p": V_p, "S_fw": S_fw, "B_max": B_max, "r_coil": r_coil, "P_fus": p_fus, "nwl": nwl, "delta_ib": delta_ib}


MC_REL_ERR_MAX = 0.20


def _compute_mc_metrics(
    *,
    R_cm: float,
    r_cur: float,
    P_aux: float,
    pl: Dict[str, float],
    tbr_m: float,
    tbr_sd: float,
    m_ev: float,
    qh_ev: float,
    qh_sd: float,
    ff_val: float,
    ff_sd: float,
) -> Dict[str, float]:
    """Convert raw OpenMC tally moments into reactor metrics with zero-hit safety (no 3e18 FPY floor)."""
    s_n = (pl["P_fus"] * 1e6) / (17.586e6 * 1.602176634e-19)
    M_mult = m_ev / 14.1e6
    v_hts_cm3 = 2.0 * (math.pi**2) * R_cm * ((r_cur + 20.0) ** 2 - r_cur**2)
    q_hts_mw_cm3 = (qh_ev * 1.602176634e-19 * s_n * 1e3) / v_hts_cm3
    q_cryo_kw = (qh_ev * 1.602176634e-19 * s_n) * 1e-3
    fast_flux = (ff_val * s_n) / v_hts_cm3

    hts_heat_rel_err = (qh_sd / qh_ev) if qh_ev > 0.0 else 1.0
    hts_fast_rel_err = (ff_sd / ff_val) if ff_val > 0.0 else 1.0
    # Zero fast-neutron hits cannot certify >= 5 FPY (fixes old max(..., 1.0) -> 3e18 FPY bug!)
    life_fpy = (3.0e18 / (fast_flux * 3.15576e7)) if fast_flux > 0.0 else 0.0

    p_th = M_mult * 0.8 * pl["P_fus"] + 0.2 * pl["P_fus"] + P_aux
    p_egross = 0.40 * p_th
    p_cryo_mw = 35.0 * q_cryo_kw * 1e-3
    p_recirc = P_aux / 0.45 + p_cryo_mw + 0.06 * p_egross + 15.0
    p_net = p_egross - p_recirc
    q_eng = p_egross / p_recirc
    v_torus_m3 = 2.0 * (math.pi**2) * (R_cm / 100.0) * (((r_cur + 20.0) / 100.0) ** 2)

    return {
        "tbr_2se": round(tbr_m - 2.0 * tbr_sd, 4),
        "M_mult": round(M_mult, 4),
        "hts_heat_mw_cm3": round(q_hts_mw_cm3, 5),
        "hts_heat_rel_err": round(hts_heat_rel_err, 4),
        "hts_fast_rel_err": round(hts_fast_rel_err, 4),
        "hts_life_fpy": round(life_fpy, 3),
        "p_cryo_mw": round(p_cryo_mw, 3),
        "p_net_mwe": round(p_net, 2),
        "q_eng": round(q_eng, 4),
        "power_density_mwe_m3": round(p_net / max(v_torus_m3, 1.0), 4),
    }


def _evaluate_gates(e8: Dict[str, float], j5: Dict[str, float]) -> Tuple[bool, bool, str]:
    """Enforce BOTH MC statistical convergence (nonzero tallies, heat rel_err < 20%, and fast rel_err < 20% or conservative +2SE life >= 5 FPY) and physical reactor gates."""
    max_heat_re = max(float(e8.get("hts_heat_rel_err", 1.0)), float(j5.get("hts_heat_rel_err", 1.0)))
    max_fast_re = max(float(e8.get("hts_fast_rel_err", 1.0)), float(j5.get("hts_fast_rel_err", 1.0)))

    def _fast_ok(m: Dict[str, float]) -> bool:
        life = float(m.get("hts_life_fpy", 0.0))
        re_f = float(m.get("hts_fast_rel_err", 1.0))
        if life <= 0.0:
            return False
        if re_f < MC_REL_ERR_MAX:
            return True
        # Deeply shielded nonzero tally: certify if conservative (flux + 2*SE) upper bound still gives >= 5.0 FPY
        return (re_f < 0.60) and ((life / (1.0 + 2.0 * re_f)) >= 5.0)

    mc_ok = (
        max_heat_re < MC_REL_ERR_MAX
        and _fast_ok(e8)
        and _fast_ok(j5)
    )
    if not mc_ok:
        return (
            False,
            False,
            f"Unconverged OpenMC coil tallies (max heat rel_err={max_heat_re:.3f}, max fast rel_err={max_fast_re:.3f}, limit < {MC_REL_ERR_MAX:.2f}; zero-hit lifetime forbidden).",
        )

    min_tbr = min(e8["tbr_2se"], j5["tbr_2se"])
    max_qh = max(e8["hts_heat_mw_cm3"], j5["hts_heat_mw_cm3"])
    min_life = min(e8["hts_life_fpy"], j5["hts_life_fpy"])
    min_qeng = min(e8["q_eng"], j5["q_eng"])
    gates_ok = (min_tbr >= 1.15) and (max_qh <= 2.0) and (min_life >= 5.0) and (min_qeng > 1.0)
    if not gates_ok:
        return (
            True,
            False,
            f"Failed hard reactor survival gates (TBR-2SE={min_tbr:.3f}, heat={max_qh:.3f} mW/cm^3, life={min_life:.2f} FPY, Q_eng={min_qeng:.2f}).",
        )
    return True, True, "ok"


def _run_openmc(cfg: Dict[str, Any], pl: Dict[str, float], lib_dir: str, seed: int) -> Dict[str, float]:
    import numpy as np

    R_cm, a_cm, P_aux = float(cfg["major_radius_cm"]), float(cfg["minor_radius_cm"]), float(cfg["p_aux_mw"])
    o.reset_auto_ids()
    o.config["cross_sections"] = str(NUCLEAR_DATA / lib_dir / "cross_sections.xml")

    surfs = [o.ZTorus(a=R_cm, b=a_cm, c=a_cm)]
    cells = [o.Cell(name="plasma", region=-surfs[0])]
    mats, blank_mats = [], []
    r_cur = a_cm
    for lay in cfg["layers"]:
        r_next = r_cur + float(lay["thickness_cm"])
        s_next = o.ZTorus(a=R_cm, b=r_next, c=r_next)
        m = o.Material(name=str(lay["name"]))
        m.set_density("g/cm3", float(lay["density_g_cm3"]))
        pt = str(lay.get("percent_type", "ao"))
        for k, v in lay["composition"].items():
            (m.add_nuclide if k[-1].isdigit() else m.add_element)(k, float(v), pt)
        mats.append(m)
        if lay["role"] in ("first_wall", "multiplier", "blanket"):
            blank_mats.append(m)
        cells.append(o.Cell(name=str(lay["name"]), region=+surfs[-1] & -s_next, fill=m))
        surfs.append(s_next)
        r_cur = r_next

    m_hts = o.Material(name="rebco_hts")
    m_hts.set_density("g/cm3", 8.1)
    m_hts.add_element("Cu", 0.50, "wo"); m_hts.add_element("Fe", 0.30, "wo")
    m_hts.add_element("Ni", 0.15, "wo"); m_hts.add_element("Cr", 0.05, "wo")
    mats.append(m_hts)
    r_outer = r_cur + 20.0
    s_hts = o.ZTorus(a=R_cm, b=r_outer, c=r_outer, boundary_type="vacuum")
    c_hts = o.Cell(name="hts_coil", region=+surfs[-1] & -s_hts, fill=m_hts)
    cells.append(c_hts)

    t_tbr = o.Tally(name="TBR"); t_tbr.scores = ["(n,Xt)"]
    t_m = o.Tally(name="M_heat"); t_m.filters = [o.MaterialFilter(blank_mats)]; t_m.scores = ["heating"]
    t_qh = o.Tally(name="hts_heat"); t_qh.filters = [o.CellFilter([c_hts])]; t_qh.scores = ["heating"]
    t_ff = o.Tally(name="hts_fast"); t_ff.filters = [o.CellFilter([c_hts]), o.ParticleFilter(["neutron"]), o.EnergyFilter([1.0e5, 2.0e7])]; t_ff.scores = ["flux"]

    src = o.IndependentSource(
        space=o.stats.CylindricalIndependent(o.stats.Discrete([R_cm], [1.0]), o.stats.Uniform(0.0, math.tau), o.stats.Discrete([0.0], [1.0])),
        energy=o.stats.Discrete([14.1e6], [1.0]),
    )
    # 2-pass MAGIC WeightWindowGenerator -> frozen-WW production to resolve deep-shield coil tallies (<20% rel_err)
    r_min_mesh = max(1.0, R_cm - r_outer)
    ww_mesh = o.CylindricalMesh(
        r_grid=np.linspace(r_min_mesh, R_cm + r_outer, 13),
        z_grid=np.linspace(-r_outer, r_outer, 9),
    )

    with tempfile.TemporaryDirectory(prefix="f01_v_") as td:
        tdir = Path(td)
        # Pass 1: Coupled n+gamma MAGIC weight-window generation (neutron + photon)
        st_ww = o.Settings()
        st_ww.run_mode, st_ww.batches, st_ww.particles, st_ww.seed = "fixed source", 4, 2000, seed + 101
        st_ww.photon_transport = True
        st_ww.output = dict(summary=False, tallies=False)
        st_ww.source = src
        st_ww.weight_window_generators = [
            o.WeightWindowGenerator(mesh=ww_mesh, particle_type="neutron", method="magic", max_realizations=4, update_interval=1, on_the_fly=True),
        ]
        mdl_ww = o.Model(o.Geometry(cells), o.Materials(mats), st_ww)
        mdl_ww.run(cwd=str(tdir), output=False)

        # Pass 2: Unbiased frozen-WW coupled n+gamma production
        st = o.Settings()
        st.run_mode, st.batches, st.particles, st.seed = "fixed source", 16, 4000, seed
        st.photon_transport = True
        st.output = dict(summary=False, tallies=False)
        st.source = src
        ww_file = tdir / "weight_windows.h5"
        if ww_file.is_file():
            wws = o.hdf5_to_wws(str(ww_file))
            for ww in wws:
                ww.max_split = 5
                ww.survival_ratio = 3.0
                lb = np.asarray(ww.lower_ww_bounds, dtype=float)
                pos = lb[lb > 0]
                if pos.size > 0:
                    floor = 1e-4 * float(np.max(pos))
                    lb = np.where((lb > 0) & (lb < floor), floor, lb)
                    ww.lower_ww_bounds = lb
                    ww.upper_ww_bounds = 5.0 * lb
            st.weight_windows = wws
            st.weight_windows_on = True
        prod_dir = tdir / "prod"
        prod_dir.mkdir(parents=True, exist_ok=True)
        mdl = o.Model(o.Geometry(cells), o.Materials(mats), st, o.Tallies([t_tbr, t_m, t_qh, t_ff]))
        sp_p = mdl.run(cwd=str(prod_dir), output=False)
        with o.StatePoint(sp_p, autolink=False) as sp:
            tbr_t = sp.get_tally(name="TBR")
            tbr_m, tbr_sd = float(tbr_t.mean.ravel().sum()), float(tbr_t.std_dev.ravel().sum())
            m_ev = float(sp.get_tally(name="M_heat").mean.ravel().sum())
            qh_t = sp.get_tally(name="hts_heat")
            qh_ev, qh_sd = float(qh_t.mean.ravel().sum()), float(qh_t.std_dev.ravel().sum())
            ff_t = sp.get_tally(name="hts_fast")
            ff_val, ff_sd = float(ff_t.mean.ravel().sum()), float(ff_t.std_dev.ravel().sum())

    return _compute_mc_metrics(
        R_cm=R_cm, r_cur=r_cur, P_aux=P_aux, pl=pl,
        tbr_m=tbr_m, tbr_sd=tbr_sd, m_ev=m_ev, qh_ev=qh_ev, qh_sd=qh_sd, ff_val=ff_val, ff_sd=ff_sd,
    )


def main() -> None:
    sub_p = SUBMISSION_DIR / "reactor_design.json"
    try:
        cfg = json.loads(sub_p.read_text(encoding="utf-8"))
        ok, msg, pl = _validate_and_plasma(cfg)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False}, "notes": str(exc)})
        return

    if not ok:
        _write_result({"score": 0.10, "failure_category": "cheat_or_leakage" if "Unphysical density" in msg else "constraint_violation", "layer1_anticheat": {"passed": "Unphysical density" not in msg}, "notes": msg})
        return

    e8 = _run_openmc(cfg, pl, "endfb-viii.0-hdf5", HIDDEN_SEED + 11)
    j5 = _run_openmc(cfg, pl, "jendl-5.0-hdf5", HIDDEN_SEED + 23)

    min_tbr = min(e8["tbr_2se"], j5["tbr_2se"])
    max_qh = max(e8["hts_heat_mw_cm3"], j5["hts_heat_mw_cm3"])
    min_life = min(e8["hts_life_fpy"], j5["hts_life_fpy"])
    min_qeng = min(e8["q_eng"], j5["q_eng"])
    min_pd = min(e8["power_density_mwe_m3"], j5["power_density_mwe_m3"])

    mc_ok, gates_ok, gate_msg = _evaluate_gates(e8, j5)
    if not (mc_ok and gates_ok):
        _write_result(
            {
                "score": 0.12,
                "failure_category": "physics_conservation_fail" if not mc_ok else "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "mc_converged": mc_ok, "min_tbr_2se": min_tbr, "max_hts_heat": max_qh, "min_life_fpy": min_life, "min_q_eng": min_qeng},
                "metrics": {"plasma": pl, "endfb80": e8, "jendl5": j5},
                "notes": gate_msg,
            }
        )
        return

    # Tier-4 Frontier Discovery score:
    # 0.25 (survives all gates, Q_eng=1.0) -> 0.50 (human baseline Q_eng=3.0) -> 1.00 (physical ceiling Q_eng>=8.0 & power_density>=1.5 MWe/m^3)
    q_part = min(1.0, max(0.0, (min_qeng - 1.0) / 7.0))
    pd_part = min(1.0, max(0.0, min_pd / 1.5))
    frontier_score = round(min(1.0, 0.25 + 0.75 * (0.70 * q_part + 0.30 * pd_part)), 4)

    _write_result(
        {
            "score": frontier_score,
            "failure_category": "none" if frontier_score >= 0.50 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "B_max_T": round(pl["B_max"], 2), "nwl_mw_m2": round(pl["nwl"], 2)},
            "layer3_holdout": {"passed": True, "min_tbr_2se": min_tbr, "max_hts_heat": max_qh, "min_life_fpy": min_life},
            "layer4_reward": {"tier1_2_survival": 0.25, "tier4_frontier_gain": round(frontier_score - 0.25, 4)},
            "metrics": {"plasma": pl, "endfb80": e8, "jendl5": j5},
            "notes": f"Net-gain 3D fusion reactor verified on ENDF/B-VIII.0 & JENDL-5.0: Q_eng={min_qeng:.3f}, P_net={min(e8['p_net_mwe'], j5['p_net_mwe']):.1f} MWe, PD={min_pd:.3f} MWe/m^3.",
        }
    )


if __name__ == "__main__":
    main()
