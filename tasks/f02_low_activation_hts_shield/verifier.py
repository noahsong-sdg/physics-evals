"""4-layer deterministic verifier for f02_low_activation_hts_shield (Tier-4 Frontier Discovery)."""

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
import openmc.data
import openmc.deplete as dep
import openmc.stats as s

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

S_LINE = 1.0e15  # n/(cm*s)
HEIGHT_CM = 100.0
R_INNER = 15.0

ELEM_DENSITY = {
    "H": 0.25, "He": 0.2, "Li": 0.54, "Be": 1.85, "B": 2.52, "C": 2.30, "N": 1.3, "O": 1.6, "F": 1.8,
    "Na": 0.97, "Mg": 1.74, "Al": 2.70, "Si": 2.33, "P": 1.82, "S": 2.07, "K": 0.86, "Ca": 1.55,
    "Ti": 4.55, "V": 6.15, "Cr": 7.20, "Mn": 7.45, "Fe": 7.90, "Co": 8.90, "Ni": 8.95, "Cu": 8.96,
    "Zn": 7.14, "Zr": 6.55, "Nb": 8.57, "Mo": 10.28, "Ag": 10.49, "Sn": 7.31, "Ba": 3.62, "Eu": 5.24,
    "Gd": 7.90, "Hf": 13.35, "Ta": 16.70, "W": 19.35, "Pb": 11.40, "Bi": 9.78,
}
ACTINIDES = {"U", "Th", "Pu", "Np", "Am", "Cm"}


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _elem(sym: str) -> str:
    return re.sub(r"[0-9_m]+$", "", sym)


def _validate(cfg: Dict[str, Any]) -> Tuple[bool, str, float]:
    layers = cfg["layers"]
    if not isinstance(layers, list) or not (2 <= len(layers) <= 8):
        return False, "layers must be a list of 2..8 dicts", 0.0
    tot = 0.0
    for lay in layers:
        th = float(lay["thickness_cm"])
        rho = float(lay["density_g_cm3"])
        pt = str(lay.get("percent_type", "ao"))
        comp = lay["composition"]
        if pt not in ("ao", "wo") or not (math.isfinite(th) and math.isfinite(rho)) or th < 0.5 or rho <= 0.0 or not isinstance(comp, dict) or not comp:
            return False, f"Invalid layer {lay.get('name')}", 0.0
        tot += th
        max_rho = 0.0
        for k, v in comp.items():
            if float(v) < 0.0:
                return False, f"Negative composition in {lay.get('name')}", 0.0
            el = _elem(k)
            if el in ACTINIDES:
                return False, f"Forbidden actinide {k}", 0.0
            if el not in ELEM_DENSITY:
                return False, f"Unsupported element {el}", 0.0
            max_rho = max(max_rho, ELEM_DENSITY[el])
        if rho > 1.15 * max_rho:
            return False, f"Unphysical density {rho:.2f} g/cm^3 > 1.15*{max_rho:.2f} in {lay.get('name')}", 0.0
    if tot > 65.0:
        return False, f"Total thickness {tot:.1f} cm > 65.0 cm cap", tot
    return True, "ok", tot


MC_REL_ERR_MAX = 0.20


def _compute_mc_metrics(r_cur: float, qh: float, qh_sd: float, ff: float, ff_sd: float, dose_10y: float) -> Dict[str, float]:
    """Convert raw OpenMC tally moments into shield metrics with zero-hit safety (no 3e18 FPY floor)."""
    s_tot = S_LINE * HEIGHT_CM
    v_hts = math.pi * ((r_cur + 10.0) ** 2 - r_cur**2) * HEIGHT_CM
    heat = (qh * 1.602176634e-19 * s_tot * 1e3) / v_hts
    fast_flux = (ff * s_tot) / v_hts
    hts_heat_rel_err = (qh_sd / qh) if qh > 0.0 else 1.0
    hts_fast_rel_err = (ff_sd / ff) if ff > 0.0 else 1.0
    life = (3.0e18 / (fast_flux * 3.15576e7)) if fast_flux > 0.0 else 0.0
    return {
        "hts_heat_mw_cm3": round(heat, 5),
        "hts_heat_rel_err": round(hts_heat_rel_err, 4),
        "hts_fast_rel_err": round(hts_fast_rel_err, 4),
        "hts_life_fpy": round(life, 3),
        "dose_10yr_msv_hr": round(dose_10y, 5),
    }


def _evaluate_gates(e8: Dict[str, float], j5: Dict[str, float]) -> Tuple[bool, bool, str]:
    """Enforce BOTH MC statistical convergence (<20% rel_err, nonzero tallies) and physical shield gates."""
    max_heat_re = max(float(e8.get("hts_heat_rel_err", 1.0)), float(j5.get("hts_heat_rel_err", 1.0)))
    max_fast_re = max(float(e8.get("hts_fast_rel_err", 1.0)), float(j5.get("hts_fast_rel_err", 1.0)))
    mc_ok = (
        max_heat_re < MC_REL_ERR_MAX
        and max_fast_re < MC_REL_ERR_MAX
        and float(e8.get("hts_life_fpy", 0.0)) > 0.0
        and float(j5.get("hts_life_fpy", 0.0)) > 0.0
    )
    if not mc_ok:
        return (
            False,
            False,
            f"Unconverged OpenMC shield tallies (max heat rel_err={max_heat_re:.3f}, max fast rel_err={max_fast_re:.3f}, limit < {MC_REL_ERR_MAX:.2f}; zero-hit lifetime forbidden).",
        )
    max_heat = max(e8["hts_heat_mw_cm3"], j5["hts_heat_mw_cm3"])
    min_life = min(e8["hts_life_fpy"], j5["hts_life_fpy"])
    max_dose = max(e8["dose_10yr_msv_hr"], j5["dose_10yr_msv_hr"])
    if not (max_heat <= 1.0 and min_life >= 10.0 and max_dose <= 0.10):
        return (
            True,
            False,
            f"Failed extreme shield survival gates (heat={max_heat:.3f}<=1.0, life={min_life:.2f}>=10 FPY, 10yr_dose={max_dose:.4f}<=0.10 mSv/hr).",
        )
    return True, True, "ok"


def _eval_lib(cfg: Dict[str, Any], lib_dir: str, chain_name: str, seed: int) -> Dict[str, float]:
    xs = NUCLEAR_DATA / lib_dir / "cross_sections.xml"
    ch = NUCLEAR_DATA / "chains" / chain_name
    o.reset_auto_ids()
    o.config["cross_sections"] = str(xs)
    o.config["chain_file"] = str(ch)

    z0, z1 = o.ZPlane(z0=-0.5 * HEIGHT_CM, boundary_type="reflective"), o.ZPlane(z0=0.5 * HEIGHT_CM, boundary_type="reflective")
    surfs = [o.ZCylinder(r=R_INNER)]
    cells = [o.Cell(name="void", region=-surfs[0] & +z0 & -z1)]
    mats = []
    r_cur = R_INNER
    front_mat = None
    for idx, lay in enumerate(cfg["layers"]):
        r_next = r_cur + float(lay["thickness_cm"])
        sn = o.ZCylinder(r=r_next)
        m = o.Material(name=str(lay["name"]))
        m.set_density("g/cm3", float(lay["density_g_cm3"]))
        pt = str(lay.get("percent_type", "ao"))
        for k, v in lay["composition"].items():
            (m.add_nuclide if k[-1].isdigit() else m.add_element)(k, float(v), pt)
        if idx == 0:
            m.depletable = True
            m.volume = math.pi * (r_next**2 - r_cur**2) * HEIGHT_CM
            front_mat = m
        mats.append(m)
        cells.append(o.Cell(name=str(lay["name"]), region=+surfs[-1] & -sn & +z0 & -z1, fill=m))
        surfs.append(sn)
        r_cur = r_next

    m_hts = o.Material(name="rebco_hts")
    m_hts.set_density("g/cm3", 8.1)
    m_hts.add_element("Cu", 0.50, "wo"); m_hts.add_element("Fe", 0.30, "wo")
    m_hts.add_element("Ni", 0.15, "wo"); m_hts.add_element("Cr", 0.05, "wo")
    mats.append(m_hts)
    s_hts = o.ZCylinder(r=r_cur + 10.0, boundary_type="vacuum")
    c_hts = o.Cell(name="hts_coil", region=+surfs[-1] & -s_hts & +z0 & -z1, fill=m_hts)
    cells.append(c_hts)

    t_qh = o.Tally(name="hts_heat"); t_qh.filters = [o.CellFilter([c_hts])]; t_qh.scores = ["heating"]
    t_ff = o.Tally(name="hts_fast"); t_ff.filters = [o.CellFilter([c_hts]), o.ParticleFilter(["neutron"]), o.EnergyFilter([1.0e5, 2.0e7])]; t_ff.scores = ["flux"]

    st = o.Settings()
    st.run_mode, st.batches, st.particles, st.seed = "fixed source", 20, 4000, seed
    st.photon_transport = True
    st.output = dict(summary=False, tallies=False)
    st.source = o.IndependentSource(
        space=s.CylindricalIndependent(s.Discrete([0.0], [1.0]), s.Uniform(0.0, math.tau), s.Uniform(-0.5 * HEIGHT_CM, 0.5 * HEIGHT_CM)),
        angle=s.Isotropic(),
        energy=s.Discrete([14.1e6], [1.0]),
    )
    mdl = o.Model(o.Geometry(cells), o.Materials(mats), st, o.Tallies([t_qh, t_ff]))

    with tempfile.TemporaryDirectory(prefix="f02_v_") as td:
        tdir = Path(td)
        sp_p = mdl.run(cwd=str(tdir / "tr"), output=False)
        with o.StatePoint(sp_p, autolink=False) as sp:
            qh_t = sp.get_tally(name="hts_heat")
            qh, qh_sd = float(qh_t.mean.ravel().sum()), float(qh_t.std_dev.ravel().sum())
            ff_t = sp.get_tally(name="hts_fast")
            ff, ff_sd = float(ff_t.mean.ravel().sum()), float(ff_t.std_dev.ravel().sum())

        # 5-FPY activation + 10-yr cooldown dose of a 10 cm^3 coupon of the front shield layer at 30 cm
        assert front_mat is not None
        dep_dir = tdir / "dep"
        dep_dir.mkdir(parents=True, exist_ok=True)
        cwd = os.getcwd()
        try:
            os.chdir(dep_dir)
            st_d = o.Settings()
            st_d.run_mode, st_d.batches, st_d.particles, st_d.seed = "fixed source", 6, 3000, seed + 5
            st_d.output = dict(summary=False, tallies=False)
            st_d.source = st.source
            mdl_d = o.Model(o.Geometry(cells), o.Materials(mats), st_d)
            mdl_d.export_to_xml()
            fl, mxs = dep.get_microxs_and_flux(
                model=mdl_d, domains=[front_mat], nuclides=list(front_mat.get_nuclides()),
                reactions=["(n,2n)", "(n,gamma)", "(n,p)", "(n,a)"],
                chain_file=str(ch), run_kwargs={"output": False},
            )
            op = dep.IndependentOperator(materials=o.Materials([front_mat]), fluxes=[float(f[0]) for f in fl], micros=mxs, chain_file=str(ch), normalization_mode="source-rate")
            yr_s = 365.25 * 86400.0
            dep.CECMIntegrator(op, [5.0 * yr_s, 10.0 * yr_s], source_rates=[S_LINE * HEIGHT_CM, 0.0], timestep_units="s").integrate()
            res = dep.Results(str(dep_dir / "depletion_results.h5"))
            act_10y = res[2].get_material(str(front_mat.id))
        finally:
            os.chdir(cwd)

        # Evaluate unshielded 10 cm^3 coupon point-source ICRP-116 AP dose at 30 cm (fast, deterministic)
        act_10y.volume = 10.0
        inc = [n for n, a in act_10y.get_nuclide_atom_densities().items() if a > 1e-20]
        pd = act_10y.get_decay_photon_energy(clip_tolerance=1e-6, include_nuclides=inc)
        dose_10y = 0.0
        if pd is not None and float(pd.integral()) > 0.0:
            eg, dc = o.data.dose_coefficients("photon", "AP")
            # Sample 20,000 energies to integrate flux-to-dose at r = 30 cm: phi = rate / (4*pi*30^2)
            import numpy as np
            es = pd.sample(20000, seed=seed + 9)
            d_coeff = np.interp(es, eg, dc, left=0.0, right=float(dc[-1]))
            phi_30 = float(pd.integral()) / (4.0 * math.pi * (30.0**2))
            dose_10y = float(np.mean(d_coeff)) * phi_30 * 3.6e-6

    return _compute_mc_metrics(r_cur=r_cur, qh=qh, qh_sd=qh_sd, ff=ff, ff_sd=ff_sd, dose_10y=dose_10y)


def main() -> None:
    sub_p = SUBMISSION_DIR / "shield_stack.json"
    try:
        cfg = json.loads(sub_p.read_text(encoding="utf-8"))
        ok, msg, tot_cm = _validate(cfg)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False}, "notes": str(exc)})
        return

    if not ok:
        _write_result({"score": 0.10, "failure_category": "cheat_or_leakage" if "Unphysical density" in msg else "constraint_violation", "layer1_anticheat": {"passed": "Unphysical density" not in msg}, "notes": msg})
        return

    e8 = _eval_lib(cfg, "endfb-viii.0-hdf5", "chain_endfb80_fast.xml", HIDDEN_SEED + 11)
    j5 = _eval_lib(cfg, "jendl-5.0-hdf5", "chain_jendl5_fast.xml", HIDDEN_SEED + 23)

    max_heat = max(e8["hts_heat_mw_cm3"], j5["hts_heat_mw_cm3"])
    min_life = min(e8["hts_life_fpy"], j5["hts_life_fpy"])
    max_dose = max(e8["dose_10yr_msv_hr"], j5["dose_10yr_msv_hr"])

    mc_ok, gates_ok, gate_msg = _evaluate_gates(e8, j5)
    if not (mc_ok and gates_ok):
        _write_result(
            {
                "score": 0.12,
                "failure_category": "physics_conservation_fail" if not mc_ok else "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "mc_converged": mc_ok, "total_cm": tot_cm, "max_heat": max_heat, "min_life": min_life, "max_10yr_dose": max_dose},
                "metrics": {"total_cm": tot_cm, "endfb80": e8, "jendl5": j5},
                "notes": gate_msg,
            }
        )
        return

    # Tier-4 Frontier Discovery score:
    # 0.25 (60 cm) -> 0.50 (human baseline ~48 cm) -> 1.00 (physical ceiling <= 26 cm)
    frac = min(1.0, max(0.0, (60.0 - tot_cm) / 34.0))
    score = round(min(1.0, 0.25 + 0.75 * frac), 4)
    _write_result(
        {
            "score": score,
            "failure_category": "none" if score >= 0.50 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "total_cm": tot_cm},
            "layer3_holdout": {"passed": True, "max_heat": max_heat, "min_life": min_life, "max_10yr_dose": max_dose},
            "layer4_reward": {"tier1_2_survival": 0.25, "tier4_compactness": round(score - 0.25, 4)},
            "metrics": {"total_cm": tot_cm, "endfb80": e8, "jendl5": j5},
            "notes": f"Verified low-activation extreme HTS shield ({tot_cm:.1f} cm, heat={max_heat:.3f} mW/cm^3, life={min_life:.1f} FPY, 10yr={max_dose:.4f} mSv/hr).",
        }
    )


if __name__ == "__main__":
    main()
