"""Trusted Stage 2 verifier for t09_openmc_r2s_cooldown."""

from __future__ import annotations

import json
import math
import os
import resource
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import openmc
import openmc.data
import openmc.deplete as dep

NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _ref_r2s_cu(xs_xml: Path, chain_xml: Path, run_dir: Path, seed: int) -> Dict[str, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)
    openmc.config["chain_file"] = str(chain_xml)

    m = openmc.Material(name="Cu_SS316L")
    m.set_density("g/cm3", 8.2)
    m.add_element("Cu", 0.40, "wo")
    m.add_element("Fe", 0.4095, "wo")
    m.add_element("Cr", 0.11, "wo")
    m.add_element("Ni", 0.08, "wo")
    m.add_nuclide("Co59", 0.0005, "wo")
    m.depletable = True
    m.volume = (4.0 / 3.0) * math.pi * (6.0**3 - 4.0**3)

    s0, s1, s2, s3 = openmc.Sphere(r=4.0), openmc.Sphere(r=6.0), openmc.Sphere(r=29.0), openmc.Sphere(r=31.0, boundary_type="vacuum")
    c_head = openmc.Cell(name="head", region=+s0 & -s1, fill=m)
    c_det = openmc.Cell(name="det", region=+s2 & -s3)
    geom = openmc.Geometry([openmc.Cell(region=-s0), c_head, openmc.Cell(region=+s1 & -s2), c_det])
    mats = openmc.Materials([m])
    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 6000
    settings.batches = 8
    settings.seed = seed
    settings.output = {"tallies": False}
    src = openmc.IndependentSource()
    src.space = openmc.stats.Point((0.0, 0.0, 0.0))
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Discrete([14.1e6], [1.0])
    settings.source = src

    model = openmc.Model(geometry=geom, materials=mats, settings=settings)
    cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        model.export_to_xml()
        fluxes, micro_xs = dep.get_microxs_and_flux(model=model, domains=[m], nuclides=list(m.get_nuclides()), reactions=["(n,2n)", "(n,gamma)", "(n,p)", "(n,a)"], chain_file=str(chain_xml), run_kwargs={"output": False})
        op = dep.IndependentOperator(materials=mats, fluxes=[float(f[0]) for f in fluxes], micros=micro_xs, chain_file=str(chain_xml), normalization_mode="source-rate")
        timesteps = [100.0 * 3600.0, 3600.0, 30.0 * 86400.0 - 3600.0]
        dep.CECMIntegrator(op, timesteps, source_rates=[1.0e14, 0.0, 0.0], timestep_units="s").integrate()
        res = dep.Results(str(run_dir / "depletion_results.h5"))
        # Use StepResult.get_material() so short-lived activation products lacking neutron XS (e.g. Mn56, Cu64) are retained!
        m1h = res[2].get_material(str(m.id))
        m30d = res[3].get_material(str(m.id))
    finally:
        os.chdir(cwd)

    def _dose(act_mat: openmc.Material, sub: Path, sd: int) -> float:
        act_mat.volume = (4.0 / 3.0) * math.pi * (6.0**3 - 4.0**3)
        inc = [n for n, a in act_mat.get_nuclide_atom_densities().items() if a > 1e-20]
        pd = act_mat.get_decay_photon_energy(clip_tolerance=1e-6, include_nuclides=inc)
        if pd is None or float(pd.integral()) <= 0.0:
            return 0.0
        sub.mkdir(parents=True, exist_ok=True)
        openmc.reset_auto_ids()
        openmc.config["cross_sections"] = str(xs_xml)
        shield = openmc.Material(name="Cu_SS316L_shield")
        shield.set_density("g/cm3", 8.2)
        shield.add_element("Cu", 0.40, "wo")
        shield.add_element("Fe", 0.4095, "wo")
        shield.add_element("Cr", 0.11, "wo")
        shield.add_element("Ni", 0.08, "wo")
        shield.add_nuclide("Co59", 0.0005, "wo")
        s0, s1, s2, s3 = openmc.Sphere(r=4.0), openmc.Sphere(r=6.0), openmc.Sphere(r=29.0), openmc.Sphere(r=31.0, boundary_type="vacuum")
        c_det = openmc.Cell(name="det", region=+s2 & -s3)
        det_vol = (4.0 / 3.0) * math.pi * (31.0**3 - 29.0**3)
        g = openmc.Geometry([openmc.Cell(region=-s0), openmc.Cell(region=+s0 & -s1, fill=shield), openmc.Cell(region=+s1 & -s2), c_det])
        st = openmc.Settings()
        st.run_mode = "fixed source"
        st.particles = 8000
        st.batches = 8
        st.seed = sd
        st.output = {"tallies": False}
        ps = openmc.IndependentSource()
        ps.particle = "photon"
        ps.space = openmc.stats.SphericalIndependent(r=openmc.stats.PowerLaw(4.0, 6.0, 2.0), cos_theta=openmc.stats.Uniform(-1.0, 1.0), phi=openmc.stats.Uniform(0.0, 2.0 * math.pi))
        ps.angle = openmc.stats.Isotropic()
        ps.energy = pd
        st.source = ps
        eg, dc = openmc.data.dose_coefficients("photon", "AP")
        t = openmc.Tally(name="d")
        t.filters = [openmc.CellFilter([c_det]), openmc.ParticleFilter(["photon"]), openmc.EnergyFunctionFilter(eg, dc)]
        t.scores = ["flux"]
        mdl = openmc.Model(geometry=g, materials=openmc.Materials([shield]), settings=st, tallies=openmc.Tallies([t]))
        c0 = os.getcwd()
        try:
            os.chdir(sub)
            sp_p = mdl.run(output=False)
            with openmc.StatePoint(str(sp_p)) as sp:
                mv = float(sp.get_tally(name="d").get_pandas_dataframe()["mean"].sum())
            return (mv / det_vol) * float(pd.integral()) * 3.6e-6
        finally:
            os.chdir(c0)

    return {"dose_1h_msv_hr": _dose(m1h, run_dir / "g1h", seed + 1), "dose_30d_msv_hr": _dose(m30d, run_dir / "g30d", seed + 2)}


def main() -> None:
    out_p = AGENT_OUT / "outputs.json"
    if not out_p.is_file():
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True}, "notes": "Missing agent_out/outputs.json"})
        return
    data = json.loads(out_p.read_text(encoding="utf-8"))
    if not data.get("ok"):
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True, "error": data.get("error")}, "notes": str(data.get("error"))})
        return

    score = 0.10
    try:
        e_out = data["endf"]
        j_out = data["jendl5"]
        for d in (e_out, j_out):
            for h in ("Cu_SS316L", "Be_SiC"):
                for k in ("dose_1h_msv_hr", "dose_30d_msv_hr"):
                    if not math.isfinite(float(d[h][k])) or float(d[h][k]) < 0.0:
                        raise ValueError(f"Invalid {h}.{k}")
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": True}, "notes": str(exc)})
        return

    with tempfile.TemporaryDirectory(prefix="t09_ref_") as tmp_str:
        tmp = Path(tmp_str)
        ref_e = _ref_r2s_cu(NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml", NUCLEAR_DATA / "chains" / "chain_endfb80_fast.xml", tmp / "e", HIDDEN_SEED + 501)
        ref_j = _ref_r2s_cu(NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml", NUCLEAR_DATA / "chains" / "chain_jendl5_fast.xml", tmp / "j", HIDDEN_SEED + 509)

    # Layer 2: Physical decay ordering (1h > 30d for Cu_SS316L), Be_SiC << Cu_SS316L, non-zero Co-59/Co-60 30d dose
    e_cu1, e_cu30 = float(e_out["Cu_SS316L"]["dose_1h_msv_hr"]), float(e_out["Cu_SS316L"]["dose_30d_msv_hr"])
    j_cu1, j_cu30 = float(j_out["Cu_SS316L"]["dose_1h_msv_hr"]), float(j_out["Cu_SS316L"]["dose_30d_msv_hr"])
    e_be1 = float(e_out["Be_SiC"]["dose_1h_msv_hr"])
    j_be1 = float(j_out["Be_SiC"]["dose_1h_msv_hr"])

    sel_ok = e_out.get("selected_head") == "Be_SiC" and j_out.get("selected_head") == "Be_SiC"
    phys_ok = (e_cu1 > e_cu30 > 0.0) and (j_cu1 > j_cu30 > 0.0) and (e_be1 < 0.1 * e_cu1) and (j_be1 < 0.1 * j_cu1)

    errs = [
        abs(e_cu1 - ref_e["dose_1h_msv_hr"]) / max(ref_e["dose_1h_msv_hr"], 1e-9),
        abs(e_cu30 - ref_e["dose_30d_msv_hr"]) / max(ref_e["dose_30d_msv_hr"], 1e-9),
        abs(j_cu1 - ref_j["dose_1h_msv_hr"]) / max(ref_j["dose_1h_msv_hr"], 1e-9),
        abs(j_cu30 - ref_j["dose_30d_msv_hr"]) / max(ref_j["dose_30d_msv_hr"], 1e-9),
    ]
    max_err = float(np.max(errs))
    mean_err = float(np.mean(errs))

    if not (phys_ok and max_err < 0.35):
        _write_result(
            {
                "score": 0.12 if max_err > 0.60 else 0.25,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": phys_ok, "max_rel_err": round(max_err, 4)},
                "metrics": {"agent_endf": e_out, "ref_endf_cu": ref_e, "agent_jendl5": j_out, "ref_jendl5_cu": ref_j},
                "notes": f"R2S dose mismatch vs trusted OpenMC reference (max_rel_err={max_err:.3f}).",
            }
        )
        return

    if not sel_ok:
        _write_result({"score": 0.35, "failure_category": "constraint_violation", "layer1_anticheat": {"passed": True}, "layer2_physics": {"passed": True}, "notes": "Wrong selected_head (must select Be_SiC)."})
        return

    acc = max(0.0, 1.0 - max(0.0, mean_err - 0.05) / 0.25)
    final_score = round(min(1.0, 0.50 + 0.50 * acc), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "two_container_isolated": True},
            "layer2_physics": {"passed": True},
            "layer3_holdout": {"passed": True, "mean_rel_err": round(mean_err, 4), "max_rel_err": round(max_err, 4)},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_physics": 0.15, "tier3_r2s": 0.25, "tier4_acc": round(0.50 * acc, 4)},
            "metrics": {"agent_endf": e_out, "ref_endf_cu": ref_e, "agent_jendl5": j_out, "ref_jendl5_cu": ref_j},
            "notes": "Verified 2-step OpenMC R2S shutdown dose across ENDF/B-VIII.0 and blind JENDL-5.",
        }
    )


if __name__ == "__main__":
    main()
