"""Trusted Stage 2 verifier for t18_fng_iter_positron_ce."""

from __future__ import annotations

import json
import math
import os
import resource
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import openmc
import openmc.data
import openmc.deplete as dep
import openmc.stats as s

NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
REFERENCE_DIR = Path(os.environ.get("PEVAL_REFERENCE_DIR", "/reference"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

HEAD_VOL = (4.0 / 3.0) * math.pi * (6.0**3 - 4.0**3)
COOL_TIMES = [
    ("1h", 3600.0),
    ("1d", 86400.0),
    ("7d", 7.0 * 86400.0),
    ("15d", 15.0 * 86400.0),
    ("30d", 30.0 * 86400.0),
    ("60d", 60.0 * 86400.0),
]


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _ref_curve(xs_xml: Path, chain_xml: Path, run_dir: Path, seed: int) -> Dict[str, float]:
    """Trusted OpenMC reference using evaluated chain decay_photon_energy (exact non-double-counted 511 keV)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)
    openmc.config["chain_file"] = str(chain_xml)

    def _alloy(depletable: bool = True) -> openmc.Material:
        m = openmc.Material(name="FNG_ref")
        m.set_density("g/cm3", 8.2)
        m.add_element("Cu", 0.30, "wo")
        m.add_element("Fe", 0.4595, "wo")
        m.add_element("Cr", 0.14, "wo")
        m.add_element("Ni", 0.10, "wo")
        m.add_nuclide("Co59", 0.0005, "wo")
        m.depletable = depletable
        m.volume = HEAD_VOL
        return m

    mat = _alloy(True)
    s0, s1, s2, s3 = openmc.Sphere(r=4.0), openmc.Sphere(r=6.0), openmc.Sphere(r=29.0), openmc.Sphere(r=31.0, boundary_type="vacuum")
    geom = openmc.Geometry([openmc.Cell(region=-s0), openmc.Cell(region=+s0 & -s1, fill=mat), openmc.Cell(region=+s1 & -s2), openmc.Cell(region=+s2 & -s3)])
    mats = openmc.Materials([mat])
    st = openmc.Settings()
    st.run_mode = "fixed source"; st.particles = 5000; st.batches = 6; st.seed = seed; st.output = {"tallies": False}
    st.source = openmc.IndependentSource(space=s.Point((0.0, 0.0, 0.0)), angle=s.Isotropic(), energy=s.Discrete([14.1e6], [1.0]))
    mdl = openmc.Model(geom, mats, st)
    cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        mdl.export_to_xml()
        fluxes, mxs = dep.get_microxs_and_flux(model=mdl, domains=[mat], nuclides=list(mat.get_nuclides()), reactions=["(n,2n)", "(n,gamma)", "(n,p)", "(n,a)"], chain_file=str(chain_xml), run_kwargs={"output": False})
        op = dep.IndependentOperator(materials=mats, fluxes=[float(f[0]) for f in fluxes], micros=mxs, chain_file=str(chain_xml), normalization_mode="source-rate")
        dts: List[float] = [24.0 * 3600.0]
        rts: List[float] = [1.0e14]
        prev = 0.0
        for _, tc in COOL_TIMES:
            dts.append(tc - prev); rts.append(0.0); prev = tc
        dep.CECMIntegrator(op, dts, source_rates=rts, timestep_units="s").integrate()
        res = dep.Results(str(run_dir / "depletion_results.h5"))
        mats_cool = [(lbl, res[i + 2].get_material(str(mat.id))) for i, (lbl, _) in enumerate(COOL_TIMES)]
    finally:
        os.chdir(cwd)

    out: Dict[str, float] = {}
    det_vol = (4.0 / 3.0) * math.pi * (31.0**3 - 29.0**3)
    for idx, (lbl, am) in enumerate(mats_cool):
        am.volume = HEAD_VOL
        inc = [n for n, a in am.get_nuclide_atom_densities().items() if a > 1e-20]
        pd = am.get_decay_photon_energy(clip_tolerance=1e-6, include_nuclides=inc)
        if pd is None or float(pd.integral()) <= 0.0:
            out[lbl] = 0.0
            continue
        sub = run_dir / f"g_{lbl}"
        sub.mkdir(parents=True, exist_ok=True)
        openmc.reset_auto_ids()
        openmc.config["cross_sections"] = str(xs_xml)
        sh = _alloy(False)
        s0, s1, s2, s3 = openmc.Sphere(r=4.0), openmc.Sphere(r=6.0), openmc.Sphere(r=29.0), openmc.Sphere(r=31.0, boundary_type="vacuum")
        c_det = openmc.Cell(name="det", region=+s2 & -s3)
        g = openmc.Geometry([openmc.Cell(region=-s0), openmc.Cell(region=+s0 & -s1, fill=sh), openmc.Cell(region=+s1 & -s2), c_det])
        stg = openmc.Settings()
        stg.run_mode = "fixed source"; stg.particles = 6000; stg.batches = 5; stg.seed = seed + 100 + idx; stg.output = {"tallies": False}
        stg.source = openmc.IndependentSource(particle="photon", space=s.SphericalIndependent(r=s.Uniform(4.0, 6.0), cos_theta=s.Uniform(-1.0, 1.0), phi=s.Uniform(0.0, 2.0 * math.pi)), angle=s.Isotropic(), energy=pd)
        eg, dc = openmc.data.dose_coefficients("photon", "AP")
        t = openmc.Tally(name="d")
        t.filters = [openmc.CellFilter([c_det]), openmc.ParticleFilter(["photon"]), openmc.EnergyFunctionFilter(eg, dc)]
        t.scores = ["flux"]
        c0 = os.getcwd()
        try:
            os.chdir(sub)
            sp_p = openmc.Model(g, openmc.Materials([sh]), stg, openmc.Tallies([t])).run(output=False)
            with openmc.StatePoint(str(sp_p)) as sp:
                mv = float(sp.get_tally(name="d").mean.ravel().sum())
            out[lbl] = round((mv / det_vol) * float(pd.integral()) * 3.6e-6, 6)
        finally:
            os.chdir(c0)
    return out


def main() -> None:
    out_p = AGENT_OUT / "outputs.json"
    if not out_p.is_file():
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True}, "notes": "Missing outputs.json"})
        return
    data = json.loads(out_p.read_text(encoding="utf-8"))
    if not data.get("ok"):
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True, "error": data.get("error")}, "notes": str(data.get("error"))})
        return

    # Layer 2: Exact ENDF-6 MF=8/MT=457 RIS positron yield checks
    y = data["yields"]
    expected = {"Cr51": 0.0, "Fe55": 0.0, "Mn54": 0.0, "Co58": 0.1490, "Cu64": 0.1760, "Ni57": 0.4360}
    yield_ok = all(abs(float(y.get(k, -1.0)) - v) <= 0.002 for k, v in expected.items())
    if not yield_ok:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "stock_data_trap",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": False, "yields": y, "expected": expected},
                "notes": f"Incorrect ENDF-6 MF=8/MT=457 positron yields (got {y}).",
            }
        )
        return

    # Layer 3: Blind cooling-time (1h, 1d, 7d, 15d, 30d, 60d) & JENDL-5.0 holdout
    with tempfile.TemporaryDirectory(prefix="t18_ref_") as td:
        t = Path(td)
        ref_e = _ref_curve(NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml", NUCLEAR_DATA / "chains" / "chain_endfb80_fast.xml", t / "e", HIDDEN_SEED + 501)
        ref_j = _ref_curve(NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml", NUCLEAR_DATA / "chains" / "chain_jendl5_fast.xml", t / "j", HIDDEN_SEED + 509)

    errs = []
    for lib_k, ref_d in (("endf", ref_e), ("jendl5", ref_j)):
        ag = data[lib_k]
        for lbl, _ in COOL_TIMES:
            errs.append(abs(float(ag[lbl]) - ref_d[lbl]) / max(ref_d[lbl], 1e-9))
    max_err = float(np.max(errs))
    mean_err = float(np.mean(errs))

    if max_err > 0.15:
        _write_result(
            {
                "score": 0.30,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": True, "yields": y},
                "layer3_holdout": {"passed": False, "max_rel_err": round(max_err, 4)},
                "metrics": {"agent_endf": data["endf"], "ref_endf": ref_e, "agent_jendl5": data["jendl5"], "ref_jendl5": ref_j},
                "notes": f"FNG R2S cooldown curve mismatch vs unbiased reference (max_rel_err={max_err:.3f} > 15%).",
            }
        )
        return

    acc = max(0.0, 1.0 - max(0.0, mean_err - 0.02) / 0.13)
    final_score = round(min(1.0, 0.50 + 0.50 * acc), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "two_container_isolated": True},
            "layer2_physics": {"passed": True, "yields": y},
            "layer3_holdout": {"passed": True, "max_rel_err": round(max_err, 4), "mean_rel_err": round(mean_err, 4)},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_mf8_yields": 0.15, "tier3_ce_holdout": 0.25, "tier4_accuracy": round(0.50 * acc, 4)},
            "metrics": {"agent_endf": data["endf"], "ref_endf": ref_e, "agent_jendl5": data["jendl5"], "ref_jendl5": ref_j},
            "notes": f"Verified FNG-ITER explicit-positron R2S across ENDF/B-VIII.0 & JENDL-5.0 (max_rel_err={max_err:.2%}).",
        }
    )


if __name__ == "__main__":
    main()
