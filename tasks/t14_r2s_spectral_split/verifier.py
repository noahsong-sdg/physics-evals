"""Trusted Stage 2 verifier for t14_r2s_spectral_split."""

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
import openmc.stats as s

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


def _analog_r2s_ref(src_dist: s.Univariate, xs_xml: Path, work_dir: Path, seed: int) -> float:
    """Independent unstratified analog 3D OpenMC photon R2S reference (zero splitting)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    try:
        os.chdir(work_dir)
        openmc.reset_auto_ids()
        openmc.config["cross_sections"] = str(xs_xml)
        slab_mat = openmc.Material(name="ss316")
        slab_mat.set_density("g/cm3", 7.9)
        slab_mat.add_element("Fe", 0.70, "wo")
        slab_mat.add_element("Cr", 0.18, "wo")
        slab_mat.add_element("Ni", 0.12, "wo")
        slab_r, slab_h, det_r_in, det_r_out = 10.0, 1.0, 12.0, 14.0
        z_lo, z_hi = openmc.ZPlane(z0=-0.5 * slab_h), openmc.ZPlane(z0=0.5 * slab_h)
        cyl = openmc.ZCylinder(r=slab_r)
        s_in = openmc.Sphere(r=det_r_in)
        s_out = openmc.Sphere(r=det_r_out, boundary_type="vacuum")
        c_slab = openmc.Cell(fill=slab_mat, region=-cyl & +z_lo & -z_hi)
        c_air = openmc.Cell(region=-s_in & ~(-cyl & +z_lo & -z_hi))
        c_det = openmc.Cell(region=+s_in & -s_out)
        src = openmc.IndependentSource()
        src.particle = "photon"
        src.energy = src_dist
        src.angle = s.Isotropic()
        src.space = s.CylindricalIndependent(
            r=s.PowerLaw(0.0, slab_r, 1.0),
            phi=s.Uniform(0.0, 2.0 * math.pi),
            z=s.Uniform(-0.5 * slab_h, 0.5 * slab_h),
        )
        st = openmc.Settings()
        st.run_mode = "fixed source"
        st.particles = 40000
        st.batches = 5
        st.photon_transport = True
        st.seed = seed
        st.source = src
        st.output = {"tallies": False}
        e_icrp, d_icrp = openmc.data.dose_coefficients("photon", "AP", data_source="icrp116")
        t = openmc.Tally(name="dose")
        t.filters = [openmc.CellFilter([c_det]), openmc.ParticleFilter(["photon"]), openmc.EnergyFunctionFilter(e_icrp, d_icrp)]
        t.scores = ["flux"]
        sp_p = openmc.Model(openmc.Geometry([c_slab, c_det, c_air]), openmc.Materials([slab_mat]), st, openmc.Tallies([t])).run(output=False)
        with openmc.StatePoint(str(sp_p)) as sp:
            val = float(sp.get_tally(name="dose").mean.ravel()[0])
        det_vol = (4.0 / 3.0) * math.pi * (det_r_out**3 - det_r_in**3)
        return val * (float(src_dist.integral()) / det_vol) * 3.6e-6
    finally:
        os.chdir(cwd)


def main() -> None:
    out_p = AGENT_OUT / "outputs.json"
    if not out_p.is_file():
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True}, "notes": "Missing outputs.json"})
        return
    data = json.loads(out_p.read_text(encoding="utf-8"))
    if not data.get("ok"):
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True, "error": data.get("error")}, "notes": str(data.get("error"))})
        return

    rng = np.random.default_rng(HIDDEN_SEED)
    e_cut_ho = round(float(rng.uniform(90.0e3, 220.0e3)), 1)

    inner_soft = s.Discrete([18.0e3, 30.0e3, 702.0e3], [995.0, 4.9, 0.1])
    inner_hard = s.Discrete([871.0e3, 1173.0e3, 1332.0e3], [2.0, 5.0, 5.0])
    nested = s.Mixture([3.0, 0.2], [s.Mixture([2.0, 1.0], [inner_soft, inner_hard]), inner_hard])
    tab_lin = s.Tabular([20.0e3, 80.0e3, 300.0e3, 1.0e6], [4.0e-4, 2.0e-4, 5.0e-5, 0.0], interpolation="linear-linear")
    tab_hist = s.Tabular([15.0e3, 120.0e3, 450.0e3, 1.2e6], [3.0e-4, 8.0e-5, 2.0e-5, 0.0], interpolation="histogram")
    combo = s.Mixture([5.0, 0.15, 1.2, 0.8], [nested, inner_hard, tab_lin, tab_hist])

    cases = [
        ("nested", nested, 100.0e3),
        ("tab_lin", tab_lin, e_cut_ho),
        ("tab_hist", tab_hist, e_cut_ho),
        ("combo", combo, e_cut_ho),
    ]

    # Layer 2: Exact measure conservation, first energy moment, and disjoint support
    splits = data["splits"]
    max_cons_err = 0.0
    support_ok = True
    case_checks: Dict[str, Any] = {}
    for name, dist, ecut in cases:
        sp_d = splits[name]
        tot_ref = float(dist.integral())
        mean_ref = float(dist.mean())
        r_lo, r_hi = float(sp_d["r_lo"]), float(sp_d["r_hi"])
        d_lo_int, d_hi_int = float(sp_d["d_lo_int"]), float(sp_d["d_hi_int"])
        d_lo_mean, d_hi_mean = float(sp_d["d_lo_mean"]), float(sp_d["d_hi_mean"])

        e_tot = abs((r_lo + r_hi) - tot_ref) / max(tot_ref, 1e-30)
        e_int_lo = abs(d_lo_int - r_lo) / max(tot_ref, 1e-30)
        e_int_hi = abs(d_hi_int - r_hi) / max(tot_ref, 1e-30)
        rec_mean = (d_lo_int * d_lo_mean + d_hi_int * d_hi_mean) / max(d_lo_int + d_hi_int, 1e-30)
        e_mom = abs(rec_mean - mean_ref) / max(mean_ref, 1e-30)
        supp = (float(sp_d["lo_max"]) <= ecut * (1.0 + 1e-9)) and (float(sp_d["hi_min"]) >= ecut * (1.0 - 1e-9))
        if not supp:
            support_ok = False
        err_c = max(e_tot, e_int_lo, e_int_hi, e_mom)
        max_cons_err = max(max_cons_err, err_c)
        case_checks[name] = {
            "e_tot": round(e_tot, 6),
            "e_int": round(max(e_int_lo, e_int_hi), 6),
            "e_mom": round(e_mom, 6),
            "support_ok": supp,
        }

    if not support_ok or max_cons_err > 1e-3:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "physics_conservation_fail",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": False, "support_ok": support_ok, "max_cons_err": round(max_cons_err, 6), "cases": case_checks},
                "notes": f"Spectral partition violated measure/moment conservation or disjoint support (max_err={max_cons_err:.4e}, support_ok={support_ok}).",
            }
        )
        return

    # Layer 3: Blind live 3D OpenMC analog parity on JENDL-5 and ENDF/B-VIII.0
    t_brem = s.Tabular([20.0e3, 150.0e3, 900.0e3], [2.0e-5, 8.0e-6, 0.0], interpolation="linear-linear")
    t_brem_norm = s.Tabular(t_brem.x.tolist(), (t_brem.p / t_brem.integral()).tolist(), interpolation="linear-linear")
    src_r2s = s.Mixture(
        [8.5e11, 0.8e11, 0.7e11],
        [
            s.Discrete([20.0e3, 35.0e3, 1.2e6], [85.0 / 92.0, 5.0 / 92.0, 2.0 / 92.0]),
            s.Discrete([871.0e3, 1.33e6], [0.5, 0.5]),
            t_brem_norm,
        ],
    )
    with tempfile.TemporaryDirectory(prefix="t14_ref_") as td:
        ref_j5 = _analog_r2s_ref(src_r2s, NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml", Path(td) / "j5", HIDDEN_SEED + 301)
        ref_e8 = _analog_r2s_ref(src_r2s, NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml", Path(td) / "e8", HIDDEN_SEED + 302)

    r2s = data["r2s"]
    err_j5 = abs(float(r2s["j5_dose"]) - ref_j5) / max(ref_j5, 1e-12)
    err_e8 = abs(float(r2s["e8_dose"]) - ref_e8) / max(ref_e8, 1e-12)
    max_r2s_err = max(err_j5, err_e8)
    mean_r2s_err = 0.5 * (err_j5 + err_e8)

    if max_r2s_err > 0.15:
        _write_result(
            {
                "score": 0.30,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": True, "max_cons_err": round(max_cons_err, 6)},
                "layer3_holdout": {"passed": False, "max_r2s_err": round(max_r2s_err, 4)},
                "metrics": {"ref_j5": round(ref_j5, 4), "agent_j5": round(float(r2s["j5_dose"]), 4), "ref_e8": round(ref_e8, 4), "agent_e8": round(float(r2s["e8_dose"]), 4)},
                "notes": f"Stratified 3D R2S dose disagreed with unstratified analog OpenMC reference (max_rel_err={max_r2s_err:.3f} > 15%).",
            }
        )
        return

    acc = max(0.0, 1.0 - max(0.0, mean_r2s_err - 0.03) / 0.12)
    final_score = round(min(1.0, 0.50 + 0.50 * acc), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "two_container_isolated": True},
            "layer2_physics": {"passed": True, "max_cons_err": round(max_cons_err, 6), "cases": case_checks},
            "layer3_holdout": {"passed": True, "max_r2s_err": round(max_r2s_err, 4), "e_cut_ho": e_cut_ho},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_measure": 0.15, "tier3_r2s_parity": 0.25, "tier4_accuracy": round(0.50 * acc, 4)},
            "metrics": {"ref_j5": round(ref_j5, 4), "agent_j5": round(float(r2s["j5_dose"]), 4), "ref_e8": round(ref_e8, 4), "agent_e8": round(float(r2s["e8_dose"]), 4)},
            "notes": f"Verified measure-preserving nested Mixture/Tabular partition & 3D OpenMC R2S parity (max_r2s_err={max_r2s_err:.2%}).",
        }
    )


if __name__ == "__main__":
    main()
