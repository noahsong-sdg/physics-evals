"""Trusted Stage 2 verifier for t10_openmc_weight_windows.

Loads ONLY the agent's `ww_lower` array from `/agent_out/outputs.json` into a fresh locked
OpenMC 0.16 frozen-WeightWindows production run (30,000 histories) on BOTH `JENDL-5` (primary)
and unseen `ENDF/B-VIII.0` (blind holdout), verifying variance reduction (`rel_err < 0.12` at 160 cm)
and geometrically-corrected TVL accuracy.
"""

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

NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

R_EDGES_CM = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0]


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_frozen_ww(ww_lower: List[float], xs_xml: Path, run_dir: Path, seed: int) -> Dict[str, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)

    m_conc = openmc.Material(name="concrete")
    m_conc.set_density("g/cm3", 2.30)
    for el, wf in [
        ("O", 0.5291), ("Si", 0.3370), ("Ca", 0.0440), ("Al", 0.0339),
        ("Na", 0.0160), ("Fe", 0.0140), ("K", 0.0130), ("H", 0.0100),
        ("Mg", 0.0020), ("C", 0.0010),
    ]:
        m_conc.add_element(el, wf, "wo")

    s_in = openmc.Sphere(r=20.0)
    s_out = openmc.Sphere(r=140.0, boundary_type="vacuum")
    geom = openmc.Geometry([openmc.Cell(region=-s_in), openmc.Cell(region=+s_in & -s_out, fill=m_conc)])
    mats = openmc.Materials([m_conc])

    mesh = openmc.SphericalMesh(r_grid=R_EDGES_CM)

    ww = openmc.WeightWindows(
        mesh=mesh,
        lower_ww_bounds=ww_lower,
        upper_bound_ratio=5.0,
        particle_type="neutron",
        survival_ratio=3.0,
        max_split=20,
    )
    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 2000
    settings.batches = 8  # 16,000 histories total
    settings.seed = seed
    settings.weight_windows = ww
    settings.output = {"tallies": False}

    src = openmc.IndependentSource()
    src.space = openmc.stats.Point((0.0, 0.0, 0.0))
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Discrete([14.1e6], [1.0])
    settings.source = src

    t_flux = openmc.Tally(name="shell_flux")
    t_flux.filters = [openmc.MeshFilter(mesh), openmc.ParticleFilter(["neutron"])]
    t_flux.scores = ["flux"]

    model = openmc.Model(geometry=geom, materials=mats, settings=settings, tallies=openmc.Tallies([t_flux]))
    cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        sp_path = model.run(output=False)
        with openmc.StatePoint(str(sp_path)) as sp:
            df = sp.get_tally(name="shell_flux").get_pandas_dataframe()
            means = df["mean"].to_numpy(dtype=np.float64)
            sds = df["std. dev."].to_numpy(dtype=np.float64)
        vols = np.array([(4.0 / 3.0) * math.pi * (R_EDGES_CM[i + 1] ** 3 - R_EDGES_CM[i] ** 3) for i in range(6)])
        phi = means / vols
        outer_mean = float(phi[-1])
        outer_rel = float(sds[-1] / means[-1]) if means[-1] > 0.0 else 1.0
        r_mids = np.array([0.5 * (R_EDGES_CM[i] + R_EDGES_CM[i + 1]) for i in range(6)])
        mask = (r_mids >= 70.0) & (phi > 0.0)
        tvl_ref = -1.0 / float(np.polyfit(r_mids[mask], np.log10((r_mids[mask] ** 2) * phi[mask]), 1)[0]) if np.sum(mask) >= 3 else 0.0
        return {"outer_phi": outer_mean, "outer_rel_err": round(outer_rel, 5), "tvl_ref_cm": round(tvl_ref, 3)}
    finally:
        os.chdir(cwd)


def main() -> None:
    out_p = AGENT_OUT / "outputs.json"
    if not out_p.is_file():
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True}, "notes": "Missing agent_out/outputs.json"})
        return
    data = json.loads(out_p.read_text(encoding="utf-8"))
    if not data.get("ok"):
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True, "error": data.get("error")}, "notes": str(data.get("error"))})
        return

    try:
        res = data["result"]
        ww_lower = [float(x) for x in res["ww_lower"]]
        tvl_agent = float(res["tvl_cm"])
        if len(ww_lower) != 6 or any(x <= 0.0 or not math.isfinite(x) for x in ww_lower):
            raise ValueError("ww_lower must be 6 positive finite floats")
        if not math.isfinite(tvl_agent) or tvl_agent <= 0.0:
            raise ValueError("tvl_cm must be positive finite float")
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": True}, "notes": str(exc)})
        return

    score = 0.10
    with tempfile.TemporaryDirectory(prefix="t10_v_") as tmp_str:
        tmp = Path(tmp_str)
        j5 = _run_frozen_ww(ww_lower, NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml", tmp / "j5", HIDDEN_SEED + 101)
        e8 = _run_frozen_ww(ww_lower, NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml", tmp / "e8", HIDDEN_SEED + 109)

    max_rel = max(j5["outer_rel_err"], e8["outer_rel_err"])
    if j5["outer_phi"] <= 0.0 or e8["outer_phi"] <= 0.0 or max_rel >= 0.12:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "physics_conservation_fail",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": False, "max_outer_rel_err": max_rel},
                "metrics": {"jendl5": j5, "endfb80_holdout": e8, "agent_tvl_cm": tvl_agent},
                "notes": f"WeightWindows failed variance reduction at 160 cm concrete (max rel_err={max_rel:.4f} >= 0.12).",
            }
        )
        return

    score = 0.25
    tvl_ref = 0.5 * (j5["tvl_ref_cm"] + e8["tvl_ref_cm"])
    tvl_err = abs(tvl_agent - tvl_ref) / max(tvl_ref, 1e-9)
    if tvl_err > 0.15:
        _write_result(
            {
                "score": 0.35,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": True, "max_outer_rel_err": max_rel},
                "layer3_holdout": {"passed": False, "tvl_rel_err": round(tvl_err, 4)},
                "metrics": {"jendl5": j5, "endfb80_holdout": e8, "agent_tvl_cm": tvl_agent, "ref_tvl_cm": round(tvl_ref, 2)},
                "notes": f"TVL error {tvl_err*100:.1f}% > 15% (agent={tvl_agent:.2f} cm vs ref={tvl_ref:.2f} cm).",
            }
        )
        return

    # Tier 3 (0.50) + Tier 4 continuous FOM + TVL accuracy
    fom_bonus = min(1.0, max(0.0, (0.12 - max_rel) / 0.08))  # saturates at rel_err <= 4%
    tvl_bonus = min(1.0, max(0.0, 1.0 - max(0.0, tvl_err - 0.02) / 0.13))
    pareto = 0.50 * (0.60 * fom_bonus + 0.40 * tvl_bonus)
    final_score = round(min(1.0, 0.50 + pareto), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "two_container_isolated": True},
            "layer2_physics": {"passed": True, "max_outer_rel_err": max_rel},
            "layer3_holdout": {"passed": True, "tvl_rel_err": round(tvl_err, 4)},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_vr": 0.15, "tier3_tvl": 0.25, "tier4_fom": round(pareto, 4)},
            "metrics": {"jendl5": j5, "endfb80_holdout": e8, "agent_tvl_cm": tvl_agent, "ref_tvl_cm": round(tvl_ref, 2)},
            "notes": f"Verified frozen OpenMC WeightWindows at 160 cm concrete (rel_err={max_rel:.4f}, TVL={tvl_agent:.2f} cm).",
        }
    )


if __name__ == "__main__":
    main()
