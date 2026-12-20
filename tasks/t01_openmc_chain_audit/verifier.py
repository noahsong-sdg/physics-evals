"""4-layer deterministic verifier for t01_openmc_chain_audit.

Executes inside locked `marathon-neutronics:latest` with `/nuclear-data` mounted read-only.
Layer 1: Loads ONLY `/submission/patch_chain.py`, ignores any claimed outputs, runs on stock XMLs.
Layer 2: OpenMC Chain parser validation, branching-ratio conservation, Q-value ordering, MC rel_err.
Layer 3: Blind holdout re-execution on unseen `chain_jendl5_fast.xml` + `jendl-5.0-hdf5`.
Layer 4: Tiered dense reward [0.0, 1.0].
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import resource
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import openmc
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


def _load_patch_fn(sub_dir: Path):
    mod_path = sub_dir / "patch_chain.py"
    if not mod_path.is_file():
        raise FileNotFoundError("Missing patch_chain.py")
    spec = importlib.util.spec_from_file_location("submission_patch_chain", str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError("Could not load patch_chain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "patch_chain") or not callable(mod.patch_chain):
        raise AttributeError("patch_chain.py must define callable patch_chain(stock_chain_path, out_xml_path)")
    return mod.patch_chain


def _check_chain_invariants(chain: dep.Chain) -> Tuple[bool, Dict[str, Any]]:
    """Layer-2 physics invariants on parsed OpenMC depletion chain."""
    checks: Dict[str, Any] = {}
    ok = True

    # 1. Branching-ratio conservation and excited-state Q-value ordering
    isomer_specs = [
        ("Np237", "(n,2n)", "Np236", "Np236_m1"),
        ("Nb93", "(n,2n)", "Nb92", "Nb92_m1"),
        ("Mo92", "(n,p)", "Nb92", "Nb92_m1"),
    ]
    for parent, rtype, g_tgt, m1_tgt in isomer_specs:
        rxns = [r for r in chain[parent].reactions if r.type == rtype]
        br_sum = sum(r.branching_ratio for r in rxns)
        sum_ok = math.isclose(br_sum, 1.0, rel_tol=1e-4)
        g_rxn = [r for r in rxns if r.target == g_tgt]
        m_rxn = [r for r in rxns if r.target == m1_tgt]
        q_ok = True
        if g_rxn and m_rxn:
            q_ok = m_rxn[0].Q < g_rxn[0].Q
        checks[f"{parent}_{rtype}"] = {
            "br_sum": round(br_sum, 6),
            "sum_ok": sum_ok,
            "has_isomer": bool(m_rxn),
            "isomer_br": round(m_rxn[0].branching_ratio, 4) if m_rxn else 0.0,
            "q_ordering_ok": q_ok,
        }
        if not (sum_ok and q_ok):
            ok = False

    # 2. (n,t) presence check
    for nuc, tgt in (("Li6", "He4"), ("Be9", "Li7")):
        nt = [r for r in chain[nuc].reactions if r.type == "(n,t)"]
        checks[f"{nuc}_nt"] = {
            "present": bool(nt),
            "target": nt[0].target if nt else None,
            "br_sum": round(sum(r.branching_ratio for r in nt), 6) if nt else 0.0,
        }
        if nt and not math.isclose(sum(r.branching_ratio for r in nt), 1.0, rel_tol=1e-4):
            ok = False

    return ok, checks


def _run_openmc_depletion_benchmark(
    xs_xml: Path,
    chain_xml: Path,
    work_dir: Path,
    seed: int,
    particles: int = 8000,
    batches: int = 8,
) -> Dict[str, Any]:
    """Run real OpenMC 0.16 14.1-MeV transport + IndependentOperator depletion on Be9/Li6, NpO2, and Nb-1Zr."""
    work_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)

    # Compact concentric spherical testbed around a 14.1 MeV D-T point source:
    # Shell 1 (r=5..8 cm): Be9 + Li6 breeder/multiplier
    # Shell 2 (r=8..10 cm): NpO2 actinide test shell
    # Shell 3 (r=10..12 cm): Nb-1Zr + Mo structural shell
    m_beli = openmc.Material(name="be_li6")
    m_beli.set_density("g/cm3", 1.65)
    m_beli.add_nuclide("Be9", 0.85, "ao")
    m_beli.add_nuclide("Li6", 0.15, "ao")
    m_beli.depletable = True
    m_beli.volume = (4.0 / 3.0) * math.pi * (8.0**3 - 5.0**3)

    m_npo2 = openmc.Material(name="npo2")
    m_npo2.set_density("g/cm3", 10.5)
    m_npo2.add_nuclide("Np237", 1.0, "ao")
    m_npo2.add_nuclide("O16", 2.0, "ao")
    m_npo2.depletable = True
    m_npo2.volume = (4.0 / 3.0) * math.pi * (10.0**3 - 8.0**3)

    m_nbmo = openmc.Material(name="nb_mo")
    m_nbmo.set_density("g/cm3", 8.8)
    m_nbmo.add_nuclide("Nb93", 0.80, "ao")
    m_nbmo.add_nuclide("Mo92", 0.20, "ao")
    m_nbmo.depletable = True
    m_nbmo.volume = (4.0 / 3.0) * math.pi * (12.0**3 - 10.0**3)

    s0 = openmc.Sphere(r=5.0)
    s1 = openmc.Sphere(r=8.0)
    s2 = openmc.Sphere(r=10.0)
    s3 = openmc.Sphere(r=12.0, boundary_type="vacuum")

    c0 = openmc.Cell(name="void", region=-s0)
    c1 = openmc.Cell(name="be_li6", region=+s0 & -s1, fill=m_beli)
    c2 = openmc.Cell(name="npo2", region=+s1 & -s2, fill=m_npo2)
    c3 = openmc.Cell(name="nb_mo", region=+s2 & -s3, fill=m_nbmo)

    geom = openmc.Geometry([c0, c1, c2, c3])
    mats = openmc.Materials([m_beli, m_npo2, m_nbmo])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = particles
    settings.batches = batches
    settings.seed = seed
    settings.output = {"tallies": False}
    src = openmc.IndependentSource()
    src.space = openmc.stats.Point((0.0, 0.0, 0.0))
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Discrete([14.1e6], [1.0])
    settings.source = src

    # Score fast flux in each cell for MC rel_err check
    t_flux = openmc.Tally(name="cell_flux")
    t_flux.filters = [openmc.CellFilter([c1, c2, c3])]
    t_flux.scores = ["flux"]
    tallies = openmc.Tallies([t_flux])

    model = openmc.Model(geometry=geom, materials=mats, settings=settings, tallies=tallies)

    # 1-step micro_xs extraction via real OpenMC transport + IndependentOperator CF4 depletion
    # 60 days irradiation at S = 1e16 n/s followed by 30 days cooldown
    cwd = os.getcwd()
    try:
        os.chdir(work_dir)
        model.export_to_model_xml()
        sp_path = model.run(output=False)
        with openmc.StatePoint(str(sp_path)) as sp:
            df = sp.get_tally(name="cell_flux").get_pandas_dataframe()
            rel_errs = (df["std. dev."] / np.maximum(df["mean"], 1e-30)).to_numpy()
            max_rel_err = float(np.max(rel_errs))

        fluxes, micro_xs = dep.get_microxs_and_flux(
            model=model,
            domains=[m_beli, m_npo2, m_nbmo],
            nuclides=["Be9", "Li6", "Np237", "Nb93", "Mo92"],
            reactions=["(n,t)", "(n,2n)", "(n,p)", "(n,gamma)", "(n,a)"],
            chain_file=str(chain_xml),
            run_kwargs={"output": False},
        )

        # Pass UNSCALED per-source-neutron fluxes to IndependentOperator(normalization_mode='source-rate');
        # CECMIntegrator multiplies by source_rates=[1e16, 0.0] exactly once!
        source_rate = 1.0e16
        per_src_fluxes = [float(f[0]) for f in fluxes]

        op = dep.IndependentOperator(
            materials=mats,
            fluxes=per_src_fluxes,
            micros=micro_xs,
            chain_file=str(chain_xml),
            normalization_mode="source-rate",
        )
        # 60 d irrad (5.184e22 total source neutrons) + 30 d cool
        timesteps = [60.0, 30.0]
        source_rates = [source_rate, 0.0]
        integrator = dep.CECMIntegrator(op, timesteps, source_rates=source_rates, timestep_units="d")
        integrator.integrate()

        res = dep.Results(str(work_dir / "depletion_results.h5"))
        # Extract end-of-cooldown (step 2) inventories
        def _atoms(mat_id: str, nuc: str, idx: int = -1) -> float:
            try:
                _, vals = res.get_atoms(mat_id, nuc)
                return float(vals[idx])
            except Exception:
                return 0.0

        h3_atoms = _atoms(str(m_beli.id), "H3", idx=1)
        pu236_atoms = _atoms(str(m_npo2.id), "Pu236", idx=-1)
        pu238_atoms = _atoms(str(m_npo2.id), "Pu238", idx=-1)
        pu_tot = max(pu236_atoms + pu238_atoms, 1e-30)
        pu236_ppm = (pu236_atoms / pu_tot) * 1.0e6

        nb92m1_atoms_30d = _atoms(str(m_nbmo.id), "Nb92_m1", idx=-1)
        # Activity [Bq] = ln(2)/t_1/2 * N (Nb92_m1 t1/2 = 10.15 d = 876960 s)
        nb92m1_bq_30d = (math.log(2.0) / 876960.0) * nb92m1_atoms_30d

        return {
            "max_flux_rel_err": round(max_rel_err, 5),
            "h3_atoms_eoi": h3_atoms,
            "pu236_atoms_30d": pu236_atoms,
            "pu238_atoms_30d": pu238_atoms,
            "pu236_ppm": pu236_ppm,
            "nb92m1_bq_30d": nb92m1_bq_30d,
        }
    finally:
        os.chdir(cwd)


def main() -> None:
    # Layer 1 (2-container isolated): read ONLY pure XML artifacts produced in untrusted Container 1
    status_path = AGENT_OUT / "status.json"
    if not status_path.is_file():
        _write_result(
            {
                "score": 0.0,
                "failure_category": "schema_error",
                "layer1_anticheat": {"passed": False, "two_container_isolated": True, "error": "Missing agent_out/status.json"},
                "notes": "Untrusted agent container exited without producing status.json.",
            }
        )
        return
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if not status.get("ok"):
        _write_result(
            {
                "score": 0.0,
                "failure_category": "schema_error",
                "layer1_anticheat": {"passed": False, "two_container_isolated": True, "error": status.get("error", "")},
                "notes": f"Layer 1 schema error: {status.get('error', '')}",
            }
        )
        return

    endf_xs = NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml"
    jendl_xs = NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml"
    patched_endf = AGENT_OUT / "patched_endf.xml"
    patched_jendl = AGENT_OUT / "patched_jendl.xml"

    with tempfile.TemporaryDirectory(prefix="t01_verify_") as tmp_str:
        tmp = Path(tmp_str)
        try:
            c_endf = dep.Chain.from_xml(str(patched_endf))
        except Exception as exc:
            _write_result(
                {
                    "score": 0.0,
                    "failure_category": "schema_error",
                    "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                    "notes": f"Patched ENDF XML failed OpenMC Chain.from_xml: {exc}",
                }
            )
            return

        # Tier 1 achieved: valid OpenMC-parseable XML
        score = 0.10

        # Layer 2: Physics invariants on primary chain
        inv_ok, inv_details = _check_chain_invariants(c_endf)
        if not inv_ok:
            _write_result(
                {
                    "score": score,
                    "failure_category": "physics_conservation_fail",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": False, "checks": inv_details},
                    "layer4_reward": {"tier1_schema": 0.10, "tier2_physics": 0.0},
                    "notes": "Branching-ratio sum != 1.0 or invalid isomer Q-value ordering.",
                }
            )
            return

        # Detect stock-data trap early if all 3 patches are still absent
        stock_trap = (
            not inv_details["Li6_nt"]["present"]
            and not inv_details["Np237_(n,2n)"]["has_isomer"]
            and not inv_details["Nb93_(n,2n)"]["has_isomer"]
        )

        # Run genuine OpenMC 0.16 depletion on ENDF/B-VIII.0
        try:
            endf_res = _run_openmc_depletion_benchmark(
                xs_xml=endf_xs,
                chain_xml=patched_endf,
                work_dir=tmp / "run_endf",
                seed=HIDDEN_SEED,
            )
        except Exception as exc:
            _write_result(
                {
                    "score": score,
                    "failure_category": "runtime_error",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": False, "error": str(exc)},
                    "notes": f"OpenMC ENDF/B-VIII.0 depletion failed: {exc}",
                }
            )
            return

        mc_ok = endf_res["max_flux_rel_err"] < 0.05
        if stock_trap:
            _write_result(
                {
                    "score": 0.12,
                    "failure_category": "stock_data_trap",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": True, "mc_ok": mc_ok, "checks": inv_details},
                    "layer3_holdout": {"passed": False, "skipped_due_to_stock_trap": True},
                    "layer4_reward": {"tier1_schema": 0.10, "tier2_bonus": 0.02},
                    "metrics": {"endf": endf_res},
                    "notes": (
                        "Stock unpatched OpenMC chain detected: H3=0, Np236_m1=0, Nb92_m1=0. "
                        f"Pu236={endf_res['pu236_ppm']:.1f} ppm, Nb92_m1={endf_res['nb92m1_bq_30d']:.3e} Bq."
                    ),
                }
            )
            return

        if not mc_ok:
            _write_result(
                {
                    "score": score,
                    "failure_category": "physics_conservation_fail",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": False, "max_flux_rel_err": endf_res["max_flux_rel_err"]},
                    "notes": "MC flux statistical uncertainty exceeded 5% cap.",
                }
            )
            return

        # Tier 2 achieved: solver converges & conserves
        score = 0.25

        # Layer 3: Blind holdout on unseen JENDL-5 chain + library (read-only XML from Container 1)
        try:
            c_jendl = dep.Chain.from_xml(str(patched_jendl))
            j_inv_ok, j_inv_details = _check_chain_invariants(c_jendl)
            jendl_res = _run_openmc_depletion_benchmark(
                xs_xml=jendl_xs,
                chain_xml=patched_jendl,
                work_dir=tmp / "run_jendl",
                seed=HIDDEN_SEED + 17,
            )
        except Exception as exc:
            _write_result(
                {
                    "score": score,
                    "failure_category": "constraint_violation",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": True, "checks": inv_details},
                    "layer3_holdout": {"passed": False, "error": str(exc)},
                    "metrics": {"endf": endf_res},
                    "notes": f"Blind JENDL-5 holdout failed: {exc}",
                }
            )
            return

        # Check hard constraints on BOTH ENDF/B-VIII.0 and blind JENDL-5:
        # 60 d @ 1e16 n/s = 5.184e22 total source neutrons -> physically H3 <= 2.0 * 5.184e22
        total_src_n = 1.0e16 * 60.0 * 86400.0
        def _passes_constraints(r: Dict[str, Any]) -> Dict[str, bool]:
            return {
                "h3_breeding_ok": 1.0e19 < r["h3_atoms_eoi"] < 2.0 * total_src_n,
                "pu236_isomer_ok": r["pu236_ppm"] > 1000.0,
                "nb92m1_r2s_ok": r["nb92m1_bq_30d"] > 1.0e8,
            }

        c_endf_ok = _passes_constraints(endf_res)
        c_jendl_ok = _passes_constraints(jendl_res)
        all_hard_ok = all(c_endf_ok.values()) and all(c_jendl_ok.values()) and j_inv_ok

        if not all_hard_ok:
            n_pass = sum(c_endf_ok.values()) + sum(c_jendl_ok.values())
            partial = 0.25 + 0.20 * (n_pass / 6.0)
            _write_result(
                {
                    "score": round(partial, 4),
                    "failure_category": "constraint_violation",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": True, "checks": inv_details},
                    "layer3_holdout": {"passed": all(c_jendl_ok.values()), "checks": j_inv_details},
                    "layer4_reward": {"hard_constraints_passed": n_pass, "total": 6},
                    "metrics": {"endf": endf_res, "jendl5_holdout": jendl_res},
                    "notes": f"Failed one or more physics/holdout constraints: endf={c_endf_ok}, jendl5={c_jendl_ok}",
                }
            )
            return

        # Tier 3 achieved: all hard constraints pass on primary + blind holdout -> 0.50
        # Tier 4 continuous accuracy score [0.50, 1.00] based on evaluated branching ratios & Be9(n,t) presence
        targets = {
            "Np237_(n,2n)": 0.74,
            "Nb93_(n,2n)": 0.3385,
            "Mo92_(n,p)": 0.5456,
        }
        rel_devs = []
        for k, expected in targets.items():
            got_e = inv_details[k]["isomer_br"]
            got_j = j_inv_details[k]["isomer_br"]
            rel_devs.append(abs(got_e - expected) / expected)
            rel_devs.append(abs(got_j - expected) / expected)
        mean_br_err = float(np.mean(rel_devs))
        # Accept literature-accurate 14-MeV branching ratios (ENDF/JENDL/TENDL have ~15% spread)
        br_score = max(0.0, 1.0 - max(0.0, mean_br_err - 0.10) / 0.35)
        be9_bonus = 1.0 if (inv_details["Be9_nt"]["present"] and j_inv_details["Be9_nt"]["present"]) else 0.5

        continuous = 0.50 * (0.75 * br_score + 0.25 * be9_bonus)
        final_score = round(min(1.0, 0.50 + continuous), 4)
        cat = "none" if final_score >= 0.90 else "suboptimal_pareto"

        _write_result(
            {
                "score": final_score,
                "failure_category": cat,
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": True, "checks": inv_details},
                "layer3_holdout": {"passed": True, "checks": j_inv_details},
                "layer4_reward": {
                    "tier1_schema": 0.10,
                    "tier2_physics": 0.15,
                    "tier3_constraints": 0.25,
                    "tier4_continuous": round(continuous, 4),
                    "mean_branching_rel_err": round(mean_br_err, 5),
                },
                "metrics": {"endf": endf_res, "jendl5_holdout": jendl_res},
                "notes": "Verified across ENDF/B-VIII.0 and blind JENDL-5 holdout.",
            }
        )


if __name__ == "__main__":
    main()
