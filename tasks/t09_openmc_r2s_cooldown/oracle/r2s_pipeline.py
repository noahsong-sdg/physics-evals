"""Oracle reference solution for t09_openmc_r2s_cooldown."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import openmc
import openmc.data
import openmc.deplete as dep


def _build_head_material(head_name: str) -> openmc.Material:
    m = openmc.Material(name=head_name)
    if head_name == "Cu_SS316L":
        m.set_density("g/cm3", 8.2)
        m.add_element("Cu", 0.40, "wo")
        m.add_element("Fe", 0.4095, "wo")
        m.add_element("Cr", 0.11, "wo")
        m.add_element("Ni", 0.08, "wo")
        m.add_nuclide("Co59", 0.0005, "wo")  # 500 wppm reactor-grade Co-59 impurity
    else:
        m.set_density("g/cm3", 2.5)
        m.add_element("Be", 0.50, "wo")
        m.add_element("Si", 0.35, "wo")
        m.add_element("C", 0.15, "wo")
    m.depletable = True
    m.volume = (4.0 / 3.0) * math.pi * (6.0**3 - 4.0**3)
    return m


def _photon_dose_msv_hr(
    act_mat: openmc.Material,
    head_name: str,
    xs_xml: Path,
    run_dir: Path,
    seed: int,
) -> float:
    act_mat.volume = (4.0 / 3.0) * math.pi * (6.0**3 - 4.0**3)
    inc = [n for n, a in act_mat.get_nuclide_atom_densities().items() if a > 1e-20]
    p_dist = act_mat.get_decay_photon_energy(clip_tolerance=1e-6, include_nuclides=inc)
    if p_dist is None:
        return 0.0
    total_gamma_s = float(p_dist.integral())
    if total_gamma_s <= 0.0:
        return 0.0

    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)

    # Fresh unactivated head composition for self-shielded photon transport (has full elemental photon XS)
    shield_mat = _build_head_material(head_name)
    shield_mat.depletable = False
    s0 = openmc.Sphere(r=4.0)
    s1 = openmc.Sphere(r=6.0)
    s2 = openmc.Sphere(r=29.0)
    s3 = openmc.Sphere(r=31.0, boundary_type="vacuum")
    c0 = openmc.Cell(region=-s0)
    c_head = openmc.Cell(name="head", region=+s0 & -s1, fill=shield_mat)
    c_air = openmc.Cell(region=+s1 & -s2)
    c_det = openmc.Cell(name="detector_30cm", region=+s2 & -s3)
    det_vol = (4.0 / 3.0) * math.pi * (31.0**3 - 29.0**3)

    geom = openmc.Geometry([c0, c_head, c_air, c_det])
    mats = openmc.Materials([shield_mat])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 10000
    settings.batches = 8
    settings.seed = seed
    settings.output = {"tallies": False}

    src = openmc.IndependentSource()
    src.particle = "photon"
    src.space = openmc.stats.SphericalIndependent(
        r=openmc.stats.Uniform(4.0, 6.0),
        cos_theta=openmc.stats.Uniform(-1.0, 1.0),
        phi=openmc.stats.Uniform(0.0, 2.0 * math.pi),
    )
    src.angle = openmc.stats.Isotropic()
    src.energy = p_dist
    settings.source = src

    e_grid, dose_coeffs = openmc.data.dose_coefficients("photon", "AP")
    e_func = openmc.EnergyFunctionFilter(e_grid, dose_coeffs)
    t_dose = openmc.Tally(name="photon_dose")
    t_dose.filters = [openmc.CellFilter([c_det]), openmc.ParticleFilter(["photon"]), e_func]
    t_dose.scores = ["flux"]

    model = openmc.Model(geometry=geom, materials=mats, settings=settings, tallies=openmc.Tallies([t_dose]))
    cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        sp_path = model.run(output=False)
        with openmc.StatePoint(str(sp_path)) as sp:
            df = sp.get_tally(name="photon_dose").get_pandas_dataframe()
            # tally mean is [pSv * cm^3 / src_photon]; divide by det_vol [cm^3] -> pSv/src_photon
            # multiply by total_gamma_s [photons/s] * 3.6e-6 [(mSv/hr)/(pSv/s)] -> mSv/hr
            mean_val = float(df["mean"].sum())
            return (mean_val / det_vol) * total_gamma_s * 3.6e-6
    finally:
        os.chdir(cwd)


def _run_one_head(head_name: str, xs_xml: Path, chain_xml: Path, run_dir: Path, source_rate_n_s: float, seed: int) -> Dict[str, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)
    openmc.config["chain_file"] = str(chain_xml)

    mat = _build_head_material(head_name)
    s0 = openmc.Sphere(r=4.0)
    s1 = openmc.Sphere(r=6.0)
    s2 = openmc.Sphere(r=29.0)
    s3 = openmc.Sphere(r=31.0, boundary_type="vacuum")
    c0 = openmc.Cell(region=-s0)
    c_head = openmc.Cell(name="head", region=+s0 & -s1, fill=mat)
    c_air = openmc.Cell(region=+s1 & -s2)
    c_det = openmc.Cell(name="detector_30cm", region=+s2 & -s3)
    geom = openmc.Geometry([c0, c_head, c_air, c_det])
    mats = openmc.Materials([mat])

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
        fluxes, micro_xs = dep.get_microxs_and_flux(
            model=model,
            domains=[mat],
            nuclides=list(mat.get_nuclides()),
            reactions=["(n,2n)", "(n,gamma)", "(n,p)", "(n,a)"],
            chain_file=str(chain_xml),
            run_kwargs={"output": False},
        )
        per_src_fluxes = [float(f[0]) for f in fluxes]
        op = dep.IndependentOperator(
            materials=mats,
            fluxes=per_src_fluxes,
            micros=micro_xs,
            chain_file=str(chain_xml),
            normalization_mode="source-rate",
        )
        # Step 0->1: 100h irrad; 1->2: 1h cool; 2->3: +29.958d cool (= 30d total)
        timesteps = [100.0 * 3600.0, 3600.0, 30.0 * 86400.0 - 3600.0]
        integrator = dep.CECMIntegrator(op, timesteps, source_rates=[source_rate_n_s, 0.0, 0.0], timestep_units="s")
        integrator.integrate()

        res = dep.Results(str(run_dir / "depletion_results.h5"))
        # Use StepResult.get_material() to preserve all short-lived activation products (e.g. Mn56, Cu64)
        mat_1h = res[2].get_material(str(mat.id))
        mat_30d = res[3].get_material(str(mat.id))
    finally:
        os.chdir(cwd)

    d_1h = _photon_dose_msv_hr(mat_1h, head_name, xs_xml, run_dir / "gamma_1h", seed + 10)
    d_30d = _photon_dose_msv_hr(mat_30d, head_name, xs_xml, run_dir / "gamma_30d", seed + 20)
    return {"dose_1h_msv_hr": round(d_1h, 6), "dose_30d_msv_hr": round(d_30d, 6)}


def run_r2s_comparison(xs_xml: Path, chain_xml: Path, work_dir: Path, source_rate_n_s: float = 1.0e14, seed: int = 12345) -> Dict[str, Any]:
    cu = _run_one_head("Cu_SS316L", xs_xml, chain_xml, work_dir / "cu", source_rate_n_s, seed)
    be = _run_one_head("Be_SiC", xs_xml, chain_xml, work_dir / "be", source_rate_n_s, seed + 100)
    selected = "Be_SiC" if be["dose_1h_msv_hr"] < cu["dose_1h_msv_hr"] else "Cu_SS316L"
    return {"Cu_SS316L": cu, "Be_SiC": be, "selected_head": selected}
