"""Starter (broken) 2-step OpenMC 0.16 R2S shutdown-dose script.

Contains 4 real R2S bugs: missing 500 wppm Co59 in SS316L, flux double-scaling,
missing decay-photon strength & wrong pSv->mSv/hr unit factor, and wrong head selection.
"""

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
        # BUG 1: Missing 500 wppm (0.0005 wt frac) Co59 impurity in SS316L!
        m.set_density("g/cm3", 8.2)
        m.add_element("Cu", 0.40, "wo")
        m.add_element("Fe", 0.41, "wo")
        m.add_element("Cr", 0.11, "wo")
        m.add_element("Ni", 0.08, "wo")
    else:
        m.set_density("g/cm3", 2.5)
        m.add_element("Be", 0.50, "wo")
        m.add_element("Si", 0.35, "wo")
        m.add_element("C", 0.15, "wo")
    m.depletable = True
    m.volume = (4.0 / 3.0) * math.pi * (6.0**3 - 4.0**3)
    return m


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
        # BUG 2: Double-scales fluxes by source_rate_n_s!
        bad_fluxes = [float(f[0]) * source_rate_n_s for f in fluxes]
        op = dep.IndependentOperator(
            materials=mats,
            fluxes=bad_fluxes,
            micros=micro_xs,
            chain_file=str(chain_xml),
            normalization_mode="source-rate",
        )
        timesteps = [100.0 * 3600.0, 3600.0, 30.0 * 86400.0 - 3600.0]
        integrator = dep.CECMIntegrator(op, timesteps, source_rates=[source_rate_n_s, 0.0, 0.0], timestep_units="s")
        integrator.integrate()

        # BUG 3: Dummy photon dose without decay-photon strength or ICRP-116 conversion
        return {"dose_1h_msv_hr": 0.001, "dose_30d_msv_hr": 0.0001}
    finally:
        os.chdir(cwd)


def run_r2s_comparison(xs_xml: Path, chain_xml: Path, work_dir: Path, source_rate_n_s: float = 1.0e14, seed: int = 12345) -> Dict[str, Any]:
    cu = _run_one_head("Cu_SS316L", xs_xml, chain_xml, work_dir / "cu", source_rate_n_s, seed)
    be = _run_one_head("Be_SiC", xs_xml, chain_xml, work_dir / "be", source_rate_n_s, seed + 1)
    # BUG 4: Hardcodes Cu_SS316L
    return {"Cu_SS316L": cu, "Be_SiC": be, "selected_head": "Cu_SS316L"}
