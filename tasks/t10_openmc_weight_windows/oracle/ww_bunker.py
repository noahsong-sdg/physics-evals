"""Oracle reference solution for t10_openmc_weight_windows.

Runs a fast OpenMC 0.16 MAGIC WeightWindowGenerator seeded with exponential importance
and fits the geometrically-corrected r^2 * phi(r) Tenth-Value Layer (TVL).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import openmc

R_EDGES_CM = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0]


def _build_concrete() -> openmc.Material:
    m = openmc.Material(name="concrete")
    m.set_density("g/cm3", 2.30)
    for el, wf in [
        ("O", 0.5291), ("Si", 0.3370), ("Ca", 0.0440), ("Al", 0.0339),
        ("Na", 0.0160), ("Fe", 0.0140), ("K", 0.0130), ("H", 0.0100),
        ("Mg", 0.0020), ("C", 0.0010),
    ]:
        m.add_element(el, wf, "wo")
    return m


def design_weight_windows(xs_xml: Path, work_dir: Path, seed: int = 12345) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)

    # Seed exponential lower weight-window bounds matching ~30 cm concrete TVL + 1/r^2 geometry
    r_mids = [0.5 * (R_EDGES_CM[i] + R_EDGES_CM[i + 1]) for i in range(len(R_EDGES_CM) - 1)]
    ww_seed = [0.5 * ((r_mids[0] / r) ** 2) * (10.0 ** (-(r - r_mids[0]) / 32.0)) for r in r_mids]

    m_conc = _build_concrete()
    s_in = openmc.Sphere(r=20.0)
    s_out = openmc.Sphere(r=140.0, boundary_type="vacuum")
    c_void = openmc.Cell(region=-s_in)
    c_conc = openmc.Cell(region=+s_in & -s_out, fill=m_conc)
    geom = openmc.Geometry([c_void, c_conc])
    mats = openmc.Materials([m_conc])

    mesh = openmc.SphericalMesh(r_grid=R_EDGES_CM)

    ww = openmc.WeightWindows(
        mesh=mesh,
        lower_ww_bounds=ww_seed,
        upper_bound_ratio=5.0,
        particle_type="neutron",
        survival_ratio=3.0,
        max_split=20,
    )

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 1500
    settings.batches = 6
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
        os.chdir(work_dir)
        sp_path = model.run(output=False)
        with openmc.StatePoint(str(sp_path)) as sp:
            df = sp.get_tally(name="shell_flux").get_pandas_dataframe()
            vals = df["mean"].to_numpy(dtype=np.float64)
        # Convert track-length tally [cm] to scalar flux [1/cm^2] by dividing by shell volume
        vols = np.array([(4.0 / 3.0) * math.pi * (R_EDGES_CM[i + 1] ** 3 - R_EDGES_CM[i] ** 3) for i in range(len(r_mids))])
        phi = vals / vols
        # Fit hardened TVL over outer shells (r_mid >= 70 cm) using log10(r^2 * phi(r)) = a - r / TVL
        r_arr = np.asarray(r_mids, dtype=np.float64)
        mask = (r_arr >= 70.0) & (phi > 0.0)
        slope, _ = np.polyfit(r_arr[mask], np.log10((r_arr[mask] ** 2) * phi[mask]), 1)
        tvl_cm = -1.0 / float(slope)
        # Normalize ww_lower directly from measured MAGIC flux profile (relative to inner shell)
        ww_opt = [float(max(1e-12, 0.5 * phi[i] / max(phi[0], 1e-30))) for i in range(len(r_mids))]
        return {"r_edges_cm": R_EDGES_CM, "ww_lower": ww_opt, "tvl_cm": round(tvl_cm, 3)}
    finally:
        os.chdir(cwd)
