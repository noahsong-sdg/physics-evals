"""Oracle reference solution for t18_fng_iter_positron_ce.

Fixes both ENDF-6 MF=8/MT=457 bugs:
  1. Uses true beta+ intensity RIS_bp (0.0 for pure-EC Cr51/Fe55/Mn54, 0.1490 for Co58, 0.1760 for Cu64).
  2. Strips evaluated 510.999 keV annihilation lines from gamma_dist before adding explicit 2*RIS_bp annihilation photons
     so real beta+ emitters (Cu64, Co58, Ni57, Cu62) are neither zeroed out nor double-counted.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import openmc
import openmc.data
import openmc.deplete as dep
import openmc.stats as s

HEAD_VOL = (4.0 / 3.0) * math.pi * (6.0**3 - 4.0**3)
COOL_TIMES = [
    ("1h", 3600.0),
    ("1d", 86400.0),
    ("7d", 7.0 * 86400.0),
    ("15d", 15.0 * 86400.0),
    ("30d", 30.0 * 86400.0),
    ("60d", 60.0 * 86400.0),
]


def extract_positron_yield(nuc: str, records: Dict[str, Any]) -> float:
    """Return true beta+ positron yield per decay (RIS, NOT combined EC+beta+ RI)."""
    rec = records.get(nuc)
    if not rec:
        return 0.0
    return float(rec.get("RIS_bp", 0.0))


def _strip_511_kev(dist: s.Univariate | None) -> s.Univariate | None:
    """Remove evaluated 510.999 keV (+/- 1.5 keV) annihilation discrete lines to prevent double-counting."""
    if dist is None:
        return None
    if isinstance(dist, s.Discrete):
        x = np.asarray(dist.x, dtype=float)
        p = np.asarray(dist.p, dtype=float)
        keep = np.abs(x - 510.999e3) > 1.5e3
        if not np.any(keep) or float(np.sum(p[keep])) <= 0.0:
            return None
        return s.Discrete(x[keep].tolist(), p[keep].tolist())
    if isinstance(dist, s.Mixture):
        ps, ds = [], []
        for pk, sub in zip(dist.probability, dist.distribution):
            sub_c = _strip_511_kev(sub)
            if sub_c is not None and float(sub_c.integral()) > 0.0 and float(pk) > 0.0:
                ps.append(float(pk))
                ds.append(sub_c)
        return s.Mixture(ps, ds) if ds else None
    return dist


def build_combined_photon_source(
    act_mat: openmc.Material,
    records: Dict[str, Any],
    volume_cm3: float = HEAD_VOL,
) -> s.Univariate | None:
    """Combine deduplicated decay gammas with exact explicit positron annihilation photons."""
    act_mat.volume = volume_cm3
    inc = [n for n, a in act_mat.get_nuclide_atom_densities().items() if a > 1e-20]
    raw_gamma = act_mat.get_decay_photon_energy(clip_tolerance=1e-6, include_nuclides=inc)
    gamma_dist = _strip_511_kev(raw_gamma)

    annih_rate = 0.0
    for nuc, atom_per_bcm in act_mat.get_nuclide_atom_densities().items():
        if atom_per_bcm <= 1e-20:
            continue
        yp = extract_positron_yield(nuc, records)
        if yp <= 0.0:
            continue
        hl = openmc.data.half_life(nuc)
        if hl is None or hl <= 0.0 or not math.isfinite(hl):
            continue
        lam = math.log(2.0) / float(hl)
        atoms = float(atom_per_bcm) * 1.0e24 * volume_cm3
        annih_rate += 2.0 * yp * lam * atoms

    if gamma_dist is None and annih_rate <= 0.0:
        return None
    if gamma_dist is None:
        return s.Discrete([510.999e3], [annih_rate])
    if annih_rate <= 0.0:
        return gamma_dist
    return s.Mixture([1.0, 1.0], [gamma_dist, s.Discrete([510.999e3], [annih_rate])])


def _build_alloy() -> openmc.Material:
    m = openmc.Material(name="FNG_CuCrZr_SS316L")
    m.set_density("g/cm3", 8.2)
    m.add_element("Cu", 0.30, "wo")
    m.add_element("Fe", 0.4595, "wo")
    m.add_element("Cr", 0.14, "wo")
    m.add_element("Ni", 0.10, "wo")
    m.add_nuclide("Co59", 0.0005, "wo")
    m.depletable = True
    m.volume = HEAD_VOL
    return m


def _photon_dose(p_dist: s.Univariate | None, xs_xml: Path, run_dir: Path, seed: int) -> float:
    if p_dist is None:
        return 0.0
    total_gamma = float(p_dist.integral())
    if total_gamma <= 0.0:
        return 0.0
    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)
    shield = _build_alloy()
    shield.depletable = False
    s0, s1, s2, s3 = openmc.Sphere(r=4.0), openmc.Sphere(r=6.0), openmc.Sphere(r=29.0), openmc.Sphere(r=31.0, boundary_type="vacuum")
    c_det = openmc.Cell(name="det", region=+s2 & -s3)
    det_vol = (4.0 / 3.0) * math.pi * (31.0**3 - 29.0**3)
    geom = openmc.Geometry([openmc.Cell(region=-s0), openmc.Cell(region=+s0 & -s1, fill=shield), openmc.Cell(region=+s1 & -s2), c_det])
    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.particles = 6000
    st.batches = 5
    st.seed = seed
    st.output = {"tallies": False}
    src = openmc.IndependentSource()
    src.particle = "photon"
    src.space = s.SphericalIndependent(r=s.Uniform(4.0, 6.0), cos_theta=s.Uniform(-1.0, 1.0), phi=s.Uniform(0.0, 2.0 * math.pi))
    src.angle = s.Isotropic()
    src.energy = p_dist
    st.source = src
    eg, dc = openmc.data.dose_coefficients("photon", "AP")
    t = openmc.Tally(name="d")
    t.filters = [openmc.CellFilter([c_det]), openmc.ParticleFilter(["photon"]), openmc.EnergyFunctionFilter(eg, dc)]
    t.scores = ["flux"]
    mdl = openmc.Model(geom, openmc.Materials([shield]), st, openmc.Tallies([t]))
    cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        sp_p = mdl.run(output=False)
        with openmc.StatePoint(str(sp_p)) as sp:
            mv = float(sp.get_tally(name="d").mean.ravel().sum())
        return (mv / det_vol) * total_gamma * 3.6e-6
    finally:
        os.chdir(cwd)


def run_fng_r2s_curve(
    xs_xml: Path,
    chain_xml: Path,
    records_path: Path,
    work_dir: Path,
    seed: int = 12345,
) -> Dict[str, float]:
    records = json.loads(Path(records_path).read_text(encoding="utf-8"))
    run_dir = Path(work_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)
    openmc.config["chain_file"] = str(chain_xml)

    mat = _build_alloy()
    s0, s1, s2, s3 = openmc.Sphere(r=4.0), openmc.Sphere(r=6.0), openmc.Sphere(r=29.0), openmc.Sphere(r=31.0, boundary_type="vacuum")
    geom = openmc.Geometry([openmc.Cell(region=-s0), openmc.Cell(region=+s0 & -s1, fill=mat), openmc.Cell(region=+s1 & -s2), openmc.Cell(region=+s2 & -s3)])
    mats = openmc.Materials([mat])
    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.particles = 5000
    st.batches = 6
    st.seed = seed
    st.output = {"tallies": False}
    st.source = openmc.IndependentSource(space=s.Point((0.0, 0.0, 0.0)), angle=s.Isotropic(), energy=s.Discrete([14.1e6], [1.0]))
    mdl = openmc.Model(geom, mats, st)

    cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        mdl.export_to_xml()
        fluxes, mxs = dep.get_microxs_and_flux(
            model=mdl, domains=[mat], nuclides=list(mat.get_nuclides()),
            reactions=["(n,2n)", "(n,gamma)", "(n,p)", "(n,a)"],
            chain_file=str(chain_xml), run_kwargs={"output": False},
        )
        op = dep.IndependentOperator(materials=mats, fluxes=[float(f[0]) for f in fluxes], micros=mxs, chain_file=str(chain_xml), normalization_mode="source-rate")
        dt_list: List[float] = [24.0 * 3600.0]
        rates: List[float] = [1.0e14]
        prev = 0.0
        for _, t_cool in COOL_TIMES:
            dt_list.append(t_cool - prev)
            rates.append(0.0)
            prev = t_cool
        dep.CECMIntegrator(op, dt_list, source_rates=rates, timestep_units="s").integrate()
        res = dep.Results(str(run_dir / "depletion_results.h5"))
        mats_cool = [(label, res[idx + 2].get_material(str(mat.id))) for idx, (label, _) in enumerate(COOL_TIMES)]
    finally:
        os.chdir(cwd)

    out: Dict[str, float] = {}
    for idx, (label, act_m) in enumerate(mats_cool):
        p_dist = build_combined_photon_source(act_m, records, HEAD_VOL)
        out[label] = round(_photon_dose(p_dist, xs_xml, run_dir / f"g_{label}", seed + 10 + idx), 6)
    return out
