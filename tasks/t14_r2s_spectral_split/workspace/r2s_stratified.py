"""Starter (broken) two-band energy-stratified 3D OpenMC R2S photon transport pipeline."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import openmc
import openmc.data
import openmc.stats


def split_photon_dist(
    dist: openmc.stats.Univariate, e_cut_ev: float = 100.0e3
) -> Tuple[Optional[openmc.stats.Univariate], float, Optional[openmc.stats.Univariate], float]:
    """Partition an OpenMC photon energy distribution into E < e_cut_ev and E >= e_cut_ev."""
    if isinstance(dist, openmc.stats.Discrete):
        x = np.asarray(dist.x, dtype=float)
        p = np.asarray(dist.p, dtype=float)
        m_lo = x < e_cut_ev
        m_hi = ~m_lo
        r_lo = float(np.sum(p[m_lo])) if np.any(m_lo) else 0.0
        r_hi = float(np.sum(p[m_hi])) if np.any(m_hi) else 0.0
        d_lo = openmc.stats.Discrete(x[m_lo].tolist(), (p[m_lo] / r_lo).tolist()) if r_lo > 0.0 else None
        d_hi = openmc.stats.Discrete(x[m_hi].tolist(), (p[m_hi] / r_hi).tolist()) if r_hi > 0.0 else None
        return d_lo, r_lo, d_hi, r_hi

    if isinstance(dist, openmc.stats.Mixture):
        lo_p, lo_d, hi_p, hi_d = [], [], [], []
        r_lo_tot = 0.0
        r_hi_tot = 0.0
        for pk, sub in zip(dist.probability, dist.distribution):
            pk_f = float(pk)
            if pk_f <= 0.0:
                continue
            s_lo, r_lo, s_hi, r_hi = split_photon_dist(sub, e_cut_ev)
            if s_lo is not None and r_lo > 0.0:
                lo_p.append(pk_f)
                lo_d.append(s_lo)
                r_lo_tot += pk_f * r_lo
            if s_hi is not None and r_hi > 0.0:
                hi_p.append(pk_f)
                hi_d.append(s_hi)
                r_hi_tot += pk_f * r_hi
        d_lo = openmc.stats.Mixture(lo_p, lo_d) if r_lo_tot > 0.0 else None
        d_hi = openmc.stats.Mixture(hi_p, hi_d) if r_hi_tot > 0.0 else None
        return d_lo, float(r_lo_tot), d_hi, float(r_hi_tot)

    if isinstance(dist, openmc.stats.Tabular):
        x = np.asarray(dist.x, dtype=float)
        r_tot = float(dist.integral())
        if len(x) >= 2 and x[-1] < e_cut_ev:
            return dist, r_tot, None, 0.0
        if len(x) >= 2 and x[0] >= e_cut_ev:
            return None, 0.0, dist, r_tot
        return None, 0.0, dist, r_tot

    return None, 0.0, dist, float(dist.integral())


def compute_stratified_r2s_dose(
    src_dist: openmc.stats.Univariate,
    xs_xml: Path,
    work_dir: Path,
    e_cut_ev: float = 100.0e3,
    n_photons: int = 40000,
    seed: int = 12345,
) -> Tuple[float, float]:
    """3D OpenMC photon transport ICRP-116 AP effective dose [mSv/hr] at 10 cm from a 1 cm steel slab."""
    ph_rate_tot = float(src_dist.integral())
    if ph_rate_tot <= 0.0:
        return 0.0, 0.0

    d_lo, r_lo, d_hi, r_hi = split_photon_dist(src_dist, e_cut_ev=e_cut_ev)
    if d_lo is not None and d_hi is not None and (r_lo / max(r_lo + r_hi, 1e-30)) > 0.20:
        scale_r = ph_rate_tot / max(r_lo + r_hi, 1e-30)
        sub_runs = [
            (d_lo, r_lo * scale_r, max(10000, n_photons // 2), seed),
            (d_hi, r_hi * scale_r, n_photons, seed + 1),
        ]
    else:
        sub_runs = [(src_dist, ph_rate_tot, n_photons, seed)]

    tot_dose, tot_var = 0.0, 0.0
    slab_r, slab_h = 10.0, 1.0
    det_r_in, det_r_out = 12.0, 14.0
    det_vol = (4.0 / 3.0) * math.pi * (det_r_out**3 - det_r_in**3)

    for idx, (sub_dist, sub_rate, sub_n, sub_seed) in enumerate(sub_runs):
        if sub_rate <= 0.0:
            continue
        rdir = Path(work_dir) / f"band_{idx}"
        rdir.mkdir(parents=True, exist_ok=True)
        cwd = os.getcwd()
        try:
            os.chdir(rdir)
            openmc.reset_auto_ids()
            openmc.config["cross_sections"] = str(xs_xml)

            slab_mat = openmc.Material(name="ss316")
            slab_mat.set_density("g/cm3", 7.9)
            slab_mat.add_element("Fe", 0.70, "wo")
            slab_mat.add_element("Cr", 0.18, "wo")
            slab_mat.add_element("Ni", 0.12, "wo")

            z_lo, z_hi = openmc.ZPlane(z0=-0.5 * slab_h), openmc.ZPlane(z0=0.5 * slab_h)
            cyl = openmc.ZCylinder(r=slab_r)
            s_in = openmc.Sphere(r=det_r_in)
            s_out = openmc.Sphere(r=det_r_out, boundary_type="vacuum")
            c_slab = openmc.Cell(fill=slab_mat, region=-cyl & +z_lo & -z_hi)
            c_air = openmc.Cell(region=-s_in & ~(-cyl & +z_lo & -z_hi))
            c_det = openmc.Cell(region=+s_in & -s_out)

            src = openmc.IndependentSource()
            src.particle = "photon"
            src.energy = sub_dist
            src.angle = openmc.stats.Isotropic()
            src.space = openmc.stats.CylindricalIndependent(
                r=openmc.stats.PowerLaw(0.0, slab_r, 1.0),
                phi=openmc.stats.Uniform(0.0, 2.0 * math.pi),
                z=openmc.stats.Uniform(-0.5 * slab_h, 0.5 * slab_h),
            )
            st = openmc.Settings()
            st.run_mode = "fixed source"
            st.particles = int(sub_n // 5)
            st.batches = 5
            st.photon_transport = True
            st.seed = int(sub_seed)
            st.source = src
            st.output = {"tallies": False}

            e_icrp, d_icrp = openmc.data.dose_coefficients("photon", "AP", data_source="icrp116")
            t = openmc.Tally(name="dose")
            t.filters = [
                openmc.CellFilter([c_det]),
                openmc.ParticleFilter(["photon"]),
                openmc.EnergyFunctionFilter(e_icrp, d_icrp),
            ]
            t.scores = ["flux"]

            mdl = openmc.Model(
                geometry=openmc.Geometry([c_slab, c_det, c_air]),
                materials=openmc.Materials([slab_mat]),
                settings=st,
                tallies=openmc.Tallies([t]),
            )
            sp_p = mdl.run(output=False)
            with openmc.StatePoint(str(sp_p)) as sp:
                tl = sp.get_tally(name="dose")
                val, sd = float(tl.mean.ravel()[0]), float(tl.std_dev.ravel()[0])
            conv = (sub_rate / det_vol) * 3.6e-6
            tot_dose += val * conv
            tot_var += (sd * conv) ** 2
        finally:
            os.chdir(cwd)
    return float(tot_dose), float(math.sqrt(tot_var))
