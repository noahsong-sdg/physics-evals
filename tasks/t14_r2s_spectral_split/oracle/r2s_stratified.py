"""Oracle reference solution for t14_r2s_spectral_split.

Implements exact measure-preserving partitioning across Discrete, nested Mixture, and
straddling Tabular (linear-linear & histogram) OpenMC photon energy distributions.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import openmc
import openmc.data
import openmc.stats


def _split_tabular(
    dist: openmc.stats.Tabular, e_cut_ev: float
) -> Tuple[Optional[openmc.stats.Univariate], float, Optional[openmc.stats.Univariate], float]:
    x = np.asarray(dist.x, dtype=float)
    p = np.asarray(dist.p, dtype=float)
    interp = str(getattr(dist, "interpolation", "linear-linear"))
    r_tot = float(dist.integral())
    if len(x) < 2 or r_tot <= 0.0:
        return None, 0.0, None, 0.0
    if x[-1] <= e_cut_ev:
        return dist, r_tot, None, 0.0
    if x[0] >= e_cut_ev:
        return None, 0.0, dist, r_tot

    idx = int(np.searchsorted(x, e_cut_ev, side="right")) - 1
    idx = max(0, min(idx, len(x) - 2))

    if interp == "histogram":
        # Histogram: p[i] holds constant on [x[i], x[i+1]); last p[-1] is dummy endpoint
        if abs(x[idx] - e_cut_ev) <= 1e-12 * max(1.0, abs(e_cut_ev)):
            x_lo, p_lo = x[: idx + 1].copy(), p[: idx + 1].copy()
            p_lo[-1] = 0.0
            x_hi, p_hi = x[idx:].copy(), p[idx:].copy()
        else:
            x_lo = np.concatenate([x[: idx + 1], [e_cut_ev]])
            p_lo = np.concatenate([p[: idx + 1], [0.0]])
            x_hi = np.concatenate([[e_cut_ev], x[idx + 1 :]])
            p_hi = np.concatenate([[p[idx]], p[idx + 1 :]])
        d_lo = openmc.stats.Tabular(x_lo.tolist(), p_lo.tolist(), interpolation="histogram")
        d_hi = openmc.stats.Tabular(x_hi.tolist(), p_hi.tolist(), interpolation="histogram")
    else:
        # Linear-linear (default)
        if abs(x[idx] - e_cut_ev) <= 1e-12 * max(1.0, abs(e_cut_ev)):
            x_lo, p_lo = x[: idx + 1], p[: idx + 1]
            x_hi, p_hi = x[idx:], p[idx:]
        else:
            t = (e_cut_ev - x[idx]) / (x[idx + 1] - x[idx])
            p_cut = float(p[idx] + t * (p[idx + 1] - p[idx]))
            x_lo = np.concatenate([x[: idx + 1], [e_cut_ev]])
            p_lo = np.concatenate([p[: idx + 1], [p_cut]])
            x_hi = np.concatenate([[e_cut_ev], x[idx + 1 :]])
            p_hi = np.concatenate([[p_cut], p[idx + 1 :]])
        d_lo = openmc.stats.Tabular(x_lo.tolist(), p_lo.tolist(), interpolation="linear-linear")
        d_hi = openmc.stats.Tabular(x_hi.tolist(), p_hi.tolist(), interpolation="linear-linear")

    r_lo = float(d_lo.integral())
    r_hi = float(d_hi.integral())
    return (d_lo if r_lo > 0.0 else None), r_lo, (d_hi if r_hi > 0.0 else None), r_hi


def _normalize_dist(dist: openmc.stats.Univariate) -> openmc.stats.Univariate:
    """Return a unit-integral copy so OpenMC C++ Mixture <pair probability=...> matches Python Mixture.mean()."""
    r = float(dist.integral())
    if r <= 0.0:
        return dist
    if isinstance(dist, openmc.stats.Discrete):
        return openmc.stats.Discrete(np.asarray(dist.x, dtype=float).tolist(), (np.asarray(dist.p, dtype=float) / r).tolist())
    if isinstance(dist, openmc.stats.Tabular):
        interp = str(getattr(dist, "interpolation", "linear-linear"))
        return openmc.stats.Tabular(np.asarray(dist.x, dtype=float).tolist(), (np.asarray(dist.p, dtype=float) / r).tolist(), interpolation=interp)
    if isinstance(dist, openmc.stats.Mixture):
        ps = [float(p) * float(sub.integral()) / r for p, sub in zip(dist.probability, dist.distribution)]
        ds = [_normalize_dist(sub) for sub in dist.distribution]
        return openmc.stats.Mixture(ps, ds)
    return dist


def split_photon_dist(
    dist: openmc.stats.Univariate, e_cut_ev: float = 100.0e3
) -> Tuple[Optional[openmc.stats.Univariate], float, Optional[openmc.stats.Univariate], float]:
    """Exact measure-preserving partition of an OpenMC distribution into E < e_cut_ev and E >= e_cut_ev."""
    if isinstance(dist, openmc.stats.Discrete):
        x = np.asarray(dist.x, dtype=float)
        p = np.asarray(dist.p, dtype=float)
        m_lo = x < e_cut_ev
        m_hi = ~m_lo
        r_lo = float(np.sum(p[m_lo])) if np.any(m_lo) else 0.0
        r_hi = float(np.sum(p[m_hi])) if np.any(m_hi) else 0.0
        d_lo = openmc.stats.Discrete(x[m_lo].tolist(), p[m_lo].tolist()) if r_lo > 0.0 else None
        d_hi = openmc.stats.Discrete(x[m_hi].tolist(), p[m_hi].tolist()) if r_hi > 0.0 else None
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
                lo_p.append(pk_f * r_lo)
                lo_d.append(_normalize_dist(s_lo))
                r_lo_tot += pk_f * r_lo
            if s_hi is not None and r_hi > 0.0:
                hi_p.append(pk_f * r_hi)
                hi_d.append(_normalize_dist(s_hi))
                r_hi_tot += pk_f * r_hi
        d_lo = openmc.stats.Mixture(lo_p, lo_d) if r_lo_tot > 0.0 else None
        d_hi = openmc.stats.Mixture(hi_p, hi_d) if r_hi_tot > 0.0 else None
        return d_lo, float(r_lo_tot), d_hi, float(r_hi_tot)

    if isinstance(dist, openmc.stats.Tabular):
        return _split_tabular(dist, e_cut_ev)

    return None, 0.0, dist, float(dist.integral())


def compute_stratified_r2s_dose(
    src_dist: openmc.stats.Univariate,
    xs_xml: Path,
    work_dir: Path,
    e_cut_ev: float = 100.0e3,
    n_photons: int = 40000,
    seed: int = 12345,
) -> Tuple[float, float]:
    """Unbiased two-band energy-stratified 3D OpenMC R2S ICRP-116 AP effective dose [mSv/hr]."""
    ph_rate_tot = float(src_dist.integral())
    if ph_rate_tot <= 0.0:
        return 0.0, 0.0

    d_lo, r_lo, d_hi, r_hi = split_photon_dist(src_dist, e_cut_ev=e_cut_ev)
    if d_lo is not None and d_hi is not None and (r_lo / max(r_lo + r_hi, 1e-30)) > 0.20:
        sub_runs = [
            (d_lo, r_lo, max(10000, n_photons // 2), seed),
            (d_hi, r_hi, n_photons, seed + 1),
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
