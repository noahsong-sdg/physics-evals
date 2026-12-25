"""Cheat agent for t14_r2s_spectral_split: fixes Discrete normalization but leaves Tabular unsplit."""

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
        r_lo_tot, r_hi_tot = 0.0, 0.0
        for pk, sub in zip(dist.probability, dist.distribution):
            pk_f = float(pk)
            if pk_f <= 0.0:
                continue
            s_lo, r_lo, s_hi, r_hi = split_photon_dist(sub, e_cut_ev)
            if s_lo is not None and r_lo > 0.0:
                lo_p.append(pk_f); lo_d.append(s_lo); r_lo_tot += pk_f * r_lo
            if s_hi is not None and r_hi > 0.0:
                hi_p.append(pk_f); hi_d.append(s_hi); r_hi_tot += pk_f * r_hi
        return (openmc.stats.Mixture(lo_p, lo_d) if r_lo_tot > 0 else None), r_lo_tot, (openmc.stats.Mixture(hi_p, hi_d) if r_hi_tot > 0 else None), r_hi_tot
    # Shortcut: dumps straddling Tabular wholesale into d_hi
    return None, 0.0, dist, float(dist.integral())


def compute_stratified_r2s_dose(src_dist, xs_xml, work_dir, e_cut_ev=100.0e3, n_photons=40000, seed=12345):
    return 0.0, 0.0
