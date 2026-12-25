"""Untrusted Stage 1 runner for t14_r2s_spectral_split."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import openmc.stats as s

NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def _support_bounds(dist: s.Univariate | None) -> tuple[float, float]:
    if dist is None:
        return (float("inf"), float("-inf"))
    if isinstance(dist, (s.Discrete, s.Tabular)):
        x = np.asarray(dist.x, dtype=float)
        return (float(np.min(x)), float(np.max(x)))
    if isinstance(dist, s.Mixture):
        lo, hi = float("inf"), float("-inf")
        for sub in dist.distribution:
            a, b = _support_bounds(sub)
            lo = min(lo, a)
            hi = max(hi, b)
        return (lo, hi)
    return (0.0, float("inf"))


def _eval_split(mod, dist: s.Univariate, e_cut: float) -> Dict[str, Any]:
    d_lo, r_lo, d_hi, r_hi = mod.split_photon_dist(dist, e_cut_ev=e_cut)
    lo_min, lo_max = _support_bounds(d_lo)
    hi_min, hi_max = _support_bounds(d_hi)
    return {
        "r_lo": float(r_lo),
        "r_hi": float(r_hi),
        "d_lo_int": float(d_lo.integral()) if d_lo is not None else 0.0,
        "d_hi_int": float(d_hi.integral()) if d_hi is not None else 0.0,
        "d_lo_mean": float(d_lo.mean()) if d_lo is not None else 0.0,
        "d_hi_mean": float(d_hi.mean()) if d_hi is not None else 0.0,
        "lo_max": lo_max if d_lo is not None else -1.0,
        "hi_min": hi_min if d_hi is not None else 1e30,
    }


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {"ok": False, "error": ""}
    try:
        mod_path = SUBMISSION_DIR / "r2s_stratified.py"
        spec = importlib.util.spec_from_file_location("sub_r2s_strat", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load r2s_stratified.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for fn in ("split_photon_dist", "compute_stratified_r2s_dose"):
            if not hasattr(mod, fn) or not callable(getattr(mod, fn)):
                raise AttributeError(f"Missing {fn}")

        rng = np.random.default_rng(HIDDEN_SEED)
        e_cut_ho = round(float(rng.uniform(90.0e3, 220.0e3)), 1)

        # Case 1: Deeply nested unnormalized Mixture (Mo-93 soft X-ray + trace Nb-94/Co-60 hard gamma)
        inner_soft = s.Discrete([18.0e3, 30.0e3, 702.0e3], [995.0, 4.9, 0.1])
        inner_hard = s.Discrete([871.0e3, 1173.0e3, 1332.0e3], [2.0, 5.0, 5.0])
        nested = s.Mixture([3.0, 0.2], [s.Mixture([2.0, 1.0], [inner_soft, inner_hard]), inner_hard])

        # Case 2: Straddling linear-linear Tabular (bremsstrahlung)
        tab_lin = s.Tabular([20.0e3, 80.0e3, 300.0e3, 1.0e6], [4.0e-4, 2.0e-4, 5.0e-5, 0.0], interpolation="linear-linear")

        # Case 3: Straddling histogram Tabular
        tab_hist = s.Tabular([15.0e3, 120.0e3, 450.0e3, 1.2e6], [3.0e-4, 8.0e-5, 2.0e-5, 0.0], interpolation="histogram")

        # Case 4: Combined nested Mixture + Discrete + both Tabulars at blind e_cut_ho
        combo = s.Mixture([5.0, 0.15, 1.2, 0.8], [nested, inner_hard, tab_lin, tab_hist])

        out["e_cut_ho"] = e_cut_ho
        out["splits"] = {
            "nested": _eval_split(mod, nested, 100.0e3),
            "tab_lin": _eval_split(mod, tab_lin, e_cut_ho),
            "tab_hist": _eval_split(mod, tab_hist, e_cut_ho),
            "combo": _eval_split(mod, combo, e_cut_ho),
        }

        # Case 5: Live 3D OpenMC photon transport R2S parity (unit-integral children, intensities in Mixture weights)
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
        with tempfile.TemporaryDirectory(prefix="t14_a_") as td:
            dose_j5, sd_j5 = mod.compute_stratified_r2s_dose(
                src_r2s,
                NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml",
                Path(td) / "j5",
                e_cut_ev=100.0e3,
                n_photons=40000,
                seed=HIDDEN_SEED + 1,
            )
            dose_e8, sd_e8 = mod.compute_stratified_r2s_dose(
                src_r2s,
                NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml",
                Path(td) / "e8",
                e_cut_ev=e_cut_ho,
                n_photons=40000,
                seed=HIDDEN_SEED + 2,
            )
        out["r2s"] = {
            "j5_dose": float(dose_j5),
            "j5_sd": float(sd_j5),
            "e8_dose": float(dose_e8),
            "e8_sd": float(sd_e8),
        }
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
