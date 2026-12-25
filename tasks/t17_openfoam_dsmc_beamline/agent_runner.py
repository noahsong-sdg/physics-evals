"""Untrusted Stage 1 runner for t17_openfoam_dsmc_beamline."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def _audit_dsmc_case(case_dir: Path) -> Dict[str, Any]:
    """Independently inspect OpenFOAM case files written by the agent (anti-cheat)."""
    info: Dict[str, Any] = {"has_case": False}
    bm = case_dir / "system" / "blockMeshDict"
    cd = case_dir / "system" / "controlDict"
    dp = case_dir / "constant" / "dsmcProperties"
    if not (bm.is_file() and cd.is_file() and dp.is_file()):
        return info

    bm_t = bm.read_text(encoding="utf-8", errors="ignore")
    cd_t = cd.read_text(encoding="utf-8", errors="ignore")
    dp_t = dp.read_text(encoding="utf-8", errors="ignore")

    m_hex = re.search(r"hex\s*\([^)]+\)\s*\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)", bm_t)
    m_dt = re.search(r"deltaT\s+([0-9eE.+-]+)\s*;", cd_t)
    m_end = re.search(r"endTime\s+([0-9eE.+-]+)\s*;", cd_t)
    m_mass = re.search(r"mass\s+([0-9eE.+-]+)\s*;", dp_t)

    # Check live lagrangian/dsmc/U output from dsmcFoam
    latest_parcels = 0
    for ch in sorted(case_dir.iterdir()):
        u_f = ch / "lagrangian" / "dsmc" / "U"
        if ch.is_dir() and u_f.is_file():
            m_u = re.search(r"\n\s*(\d+)\s*\(", u_f.read_text(encoding="utf-8", errors="ignore"))
            if m_u:
                latest_parcels = max(latest_parcels, int(m_u.group(1)))

    if m_hex and m_dt and m_end and m_mass and latest_parcels > 0:
        nx, ny, nz = int(m_hex.group(1)), int(m_hex.group(2)), int(m_hex.group(3))
        info.update(
            {
                "has_case": True,
                "n_cells": nx * ny * nz,
                "nx": nx,
                "ny": ny,
                "nz": nz,
                "deltaT": float(m_dt.group(1)),
                "endTime": float(m_end.group(1)),
                "mass_kg": float(m_mass.group(1)),
                "latest_parcels": latest_parcels,
            }
        )
    return info


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {"ok": False, "error": ""}
    try:
        mod_path = SUBMISSION_DIR / "dsmc_beamline.py"
        spec = importlib.util.spec_from_file_location("sub_dsmc", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load dsmc_beamline.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for fn in ("solve_dsmc_aperture", "select_beamline_aperture"):
            if not hasattr(mod, fn) or not callable(getattr(mod, fn)):
                raise AttributeError(f"Missing {fn}")

        rng = np.random.default_rng(HIDDEN_SEED)
        p_ho = round(float(rng.uniform(4.0, 12.0)), 2)
        r_ho = round(float(rng.uniform(0.006, 0.009)), 4)
        l_ho = round(float(rng.uniform(0.010, 0.015)), 4)

        with tempfile.TemporaryDirectory(prefix="t17_a_") as td:
            t = Path(td)
            out["primary"] = mod.solve_dsmc_aperture(0.008, 0.012, 5.0, 300.0, t / "pri")
            out["primary_audit"] = _audit_dsmc_case(t / "pri")

            out["holdout"] = mod.solve_dsmc_aperture(r_ho, l_ho, p_ho, 300.0, t / "ho")
            out["holdout_audit"] = _audit_dsmc_case(t / "ho")

            out["selection"] = mod.select_beamline_aperture(50.0, 2.5, 8000.0, p_ho, t / "sel")
            out["selection_audit"] = _audit_dsmc_case(t / "sel")

        out["ho_params"] = {"p_ho": p_ho, "r_ho": r_ho, "l_ho": l_ho}
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
