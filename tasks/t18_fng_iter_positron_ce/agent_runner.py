"""Untrusted Stage 1 runner for t18_fng_iter_positron_ce."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
INPUTS_DIR = Path(os.environ.get("PEVAL_INPUTS_DIR", "/inputs"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {"ok": False, "error": ""}
    try:
        mod_path = SUBMISSION_DIR / "fng_r2s.py"
        spec = importlib.util.spec_from_file_location("sub_fng", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load fng_r2s.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for fn in ("extract_positron_yield", "build_combined_photon_source", "run_fng_r2s_curve"):
            if not hasattr(mod, fn) or not callable(getattr(mod, fn)):
                raise AttributeError(f"Missing {fn}")

        rec_path = INPUTS_DIR / "endf_mf8_457.json"
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        out["yields"] = {n: float(mod.extract_positron_yield(n, rec)) for n in ("Cr51", "Fe55", "Co58", "Cu64", "Ni57", "Mn54")}

        with tempfile.TemporaryDirectory(prefix="t18_a_") as td:
            t = Path(td)
            out["endf"] = mod.run_fng_r2s_curve(
                NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml",
                NUCLEAR_DATA / "chains" / "chain_endfb80_fast.xml",
                rec_path,
                t / "endf",
                seed=HIDDEN_SEED + 1,
            )
            out["jendl5"] = mod.run_fng_r2s_curve(
                NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml",
                NUCLEAR_DATA / "chains" / "chain_jendl5_fast.xml",
                rec_path,
                t / "jendl5",
                seed=HIDDEN_SEED + 7,
            )
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
