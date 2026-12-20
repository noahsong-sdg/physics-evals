"""Untrusted Stage 1 runner for t09_openmc_r2s_cooldown."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from pathlib import Path

NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out = {"ok": False, "error": ""}
    try:
        mod_path = SUBMISSION_DIR / "r2s_pipeline.py"
        spec = importlib.util.spec_from_file_location("sub_r2s", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load r2s_pipeline.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "run_r2s_comparison") or not callable(mod.run_r2s_comparison):
            raise AttributeError("Missing run_r2s_comparison")

        with tempfile.TemporaryDirectory(prefix="t09_a_") as tmp_str:
            tmp = Path(tmp_str)
            out["endf"] = mod.run_r2s_comparison(
                NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml",
                NUCLEAR_DATA / "chains" / "chain_endfb80_fast.xml",
                tmp / "endf",
                source_rate_n_s=1.0e14,
                seed=HIDDEN_SEED,
            )
            out["jendl5"] = mod.run_r2s_comparison(
                NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml",
                NUCLEAR_DATA / "chains" / "chain_jendl5_fast.xml",
                tmp / "jendl5",
                source_rate_n_s=1.0e14,
                seed=HIDDEN_SEED + 7,
            )
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
