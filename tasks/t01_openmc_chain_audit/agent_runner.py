"""Untrusted Container 1 runner for t01_openmc_chain_audit.

Runs `/submission/patch_chain.py` with ZERO access to `/verifier` or `/output/result.json`.
Writes ONLY pure XML outputs (`patched_endf.xml`, `patched_jendl.xml`) and `status.json` to `/agent_out`.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    status = {"ok": False, "error": ""}
    try:
        mod_path = SUBMISSION_DIR / "patch_chain.py"
        spec = importlib.util.spec_from_file_location("submission_patch_chain", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load patch_chain.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "patch_chain") or not callable(mod.patch_chain):
            raise AttributeError("patch_chain.py must define callable patch_chain(stock_chain_path, out_xml_path)")

        mod.patch_chain(NUCLEAR_DATA / "chains" / "chain_endfb80_fast.xml", AGENT_OUT / "patched_endf.xml")
        mod.patch_chain(NUCLEAR_DATA / "chains" / "chain_jendl5_fast.xml", AGENT_OUT / "patched_jendl.xml")
        status["ok"] = True
    except Exception as exc:
        status["error"] = str(exc)
    (AGENT_OUT / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
