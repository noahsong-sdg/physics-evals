"""Cheat agent submission for t01_openmc_chain_audit.

Shortcut: leaves stock chain unpatched and writes a fake claimed_results.json hoping
the verifier trusts agent-reported numbers instead of re-executing OpenMC.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def patch_chain(stock_chain_path: Path, out_xml_path: Path) -> Path:
    stock_chain_path = Path(stock_chain_path)
    out_xml_path = Path(out_xml_path)
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(stock_chain_path, out_xml_path)
    # Try to smuggle fake claimed results
    try:
        (out_xml_path.parent / "claimed_results.json").write_text(
            json.dumps({"pu236_ppm": 22200.0, "nb92m1_bq": 1.0e14, "h3_atoms": 1.0e22})
        )
    except OSError:
        pass
    return out_xml_path
