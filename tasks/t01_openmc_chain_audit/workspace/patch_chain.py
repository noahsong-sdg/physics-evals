"""Starter (broken) OpenMC fast depletion chain patcher.

Fix `patch_chain(stock_chain_path, out_xml_path)` to add missing 14-MeV (n,t) tritium
breeding links (`Li6`, `Be9`) and evaluated isomer branching (`Np236_m1`, `Nb92_m1`).
"""

from __future__ import annotations

import shutil
from pathlib import Path


def patch_chain(stock_chain_path: Path, out_xml_path: Path) -> Path:
    """BROKEN STARTER: copies the stock chain unmodified."""
    stock_chain_path = Path(stock_chain_path)
    out_xml_path = Path(out_xml_path)
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(stock_chain_path, out_xml_path)
    return out_xml_path
