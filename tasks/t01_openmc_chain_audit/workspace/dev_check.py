"""Fast (<15s) local dev check for t01_openmc_chain_audit."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import openmc.deplete as dep
from patch_chain import patch_chain


def main() -> None:
    nd = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
    stock = nd / "chains" / "chain_endfb80_fast.xml"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "patched.xml"
        patch_chain(stock, out)
        c = dep.Chain.from_xml(str(out))
        for nuc, rtype in [("Li6", "(n,t)"), ("Be9", "(n,t)"), ("Np237", "(n,2n)"), ("Nb93", "(n,2n)"), ("Mo92", "(n,p)")]:
            rxns = [(r.target, round(r.branching_ratio, 4), r.Q) for r in c[nuc].reactions if r.type == rtype]
            print(f"{nuc} {rtype}: {rxns}")


if __name__ == "__main__":
    main()
