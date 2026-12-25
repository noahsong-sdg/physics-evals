"""Fast local dev check for t18_fng_iter_positron_ce."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from fng_r2s import extract_positron_yield, run_fng_r2s_curve


def main() -> int:
    rec = json.loads(Path("endf_mf8_457.json").read_text(encoding="utf-8"))
    for nuc in ("Cr51", "Fe55", "Co58", "Cu64"):
        print(f"Positron yield {nuc:4s}: {extract_positron_yield(nuc, rec):.4f}")
    nd = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
    with tempfile.TemporaryDirectory(prefix="t18_dev_") as td:
        curve = run_fng_r2s_curve(
            nd / "endfb-viii.0-hdf5" / "cross_sections.xml",
            nd / "chains" / "chain_endfb80_fast.xml",
            Path("endf_mf8_457.json"),
            Path(td),
            seed=12345,
        )
    print("ENDF/B-VIII.0 cooldown curve [mSv/hr]:", curve)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
