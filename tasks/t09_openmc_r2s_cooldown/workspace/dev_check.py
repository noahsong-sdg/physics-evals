"""Fast local dev check for t09_openmc_r2s_cooldown."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from r2s_pipeline import run_r2s_comparison


def main() -> None:
    nd = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
    xs = nd / "endfb-viii.0-hdf5" / "cross_sections.xml"
    chain = nd / "chains" / "chain_endfb80_fast.xml"
    with tempfile.TemporaryDirectory() as tmp:
        res = run_r2s_comparison(xs, chain, Path(tmp), source_rate_n_s=1.0e14, seed=42)
        print("R2S dev_check:", res)


if __name__ == "__main__":
    main()
