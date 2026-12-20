"""Fast local dev check for t10_openmc_weight_windows."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ww_bunker import design_weight_windows


def main() -> None:
    nd = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
    xs = nd / "jendl-5.0-hdf5" / "cross_sections.xml"
    with tempfile.TemporaryDirectory() as tmp:
        res = design_weight_windows(xs, Path(tmp), seed=42)
        print("WW dev_check:", res)


if __name__ == "__main__":
    main()
