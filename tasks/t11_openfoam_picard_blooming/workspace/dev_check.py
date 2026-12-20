"""Fast local dev check for t11_openfoam_picard_blooming."""

from __future__ import annotations

import tempfile
from pathlib import Path

from picard_solver import solve_coupled_blooming


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        res = solve_coupled_blooming(10.0, Path(tmp))
        print("10 kW blooming dev_check:", res)


if __name__ == "__main__":
    main()
