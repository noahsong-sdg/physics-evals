"""Fast compile & run dev check for t12_ibsimu_electrode_cad."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "ecris_solver"
        out = Path(tmp) / "out.json"
        cflags = subprocess.check_output(["pkg-config", "--cflags", "ibsimu-1.0.6dev"], text=True).split()
        libs = subprocess.check_output(["pkg-config", "--libs", "ibsimu-1.0.6dev"], text=True).split()
        subprocess.run(["g++", "-O2", "-std=c++17", "ecris_solver.cpp", "-o", str(exe), *cflags, *libs], check=True)
        subprocess.run([str(exe), "30.0", "0.85", str(out)], check=True)
        print("IBSimu dev_check:", out.read_text(encoding="utf-8").strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
