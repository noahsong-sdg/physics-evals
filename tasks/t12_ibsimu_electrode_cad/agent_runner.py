"""Untrusted Stage 1 runner for t12_ibsimu_electrode_cad: compiles & runs /submission/ecris_solver.cpp."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out = {"ok": False, "error": ""}
    try:
        src = SUBMISSION_DIR / "ecris_solver.cpp"
        if not src.is_file():
            raise FileNotFoundError("Missing ecris_solver.cpp")
        shutil.copy2(src, AGENT_OUT / "source_copy.cpp")

        cflags = subprocess.check_output(["pkg-config", "--cflags", "ibsimu-1.0.6dev"], text=True).split()
        libs = subprocess.check_output(["pkg-config", "--libs", "ibsimu-1.0.6dev"], text=True).split()
        rng = np.random.default_rng(HIDDEN_SEED)
        i_ho = float(rng.choice([24.0, 35.0, 42.0]))

        with tempfile.TemporaryDirectory(prefix="t12_build_") as tmp_str:
            tmp = Path(tmp_str)
            exe = tmp / "ecris_solver"
            cp = subprocess.run(["g++", "-O2", "-std=c++17", str(src), "-o", str(exe), *cflags, *libs], capture_output=True, text=True, check=False)
            if cp.returncode != 0:
                raise RuntimeError(f"g++ compile error: {cp.stderr[-400:]}")

            for key, i_ma, f_n in [("p30_85", 30.0, 0.85), ("p30_00", 30.0, 0.0), ("p_ho_50", i_ho, 0.50)]:
                oj = tmp / f"{key}.json"
                rp = subprocess.run([str(exe), str(i_ma), str(f_n), str(oj)], capture_output=True, text=True, check=False)
                if rp.returncode != 0 or not oj.is_file():
                    raise RuntimeError(f"ecris_solver failed on {key} (rc={rp.returncode})")
                out[key] = json.loads(oj.read_text(encoding="utf-8"))
        out["i_holdout_ma"] = i_ho
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
