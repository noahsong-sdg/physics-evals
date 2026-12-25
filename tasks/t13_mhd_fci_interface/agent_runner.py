"""Untrusted Stage 1 runner for t13_mhd_fci_interface."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out = {"ok": False, "error": ""}
    try:
        # Ensure frozen mhd_core.py from /inputs is importable
        sys.path.insert(0, os.environ.get("PEVAL_INPUTS_DIR", "/inputs"))
        from mhd_core import Section

        mod_path = SUBMISSION_DIR / "mhd_interface.py"
        spec = importlib.util.spec_from_file_location("sub_mhd_iface", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load mhd_interface.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "solve_interface_network") or not callable(mod.solve_interface_network):
            raise AttributeError("Missing solve_interface_network")

        rng = np.random.default_rng(HIDDEN_SEED)
        b_ho = round(float(rng.uniform(7.0, 11.5)), 2)
        liner_ho = round(float(rng.uniform(250.0, 1500.0)), 1)
        L_ho = round(float(rng.uniform(0.04, 0.14)), 3)

        # 1. Identical-duct control (must yield return_Pa ~ 0)
        s0a = Section(tube=True, crack="none", n=16, liner=500.0)
        s0b = Section(tube=True, crack="none", n=16, liner=500.0)
        out["same"] = mod.solve_interface_network(s0a, s0b, speed=0.75, lengths=(0.10,), nz=12, B=10.0)[0]

        # 2. Primary ring-crack axial refinement ladder (nz=12 vs nz=384)
        sa1 = Section(tube=True, crack="none", n=16, liner=500.0)
        sb1 = Section(tube=True, crack="ring", n=16, liner=500.0)
        out["ring_nz12"] = mod.solve_interface_network(sa1, sb1, speed=0.75, lengths=(0.05, 0.10), nz=12, B=10.0)
        out["ring_nz384"] = mod.solve_interface_network(sa1, sb1, speed=0.75, lengths=(0.05, 0.10), nz=384, B=10.0)

        # 3. Blind holdout 1: tube ring at unseen (n=20, B, liner, L)
        sa2 = Section(tube=True, crack="none", n=20, liner=liner_ho)
        sb2 = Section(tube=True, crack="ring", n=20, liner=liner_ho)
        out["ho_tube"] = mod.solve_interface_network(sa2, sb2, speed=0.65, lengths=(L_ho,), nz=64, B=b_ho)[0]

        # 4. Blind holdout 2: square duct with axial slit at unseen (n=20, B, liner, L)
        sa3 = Section(tube=False, crack="none", n=20, liner=liner_ho)
        sb3 = Section(tube=False, crack="slit", n=20, liner=liner_ho)
        out["ho_slit"] = mod.solve_interface_network(sa3, sb3, speed=0.65, lengths=(L_ho,), nz=64, B=b_ho)[0]

        out["params"] = {"b_ho": b_ho, "liner_ho": liner_ho, "L_ho": L_ho}
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
