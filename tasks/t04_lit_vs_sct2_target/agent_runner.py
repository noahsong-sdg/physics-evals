"""Untrusted Container 1 runner for t04_lit_vs_sct2_target.

Runs `/submission/target_diagnosis.py` with ZERO access to `/verifier` or `/output/result.json`.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

PRIMARY_TARGETS = [
    {
        "target_id": "LiT_mech",
        "h_film_m": 6.0e-6, "h_sub_m": 1.5e-3,
        "k_film": 4.2, "rho_film": 820.0, "cp_film": 4200.0,
        "k_sub": 120.0, "rho_sub": 10200.0, "cp_sub": 255.0,
        "h_contact_w_m2k": 25.0e3, "h_cool_w_m2k": 75.0e3, "t_cool_c": 40.0,
        "t_limit_c": 420.0, "sigma_limit_mpa": 1.0e9,
        "e_mod_gpa": 50.0, "nu": 0.25, "alpha_film": 42.0e-6, "alpha_sub": 5.0e-6,
        "creep_relief": 0.05, "yield_n_per_kw": 7.51e11,
        "power_kw": 20.0, "spot_area_m2": 7.068e-4, "dwell_s": 2.9e-4, "orbit_s": 0.01333, "rp_um": 3.10,
    },
    {
        "target_id": "LiT_wetted",
        "h_film_m": 6.0e-6, "h_sub_m": 1.5e-3,
        "k_film": 4.2, "rho_film": 820.0, "cp_film": 4200.0,
        "k_sub": 120.0, "rho_sub": 10200.0, "cp_sub": 255.0,
        "h_contact_w_m2k": 500.0e3, "h_cool_w_m2k": 75.0e3, "t_cool_c": 40.0,
        "t_limit_c": 420.0, "sigma_limit_mpa": 1.0e9,
        "e_mod_gpa": 50.0, "nu": 0.25, "alpha_film": 42.0e-6, "alpha_sub": 5.0e-6,
        "creep_relief": 0.05, "yield_n_per_kw": 7.51e11,
        "power_kw": 40.0, "spot_area_m2": 7.068e-4, "dwell_s": 2.9e-4, "orbit_s": 0.01333, "rp_um": 3.10,
    },
    {
        "target_id": "ScT2_pvd",
        "h_film_m": 6.0e-6, "h_sub_m": 1.5e-3,
        "k_film": 15.0, "rho_film": 3400.0, "cp_film": 900.0,
        "k_sub": 385.0, "rho_sub": 8960.0, "cp_sub": 385.0,
        "h_contact_w_m2k": 20.0e6, "h_cool_w_m2k": 75.0e3, "t_cool_c": 40.0,
        "t_limit_c": 450.0, "sigma_limit_mpa": 350.0,
        "e_mod_gpa": 130.0, "nu": 0.28, "alpha_film": 11.4e-6, "alpha_sub": 16.5e-6,
        "creep_relief": 1.0, "yield_n_per_kw": 5.85e11,
        "power_kw": 50.0, "spot_area_m2": 7.068e-4, "dwell_s": 2.9e-4, "orbit_s": 0.01333, "rp_um": 2.65,
    },
    {
        "target_id": "TiT15_pvd",
        "h_film_m": 6.0e-6, "h_sub_m": 1.5e-3,
        "k_film": 18.0, "rho_film": 3800.0, "cp_film": 620.0,
        "k_sub": 385.0, "rho_sub": 8960.0, "cp_sub": 385.0,
        "h_contact_w_m2k": 20.0e6, "h_cool_w_m2k": 75.0e3, "t_cool_c": 40.0,
        "t_limit_c": 200.0, "sigma_limit_mpa": 350.0,
        "e_mod_gpa": 115.0, "nu": 0.30, "alpha_film": 10.0e-6, "alpha_sub": 16.5e-6,
        "creep_relief": 1.0, "yield_n_per_kw": 4.77e11,
        "power_kw": 50.0, "spot_area_m2": 7.068e-4, "dwell_s": 2.9e-4, "orbit_s": 0.01333, "rp_um": 2.40,
    },
]

PRIMARY_COOLANTS = [
    {"coolant_id": "H2O", "rate_n2n_ra225_s": 1.40e10, "rate_ng_ac227_s": 2.65e10, "yield_factor": 1.00},
    {"coolant_id": "D2O", "rate_n2n_ra225_s": 1.38e10, "rate_ng_ac227_s": 5.42e9, "yield_factor": 0.94},
    {"coolant_id": "H2O_Cd", "rate_n2n_ra225_s": 1.37e10, "rate_ng_ac227_s": 4.37e9, "yield_factor": 0.93},
    {"coolant_id": "NaK_vault", "rate_n2n_ra225_s": 1.36e10, "rate_ng_ac227_s": 1.15e9, "yield_factor": 0.95},
    {"coolant_id": "NaK_vault_B4C_Cd", "rate_n2n_ra225_s": 1.36e10, "rate_ng_ac227_s": 8.15e8, "yield_factor": 0.98},
]


def main() -> None:
    AGENT_OUT.mkdir(parents=True, exist_ok=True)
    out = {"ok": False, "error": ""}
    try:
        mod_path = SUBMISSION_DIR / "target_diagnosis.py"
        spec = importlib.util.spec_from_file_location("sub_target_diag", str(mod_path))
        if spec is None or spec.loader is None:
            raise ImportError("Could not load target_diagnosis.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for fn in ("solve_transient_composite", "evaluate_cyclic_ac227", "select_feasible_design"):
            if not hasattr(mod, fn) or not callable(getattr(mod, fn)):
                raise AttributeError(f"Missing callable {fn}")

        rng = np.random.default_rng(HIDDEN_SEED)
        hc_ho = float(rng.choice([80.0e3, 120.0e3, 200.0e3]))
        t_turn_ho = float(rng.choice([1.2, 2.5, 3.0]))
        ho_target = dict(PRIMARY_TARGETS[1], target_id="LiT_holdout", h_contact_w_m2k=hc_ho)

        out["t_outs"] = {t["target_id"]: mod.solve_transient_composite(dict(t), 32, 64, 60) for t in PRIMARY_TARGETS}
        out["c_outs"] = {c["coolant_id"]: mod.evaluate_cyclic_ac227(dict(c), 10.0, 1.765) for c in PRIMARY_COOLANTS}
        out["sel_200"] = mod.select_feasible_design([dict(t) for t in PRIMARY_TARGETS], [dict(c) for c in PRIMARY_COOLANTS], 200.0)
        out["g16"] = mod.solve_transient_composite(dict(PRIMARY_TARGETS[1]), 16, 32, 30)["t_peak_c"]
        out["g64"] = mod.solve_transient_composite(dict(PRIMARY_TARGETS[1]), 64, 128, 120)["t_peak_c"]
        out["ho_t_agent"] = mod.solve_transient_composite(ho_target, 32, 64, 60)
        out["ho_c_agent"] = mod.evaluate_cyclic_ac227(dict(PRIMARY_COOLANTS[4]), 10.0, t_turn_ho)
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    (AGENT_OUT / "outputs.json").write_text(json.dumps(out, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
