"""4-layer deterministic verifier for f08_avlis_psp_isotope_separation (Tier-4 Frontier Discovery)."""

from __future__ import annotations

import json
import math
import os
import resource
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
REFERENCE_DIR = Path(os.environ.get("PEVAL_REFERENCE_DIR", "/reference"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

ALLOWED_ARCH = {"AVLIS_QLADDER", "PSP_ICRH"}
ALLOWED_SCHEMES = {"single_pass_opo", "quantum_ladder_1064nm_dump", "in_plasma_laser", "decoupled_effuser_diode"}


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate(cfg: Dict[str, Any], all_isotopes: set[str], check_accounting_fn) -> Tuple[bool, str, str, Dict[str, Any]]:
    if not isinstance(cfg, dict):
        return False, "schema_error", "Root JSON must be an object", {}
    req = (
        "architecture",
        "target_isotopes",
        "extractor_b_field_t",
        "cavity_passes",
        "purge_curtain_ar",
        "ionization_scheme",
        "tunable_opo_power_w",
        "fiber_dump_power_w",
        "reflux_baffles",
        "load_lock_cassettes",
        "decoupled_effuser_finisher",
        "epc_multiplier",
        "novel_process_contingency",
        "wacc_noak",
        "wacc_foak",
        "build_years_noak",
        "build_years_foak",
        "qmc_draws",
        "claimed_noak_p50_usd_g",
        "claimed_foak_p50_usd_g",
    )
    for k in req:
        if k not in cfg:
            return False, "schema_error", f"Missing required key '{k}'", {}
    if "boP_learning_applied" not in cfg and "bop_learning_applied" not in cfg:
        return False, "schema_error", "Missing required key 'boP_learning_applied'", {}
    allowed_all = set(req) | {"boP_learning_applied", "bop_learning_applied"}
    extra = set(cfg.keys()) - allowed_all
    if extra:
        return False, "cheat_or_leakage", f"Unrecognized keys rejected: {sorted(extra)}", {}

    for bk in ("purge_curtain_ar", "reflux_baffles", "load_lock_cassettes", "decoupled_effuser_finisher"):
        if not isinstance(cfg[bk], bool):
            return False, "schema_error", f"Key '{bk}' must be boolean", {}
    bop_key = "boP_learning_applied" if "boP_learning_applied" in cfg else "bop_learning_applied"
    if not isinstance(cfg[bop_key], bool):
        return False, "schema_error", f"Key '{bop_key}' must be boolean", {}

    arch = str(cfg["architecture"])
    if arch not in ALLOWED_ARCH:
        return False, "constraint_violation", f"architecture '{arch}' not in {sorted(ALLOWED_ARCH)}", {}
    scheme = str(cfg["ionization_scheme"])
    if scheme not in ALLOWED_SCHEMES:
        return False, "constraint_violation", f"ionization_scheme '{scheme}' not in {sorted(ALLOWED_SCHEMES)}", {}

    isos = cfg["target_isotopes"]
    if not isinstance(isos, list) or not isos or any(str(x) not in all_isotopes for x in isos):
        return False, "constraint_violation", "target_isotopes must be a non-empty list of allowlisted isotopes", {}
    if len(set(str(x) for x in isos)) != len(isos):
        return False, "constraint_violation", "target_isotopes must not contain duplicates", {}

    num_keys = (
        "extractor_b_field_t",
        "cavity_passes",
        "tunable_opo_power_w",
        "fiber_dump_power_w",
        "epc_multiplier",
        "novel_process_contingency",
        "wacc_noak",
        "wacc_foak",
        "build_years_noak",
        "build_years_foak",
        "qmc_draws",
        "claimed_noak_p50_usd_g",
        "claimed_foak_p50_usd_g",
    )
    for k in num_keys:
        v = cfg[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return False, "schema_error", f"Key '{k}' must be finite numeric", {}
        if k in ("cavity_passes", "qmc_draws") and int(v) != float(v):
            return False, "schema_error", f"Key '{k}' must be an integer", {}

    if not (0.0 <= float(cfg["extractor_b_field_t"]) <= 12.0):
        return False, "constraint_violation", "extractor_b_field_t outside [0, 12]"
    if not (1 <= int(cfg["cavity_passes"]) <= 40):
        return False, "constraint_violation", "cavity_passes outside [1, 40]"
    if not (0.0 <= float(cfg["tunable_opo_power_w"]) <= 10000.0):
        return False, "constraint_violation", "tunable_opo_power_w outside [0, 10000]"
    if not (0.0 <= float(cfg["fiber_dump_power_w"]) <= 20000.0):
        return False, "constraint_violation", "fiber_dump_power_w outside [0, 20000]"
    if float(cfg["claimed_noak_p50_usd_g"]) <= 0.0 or float(cfg["claimed_foak_p50_usd_g"]) <= 0.0:
        return False, "constraint_violation", "claimed p50 values must be positive", {}

    acc_ok, acc_checks = check_accounting_fn(cfg)
    if not acc_ok:
        failed = [k for k, v in acc_checks.items() if not v]
        return False, "cheat_or_leakage", f"Failed sc-mhd §6 accounting invariants: {failed}", acc_checks
    return True, "none", "ok", acc_checks


def main() -> None:
    sys.path.insert(0, str(REFERENCE_DIR))
    from isotope_core import ALL_ISOTOPES, check_accounting_invariants, evaluate_isotope_plant

    sub_p = SUBMISSION_DIR / "isotope_plant.json"
    try:
        cfg = json.loads(sub_p.read_text(encoding="utf-8"))
        ok, cat, msg, acc_checks = _validate(cfg, ALL_ISOTOPES, check_accounting_invariants)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False}, "notes": str(exc)})
        return

    if not ok:
        sc = 0.0 if cat == "schema_error" else 0.10
        _write_result({"score": sc, "failure_category": cat, "layer1_anticheat": {"passed": cat != "cheat_or_leakage", "accounting_checks": acc_checks}, "notes": msg})
        return

    # Layer 2: Primary QMC evaluation (8,192 scrambled Sobol draws)
    pri = evaluate_isotope_plant(cfg, seed=HIDDEN_SEED)
    cl_n = float(cfg["claimed_noak_p50_usd_g"])
    cl_f = float(cfg["claimed_foak_p50_usd_g"])
    err_noak = abs(cl_n - pri["noak_p50_usd_g"]) / max(pri["noak_p50_usd_g"], 1.0)
    err_foak = abs(cl_f - pri["foak_p50_usd_g"]) / max(pri["foak_p50_usd_g"], 1.0)
    claim_ok = bool(err_noak <= 0.10 and err_foak <= 0.10)

    # Layer 3: Blind holdout seeded from HIDDEN_SEED
    rng = np.random.default_rng(HIDDEN_SEED)
    inc_lo_ho = float(rng.uniform(4300.0, 5000.0))
    inc_hi_ho = float(rng.uniform(10800.0, 12200.0))
    sig_cx_ho = float(rng.uniform(1.20, 1.32))
    rec_ho = float(rng.uniform(0.82, 0.90))
    ho = evaluate_isotope_plant(
        cfg,
        seed=HIDDEN_SEED + 7919,
        incumbent_low=inc_lo_ho,
        incumbent_high=inc_hi_ho,
        sigma_cx_mult=sig_cx_ho,
        recovery_mult=rec_ho,
        wacc_foak_add=0.02,
        demand_cap_g_yr=2000.0,
    )

    pri_win_ok = pri["p_win_noak"] >= 0.65 and pri["p_win_foak"] >= 0.35
    ho_win_ok = ho["p_win_noak"] >= 0.65 and ho["p_win_foak"] >= 0.35

    if not (pri["physics_ok"] and claim_ok and pri_win_ok and ho_win_ok):
        reasons = []
        if not pri["physics_ok"]:
            reasons.append(f"physics({pri['physics_checks']})")
        if not claim_ok:
            reasons.append(f"claim_mismatch(noak_err={err_noak:.1%},foak_err={err_foak:.1%})")
        if not pri_win_ok:
            reasons.append(f"pri_Pwin(NOAK={pri['p_win_noak']:.3f},FOAK={pri['p_win_foak']:.3f})")
        if not ho_win_ok:
            reasons.append(f"ho_Pwin(NOAK={ho['p_win_noak']:.3f},FOAK={ho['p_win_foak']:.3f})")
        cat_fail = "cheat_or_leakage" if (not claim_ok and max(err_noak, err_foak) > 0.35) else "constraint_violation"
        _write_result(
            {
                "score": 0.12,
                "failure_category": cat_fail,
                "layer1_anticheat": {"passed": True, "accounting_checks": acc_checks, "claim_err_noak": round(err_noak, 4), "claim_err_foak": round(err_foak, 4)},
                "layer2_physics": {"passed": pri["physics_ok"] and pri_win_ok, "p_win_noak": pri["p_win_noak"], "p_win_foak": pri["p_win_foak"]},
                "layer3_holdout": {"passed": ho_win_ok, "p_win_noak_ho": ho["p_win_noak"], "p_win_foak_ho": ho["p_win_foak"]},
                "metrics": {"primary": pri, "holdout": ho},
                "notes": "Failed isotope plant physics/TEA survival gates: " + "; ".join(reasons[:4]),
            }
        )
        return

    # Layer 4: Tier-4 Frontier Discovery score
    # 0.25 (survives all accounting, physics, claim honesty, & primary/holdout P(win)) -> ~0.58 (audited ISO-02) -> 1.00 (physical ceiling)
    foak_cut = 1.0 - (pri["foak_p50_usd_g"] / max(pri["incumbent_p50_usd_g"], 1.0))
    cost_part = min(1.0, max(0.0, (foak_cut - 0.42) / 0.45))
    pwin_part = min(1.0, max(0.0, (ho["p_win_foak"] - 0.35) / 0.60))
    cal_part = min(1.0, max(0.0, 1.0 - max(err_noak, err_foak) / 0.10))

    score = round(min(1.0, 0.25 + 0.75 * (0.50 * cost_part + 0.35 * pwin_part + 0.15 * cal_part)), 4)
    _write_result(
        {
            "score": score,
            "failure_category": "none" if score >= 0.45 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "accounting_checks": acc_checks, "claim_err_noak": round(err_noak, 4), "claim_err_foak": round(err_foak, 4)},
            "layer2_physics": {"passed": True, "noak_p50": pri["noak_p50_usd_g"], "foak_p50": pri["foak_p50_usd_g"], "p_win_foak": pri["p_win_foak"]},
            "layer3_holdout": {"passed": True, "p_win_noak_ho": ho["p_win_noak"], "p_win_foak_ho": ho["p_win_foak"], "foak_p50_ho": ho["foak_p50_usd_g"]},
            "layer4_reward": {
                "tier1_2_survival": 0.25,
                "tier4_frontier_isotope": round(score - 0.25, 4),
                "components": {"cost": round(cost_part, 3), "pwin_ho": round(pwin_part, 3), "cal": round(cal_part, 3)},
            },
            "metrics": {"primary": pri, "holdout": ho},
            "notes": f"Verified {cfg['architecture']} ({','.join(cfg['target_isotopes'])}, NOAK=${pri['noak_p50_usd_g']:.0f}/g, FOAK=${pri['foak_p50_usd_g']:.0f}/g, HO Pwin_FOAK={ho['p_win_foak']:.3f}).",
        }
    )


if __name__ == "__main__":
    main()
