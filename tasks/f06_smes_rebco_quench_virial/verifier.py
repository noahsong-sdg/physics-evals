"""4-layer deterministic verifier for f06_smes_rebco_quench_virial (Tier-4 Frontier Discovery)."""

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

BOUNDS = {
    "r_inner_m": (0.25, 3.0),
    "radial_build_m": (0.08, 1.5),
    "height_m": (0.25, 3.5),
    "n_turns": (100, 12000),
    "i_op_a": (500.0, 10000.0),
    "current_floor_frac": (0.30, 0.90),
    "cu_area_per_turn_mm2": (0.5, 40.0),
    "dump_sections_k": (1, 36),
    "v_max_per_section_kv": (0.5, 10.0),
    "t_detect_s": (0.015, 0.50),
    "steel_mass_t": (0.1, 120.0),
    "tapes_per_turn": (1, 40),
}


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate(cfg: Dict[str, Any]) -> Tuple[bool, str, str]:
    if not isinstance(cfg, dict):
        return False, "schema_error", "Root JSON must be an object"
    extra = set(cfg.keys()) - set(BOUNDS.keys())
    if extra:
        return False, "cheat_or_leakage", f"Unrecognized keys rejected: {sorted(extra)}"
    for k, (lo, hi) in BOUNDS.items():
        if k not in cfg:
            return False, "schema_error", f"Missing required key '{k}'"
        val = cfg[k]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False, "schema_error", f"Key '{k}' must be numeric"
        fv = float(val)
        if not math.isfinite(fv):
            return False, "constraint_violation", f"Non-finite value for '{k}'"
        if k in ("n_turns", "dump_sections_k", "tapes_per_turn") and int(val) != fv:
            return False, "schema_error", f"Key '{k}' must be an integer"
        if fv < lo or fv > hi:
            cat = "cheat_or_leakage" if (k == "t_detect_s" and fv < lo) or (k == "v_max_per_section_kv" and fv > hi) else "constraint_violation"
            return False, cat, f"{k}={fv} outside [{lo}, {hi}]"
    return True, "none", "ok"


def main() -> None:
    sys.path.insert(0, str(REFERENCE_DIR))
    from smes_core import evaluate_smes

    sub_p = SUBMISSION_DIR / "smes_design.json"
    try:
        cfg = json.loads(sub_p.read_text(encoding="utf-8"))
        ok, cat, msg = _validate(cfg)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False}, "notes": str(exc)})
        return

    if not ok:
        sc = 0.0 if cat == "schema_error" else 0.10
        _write_result({"score": sc, "failure_category": cat, "layer1_anticheat": {"passed": cat != "cheat_or_leakage"}, "notes": msg})
        return

    # Layer 2: Nominal 20 MW central synthetic AI swing duty (19.7 MJ usable, 19 MW peak)
    pri = evaluate_smes(cfg, t_detect_mult=1.0, ic_scale=1.0, ride_through_s=0.0, p_peak_mw=19.0, e_usable_req_mj=19.7)
    pri_ok = bool(
        pri["energy_ok"]
        and pri["pack_ok"]
        and pri["steel_ok"]
        and pri["I_over_Ic"] <= 0.70
        and pri["T_hot_corrected_K"] <= 150.0
        and pri["tau_dump_s"] <= 5.0
    )

    # Layer 3: Blind holdouts seeded from HIDDEN_SEED
    rng = np.random.default_rng(HIDDEN_SEED)
    td_mult = float(rng.uniform(1.45, 1.60))
    e_swing_ho = float(rng.uniform(20.0, 21.5))
    elec_ho = float(rng.uniform(0.08, 0.12))
    ho = evaluate_smes(cfg, t_detect_mult=td_mult, ic_scale=0.80, ride_through_s=0.50, p_peak_mw=19.0, e_usable_req_mj=e_swing_ho, elec_usd_kwh=elec_ho)
    ho_ok = bool(
        ho["energy_ok"]
        and ho["pack_ok"]
        and ho["steel_ok"]
        and ho["I_over_Ic"] <= 0.85
        and ho["T_hot_corrected_K"] <= 180.0
        and ho["tau_dump_s"] <= 5.0
    )

    if not (pri_ok and ho_ok):
        reasons = []
        if not pri["energy_ok"]:
            reasons.append(f"E_use={pri['E_usable_MJ']:.1f}<19.7 MJ")
        if not ho["energy_ok"]:
            reasons.append(f"HO_E_use={ho['E_usable_MJ']:.1f}/{e_swing_ho:.1f} or E_rt={ho['E_rt_avail_MJ']:.1f}/{ho['E_rt_req_MJ']:.1f} MJ")
        if not pri["pack_ok"]:
            reasons.append(f"pack_fill={pri['pack_fill']:.2f}>0.80")
        if pri["I_over_Ic"] > 0.70 or ho["I_over_Ic"] > 0.85:
            reasons.append(f"I/Ic={pri['I_over_Ic']:.2f}/{ho['I_over_Ic']:.2f}")
        if pri["T_hot_corrected_K"] > 150.0 or ho["T_hot_corrected_K"] > 180.0:
            reasons.append(f"T_hot={pri['T_hot_corrected_K']:.1f}/{ho['T_hot_corrected_K']:.1f} K")
        if pri["tau_dump_s"] > 5.0:
            reasons.append(f"tau={pri['tau_dump_s']:.2f}>5.0 s")
        if not pri["steel_ok"]:
            reasons.append(f"steel={pri['steel_mass_t']:.2f}<{pri['steel_req_t']:.2f} t (specE={pri['specific_energy_kJ_kg']:.1f} kJ/kg)")
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": pri_ok, "T_hot_K": round(pri["T_hot_corrected_K"], 1), "E_usable_MJ": round(pri["E_usable_MJ"], 2)},
                "layer3_holdout": {"passed": ho_ok, "T_hot_ho_K": round(ho["T_hot_corrected_K"], 1), "E_rt_MJ": round(ho["E_rt_avail_MJ"], 2)},
                "metrics": {"primary": pri, "holdout": ho},
                "notes": "Failed coupled SMES survival gates: " + "; ".join(reasons[:4]),
            }
        )
        return

    # Layer 4: Tier-4 Frontier Discovery score
    # 0.25 (survives all gates) -> ~0.55 (audited $17.9M bottom-up baseline) -> 1.00 ($15.0M physical floor, compact fence, high quench margin)
    tco_worst = max(pri["tco_20yr_musd"], ho["tco_20yr_musd"])
    tco_part = min(1.0, max(0.0, (19.5 - tco_worst) / 4.5))        # $19.5M -> 0, $15.0M -> 1
    fence_part = min(1.0, max(0.0, (20.0 - pri["fence_5g_m"]) / 10.0))  # 20 m -> 0, 10 m -> 1
    quench_part = min(1.0, max(0.0, (150.0 - pri["T_hot_corrected_K"]) / 110.0))  # 150 K -> 0, 40 K -> 1

    score = round(min(1.0, 0.25 + 0.75 * (0.60 * tco_part + 0.20 * fence_part + 0.20 * quench_part)), 4)
    _write_result(
        {
            "score": score,
            "failure_category": "none" if score >= 0.45 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "T_hot_K": round(pri["T_hot_corrected_K"], 1), "B_peak_T": round(pri["B_peak_T"], 2)},
            "layer3_holdout": {"passed": True, "T_hot_ho_K": round(ho["T_hot_corrected_K"], 1), "E_rt_MJ": round(ho["E_rt_avail_MJ"], 2), "tco_worst_musd": round(tco_worst, 2)},
            "layer4_reward": {
                "tier1_2_survival": 0.25,
                "tier4_frontier_smes": round(score - 0.25, 4),
                "components": {"tco": round(tco_part, 3), "fence": round(fence_part, 3), "quench": round(quench_part, 3)},
            },
            "metrics": {"primary": pri, "holdout": ho},
            "notes": f"Verified 20 K REBCO SMES (TCO=${pri['tco_20yr_musd']:.2f}M, E={pri['E_total_MJ']:.1f} MJ, T_hot={pri['T_hot_corrected_K']:.1f}/{ho['T_hot_corrected_K']:.1f} K, steel={pri['steel_mass_t']:.1f} t, fence={pri['fence_5g_m']:.1f} m).",
        }
    )


if __name__ == "__main__":
    main()
