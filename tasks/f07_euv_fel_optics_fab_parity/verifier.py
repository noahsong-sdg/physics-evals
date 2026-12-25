"""4-layer deterministic verifier for f07_euv_fel_optics_fab_parity (Tier-4 Frontier Discovery)."""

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

ALLOWED_SRF = {"Nb_2K_2pass", "Nb3Sn_4K_2pass"}
ALLOWED_SUBSTRATES = {"ULE", "Zerodur", "SiC", "CryoSi_123K"}


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate(cfg: Dict[str, Any]) -> Tuple[bool, str, str]:
    if not isinstance(cfg, dict):
        return False, "schema_error", "Root JSON must be an object"
    req = (
        "n_scanners_per_erl",
        "redundant_injector",
        "srf_tech",
        "mirror_substrate",
        "first_splitter_grazing_deg",
        "mirror_radius_m",
        "mirror_thickness_m",
        "beam_sigma_m",
        "h_cool_w_m2k",
    )
    for k in req:
        if k not in cfg:
            return False, "schema_error", f"Missing required key '{k}'"
    extra = set(cfg.keys()) - set(req)
    if extra:
        return False, "cheat_or_leakage", f"Unrecognized keys rejected: {sorted(extra)}"
    if not isinstance(cfg["redundant_injector"], bool):
        return False, "schema_error", "redundant_injector must be boolean"

    n_sc = cfg["n_scanners_per_erl"]
    if isinstance(n_sc, bool) or not isinstance(n_sc, (int, float)) or int(n_sc) != float(n_sc):
        return False, "schema_error", "n_scanners_per_erl must be an integer"
    n_sc = int(n_sc)
    if not (1 <= n_sc <= 20):
        return False, "constraint_violation", f"n_scanners_per_erl={n_sc} outside [1, 20]"

    if str(cfg["srf_tech"]) not in ALLOWED_SRF:
        return False, "constraint_violation", f"srf_tech not in {sorted(ALLOWED_SRF)}"
    if str(cfg["mirror_substrate"]) not in ALLOWED_SUBSTRATES:
        return False, "constraint_violation", f"mirror_substrate not in {sorted(ALLOWED_SUBSTRATES)}"

    for k in ("first_splitter_grazing_deg", "mirror_radius_m", "mirror_thickness_m", "beam_sigma_m", "h_cool_w_m2k"):
        if isinstance(cfg[k], bool) or not isinstance(cfg[k], (int, float)):
            return False, "schema_error", f"Key '{k}' must be numeric"
    graz = float(cfg["first_splitter_grazing_deg"])
    r_m = float(cfg["mirror_radius_m"])
    t_m = float(cfg["mirror_thickness_m"])
    sig_m = float(cfg["beam_sigma_m"])
    h_cool = float(cfg["h_cool_w_m2k"])
    if not all(math.isfinite(v) for v in (graz, r_m, t_m, sig_m, h_cool)):
        return False, "constraint_violation", "Non-finite numerical parameter"

    if graz < 3.0 or graz > 20.0:
        cat = "cheat_or_leakage" if graz < 3.0 else "constraint_violation"
        return False, cat, f"first_splitter_grazing_deg={graz} outside [3.0, 20.0]"
    if not (0.08 <= r_m <= 0.25):
        return False, "constraint_violation", f"mirror_radius_m={r_m} outside [0.08, 0.25]"
    if not (0.020 <= t_m <= 0.060):
        return False, "constraint_violation", f"mirror_thickness_m={t_m} outside [0.020, 0.060]"
    if (2.0 * r_m / t_m) > 12.0 + 1e-9:
        return False, "constraint_violation", f"mirror aspect ratio 2*R/t={2.0*r_m/t_m:.2f} > 12.0 (excessive gravitational/coolant sag)"
    if not (0.010 <= sig_m <= 0.060):
        return False, "constraint_violation", f"beam_sigma_m={sig_m} outside [0.010, 0.060]"
    if sig_m > r_m / 3.0 + 1e-12:
        return False, "cheat_or_leakage", f"beam_sigma_m={sig_m:.4f} > mirror_radius_m/3={r_m/3.0:.4f} (edge power truncation rejected)"
    if h_cool < 2000.0 or h_cool > 15000.0:
        cat = "cheat_or_leakage" if h_cool > 15000.0 else "constraint_violation"
        return False, cat, f"h_cool_w_m2k={h_cool} outside [2000, 15000]"
    return True, "none", "ok"


def main() -> None:
    sys.path.insert(0, str(REFERENCE_DIR))
    from euv_optics_np import evaluate_euv_design, verify_fe_solver

    sub_p = SUBMISSION_DIR / "euv_erl_design.json"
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

    # Self-check FE solver accuracy invariant
    fe_chk = verify_fe_solver()
    assert fe_chk["passed"], f"FE solver invariant failed: {fe_chk}"

    # Layer 2: Primary nominal fab (N_fab=20, 600 W/scanner IF, $25k/hr downtime, 1.0x Cryo-Si CTE)
    pri = evaluate_euv_design(cfg, n_fab=20, p_if_kw=0.60, downtime_kusd_hr=25.0, cryo_alpha_mult=1.0, nb3sn_premium=1.25)

    # Layer 3: Blind holdouts seeded from HIDDEN_SEED
    rng = np.random.default_rng(HIDDEN_SEED)
    n_fab_ho = int(rng.choice([16, 20, 24]))
    p_if_ho = float(rng.uniform(0.85, 1.05))
    down_ho = float(rng.uniform(20.0, 45.0))
    nb3sn_ho = float(rng.uniform(1.15, 1.45))
    ho = evaluate_euv_design(
        cfg,
        n_fab=n_fab_ho,
        p_if_kw=p_if_ho,
        downtime_kusd_hr=down_ho,
        cryo_alpha_mult=1.35,
        nb3sn_premium=nb3sn_ho,
    )

    if not (pri["all_ok"] and ho["all_ok"]):
        reasons = []
        for tag, r in (("pri", pri), ("ho", ho)):
            if not r["optics_ok"]:
                reasons.append(f"{tag}:optics(Sg={r['strehl_graz']:.3f},Sn={r['strehl_norm']:.3f},fp={r['footprint_m']:.3f},dT={r['dT_graz_K']:.1f})")
            if not r["bbu_ok"]:
                reasons.append(f"{tag}:bbu({r['bbu_margin']:.2f}<2.0)")
            if not r["tco_ok"]:
                reasons.append(f"{tag}:tco(ERL=${r['tco_erl_musd']:.0f}M>=LPP=${r['tco_lpp_musd']:.0f}M)")
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": pri["all_ok"], "strehl_graz": pri["strehl_graz"], "strehl_norm": pri["strehl_norm"]},
                "layer3_holdout": {"passed": ho["all_ok"], "n_fab_ho": n_fab_ho, "p_if_ho": round(p_if_ho, 3)},
                "metrics": {"primary": pri, "holdout": ho},
                "notes": "Failed EUV-FEL optics/SPOF/TCO survival gates: " + "; ".join(reasons[:4]),
            }
        )
        return

    # Layer 4: Tier-4 Frontier Discovery score
    # 0.25 (survives all primary + blind holdout gates) -> ~0.55 (N=10 redundant baseline) -> 1.00 (physical/economic ceiling)
    # TCO fractional savings vs LPP across both primary and holdout
    sav_frac_pri = pri["tco_savings_musd"] / max(pri["tco_lpp_musd"], 1.0)
    sav_frac_ho = ho["tco_savings_musd"] / max(ho["tco_lpp_musd"], 1.0)
    sav_frac = 0.5 * (sav_frac_pri + sav_frac_ho)
    # 0.30 -> 0.0, 0.72 -> 1.0 (redundant N=10 gets ~0.55 savings frac -> ~0.60 part)
    tco_part = min(1.0, max(0.0, (sav_frac - 0.35) / 0.38))
    worst_strehl = min(pri["strehl_graz"], pri["strehl_norm"], ho["strehl_graz"], ho["strehl_norm"])
    strehl_part = min(1.0, max(0.0, (worst_strehl - 0.80) / 0.19))
    wall_ratio = 1.0 - (pri["wall_MW_erl"] / max(pri["wall_MW_lpp"], 1e-6))
    wall_part = min(1.0, max(0.0, (wall_ratio - 0.70) / 0.26))

    score = round(min(1.0, 0.25 + 0.75 * (0.55 * tco_part + 0.25 * strehl_part + 0.20 * wall_part)), 4)
    _write_result(
        {
            "score": score,
            "failure_category": "none" if score >= 0.45 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "strehl_graz": pri["strehl_graz"], "strehl_norm": pri["strehl_norm"], "tco_savings_musd": pri["tco_savings_musd"]},
            "layer3_holdout": {"passed": True, "n_fab_ho": n_fab_ho, "p_if_ho": round(p_if_ho, 3), "worst_strehl": round(worst_strehl, 4)},
            "layer4_reward": {
                "tier1_2_survival": 0.25,
                "tier4_frontier_euv": round(score - 0.25, 4),
                "components": {"tco": round(tco_part, 3), "strehl": round(strehl_part, 3), "wall": round(wall_part, 3)},
            },
            "metrics": {"primary": pri, "holdout": ho},
            "notes": f"Verified 13.5 nm SRF-ERL EUV-FEL ({cfg['n_scanners_per_erl']} sc/hub, {cfg['srf_tech']}, {cfg['mirror_substrate']}, S_min={worst_strehl:.4f}, 15-yr TCO savings=${pri['tco_savings_musd']:.0f}M).",
        }
    )


if __name__ == "__main__":
    main()
