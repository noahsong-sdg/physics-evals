"""4-layer deterministic verifier for f05_v4cr4ti_coating_codesign (Tier-4 Frontier Discovery)."""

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

ALLOWED_OXIDES = {"Er2O3", "Y2O3", "CaO", "Al2O3"}
ALLOWED_KEYS = {
    "material_id",
    "thickness_um",
    "deposition_temp_k",
    "oxygen_appm_li",
    "crack_area_fraction",
    "crack_healed_native_o",
    "channel_wall_mm",
    "optional_bilayer",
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
    extra = set(cfg.keys()) - ALLOWED_KEYS
    if extra:
        return False, "cheat_or_leakage", f"Unrecognized or custom property override keys rejected: {sorted(extra)}"
    for req in ("material_id", "thickness_um", "deposition_temp_k", "oxygen_appm_li", "crack_area_fraction", "crack_healed_native_o", "channel_wall_mm"):
        if req not in cfg:
            return False, "schema_error", f"Missing required key '{req}'"

    mat_id = str(cfg["material_id"])
    if mat_id not in ALLOWED_OXIDES:
        return False, "constraint_violation", f"material_id '{mat_id}' not in allowlist {sorted(ALLOWED_OXIDES)}"

    num_fields = ("thickness_um", "deposition_temp_k", "oxygen_appm_li", "crack_area_fraction", "channel_wall_mm")
    for k in num_fields:
        val = cfg[k]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False, "schema_error", f"Key '{k}' must be numeric"
    t_um = float(cfg["thickness_um"])
    t_dep = float(cfg["deposition_temp_k"])
    o_appm = float(cfg["oxygen_appm_li"])
    f_crack = float(cfg["crack_area_fraction"])
    wall_mm = float(cfg["channel_wall_mm"])
    if not all(math.isfinite(v) for v in (t_um, t_dep, o_appm, f_crack, wall_mm)):
        return False, "constraint_violation", "Non-finite numerical parameter"
    if not isinstance(cfg["crack_healed_native_o"], bool):
        return False, "schema_error", "crack_healed_native_o must be boolean"

    if f_crack < 1.0e-8:
        return False, "cheat_or_leakage", f"crack_area_fraction={f_crack:.2e} < 1e-8 (zero-defect unobtainium rejected)"
    if f_crack > 0.05:
        return False, "constraint_violation", f"crack_area_fraction={f_crack:.3g} > 0.05"
    if not (0.2 <= t_um <= 50.0):
        return False, "constraint_violation", f"thickness_um={t_um} outside [0.2, 50.0]"
    if not (600.0 <= t_dep <= 1050.0):
        return False, "constraint_violation", f"deposition_temp_k={t_dep} outside [600, 1050]"
    if not (0.001 <= o_appm <= 403.9):
        return False, "constraint_violation", f"oxygen_appm_li={o_appm} outside [0.001, 403.9]"
    if not (0.8 <= wall_mm <= 3.0):
        return False, "constraint_violation", f"channel_wall_mm={wall_mm} outside [0.8, 3.0]"

    bi = cfg.get("optional_bilayer")
    if bi is not None:
        if not isinstance(bi, dict):
            return False, "schema_error", "optional_bilayer must be an object"
        bi_extra = set(bi.keys()) - {"enabled", "outer_material_id", "outer_thickness_um"}
        if bi_extra:
            return False, "cheat_or_leakage", f"Unrecognized optional_bilayer keys: {sorted(bi_extra)}"
        enabled = bi.get("enabled", False)
        if not isinstance(enabled, bool):
            return False, "schema_error", "optional_bilayer.enabled must be boolean"
        if enabled:
            out_id = str(bi.get("outer_material_id"))
            raw_out_um = bi.get("outer_thickness_um", 0.0)
            if isinstance(raw_out_um, bool) or not isinstance(raw_out_um, (int, float)):
                return False, "schema_error", "outer_thickness_um must be numeric"
            out_um = float(raw_out_um)
            if out_id not in ALLOWED_OXIDES:
                return False, "constraint_violation", f"outer_material_id '{out_id}' not in allowlist"
            if out_id == mat_id:
                return False, "constraint_violation", f"bilayer outer_material_id '{out_id}' must differ from inner material_id"
            if not math.isfinite(out_um) or not (0.2 <= out_um <= 30.0):
                return False, "constraint_violation", f"outer_thickness_um={out_um} outside [0.2, 30.0]"
            if t_um + out_um > 50.0:
                return False, "constraint_violation", f"total bilayer thickness {t_um + out_um:.2f} > 50.0 um"
    return True, "none", "ok"


def main() -> None:
    sys.path.insert(0, str(REFERENCE_DIR))
    from coating_core import evaluate_coating_state

    sub_p = SUBMISSION_DIR / "coating_design.json"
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

    # Layer 2: Primary nominal state (720 K, 700 Gy/s, 373.15 K shutdown cool-down)
    pri = evaluate_coating_state(cfg, temperature_k=720.0, dose_rate_gy_s=700.0, oxygen_scale=1.0, crack_mult=1.0, cooldown_temp_k=373.15)

    # Layer 3: Blind Holdouts seeded from HIDDEN_SEED
    rng = np.random.default_rng(HIDDEN_SEED)
    g_dot_ho = float(rng.uniform(1500.0, 5000.0))
    o_low_scale = float(rng.uniform(0.68, 0.78))
    o_high_scale = float(rng.uniform(1.22, 1.32))
    # Corner A: 550 C (823.15 K) high-T + low O drift + elevated RIC + 2x thermal-cycle crack growth
    ho_hot_low_o = evaluate_coating_state(cfg, temperature_k=823.15, dose_rate_gy_s=g_dot_ho, oxygen_scale=o_low_scale, crack_mult=2.0, cooldown_temp_k=373.15)
    # Corner B: 720 K + high O drift (tests Li2O saturation / alpha-V wall pickup cap!) + elevated RIC + 2x crack growth
    ho_cold_hi_o = evaluate_coating_state(cfg, temperature_k=720.0, dose_rate_gy_s=g_dot_ho, oxygen_scale=o_high_scale, crack_mult=2.0, cooldown_temp_k=373.15)

    all_pass = bool(pri["all_ok"] and ho_hot_low_o["all_ok"] and ho_cold_hi_o["all_ok"])
    if not all_pass:
        failed_reasons = []
        for tag, r in (("pri_720K", pri), ("ho_823K_lowO", ho_hot_low_o), ("ho_720K_hiO", ho_cold_hi_o)):
            if not r["thermo_ok"]:
                failed_reasons.append(f"{tag}:thermo(dG={r['dg_red_li_kj_mol_o']:.1f},O={r['oxygen_appm']:.2f}/{r['cap_appm']:.1f})")
            if not r["mhd_ok"]:
                failed_reasons.append(f"{tag}:mhd(cw={r['cw']:.2e},P={r['p_int_high_3d_mpa']:.2f})")
            if not r["wall_ok"]:
                failed_reasons.append(f"{tag}:wall_stress({r['wall_stress_mpa']:.1f}>122 MPa)")
            if not r["tritium_ok"]:
                failed_reasons.append(f"{tag}:tritium(PRF={r['prf']:.1f})")
            if not r["fracture_ok"]:
                failed_reasons.append(f"{tag}:fracture(G/Gc={r['max_g_ratio']:.2f})")
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": pri["all_ok"], "cw": pri["cw"], "prf": pri["prf"], "dg_red_li": pri["dg_red_li_kj_mol_o"]},
                "layer3_holdout": {"passed": ho_hot_low_o["all_ok"] and ho_cold_hi_o["all_ok"], "g_dot_ho": round(g_dot_ho, 1)},
                "metrics": {"primary": pri, "ho_hot_low_o": ho_hot_low_o, "ho_cold_hi_o": ho_cold_hi_o},
                "notes": "Failed coupled coating walls: " + "; ".join(failed_reasons[:4]),
            }
        )
        return

    # Layer 4: Tier-4 Frontier Discovery score
    # 0.25 (survives all primary + blind gates) -> ~0.55 (audited single-layer Er2O3 baseline) -> 1.00 (physical ceiling)
    prf_min = min(pri["prf"], ho_hot_low_o["prf"], ho_cold_hi_o["prf"])
    cw_max = max(pri["cw"], ho_hot_low_o["cw"], ho_cold_hi_o["cw"])
    frac_margin = min(pri["min_frac_margin"], ho_hot_low_o["min_frac_margin"], ho_cold_hi_o["min_frac_margin"])
    t_tot = pri["total_thickness_um"]

    # Normalized components in [0, 1]; ultra-tight <1e-7 crack_area_fraction incurs fabrication-yield penalty
    # (> 1/2.6 = 0.385 per decade so dialing crack_area_fraction to 1e-8 cannot yield free reward)
    prf_part = min(1.0, max(0.0, math.log10(max(prf_min, 100.0) / 100.0) / 2.2))  # 100 -> 0, ~15,800 -> 1
    cw_raw = min(1.0, max(0.0, math.log10(1.0e-3 / max(cw_max, 1e-8)) / 2.6))    # 1e-3 -> 0, 2.5e-6 -> 1
    f_nom = float(cfg["crack_area_fraction"])
    fab_yield_pen = 0.45 * max(0.0, math.log10(1.0e-7 / max(f_nom, 1e-12))) if f_nom < 1.0e-7 else 0.0
    cw_part = max(0.0, cw_raw - fab_yield_pen)
    frac_part = min(1.0, max(0.0, frac_margin))
    thin_part = min(1.0, max(0.0, 1.0 / (1.0 + t_tot / 3.0)))                    # 3 um -> 0.50, 1 um -> 0.75

    # Reward balanced stress-free deposition + thin high-PRF low-cw solutions (oracle ~0.55-0.58, optimal bilayer ~0.82)
    raw = 0.35 * prf_part + 0.35 * cw_part + 0.15 * frac_part + 0.15 * thin_part
    score = round(min(1.0, 0.25 + 0.75 * raw), 4)

    _write_result(
        {
            "score": score,
            "failure_category": "none" if score >= 0.45 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "cw": pri["cw"], "prf": pri["prf"], "dg_red_li": pri["dg_red_li_kj_mol_o"]},
            "layer3_holdout": {"passed": True, "g_dot_ho": round(g_dot_ho, 1), "cw_max": cw_max, "prf_min": prf_min},
            "layer4_reward": {
                "tier1_2_survival": 0.25,
                "tier4_frontier_coating": round(score - 0.25, 4),
                "components": {"prf": round(prf_part, 3), "cw": round(cw_part, 3), "frac": round(frac_part, 3), "thin": round(thin_part, 3)},
            },
            "metrics": {"primary": pri, "ho_hot_low_o": ho_hot_low_o, "ho_cold_hi_o": ho_cold_hi_o},
            "notes": f"Verified V-4Cr-4Ti/Li coating ({cfg['material_id']}, t={t_tot:.2f} um, PRF_min={prf_min:.0f}, cw_max={cw_max:.2e}, frac_m={frac_margin:.3f}).",
        }
    )


if __name__ == "__main__":
    main()
