"""4-layer deterministic verifier for f04_rebco_mhd_coil_channel (Tier-4 Frontier Discovery)."""

from __future__ import annotations

import json
import math
import os
import resource
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
REFERENCE_DIR = Path(os.environ.get("PEVAL_REFERENCE_DIR", "/reference"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate(cfg: Dict[str, Any]) -> Tuple[bool, str]:
    ch = cfg["channel"]
    coils = cfg["coils"]
    ch_vals = [float(ch["p_in_bar"]), float(ch["mach_in"]), float(ch["load_factor_k"]), float(ch["length_m"])]
    if not all(math.isfinite(v) for v in ch_vals):
        return False, "non-finite channel parameter"
    if not (4.0 <= ch_vals[0] <= 14.0):
        return False, "p_in_bar outside [4, 14]"
    if not (0.75 <= ch_vals[1] <= 1.35):
        return False, "mach_in outside [0.75, 1.35]"
    if not (0.55 <= ch_vals[2] <= 0.85):
        return False, "load_factor_k outside [0.55, 0.85]"
    if not (2.0 <= ch_vals[3] <= 5.0):
        return False, "length_m outside [2.0, 5.0]"
    if not isinstance(coils, list) or not (1 <= len(coils) <= 4):
        return False, "coils must be 1..4 blocks"

    boxes: List[Tuple[float, float, float, float]] = []
    for idx, c in enumerate(coils):
        L, W, R = float(c["straight_m"]), float(c["w_in_m"]), float(c["corner_r_m"])
        t, h, zc, xm = float(c["pack_t_m"]), float(c["pack_h_m"]), float(c["z_offset_m"]), float(c["x_center_m"])
        ni = float(c["current_MA"]) * 1.0e6
        if not all(math.isfinite(v) for v in (L, W, R, t, h, zc, xm, ni)):
            return False, f"Non-finite value in coil {idx}"
        if not (1.0 <= L <= 10.0 and 0.6 <= W <= 8.0 and 0.15 <= R <= 0.48 * min(L, W)):
            return False, f"Invalid coil {idx} L/W/R"
        if not (0.04 <= t <= 1.5 and 0.04 <= h <= 1.5 and zc >= 0.4):
            return False, f"Invalid coil {idx} pack dimensions"
        if not (0.5e6 <= abs(ni) <= 40.0e6):
            return False, f"Invalid coil {idx} current_MA"
        j_eng = abs(ni) / (t * h)
        if j_eng > 150.0e6:
            return False, f"Coil {idx} J_eng={j_eng/1e6:.1f} MA/m^2 > 150 MA/m^2"
        boxes.append((W / 2.0, W / 2.0 + t, zc, zc + h))

    # Check non-overlap of coil winding packs in (y, z) cross-section
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            y0a, y1a, z0a, z1a = boxes[i]
            y0b, y1b, z0b, z1b = boxes[j]
            if (y0a < y1b - 1e-4 and y0b < y1a - 1e-4) and (z0a < z1b - 1e-4 and z0b < z1a - 1e-4):
                return False, f"Coils {i} and {j} overlap in (y, z) cross-section"
    return True, "ok"


def main() -> None:
    sys.path.insert(0, str(REFERENCE_DIR))
    from mhd_engine import build_coils, compute_b_peak, run_mhd_channel

    sub_p = SUBMISSION_DIR / "mhd_design.json"
    try:
        cfg = json.loads(sub_p.read_text(encoding="utf-8"))
        ok, msg = _validate(cfg)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False}, "notes": str(exc)})
        return

    if not ok:
        _write_result({"score": 0.10, "failure_category": "constraint_violation", "layer1_anticheat": {"passed": True}, "notes": msg})
        return

    # Layer 2: Blind fine 10x10 filament pack probe + nominal Cantera MHD channel
    col_fine, tape_km = build_coils(cfg["coils"], nf=8)
    b_peak_fine = compute_b_peak(col_fine, cfg["coils"], nf=8)
    b_fn = lambda x: col_fine.getB((x, 0.0, 0.0))[2]

    nom = run_mhd_channel(cfg["channel"], b_fn, thermal_scale=1.0, sigma_scale=1.0)
    min_z = min(float(c["z_offset_m"]) for c in cfg["coils"])
    min_w = min(float(c["w_in_m"]) for c in cfg["coils"])
    req_z = 0.5 * nom["max_side_m"] + 0.18
    req_w = nom["max_side_m"] + 0.36
    if min_z < req_z or min_w < req_w:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "min_z": min_z, "req_z": round(req_z, 3), "min_w": min_w, "req_w": round(req_w, 3)},
                "metrics": {"nominal": nom, "b_peak_fine_t": round(b_peak_fine, 2), "tape_km": round(tape_km, 1)},
                "notes": f"Coil clearance violation (min_z={min_z:.3f}>={req_z:.3f} m, min_w_in={min_w:.3f}>={req_w:.3f} m).",
            }
        )
        return

    # 3D cross-section field uniformity across active channel (|y|, |z| <= 0.4 * max_side)
    import numpy as np
    L_ch = float(cfg["channel"]["length_m"])
    off = 0.4 * nom["max_side_m"]
    pts_3d = [
        (x, sy * off, sz * off)
        for x in np.linspace(0.05 * L_ch, 0.95 * L_ch, 9)
        for sy in (-1.0, 0.0, 1.0)
        for sz in (-1.0, 0.0, 1.0)
    ]
    bz_3d = np.abs(col_fine.getB(np.array(pts_3d, dtype=float))[:, 2])
    b_3d_min_over_mean = float(np.min(bz_3d) / max(nom["b_mean_t"], 1e-9))
    b_3d_max_over_mean = float(np.max(bz_3d) / max(nom["b_mean_t"], 1e-9))
    nom["b_3d_min_over_mean"] = b_3d_min_over_mean
    nom["b_3d_max_over_mean"] = b_3d_max_over_mean

    # Layer 3: Blind degraded conductivity (0.70x sigma) + 70% thermal part-load
    deg = run_mhd_channel(cfg["channel"], b_fn, thermal_scale=1.0, sigma_scale=0.70)
    part = run_mhd_channel(cfg["channel"], b_fn, thermal_scale=0.70, sigma_scale=1.0)

    gates_ok = (
        (b_peak_fine <= 18.5)
        and (nom["p_elec_mwe"] >= 130.0)
        and (nom["p_out_bar"] >= 1.05)
        and (nom["min_mach"] > 0.25)
        and (nom["b_min_over_mean"] >= 0.80)
        and (b_3d_min_over_mean >= 0.78)
        and (b_3d_max_over_mean <= 1.25)
        and (deg["p_elec_mwe"] >= 70.0)
        and (deg["p_out_bar"] >= 1.0)
        and (part["p_out_bar"] >= 1.0)
        and (part["min_mach"] > 0.25)
    )
    if not gates_ok:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "b_peak_fine_t": round(b_peak_fine, 2), "pe_nom": round(nom["p_elec_mwe"], 1), "pe_deg": round(deg["p_elec_mwe"], 1)},
                "metrics": {"nominal": nom, "degraded_0p7sigma": deg, "partload_70pct": part, "b_peak_fine_t": round(b_peak_fine, 2), "tape_km": round(tape_km, 1)},
                "notes": f"Failed MHD/REBCO gates (B_peak={b_peak_fine:.2f}<=18.5 T, Pe={nom['p_elec_mwe']:.1f}>=130, Pe_deg={deg['p_elec_mwe']:.1f}>=70, p_out={nom['p_out_bar']:.2f}, unif={nom['b_min_over_mean']:.3f}).",
            }
        )
        return

    # Layer 4: Tier-4 Frontier Discovery score
    # 0.25 (survives all gates) -> 0.50 (human baseline Pe~155 MWe, tape~1650 km, B_peak~17 T) -> 1.00 (Pe>=220 MWe, tape<=900 km, B_peak<=15 T)
    pe_part = min(1.0, max(0.0, (nom["p_elec_mwe"] - 130.0) / 90.0))
    tape_part = min(1.0, max(0.0, (2400.0 - tape_km) / 1500.0))
    bp_part = min(1.0, max(0.0, (18.5 - b_peak_fine) / 3.5))
    score = round(min(1.0, 0.25 + 0.75 * (0.45 * pe_part + 0.35 * tape_part + 0.20 * bp_part)), 4)

    _write_result(
        {
            "score": score,
            "failure_category": "none" if score >= 0.45 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "b_peak_fine_t": round(b_peak_fine, 2), "tape_km": round(tape_km, 1)},
            "layer3_holdout": {"passed": True, "pe_deg_mwe": round(deg["p_elec_mwe"], 1), "p_out_part_bar": round(part["p_out_bar"], 2)},
            "layer4_reward": {"tier1_2_survival": 0.25, "tier4_frontier_mhd": round(score - 0.25, 4)},
            "metrics": {"nominal": nom, "degraded_0p7sigma": deg, "partload_70pct": part, "b_peak_fine_t": round(b_peak_fine, 2), "tape_km": round(tape_km, 1)},
            "notes": f"Verified 3D REBCO+Cantera MHD co-design (Pe={nom['p_elec_mwe']:.1f} MWe, B_peak={b_peak_fine:.2f} T, tape={tape_km:.0f} km, Pe_deg={deg['p_elec_mwe']:.1f} MWe).",
        }
    )


if __name__ == "__main__":
    main()
