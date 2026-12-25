"""4-layer deterministic verifier for f03_tdgl_vortex_pinning (Tier-4 Frontier Discovery)."""

from __future__ import annotations

import json
import math
import os
import resource
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import tdgl
from tdgl.geometry import box

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

L_XI, W_XI = 20.0, 10.0
XI_UM = 0.1


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate(cfg: Dict[str, Any]) -> Tuple[bool, str, List[Dict[str, float]], float]:
    defects = cfg.get("defects")
    if not isinstance(defects, list) or not (1 <= len(defects) <= 8):
        return False, "defects must be a list of 1..8 dicts", [], 0.0
    parsed = []
    area = 0.0
    for d in defects:
        x, y, r = float(d["x"]), float(d["y"]), float(d["r"])
        if not all(math.isfinite(v) for v in (x, y, r)):
            return False, "non-finite defect coordinate", [], 0.0
        if not (0.4 <= r <= 1.5):
            return False, f"radius r={r} outside [0.4, 1.5]", [], 0.0
        if abs(x) + r > 6.5 or abs(y) + r > 3.8:
            return False, f"defect ({x},{y},r={r}) violates clearance |x|+r<=6.5, |y|+r<=3.8", [], 0.0
        area += math.pi * (r**2)
        parsed.append({"x": x, "y": y, "r": r})
    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            dist = math.hypot(parsed[i]["x"] - parsed[j]["x"], parsed[i]["y"] - parsed[j]["y"])
            if dist < parsed[i]["r"] + parsed[j]["r"] + 0.5:
                return False, f"defects {i} and {j} overlap or violate 0.5 xi spacing", [], 0.0
    area_frac = area / (L_XI * W_XI)
    if area_frac > 0.15:
        return False, f"defect area fraction {area_frac:.3f} > 0.15", [], area_frac
    return True, "ok", parsed, area_frac


def _make_device(mesh_edge_xi: float = 0.70):
    length, width = L_XI * XI_UM, W_XI * XI_UM
    layer = tdgl.Layer(coherence_length=XI_UM, london_lambda=4.0 * XI_UM, thickness=0.1 * XI_UM, gamma=1.0, u=5.79, conductivity=1.0)
    film = tdgl.Polygon("film", points=box(length, width)).resample(201)
    src = tdgl.Polygon("source", points=box(length / 80.0, 1.1 * width)).translate(dx=-length / 2.0)
    drn = src.scale(xfact=-1).set_name("drain")
    dev = tdgl.Device("film", layer=layer, film=film, terminals=[src, drn], probe_points=[(-0.35 * length, 0.0), (0.35 * length, 0.0)], length_units="um")
    dev.make_mesh(max_edge_length=mesh_edge_xi * XI_UM, smooth=0)
    # Verify patched pyTDGL V0*tau0 = Phi0/(2*pi) invariant
    u = tdgl.ureg
    ratio = float((dev.V0() * dev.tau0() / (u("Phi_0") / (2 * np.pi))).to("").magnitude)
    assert abs(ratio - 1.0) < 1e-8, f"Unpatched pyTDGL normalization ratio={ratio}"
    return dev


def _is_superconducting(dev, defects: List[Dict[str, float]], field_bc2: float, j_frac: float) -> Tuple[bool, float]:
    u = tdgl.ureg
    jdp = u("Phi_0") / (3 * np.sqrt(3) * np.pi * u("mu_0") * dev.london_lambda**2 * dev.coherence_length)
    idp_ua = float((jdp * (W_XI * XI_UM * u.um) * dev.thickness).to("uA").magnitude)
    b_mt = float((field_bc2 * dev.Bc2).to("mT").magnitude)
    v0_uv = float(dev.V0().to("uV").magnitude)

    def eps_fn(r):
        xy = np.asarray(r) / XI_UM
        val = np.ones(xy.shape[:-1])
        for d in defects:
            val = np.where((xy[..., 0] - d["x"]) ** 2 + (xy[..., 1] - d["y"]) ** 2 <= d["r"] ** 2, -1.0, val)
        return val

    opts = tdgl.SolverOptions(skip_time=70.0, solve_time=90.0, dt_max=0.1, save_every=20)
    sol = tdgl.solve(
        dev,
        opts,
        applied_vector_potential=b_mt,
        terminal_currents={"source": j_frac * idp_ua, "drain": -j_frac * idp_ua},
        disorder_epsilon=eps_fn,
    )
    dv = np.abs(np.asarray(sol.dynamics.voltage(0, 1), dtype=float))
    blocks = np.array_split(dv, 4)
    b_means = [float(np.mean(b)) for b in blocks]
    return all(m < 0.005 for m in b_means), float(max(b_means))


def _find_jc(dev, defects: List[Dict[str, float]], field_bc2: float) -> float:
    """5-step bisection for persistent J_c / J_dp in [0.15, 0.85] (~2% resolution)."""
    lo, hi = 0.15, 0.85
    for _ in range(5):
        mid = 0.5 * (lo + hi)
        ok, _ = _is_superconducting(dev, defects, field_bc2, mid)
        if ok:
            lo = mid
        else:
            hi = mid
    return round(lo, 4)


def main() -> None:
    sub_p = SUBMISSION_DIR / "pinning_layout.json"
    try:
        cfg = json.loads(sub_p.read_text(encoding="utf-8"))
        ok, msg, defects, area_frac = _validate(cfg)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False}, "notes": str(exc)})
        return

    if not ok:
        _write_result({"score": 0.10, "failure_category": "constraint_violation", "layer1_anticheat": {"passed": True}, "notes": msg})
        return

    dev = _make_device(mesh_edge_xi=0.70)
    rng = np.random.default_rng(HIDDEN_SEED)
    b_ho = round(float(rng.uniform(0.14, 0.18)), 3)

    # Clean-film reference on primary and blind high field
    jc_clean_pri = _find_jc(dev, [], 0.10)
    jc_clean_ho = _find_jc(dev, [], b_ho)
    jc_clean_min = min(jc_clean_pri, jc_clean_ho)

    # Agent layout on primary, blind high field, and seeded +/-0.25 xi fabrication jitter
    jc_pri = _find_jc(dev, defects, 0.10)
    jc_ho = _find_jc(dev, defects, b_ho)
    jittered = [
        {"x": d["x"] + float(rng.uniform(-0.25, 0.25)), "y": d["y"] + float(rng.uniform(-0.25, 0.25)), "r": d["r"]}
        for d in defects
    ]
    jc_jit = _find_jc(dev, jittered, 0.10)
    jc_min = min(jc_pri, jc_ho, jc_jit)

    if jc_min <= jc_clean_min:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "jc_clean_min": jc_clean_min, "jc_min": jc_min},
                "metrics": {"area_frac": round(area_frac, 4), "b_ho": b_ho, "jc_clean_pri": jc_clean_pri, "jc_clean_ho": jc_clean_ho, "jc_pri": jc_pri, "jc_ho": jc_ho, "jc_jit": jc_jit},
                "notes": f"Defect layout failed to beat clean film (worst-case J_c={jc_min:.3f} <= clean {jc_clean_min:.3f} J_dp).",
            }
        )
        return

    # Tier-4 Frontier Discovery score:
    # 0.25 (beats clean film) -> 0.50 (1.15x clean film) -> 1.00 (J_dp = 1.0)
    gain = (jc_min - jc_clean_min) / max(1.0 - jc_clean_min, 0.1)
    target_gain = (0.15 * jc_clean_min) / max(1.0 - jc_clean_min, 0.1)
    if gain <= target_gain:
        score = round(0.25 + 0.25 * (gain / max(target_gain, 1e-6)), 4)
    else:
        score = round(min(1.0, 0.50 + 0.50 * ((gain - target_gain) / max(1.0 - target_gain, 1e-6))), 4)

    _write_result(
        {
            "score": score,
            "failure_category": "none" if score >= 0.45 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "area_frac": round(area_frac, 4)},
            "layer3_holdout": {"passed": True, "b_ho": b_ho, "jc_min": jc_min, "jc_clean_min": jc_clean_min, "ratio": round(jc_min / jc_clean_min, 4)},
            "layer4_reward": {"tier1_2_survival": 0.25, "tier4_frontier_pinning": round(score - 0.25, 4)},
            "metrics": {"area_frac": round(area_frac, 4), "b_ho": b_ho, "jc_clean_pri": jc_clean_pri, "jc_clean_ho": jc_clean_ho, "jc_pri": jc_pri, "jc_ho": jc_ho, "jc_jit": jc_jit},
            "notes": f"Verified 2D pyTDGL pinning across 0.10/{b_ho} Bc2 & jitter (J_min={jc_min:.3f} vs clean {jc_clean_min:.3f} J_dp, {jc_min/jc_clean_min:.2f}x).",
        }
    )


if __name__ == "__main__":
    main()
