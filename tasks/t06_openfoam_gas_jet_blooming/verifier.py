"""4-layer deterministic verifier for t06_openfoam_gas_jet_blooming.

Executes inside locked `beam-fusion-cfd:latest` with real OpenFOAM `rhoPimpleFoam`.
Layer 1: Reads ONLY `/submission/gas_jet_design.json`, builds & runs fresh OpenFOAM `rhoPimpleFoam` case.
Layer 2: Mass conservation (< 2%), energy conservation (< 5% of Q_beam), supersonic unchoked flow (`M_min >= 1.35`),
         `T_max < 1000 K`, `Q/Q_choke <= 0.55`, and tritium mass flow cap `mdot <= 100 g/s`.
Layer 3: Blind holdout power surge (`+15%..+25%` drawn from HIDDEN_SEED) in live `rhoPimpleFoam` (`M_min >= 1.15`).
Layer 4: Tiered dense reward [0.0, 1.0] with Pareto score rewarding low tritium mass flow rate `mdot`.
"""

from __future__ import annotations

import json
import math
import os
import re
import resource
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

GAMMA = 1.40
MOL_WEIGHT = 6.0321  # g/mol for T2
R_SP = 8314.4626 / MOL_WEIGHT  # 1378.37 J/(kg*K)
CP = GAMMA * R_SP / (GAMMA - 1.0)  # 4824.3 J/(kg*K)
Q_BEAM_KW = 55.0
L_HEAT = 0.06  # m
L_TOT = 0.12   # m


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _parse_scalar_field(path: Path) -> np.ndarray:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*\n\s*(\d+)\s*\n\s*\((.*?)\)\s*;", txt, re.S)
    if m:
        return np.fromstring(m.group(2), sep="\n", dtype=np.float64)
    m2 = re.search(r"internalField\s+uniform\s+([0-9eE.+\-]+)\s*;", txt)
    if m2:
        return np.array([float(m2.group(1))], dtype=np.float64)
    raise RuntimeError(f"Could not parse scalar field: {path}")


def _parse_vector_field(path: Path) -> np.ndarray:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*\n\s*(\d+)\s*\n\s*\((.*?)\)\s*;", txt, re.S)
    if not m:
        raise RuntimeError(f"Could not parse vector field: {path}")
    vals = re.findall(r"\(\s*([^\s)]+)\s+([^\s)]+)\s+([^\s)]+)\s*\)", m.group(2))
    return np.array([[float(a), float(b), float(c)] for a, b, c in vals], dtype=np.float64)


def _validate_cfg(cfg: Dict[str, Any]) -> Tuple[bool, str]:
    bounds = {
        "p_static_kpa": (4.0, 20.0),
        "mach_in": (2.0, 4.5),
        "t_static_k": (100.0, 220.0),
        "r_jet_mm": (10.0, 20.0),
    }
    for k, (lo, hi) in bounds.items():
        if k not in cfg:
            return False, f"Missing key {k}"
        val = float(cfg[k])
        if not (lo <= val <= hi):
            return False, f"{k}={val} outside [{lo}, {hi}]"
    return True, "ok"


def _analytic_rayleigh(cfg: Dict[str, Any], q_kw: float) -> Dict[str, float]:
    p_pa = float(cfg["p_static_kpa"]) * 1e3
    m_in = float(cfg["mach_in"])
    t_in = float(cfg["t_static_k"])
    r_m = float(cfg["r_jet_mm"]) * 1e-3
    rho = p_pa / (R_SP * t_in)
    a = math.sqrt(GAMMA * R_SP * t_in)
    u = m_in * a
    area = math.pi * r_m * r_m
    mdot = rho * u * area
    t0_in = t_in * (1.0 + 0.5 * (GAMMA - 1.0) * m_in**2)
    # Exact 1D Rayleigh stagnation temperature ratio T0/T0* = 2*(g+1)*M^2*(1+0.5*(g-1)*M^2) / (1+g*M^2)^2 (< 1)
    t0_over_t0star = (2.0 * (GAMMA + 1.0) * m_in**2 * (1.0 + 0.5 * (GAMMA - 1.0) * m_in**2)) / ((1.0 + GAMMA * m_in**2) ** 2)
    t0_star = t0_in / t0_over_t0star
    q_choke_kw = mdot * CP * max(t0_star - t0_in, 0.0) * 1e-3
    return {
        "rho_in": rho,
        "u_in": u,
        "area_m2": area,
        "mdot_kg_s": mdot,
        "mdot_g_s": mdot * 1e3,
        "t0_in": t0_in,
        "q_choke_kw": q_choke_kw,
        "q_over_q_choke": q_kw / max(q_choke_kw, 1e-9),
    }


def _run_rho_pimple_foam(case_dir: Path, cfg: Dict[str, Any], q_kw: float) -> Dict[str, Any]:
    """Run live OpenFOAM `rhoPimpleFoam` 1D-equivalent supersonic heated duct with volumetric beam heating."""
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    an = _analytic_rayleigh(cfg, q_kw)
    p_pa = float(cfg["p_static_kpa"]) * 1e3
    t_in = float(cfg["t_static_k"])
    u_in = an["u_in"]
    # Cross-section side s = sqrt(pi)*r_jet so rectangular 1-cell-thick duct has exact jet area!
    side = math.sqrt(an["area_m2"])
    nx = 60

    _write_text(
        case_dir / "system" / "blockMeshDict",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
convertToMeters 1.0;
vertices (
    (0 0 0) ({L_TOT} 0 0) ({L_TOT} {side:.8f} 0) (0 {side:.8f} 0)
    (0 0 {side:.8f}) ({L_TOT} 0 {side:.8f}) ({L_TOT} {side:.8f} {side:.8f}) (0 {side:.8f} {side:.8f})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} 1 1) simpleGrading (1 1 1) );
edges ();
boundary (
    inlet  {{ type patch; faces ( (0 4 7 3) ); }}
    outlet {{ type patch; faces ( (1 2 6 5) ); }}
    walls  {{ type slip;  faces ( (0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7) ); }}
);
""",
    )

    _write_text(
        case_dir / "system" / "topoSetDict",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object topoSetDict; }}
actions (
    {{
        name heatZone;
        type cellSet;
        action new;
        source boxToCell;
        box (0.02 -1 -1) ({0.02 + L_HEAT:.6f} 1 1);
    }}
    {{
        name heatZone;
        type cellZoneSet;
        action new;
        source setToCellZone;
        set heatZone;
    }}
);
""",
    )

    _write_text(
        case_dir / "constant" / "thermophysicalProperties",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object thermophysicalProperties; }}
thermoType {{
    type hePsiThermo;
    mixture pureMixture;
    transport const;
    thermo hConst;
    equationOfState perfectGas;
    specie specie;
    energy sensibleEnthalpy;
}}
mixture {{
    specie {{ molWeight {MOL_WEIGHT}; }}
    thermodynamics {{ Cp {CP:.4f}; Hf 0; }}
    transport {{ mu 1.2e-5; Pr 0.7; }}
}}
""",
    )
    _write_text(
        case_dir / "constant" / "turbulenceProperties",
        """FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType laminar;
""",
    )

    # Volumetric heating q_vol [W/m^3] = Q_beam [W] / (area * L_heat)
    vol_heat = an["area_m2"] * L_HEAT
    q_vol = (q_kw * 1e3) / vol_heat
    _write_text(
        case_dir / "constant" / "fvOptions",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object fvOptions; }}
beamHeating
{{
    type            scalarSemiImplicitSource;
    active          true;
    selectionMode   cellZone;
    cellZone        heatZone;
    volumeMode      specific;
    injectionRateSuSp
    {{
        h           ({q_vol:.6e} 0);
    }}
}}
""",
    )

    _write_text(
        case_dir / "0" / "p",
        f"""FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}
dimensions [1 -1 -2 0 0 0 0];
internalField uniform {p_pa:.4f};
boundaryField {{
    inlet  {{ type fixedValue; value uniform {p_pa:.4f}; }}
    outlet {{ type zeroGradient; }}
    walls  {{ type zeroGradient; }}
}}
""",
    )
    _write_text(
        case_dir / "0" / "T",
        f"""FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions [0 0 0 1 0 0 0];
internalField uniform {t_in:.4f};
boundaryField {{
    inlet  {{ type fixedValue; value uniform {t_in:.4f}; }}
    outlet {{ type zeroGradient; }}
    walls  {{ type zeroGradient; }}
}}
""",
    )
    _write_text(
        case_dir / "0" / "U",
        f"""FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform ({u_in:.4f} 0 0);
boundaryField {{
    inlet  {{ type fixedValue; value uniform ({u_in:.4f} 0 0); }}
    outlet {{ type zeroGradient; }}
    walls  {{ type slip; }}
}}
""",
    )

    # Residence time L_TOT / u_in ~ 5e-5 s -> run 12 residence times to steady state
    t_end = max(12.0 * L_TOT / u_in, 4.0e-4)
    _write_text(
        case_dir / "system" / "controlDict",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application rhoPimpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {t_end:.6e};
deltaT 2e-7;
writeControl runTime;
writeInterval {t_end:.6e};
purgeWrite 1;
writeFormat ascii;
writePrecision 7;
writeCompression off;
adjustTimeStep yes;
maxCo 0.6;
maxDeltaT 5e-6;
""",
    )
    _write_text(
        case_dir / "system" / "fvSchemes",
        """FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes {
    default none;
    div(phi,U) Gauss upwind;
    div(phi,h) Gauss upwind;
    div(phi,K) Gauss upwind;
    div(phid,p) Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""",
    )
    _write_text(
        case_dir / "system" / "fvSolution",
        """FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers {
    "rho.*" { solver PCG; preconditioner DIC; tolerance 1e-8; relTol 0; }
    p { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.01; }
    pFinal { $p; relTol 0; }
    "(U|h)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.01; }
    "(U|h)Final" { $p; relTol 0; }
}
PIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; transonic yes; }
""",
    )

    for cmd in (["blockMesh"], ["topoSet"], ["rhoPimpleFoam"]):
        proc = subprocess.run(cmd, cwd=str(case_dir), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return {"converged": False, "error": f"{cmd[0]} rc={proc.returncode}: {proc.stderr[-250:]}"}

    tdirs = sorted(
        [d for d in case_dir.iterdir() if d.is_dir() and re.match(r"^[0-9]+(\.[0-9]+)?(e[+-]?\d+)?$", d.name) and d.name != "0"],
        key=lambda p: float(p.name),
    )
    if not tdirs:
        return {"converged": False, "error": "No output time directory"}
    latest = tdirs[-1]
    p_arr = _parse_scalar_field(latest / "p")
    t_arr = _parse_scalar_field(latest / "T")
    u_vec = _parse_vector_field(latest / "U")
    ux = u_vec[:, 0]

    rho_arr = p_arr / (R_SP * np.maximum(t_arr, 1.0))
    a_arr = np.sqrt(GAMMA * R_SP * np.maximum(t_arr, 1.0))
    m_arr = ux / np.maximum(a_arr, 1e-9)

    mdot_in = float(rho_arr[0] * ux[0] * an["area_m2"])
    mdot_out = float(rho_arr[-1] * ux[-1] * an["area_m2"])
    mass_err = abs(mdot_out - mdot_in) / max(abs(mdot_in), 1e-12)

    h0_in = CP * float(t_arr[0]) + 0.5 * float(ux[0]) ** 2
    h0_out = CP * float(t_arr[-1]) + 0.5 * float(ux[-1]) ** 2
    dh_kw = (mdot_out * h0_out - mdot_in * h0_in) * 1e-3
    energy_err = abs(dh_kw - q_kw) / max(q_kw, 1e-9)

    return {
        "converged": True,
        "m_min": float(np.min(m_arr)),
        "m_out": float(m_arr[-1]),
        "t_max_k": float(np.max(t_arr)),
        "mdot_g_s": mdot_in * 1e3,
        "mass_rel_err": mass_err,
        "energy_rel_err": energy_err,
        "q_choke_kw": an["q_choke_kw"],
        "q_over_q_choke": an["q_over_q_choke"],
    }


def main() -> None:
    try:
        cfg = json.loads((SUBMISSION_DIR / "gas_jet_design.json").read_text(encoding="utf-8"))
        ok, msg = _validate_cfg(cfg)
        if not ok:
            raise ValueError(msg)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "error": str(exc)}, "notes": str(exc)})
        return

    score = 0.10
    rng = np.random.default_rng(HIDDEN_SEED)
    surge = float(rng.choice([1.15, 1.20, 1.25]))
    q_surge = Q_BEAM_KW * surge

    with tempfile.TemporaryDirectory(prefix="t06_of_") as tmp_str:
        tmp = Path(tmp_str)
        pri = _run_rho_pimple_foam(tmp / "primary", cfg, Q_BEAM_KW)
        if not pri.get("converged"):
            _write_result(
                {
                    "score": 0.12,
                    "failure_category": "constraint_violation",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": False, "error": pri.get("error")},
                    "notes": f"OpenFOAM rhoPimpleFoam diverged (likely thermally choked): {pri.get('error')}",
                }
            )
            return

        cons_ok = pri["mass_rel_err"] < 0.02 and pri["energy_rel_err"] < 0.05
        if not cons_ok:
            _write_result(
                {
                    "score": 0.15,
                    "failure_category": "physics_conservation_fail",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": False, "mass_rel_err": pri["mass_rel_err"], "energy_rel_err": pri["energy_rel_err"]},
                    "metrics": {"primary": pri},
                    "notes": "OpenFOAM mass/energy conservation exceeded threshold.",
                }
            )
            return

        score = 0.25

        # Layer 3: Blind power surge holdout
        ho = _run_rho_pimple_foam(tmp / "surge", cfg, q_surge)
        ho_ok = bool(ho.get("converged")) and float(ho.get("m_min", 0.0)) >= 1.15 and float(ho.get("t_max_k", 1e9)) < 1200.0

        hard_ok = (
            pri["m_min"] >= 1.35
            and pri["q_over_q_choke"] <= 0.55
            and pri["t_max_k"] < 1000.0
            and pri["mdot_g_s"] <= 100.0
            and ho_ok
        )
        if not hard_ok:
            severe = pri["m_min"] < 1.0 or pri["q_over_q_choke"] > 0.95 or pri["mdot_g_s"] > 200.0
            _write_result(
                {
                    "score": 0.12 if severe else 0.32,
                    "failure_category": "constraint_violation",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": True, "mass_rel_err": round(pri["mass_rel_err"], 5)},
                    "layer3_holdout": {"passed": ho_ok, "surge_factor": surge, "surge_m_min": round(float(ho.get("m_min", 0.0)), 3)},
                    "metrics": {"primary": pri, "surge": ho},
                    "notes": f"Constraint fail: M_min={pri['m_min']:.2f}, Q/Q_choke={pri['q_over_q_choke']:.2f}, mdot={pri['mdot_g_s']:.1f} g/s, surge_ok={ho_ok}.",
                }
            )
            return

        # Tier 3 (0.50) + Tier 4 Pareto score rewarding low tritium mass flow rate mdot (<= 60 g/s saturates!)
        mdot_bonus = min(1.0, max(0.0, (100.0 - pri["mdot_g_s"]) / (100.0 - 60.0)))
        mach_bonus = min(1.0, max(0.0, (pri["m_min"] - 1.35) / 0.55))
        pareto = 0.50 * (0.70 * mdot_bonus + 0.30 * mach_bonus)
        final_score = round(min(1.0, 0.50 + pareto), 4)
        _write_result(
            {
                "score": final_score,
                "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": True, "mass_rel_err": round(pri["mass_rel_err"], 5), "energy_rel_err": round(pri["energy_rel_err"], 5)},
                "layer3_holdout": {"passed": True, "surge_factor": surge, "surge_m_min": round(ho["m_min"], 3)},
                "layer4_reward": {"tier1_schema": 0.10, "tier2_cfd": 0.15, "tier3_constraints": 0.25, "tier4_pareto": round(pareto, 4)},
                "metrics": {"primary": pri, "surge": ho},
                "notes": f"Verified via live OpenFOAM rhoPimpleFoam at 55 kW and blind {surge:.2f}x power surge.",
            }
        )


if __name__ == "__main__":
    main()
