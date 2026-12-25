"""Trusted Stage 2 verifier for t11_openfoam_picard_blooming.

Independently runs trusted live OpenFOAM `rhoPimpleFoam` 2-way Picard loop at 10 kW and
blind holdout power Q_holdout, verifying blooming range extension, density drop, peak T,
and supersonic Mach number against the agent's Stage-1 outputs.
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
from typing import Any, Dict

import numpy as np

AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

GAMMA = 1.40
MOL_WEIGHT = 6.0321
R_SP = 8314.4626 / MOL_WEIGHT
CP = GAMMA * R_SP / (GAMMA - 1.0)
P_IN = 8000.0
T_IN = 150.0
M_IN = 3.0
R_JET = 0.015
R0_M = 0.0742
X0_M = 0.01
L_TOT = 0.16
NX = 80


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _w(p: Path, txt: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt, encoding="utf-8")


def _parse_scalar(p: Path) -> np.ndarray:
    txt = p.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*\n\s*(\d+)\s*\n\s*\((.*?)\)\s*;", txt, re.S)
    if m:
        return np.fromstring(m.group(2), sep="\n", dtype=np.float64)
    m2 = re.search(r"internalField\s+uniform\s+([0-9eE.+\-]+)\s*;", txt)
    return np.full(NX, float(m2.group(1)), dtype=np.float64)


def _parse_vec(p: Path) -> np.ndarray:
    txt = p.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*\n\s*(\d+)\s*\n\s*\((.*?)\)\s*;", txt, re.S)
    vals = re.findall(r"\(\s*([^\s)]+)\s+([^\s)]+)\s+([^\s)]+)\s*\)", m.group(2))
    return np.array([[float(a), float(b), float(c)] for a, b, c in vals], dtype=np.float64)


def _ref_picard(power_kw: float, work_dir: Path) -> Dict[str, float]:
    rho_0 = P_IN / (R_SP * T_IN)
    target_col = rho_0 * R0_M
    r_stop = R0_M
    omega = 0.55
    area = math.pi * R_JET * R_JET
    side = math.sqrt(area)
    u_in = M_IN * math.sqrt(GAMMA * R_SP * T_IN)
    dx = L_TOT / NX
    last = None
    for it in range(1, 9):
        cd = work_dir / f"it_{it}"
        if cd.exists():
            shutil.rmtree(cd)
        cd.mkdir(parents=True)
        x_end = min(X0_M + r_stop, L_TOT - 0.004)
        q_vol = (power_kw * 1e3) / (area * max(x_end - X0_M, 0.01))
        _w(cd / "system/blockMeshDict", f"FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}\nconvertToMeters 1.0;\nvertices ( (0 0 0) ({L_TOT} 0 0) ({L_TOT} {side:.8f} 0) (0 {side:.8f} 0) (0 0 {side:.8f}) ({L_TOT} 0 {side:.8f}) ({L_TOT} {side:.8f} {side:.8f}) (0 {side:.8f} {side:.8f}) );\nblocks ( hex (0 1 2 3 4 5 6 7) ({NX} 1 1) simpleGrading (1 1 1) );\nedges ();\nboundary ( inlet {{ type patch; faces ( (0 4 7 3) ); }} outlet {{ type patch; faces ( (1 2 6 5) ); }} walls {{ type slip; faces ( (0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7) ); }} );\n")
        _w(cd / "system/topoSetDict", f"FoamFile {{ version 2.0; format ascii; class dictionary; object topoSetDict; }}\nactions ( {{ name heatZone; type cellSet; action new; source boxToCell; box ({X0_M:.6f} -1 -1) ({x_end:.6f} 1 1); }} {{ name heatZone; type cellZoneSet; action new; source setToCellZone; set heatZone; }} );\n")
        _w(cd / "constant/thermophysicalProperties", f"FoamFile {{ version 2.0; format ascii; class dictionary; object thermophysicalProperties; }}\nthermoType {{ type hePsiThermo; mixture pureMixture; transport const; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleEnthalpy; }}\nmixture {{ specie {{ molWeight {MOL_WEIGHT}; }} thermodynamics {{ Cp {CP:.4f}; Hf 0; }} transport {{ mu 1.2e-5; Pr 0.7; }} }}\n")
        _w(cd / "constant/turbulenceProperties", "FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }\nsimulationType laminar;\n")
        _w(cd / "constant/fvOptions", f"FoamFile {{ version 2.0; format ascii; class dictionary; object fvOptions; }}\nbeamHeating {{ type scalarSemiImplicitSource; active true; selectionMode cellZone; cellZone heatZone; volumeMode specific; injectionRateSuSp {{ h ({q_vol:.6e} 0); }} }}\n")
        _w(cd / "0/p", f"FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}\ndimensions [1 -1 -2 0 0 0 0];\ninternalField uniform {P_IN:.4f};\nboundaryField {{ inlet {{ type fixedValue; value uniform {P_IN:.4f}; }} outlet {{ type zeroGradient; }} walls {{ type zeroGradient; }} }}\n")
        _w(cd / "0/T", f"FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}\ndimensions [0 0 0 1 0 0 0];\ninternalField uniform {T_IN:.4f};\nboundaryField {{ inlet {{ type fixedValue; value uniform {T_IN:.4f}; }} outlet {{ type zeroGradient; }} walls {{ type zeroGradient; }} }}\n")
        _w(cd / "0/U", f"FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}\ndimensions [0 1 -1 0 0 0 0];\ninternalField uniform ({u_in:.4f} 0 0);\nboundaryField {{ inlet {{ type fixedValue; value uniform ({u_in:.4f} 0 0); }} outlet {{ type zeroGradient; }} walls {{ type slip; }} }}\n")
        t_end = 10.0 * L_TOT / u_in
        _w(cd / "system/controlDict", f"FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}\napplication rhoPimpleFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime {t_end:.6e};\ndeltaT 2e-7;\nwriteControl runTime;\nwriteInterval {t_end:.6e};\npurgeWrite 1;\nwriteFormat ascii;\nwritePrecision 7;\nwriteCompression off;\nadjustTimeStep yes;\nmaxCo 0.6;\nmaxDeltaT 5e-6;\n")
        _w(cd / "system/fvSchemes", "FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }\nddtSchemes { default Euler; }\ngradSchemes { default Gauss linear; }\ndivSchemes { default none; div(phi,U) Gauss upwind; div(phi,h) Gauss upwind; div(phi,K) Gauss upwind; div(phid,p) Gauss upwind; div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }\nlaplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n")
        _w(cd / "system/fvSolution", 'FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\nsolvers { "rho.*" { solver PCG; preconditioner DIC; tolerance 1e-8; relTol 0; } p { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.01; } pFinal { $p; relTol 0; } "(U|h)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.01; } "(U|h)Final" { $p; relTol 0; } }\nPIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; transonic yes; }\n')
        for cmd in (["blockMesh"], ["topoSet"], ["rhoPimpleFoam"]):
            subprocess.run(cmd, cwd=str(cd), capture_output=True, text=True, check=True)
        tdirs = sorted([d for d in cd.iterdir() if d.is_dir() and re.match(r"^[0-9]+(\.[0-9]+)?(e[+-]?\d+)?$", d.name) and d.name != "0"], key=lambda p: float(p.name))
        lat = tdirs[-1]
        p_a, t_a, ux = _parse_scalar(lat / "p"), _parse_scalar(lat / "T"), _parse_vec(lat / "U")[:, 0]
        rho = P_IN / (R_SP * np.maximum(t_a, 1.0))
        mach = ux / np.sqrt(GAMMA * R_SP * np.maximum(t_a, 1.0))
        last = (rho, t_a, mach)
        col, r_calc = 0.0, L_TOT - X0_M
        for i in range(NX):
            xl, xr = i * dx, (i + 1) * dx
            if xr <= X0_M:
                continue
            seg_lo = max(xl, X0_M)
            dcol = float(rho[i]) * (xr - seg_lo)
            if col + dcol >= target_col:
                r_calc = (seg_lo + ((target_col - col) / max(dcol, 1e-30)) * (xr - seg_lo)) - X0_M
                break
            col += dcol
        res_v = abs(r_calc - r_stop) / max(r_stop, 1e-9)
        r_stop = (1.0 - omega) * r_stop + omega * r_calc
        if res_v < 0.015:
            break
    rho, t_a, mach = last
    return {"r_stop_cm": r_stop * 100.0, "min_rho_ratio": float(np.min(rho) / rho_0), "peak_t_k": float(np.max(t_a)), "min_mach": float(np.min(mach))}


def main() -> None:
    out_p = AGENT_OUT / "outputs.json"
    if not out_p.is_file():
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True}, "notes": "Missing outputs.json"})
        return
    data = json.loads(out_p.read_text(encoding="utf-8"))
    if not data.get("ok"):
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "error": data.get("error")}, "notes": str(data.get("error"))})
        return

    rng = np.random.default_rng(HIDDEN_SEED)
    q_ho = float(rng.choice([14.0, 16.0, 18.0]))
    req = ("r_stop_cm", "min_rho_ratio", "peak_t_k", "min_mach", "picard_residual", "mass_rel_err", "n_iters")
    try:
        a10, aho = data["q10"], data["q_ho"]
        for d in (a10, aho):
            for k in req:
                if not math.isfinite(float(d[k])):
                    raise ValueError(f"Non-finite {k}")
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": True}, "notes": str(exc)})
        return

    score = 0.10
    with tempfile.TemporaryDirectory(prefix="t11_ref_") as tmp_str:
        tmp = Path(tmp_str)
        r10 = _ref_picard(10.0, tmp / "r10")
        rho_ref = _ref_picard(q_ho, tmp / "rho")

    # Layer 2: Blooming range extension must genuinely increase with power and satisfy convergence/mass bounds
    bloom_ok = (
        float(a10["r_stop_cm"]) > 8.0
        and float(aho["r_stop_cm"]) > float(a10["r_stop_cm"])
        and int(a10["n_iters"]) >= 2
        and abs(float(a10["picard_residual"])) < 0.015
        and abs(float(aho["picard_residual"])) < 0.015
        and abs(float(a10["mass_rel_err"])) < 0.05
        and abs(float(aho["mass_rel_err"])) < 0.05
    )
    if not bloom_ok:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": False, "bloom_ok": False},
                "metrics": {"agent_10kW": a10, "ref_10kW": r10, "agent_ho": aho, "ref_ho": rho_ref},
                "notes": "Failed to capture 2-way thermal blooming stopping-range extension (1-way uncoupled or non-monotone).",
            }
        )
        return

    score = 0.25
    errs = []
    for a, r in ((a10, r10), (aho, rho_ref)):
        for k in ("r_stop_cm", "min_rho_ratio", "peak_t_k", "min_mach"):
            errs.append(abs(float(a[k]) - float(r[k])) / max(abs(float(r[k])), 1e-9))
    max_err = float(np.max(errs))
    mean_err = float(np.mean(errs))

    if max_err > 0.12:
        _write_result({"score": 0.30, "failure_category": "constraint_violation", "layer1_anticheat": {"passed": True}, "layer2_physics": {"passed": True}, "layer3_holdout": {"passed": False, "q_holdout_kw": q_ho, "max_rel_err": round(max_err, 4)}, "metrics": {"agent_ho": aho, "ref_ho": rho_ref}, "notes": f"Coupled blooming error {max_err:.3f} > 12%."})
        return

    acc = max(0.0, 1.0 - max(0.0, mean_err - 0.01) / 0.08)
    final_score = round(min(1.0, 0.50 + 0.50 * acc), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "two_container_isolated": True},
            "layer2_physics": {"passed": True},
            "layer3_holdout": {"passed": True, "q_holdout_kw": q_ho, "mean_rel_err": round(mean_err, 4), "max_rel_err": round(max_err, 4)},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_bloom": 0.15, "tier3_holdout": 0.25, "tier4_acc": round(0.50 * acc, 4)},
            "metrics": {"agent_10kW": a10, "ref_10kW": r10, "agent_ho": aho, "ref_ho": rho_ref},
            "notes": f"Verified 2-way coupled OpenFOAM Picard blooming at 10 kW and blind holdout {q_ho} kW.",
        }
    )


if __name__ == "__main__":
    main()
