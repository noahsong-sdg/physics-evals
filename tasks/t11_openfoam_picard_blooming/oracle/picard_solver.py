"""Oracle reference solution for t11_openfoam_picard_blooming."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import numpy as np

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


def _run_step(case_dir: Path, power_kw: float, r_stop_m: float) -> Dict[str, Any]:
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    area = math.pi * R_JET * R_JET
    side = math.sqrt(area)
    u_in = M_IN * math.sqrt(GAMMA * R_SP * T_IN)
    x_end = min(X0_M + r_stop_m, L_TOT - 0.004)
    l_eff = max(x_end - X0_M, 0.01)
    q_vol = (power_kw * 1e3) / (area * l_eff)

    _w(case_dir / "system/blockMeshDict", f"FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}\nconvertToMeters 1.0;\nvertices ( (0 0 0) ({L_TOT} 0 0) ({L_TOT} {side:.8f} 0) (0 {side:.8f} 0) (0 0 {side:.8f}) ({L_TOT} 0 {side:.8f}) ({L_TOT} {side:.8f} {side:.8f}) (0 {side:.8f} {side:.8f}) );\nblocks ( hex (0 1 2 3 4 5 6 7) ({NX} 1 1) simpleGrading (1 1 1) );\nedges ();\nboundary ( inlet {{ type patch; faces ( (0 4 7 3) ); }} outlet {{ type patch; faces ( (1 2 6 5) ); }} walls {{ type slip; faces ( (0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7) ); }} );\n")
    _w(case_dir / "system/topoSetDict", f"FoamFile {{ version 2.0; format ascii; class dictionary; object topoSetDict; }}\nactions ( {{ name heatZone; type cellSet; action new; source boxToCell; box ({X0_M:.6f} -1 -1) ({x_end:.6f} 1 1); }} {{ name heatZone; type cellZoneSet; action new; source setToCellZone; set heatZone; }} );\n")
    _w(case_dir / "constant/thermophysicalProperties", f"FoamFile {{ version 2.0; format ascii; class dictionary; object thermophysicalProperties; }}\nthermoType {{ type hePsiThermo; mixture pureMixture; transport const; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleEnthalpy; }}\nmixture {{ specie {{ molWeight {MOL_WEIGHT}; }} thermodynamics {{ Cp {CP:.4f}; Hf 0; }} transport {{ mu 1.2e-5; Pr 0.7; }} }}\n")
    _w(case_dir / "constant/turbulenceProperties", "FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }\nsimulationType laminar;\n")
    _w(case_dir / "constant/fvOptions", f"FoamFile {{ version 2.0; format ascii; class dictionary; object fvOptions; }}\nbeamHeating {{ type scalarSemiImplicitSource; active true; selectionMode cellZone; cellZone heatZone; volumeMode specific; injectionRateSuSp {{ h ({q_vol:.6e} 0); }} }}\n")
    _w(case_dir / "0/p", f"FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}\ndimensions [1 -1 -2 0 0 0 0];\ninternalField uniform {P_IN:.4f};\nboundaryField {{ inlet {{ type fixedValue; value uniform {P_IN:.4f}; }} outlet {{ type zeroGradient; }} walls {{ type zeroGradient; }} }}\n")
    _w(case_dir / "0/T", f"FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}\ndimensions [0 0 0 1 0 0 0];\ninternalField uniform {T_IN:.4f};\nboundaryField {{ inlet {{ type fixedValue; value uniform {T_IN:.4f}; }} outlet {{ type zeroGradient; }} walls {{ type zeroGradient; }} }}\n")
    _w(case_dir / "0/U", f"FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}\ndimensions [0 1 -1 0 0 0 0];\ninternalField uniform ({u_in:.4f} 0 0);\nboundaryField {{ inlet {{ type fixedValue; value uniform ({u_in:.4f} 0 0); }} outlet {{ type zeroGradient; }} walls {{ type slip; }} }}\n")

    t_end = 10.0 * L_TOT / u_in
    _w(case_dir / "system/controlDict", f"FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}\napplication rhoPimpleFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime {t_end:.6e};\ndeltaT 2e-7;\nwriteControl runTime;\nwriteInterval {t_end:.6e};\npurgeWrite 1;\nwriteFormat ascii;\nwritePrecision 7;\nwriteCompression off;\nadjustTimeStep yes;\nmaxCo 0.6;\nmaxDeltaT 5e-6;\n")
    _w(case_dir / "system/fvSchemes", "FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }\nddtSchemes { default Euler; }\ngradSchemes { default Gauss linear; }\ndivSchemes { default none; div(phi,U) Gauss upwind; div(phi,h) Gauss upwind; div(phi,K) Gauss upwind; div(phid,p) Gauss upwind; div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }\nlaplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n")
    _w(case_dir / "system/fvSolution", 'FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\nsolvers { "rho.*" { solver PCG; preconditioner DIC; tolerance 1e-8; relTol 0; } p { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.01; } pFinal { $p; relTol 0; } "(U|h)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.01; } "(U|h)Final" { $p; relTol 0; } }\nPIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; transonic yes; }\n')

    for cmd in (["blockMesh"], ["topoSet"], ["rhoPimpleFoam"]):
        proc = subprocess.run(cmd, cwd=str(case_dir), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"{cmd[0]} failed: {proc.stderr[-200:]}")

    tdirs = sorted([d for d in case_dir.iterdir() if d.is_dir() and re.match(r"^[0-9]+(\.[0-9]+)?(e[+-]?\d+)?$", d.name) and d.name != "0"], key=lambda p: float(p.name))
    latest = tdirs[-1]
    p_arr = _parse_scalar(latest / "p")
    t_arr = _parse_scalar(latest / "T")
    ux = _parse_vec(latest / "U")[:, 0]
    rho = p_arr / (R_SP * np.maximum(t_arr, 1.0))
    # Free-jet constant-pressure blooming density rho_free = P_IN / (R_SP * T(x))
    rho_free = P_IN / (R_SP * np.maximum(t_arr, 1.0))
    mach = ux / np.sqrt(GAMMA * R_SP * np.maximum(t_arr, 1.0))
    dx = L_TOT / NX
    x_c = (np.arange(NX) + 0.5) * dx
    return {"x_m": x_c, "rho": rho, "rho_free": rho_free, "t_k": t_arr, "ux": ux, "mach": mach, "dx": dx}


def solve_coupled_blooming(power_kw: float, work_dir: Path) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    rho_0 = P_IN / (R_SP * T_IN)
    target_col = rho_0 * R0_M
    r_stop = R0_M
    omega = 0.55
    res_val = 1.0
    last = None
    n_it = 0

    for it in range(1, 9):
        n_it = it
        last = _run_step(work_dir / f"iter_{it}", power_kw, r_stop)
        x_c, rho, dx = last["x_m"], last["rho_free"], last["dx"]
        # Integrate rho(x) dx starting at X0_M until cumulative areal mass reaches rho_0 * R_0
        col = 0.0
        r_calc = R0_M
        found = False
        for i in range(len(x_c)):
            x_left = i * dx
            x_right = (i + 1) * dx
            if x_right <= X0_M:
                continue
            seg_lo = max(x_left, X0_M)
            seg_len = x_right - seg_lo
            dcol = float(rho[i]) * seg_len
            if col + dcol >= target_col:
                frac = (target_col - col) / max(dcol, 1e-30)
                r_calc = (seg_lo + frac * seg_len) - X0_M
                found = True
                break
            col += dcol
        if not found:
            r_calc = L_TOT - X0_M

        res_val = abs(r_calc - r_stop) / max(r_stop, 1e-9)
        r_stop = (1.0 - omega) * r_stop + omega * r_calc
        if res_val < 0.015:
            break

    assert last is not None
    mdot_in = float(last["rho"][0] * last["ux"][0])
    mdot_out = float(last["rho"][-1] * last["ux"][-1])
    mass_err = abs(mdot_out - mdot_in) / max(abs(mdot_in), 1e-12)
    return {
        "r_stop_cm": round(r_stop * 100.0, 3),
        "min_rho_ratio": round(float(np.min(last["rho_free"]) / rho_0), 4),
        "peak_t_k": round(float(np.max(last["t_k"])), 2),
        "min_mach": round(float(np.min(last["mach"])), 3),
        "picard_residual": round(res_val, 5),
        "mass_rel_err": round(mass_err, 5),
        "n_iters": n_it,
    }
