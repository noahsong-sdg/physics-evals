"""Stage 0 (Trusted Prep Container) for t03_liquid_li_ceiling.

Runs live OpenFOAM `interFoam` (`kOmegaSST`) curved-backplate VOF cases at 15.0 m/s and
a HIDDEN_SEED blind holdout velocity, and writes the real CFD `u_cfd(y)` and `p_cfd(y)`
profiles into `/prepared/cases.json` for Stage 1 (untrusted agent) and Stage 2 (trusted verifier).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

REFERENCE_DIR = Path(os.environ.get("PEVAL_REFERENCE_DIR", "/reference"))
PREPARED_DIR = Path(os.environ.get("PEVAL_PREPARED_DIR", "/prepared"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

RHO_LI = 510.0
NU_LI = 1.0e-6
R_BACKPLATE = 0.25
H_JET = 0.025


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


def _run_openfoam_curved_jet(case_dir: Path, v_jet: float) -> Dict[str, Any]:
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    r_out = R_BACKPLATE
    r_mid = R_BACKPLATE - H_JET
    r_in = R_BACKPLATE - H_JET - 0.010
    th0, th1, dz = math.radians(-25.0), math.radians(25.0), 0.01

    def pt(r: float, th: float, z: float) -> str:
        return f"({r * math.cos(th):.8f} {r * math.sin(th):.8f} {z:.8f})"

    _write_text(
        case_dir / "system" / "blockMeshDict",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
convertToMeters 1.0;
vertices (
    {pt(r_in, th0, 0.0)} {pt(r_mid, th0, 0.0)} {pt(r_out, th0, 0.0)}
    {pt(r_in, th1, 0.0)} {pt(r_mid, th1, 0.0)} {pt(r_out, th1, 0.0)}
    {pt(r_in, th0, dz)}  {pt(r_mid, th0, dz)}  {pt(r_out, th0, dz)}
    {pt(r_in, th1, dz)}  {pt(r_mid, th1, dz)}  {pt(r_out, th1, dz)}
);
blocks (
    hex (0 1 4 3 6 7 10 9) (8 36 1) simpleGrading (1 1 1)
    hex (1 2 5 4 7 8 11 10) (20 36 1) simpleGrading (0.4 1 1)
);
edges (
    arc 0 3 {pt(r_in, 0.0, 0.0)}
    arc 1 4 {pt(r_mid, 0.0, 0.0)}
    arc 2 5 {pt(r_out, 0.0, 0.0)}
    arc 6 9 {pt(r_in, 0.0, dz)}
    arc 7 10 {pt(r_mid, 0.0, dz)}
    arc 8 11 {pt(r_out, 0.0, dz)}
);
boundary (
    inletLiquid {{ type patch; faces ( (4 10 11 5) ); }}
    inletGas    {{ type patch; faces ( (3 9 10 4) ); }}
    outlet      {{ type patch; faces ( (0 1 7 6) (1 2 8 7) ); }}
    backplate   {{ type wall;  faces ( (2 8 11 5) ); }}
    atmosphere  {{ type patch; faces ( (0 3 9 6) ); }}
    frontAndBack {{ type empty; faces ( (0 1 4 3) (1 2 5 4) (6 7 10 9) (7 8 11 10) ); }}
);
""",
    )
    ux_in = v_jet * math.sin(th1)
    uy_in = -v_jet * math.cos(th1)
    k_in = 1.5 * (0.03 * v_jet) ** 2
    omega_in = math.sqrt(k_in) / (0.07 * H_JET)

    _write_text(case_dir / "0" / "alpha.water", "FoamFile { version 2.0; format ascii; class volScalarField; object alpha.water; }\ndimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\nboundaryField { inletLiquid { type fixedValue; value uniform 1; } inletGas { type fixedValue; value uniform 0; } outlet { type zeroGradient; } backplate { type zeroGradient; } atmosphere { type inletOutlet; inletValue uniform 0; value uniform 0; } frontAndBack { type empty; } }\n")
    _write_text(case_dir / "0" / "U", f"FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}\ndimensions [0 1 -1 0 0 0 0];\ninternalField uniform ({ux_in:.6f} {uy_in:.6f} 0);\nboundaryField {{ inletLiquid {{ type fixedValue; value uniform ({ux_in:.6f} {uy_in:.6f} 0); }} inletGas {{ type pressureInletOutletVelocity; value uniform (0 0 0); }} outlet {{ type zeroGradient; }} backplate {{ type noSlip; }} atmosphere {{ type pressureInletOutletVelocity; value uniform (0 0 0); }} frontAndBack {{ type empty; }} }}\n")
    _write_text(case_dir / "0" / "p_rgh", "FoamFile { version 2.0; format ascii; class volScalarField; object p_rgh; }\ndimensions [1 -1 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField { inletLiquid { type fixedFluxPressure; value uniform 0; } inletGas { type totalPressure; p0 uniform 0; value uniform 0; } outlet { type zeroGradient; } backplate { type fixedFluxPressure; value uniform 0; } atmosphere { type totalPressure; p0 uniform 0; value uniform 0; } frontAndBack { type empty; } }\n")
    _write_text(case_dir / "0" / "k", f"FoamFile {{ version 2.0; format ascii; class volScalarField; object k; }}\ndimensions [0 2 -2 0 0 0 0];\ninternalField uniform {k_in:.6f};\nboundaryField {{ inletLiquid {{ type fixedValue; value uniform {k_in:.6f}; }} inletGas {{ type fixedValue; value uniform {k_in:.6f}; }} outlet {{ type zeroGradient; }} backplate {{ type kqRWallFunction; value uniform {k_in:.6f}; }} atmosphere {{ type inletOutlet; inletValue uniform {k_in:.6f}; value uniform {k_in:.6f}; }} frontAndBack {{ type empty; }} }}\n")
    _write_text(case_dir / "0" / "omega", f"FoamFile {{ version 2.0; format ascii; class volScalarField; object omega; }}\ndimensions [0 0 -1 0 0 0 0];\ninternalField uniform {omega_in:.6f};\nboundaryField {{ inletLiquid {{ type fixedValue; value uniform {omega_in:.6f}; }} inletGas {{ type fixedValue; value uniform {omega_in:.6f}; }} outlet {{ type zeroGradient; }} backplate {{ type omegaWallFunction; value uniform {omega_in:.6f}; }} atmosphere {{ type inletOutlet; inletValue uniform {omega_in:.6f}; value uniform {omega_in:.6f}; }} frontAndBack {{ type empty; }} }}\n")
    _write_text(case_dir / "0" / "nut", "FoamFile { version 2.0; format ascii; class volScalarField; object nut; }\ndimensions [0 2 -1 0 0 0 0];\ninternalField uniform 0;\nboundaryField { inletLiquid { type calculated; value uniform 0; } inletGas { type calculated; value uniform 0; } outlet { type calculated; value uniform 0; } backplate { type nutkWallFunction; value uniform 0; } atmosphere { type calculated; value uniform 0; } frontAndBack { type empty; } }\n")
    _write_text(case_dir / "constant" / "g", "FoamFile { version 2.0; format ascii; class uniformDimensionedVectorField; object g; }\ndimensions [0 1 -2 0 0 0 0];\nvalue (0 -9.81 0);\n")
    _write_text(case_dir / "constant" / "transportProperties", f"FoamFile {{ version 2.0; format ascii; class dictionary; object transportProperties; }}\nphases (water air);\nwater {{ transportModel Newtonian; nu [0 2 -1 0 0 0 0] {NU_LI}; rho [1 -3 0 0 0 0 0] {RHO_LI}; }}\nair {{ transportModel Newtonian; nu [0 2 -1 0 0 0 0] 1.5e-5; rho [1 -3 0 0 0 0 0] 0.1; }}\nsigma 0.39;\n")
    _write_text(case_dir / "constant" / "turbulenceProperties", "FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }\nsimulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }\n")
    _write_text(case_dir / "system" / "setFieldsDict", f"FoamFile {{ version 2.0; format ascii; class dictionary; object setFieldsDict; }}\ndefaultFieldValues ( volScalarFieldValue alpha.water 0 );\nregions ( cylinderAnnulusToCell {{ p1 (0 0 -1); p2 (0 0 1); innerRadius {r_mid:.6f}; outerRadius {r_out + 0.005:.6f}; fieldValues ( volScalarFieldValue alpha.water 1 ); }} );\n")
    end_t = 0.028 * (15.0 / v_jet)
    _write_text(case_dir / "system" / "controlDict", f"FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}\napplication interFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime {end_t:.5f};\ndeltaT 2e-5;\nwriteControl runTime;\nwriteInterval {end_t:.5f};\npurgeWrite 1;\nwriteFormat ascii;\nwritePrecision 7;\nwriteCompression off;\nadjustTimeStep yes;\nmaxCo 0.6;\nmaxAlphaCo 0.5;\nmaxDeltaT 5e-4;\n")
    _write_text(case_dir / "system" / "fvSchemes", "FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }\nddtSchemes { default Euler; }\ngradSchemes { default Gauss linear; }\ndivSchemes { div(rhoPhi,U) Gauss upwind; div(phi,alpha) Gauss vanLeer; div(phirb,alpha) Gauss linear; div(phi,k) Gauss upwind; div(phi,omega) Gauss upwind; div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }\nlaplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\nwallDist { method meshWave; }\n")
    _write_text(case_dir / "system" / "fvSolution", 'FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\nsolvers { "alpha.water.*" { nAlphaCorr 2; nAlphaSubCycles 2; cAlpha 1; MULESCorr yes; nLimiterIter 3; solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; } "pcorr.*" { solver PCG; preconditioner DIC; tolerance 1e-5; relTol 0; } p_rgh { solver PCG; preconditioner DIC; tolerance 1e-7; relTol 0.02; } p_rghFinal { $p_rgh; relTol 0; } "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0.05; } "(U|k|omega)Final" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0; } }\nPIMPLE { momentumPredictor yes; nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; }\nrelaxationFactors { equations { "U|k|omega" 0.7; "(U|k|omega)Final" 1.0; } }\n')

    for cmd in (["blockMesh"], ["setFields"], ["interFoam"]):
        proc = subprocess.run(cmd, cwd=str(case_dir), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"OpenFOAM {cmd[0]} failed: {proc.stderr[-300:]}")

    pm = case_dir / "constant" / "polyMesh"
    pt_txt = (pm / "points").read_text(encoding="utf-8", errors="ignore")
    m_pt = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", pt_txt, re.S)
    pts = np.fromstring(m_pt.group(2).replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64).reshape(int(m_pt.group(1)), 3)
    fa_txt = (pm / "faces").read_text(encoding="utf-8", errors="ignore")
    m_fa = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", fa_txt, re.S)
    fms = re.findall(r"\d+\(([^)]+)\)", m_fa.group(2))
    fc = np.array([np.mean(pts[np.fromstring(s, sep=" ", dtype=np.int64)], axis=0) for s in fms], dtype=np.float64)

    def _ints(p: Path) -> np.ndarray:
        m = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", p.read_text(encoding="utf-8", errors="ignore"), re.S)
        return np.fromstring(m.group(2), sep="\n", dtype=np.int64)

    own, nbr = _ints(pm / "owner"), _ints(pm / "neighbour")
    nc = int(max(own.max(), nbr.max() if nbr.size else 0)) + 1
    cs, cc = np.zeros((nc, 3)), np.zeros(nc)
    np.add.at(cs, own, fc[: len(own)])
    np.add.at(cc, own, 1.0)
    if nbr.size:
        np.add.at(cs, nbr, fc[: len(nbr)])
        np.add.at(cc, nbr, 1.0)
    centres = cs / np.maximum(cc[:, None], 1.0)

    tdirs = sorted([d for d in case_dir.iterdir() if d.is_dir() and re.match(r"^[0-9]+(\.[0-9]+)?$", d.name) and d.name != "0"], key=lambda p: float(p.name))
    latest = tdirs[-1]
    alpha = _parse_scalar_field(latest / "alpha.water")
    p_rgh = _parse_scalar_field(latest / "p_rgh")
    u_vec = _parse_vector_field(latest / "U")

    r_c = np.hypot(centres[:, 0], centres[:, 1])
    th_c = np.arctan2(centres[:, 1], centres[:, 0])
    mask = (np.abs(th_c) < math.radians(6.0)) & (alpha >= 0.5)
    order = np.argsort(r_c[mask])
    r_liq = r_c[mask][order]
    p_liq = p_rgh[mask][order]
    u_mag = np.hypot(u_vec[mask, 0], u_vec[mask, 1])[order]
    r_surf = float(r_liq[0])
    y_cfd = r_liq - r_surf
    p_cfd = np.maximum(p_liq - float(p_liq[0]), 0.0)
    h_cfd = float(r_out - r_surf)
    p_bp_an = RHO_LI * (v_jet**2) * math.log(r_out / (r_out - h_cfd))
    return {
        "y_cfd": y_cfd,
        "u_cfd": u_mag,
        "p_cfd": p_cfd,
        "p_bp_cfd_kpa": float(p_cfd[-1]) * 1e-3,
        "p_rel_err_pct": 100.0 * abs(float(p_cfd[-1]) - p_bp_an) / max(p_bp_an, 1e-9),
    }


def main() -> None:
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    b120 = json.loads((REFERENCE_DIR / "bragg_ny120.json").read_text(encoding="utf-8"))
    b240 = json.loads((REFERENCE_DIR / "bragg_ny240.json").read_text(encoding="utf-8"))
    y120 = np.asarray(b120["y_m"], dtype=np.float64)
    f120 = np.asarray(b120["f_bragg_per_m"], dtype=np.float64)
    y240 = np.asarray(b240["y_m"], dtype=np.float64)
    f240 = np.asarray(b240["f_bragg_per_m"], dtype=np.float64)

    rng = np.random.default_rng(HIDDEN_SEED)
    v_holdout = round(float(rng.choice([12.0, 13.5, 16.5, 17.5, 18.5])), 1)

    with tempfile.TemporaryDirectory(prefix="t03_prep_") as tmp_str:
        tmp = Path(tmp_str)
        cfd_15 = _run_openfoam_curved_jet(tmp / "of_15", 15.0)
        cfd_ho = _run_openfoam_curved_jet(tmp / "of_ho", v_holdout)

    def _interp(cfd: Dict[str, Any], yg: np.ndarray, scale: float = 1.0):
        u_i = np.interp(yg, cfd["y_cfd"], cfd["u_cfd"]) * scale
        p_i = np.interp(yg, cfd["y_cfd"], cfd["p_cfd"]) * (scale**2)
        return u_i.tolist(), p_i.tolist()

    cases = {}
    for cname, v, yg, fg, cfd, sc in [
        ("v10", 10.0, y120, f120, cfd_15, 10.0 / 15.0),
        ("v15_cfd", 15.0, y120, f120, cfd_15, 1.0),
        ("v20", 20.0, y120, f120, cfd_15, 20.0 / 15.0),
        ("v_holdout_ny240", v_holdout, y240, f240, cfd_ho, 1.0),
    ]:
        u_l, p_l = _interp(cfd, yg, sc)
        cases[cname] = {"v_jet_m_s": v, "y_m": yg.tolist(), "f_bragg_per_m": fg.tolist(), "u_prof_m_s": u_l, "p_cfd_pa": p_l}

    payload = {
        "v_holdout": v_holdout,
        "cfd_15_meta": {"p_bp_cfd_kpa": round(cfd_15["p_bp_cfd_kpa"], 3), "p_rel_err_pct": round(cfd_15["p_rel_err_pct"], 3)},
        "cfd_ho_meta": {"p_bp_cfd_kpa": round(cfd_ho["p_bp_cfd_kpa"], 3), "p_rel_err_pct": round(cfd_ho["p_rel_err_pct"], 3)},
        "cases": cases,
    }
    (PREPARED_DIR / "cases.json").write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
