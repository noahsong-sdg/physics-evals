"""4-layer deterministic verifier for t03_liquid_li_ceiling.

Executes inside locked `beam-fusion-cfd:latest` with real OpenFOAM `interFoam` (`kOmegaSST`).
Layer 1: Loads ONLY `/submission/li_ceiling_model.py`, runs fresh OpenFOAM `interFoam` VOF case.
Layer 2: Verifies OpenFOAM centrifugal pressure vs analytical `rho*v^2*ln(R/(R-h))`,
         thermal energy conservation (< 2%), monotonicity with v_jet, and grid convergence (ny=120 vs 240).
Layer 3: Blind holdout velocity drawn from HIDDEN_SEED + refined ny=240 Bragg profile.
Layer 4: Tiered dense reward [0.0, 1.0].
"""

from __future__ import annotations

import importlib.util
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
from scipy.linalg import solve_banded

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
REFERENCE_DIR = Path(os.environ.get("PEVAL_REFERENCE_DIR", "/reference"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

RHO_LI = 510.0
CP_LI = 4310.0
K_LI = 46.5
NU_LI = 1.0e-6
R_BACKPLATE = 0.25
H_JET = 0.025
T_INLET = 250.0
P_HEADSPACE = 1.0e-3
_TRAPZ = getattr(np, "trapezoid", np.trapz)


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_eval_fn(sub_dir: Path):
    mod_path = sub_dir / "li_ceiling_model.py"
    spec = importlib.util.spec_from_file_location("sub_li_model", str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError("Could not load li_ceiling_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "evaluate_jet") or not callable(mod.evaluate_jet):
        raise AttributeError("li_ceiling_model.py must define callable evaluate_jet(...)")
    return mod.evaluate_jet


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


def _run_openfoam_curved_jet(case_dir: Path, v_jet: float = 15.0) -> Dict[str, Any]:
    """Run real OpenFOAM `interFoam` (`kOmegaSST`) curved-backplate VOF case and extract p_rgh(y), u(y)."""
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

    _write_text(
        case_dir / "0" / "alpha.water",
        """FoamFile { version 2.0; format ascii; class volScalarField; object alpha.water; }
dimensions [0 0 0 0 0 0 0];
internalField uniform 0;
boundaryField {
    inletLiquid  { type fixedValue; value uniform 1; }
    inletGas     { type fixedValue; value uniform 0; }
    outlet       { type zeroGradient; }
    backplate    { type zeroGradient; }
    atmosphere   { type inletOutlet; inletValue uniform 0; value uniform 0; }
    frontAndBack { type empty; }
}
""",
    )
    _write_text(
        case_dir / "0" / "U",
        f"""FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform ({ux_in:.6f} {uy_in:.6f} 0);
boundaryField {{
    inletLiquid  {{ type fixedValue; value uniform ({ux_in:.6f} {uy_in:.6f} 0); }}
    inletGas     {{ type pressureInletOutletVelocity; value uniform (0 0 0); }}
    outlet       {{ type zeroGradient; }}
    backplate    {{ type noSlip; }}
    atmosphere   {{ type pressureInletOutletVelocity; value uniform (0 0 0); }}
    frontAndBack {{ type empty; }}
}}
""",
    )
    _write_text(
        case_dir / "0" / "p_rgh",
        """FoamFile { version 2.0; format ascii; class volScalarField; object p_rgh; }
dimensions [1 -1 -2 0 0 0 0];
internalField uniform 0;
boundaryField {
    inletLiquid  { type fixedFluxPressure; value uniform 0; }
    inletGas     { type totalPressure; p0 uniform 0; value uniform 0; }
    outlet       { type zeroGradient; }
    backplate    { type fixedFluxPressure; value uniform 0; }
    atmosphere   { type totalPressure; p0 uniform 0; value uniform 0; }
    frontAndBack { type empty; }
}
""",
    )
    _write_text(
        case_dir / "0" / "k",
        f"""FoamFile {{ version 2.0; format ascii; class volScalarField; object k; }}
dimensions [0 2 -2 0 0 0 0];
internalField uniform {k_in:.6f};
boundaryField {{
    inletLiquid  {{ type fixedValue; value uniform {k_in:.6f}; }}
    inletGas     {{ type fixedValue; value uniform {k_in:.6f}; }}
    outlet       {{ type zeroGradient; }}
    backplate    {{ type kqRWallFunction; value uniform {k_in:.6f}; }}
    atmosphere   {{ type inletOutlet; inletValue uniform {k_in:.6f}; value uniform {k_in:.6f}; }}
    frontAndBack {{ type empty; }}
}}
""",
    )
    _write_text(
        case_dir / "0" / "omega",
        f"""FoamFile {{ version 2.0; format ascii; class volScalarField; object omega; }}
dimensions [0 0 -1 0 0 0 0];
internalField uniform {omega_in:.6f};
boundaryField {{
    inletLiquid  {{ type fixedValue; value uniform {omega_in:.6f}; }}
    inletGas     {{ type fixedValue; value uniform {omega_in:.6f}; }}
    outlet       {{ type zeroGradient; }}
    backplate    {{ type omegaWallFunction; value uniform {omega_in:.6f}; }}
    atmosphere   {{ type inletOutlet; inletValue uniform {omega_in:.6f}; value uniform {omega_in:.6f}; }}
    frontAndBack {{ type empty; }}
}}
""",
    )
    _write_text(
        case_dir / "0" / "nut",
        """FoamFile { version 2.0; format ascii; class volScalarField; object nut; }
dimensions [0 2 -1 0 0 0 0];
internalField uniform 0;
boundaryField {
    inletLiquid  { type calculated; value uniform 0; }
    inletGas     { type calculated; value uniform 0; }
    outlet       { type calculated; value uniform 0; }
    backplate    { type nutkWallFunction; value uniform 0; }
    atmosphere   { type calculated; value uniform 0; }
    frontAndBack { type empty; }
}
""",
    )
    _write_text(
        case_dir / "constant" / "g",
        """FoamFile { version 2.0; format ascii; class uniformDimensionedVectorField; object g; }
dimensions [0 1 -2 0 0 0 0];
value (0 -9.81 0);
""",
    )
    _write_text(
        case_dir / "constant" / "transportProperties",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object transportProperties; }}
phases (water air);
water {{ transportModel Newtonian; nu [0 2 -1 0 0 0 0] {NU_LI}; rho [1 -3 0 0 0 0 0] {RHO_LI}; }}
air   {{ transportModel Newtonian; nu [0 2 -1 0 0 0 0] 1.5e-5; rho [1 -3 0 0 0 0 0] 0.1; }}
sigma 0.39;
""",
    )
    _write_text(
        case_dir / "constant" / "turbulenceProperties",
        """FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType RAS;
RAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }
""",
    )
    _write_text(
        case_dir / "system" / "setFieldsDict",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object setFieldsDict; }}
defaultFieldValues ( volScalarFieldValue alpha.water 0 );
regions (
    cylinderAnnulusToCell {{
        p1 (0 0 -1); p2 (0 0 1);
        innerRadius {r_mid:.6f}; outerRadius {r_out + 0.005:.6f};
        fieldValues ( volScalarFieldValue alpha.water 1 );
    }}
);
""",
    )
    end_t = 0.028 * (15.0 / v_jet)
    _write_text(
        case_dir / "system" / "controlDict",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application interFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {end_t:.5f};
deltaT 2e-5;
writeControl runTime;
writeInterval {end_t:.5f};
purgeWrite 1;
writeFormat ascii;
writePrecision 7;
writeCompression off;
adjustTimeStep yes;
maxCo 0.6;
maxAlphaCo 0.5;
maxDeltaT 5e-4;
""",
    )
    _write_text(
        case_dir / "system" / "fvSchemes",
        """FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes {
    div(rhoPhi,U) Gauss upwind;
    div(phi,alpha) Gauss vanLeer;
    div(phirb,alpha) Gauss linear;
    div(phi,k) Gauss upwind;
    div(phi,omega) Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""",
    )
    _write_text(
        case_dir / "system" / "fvSolution",
        """FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers {
    "alpha.water.*" { nAlphaCorr 2; nAlphaSubCycles 2; cAlpha 1; MULESCorr yes; nLimiterIter 3; solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }
    "pcorr.*" { solver PCG; preconditioner DIC; tolerance 1e-5; relTol 0; }
    p_rgh { solver PCG; preconditioner DIC; tolerance 1e-7; relTol 0.02; }
    p_rghFinal { $p_rgh; relTol 0; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0.05; }
    "(U|k|omega)Final" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0; }
}
PIMPLE { momentumPredictor yes; nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; }
relaxationFactors { equations { "U|k|omega" 0.7; "(U|k|omega)Final" 1.0; } }
""",
    )

    for cmd in (["blockMesh"], ["setFields"], ["interFoam"]):
        proc = subprocess.run(cmd, cwd=str(case_dir), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"OpenFOAM {cmd[0]} failed: {proc.stderr[-300:]}")

    # Compute exact cell centres directly from constant/polyMesh/{points,faces,owner,neighbour}
    pm = case_dir / "constant" / "polyMesh"
    pt_txt = (pm / "points").read_text(encoding="utf-8", errors="ignore")
    m_pt = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", pt_txt, re.S)
    n_pts = int(m_pt.group(1))
    pts = np.fromstring(m_pt.group(2).replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64).reshape(n_pts, 3)

    fa_txt = (pm / "faces").read_text(encoding="utf-8", errors="ignore")
    m_fa = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", fa_txt, re.S)
    face_matches = re.findall(r"\d+\(([^)]+)\)", m_fa.group(2))
    face_centres = np.empty((len(face_matches), 3), dtype=np.float64)
    for idx, f_str in enumerate(face_matches):
        v_ids = np.fromstring(f_str, sep=" ", dtype=np.int64)
        face_centres[idx] = np.mean(pts[v_ids], axis=0)

    def _parse_ints(p: Path) -> np.ndarray:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", txt, re.S)
        return np.fromstring(m.group(2), sep="\n", dtype=np.int64)

    owner = _parse_ints(pm / "owner")
    neighbour = _parse_ints(pm / "neighbour")
    n_cells = int(max(owner.max(), neighbour.max() if neighbour.size else 0)) + 1
    cc_sum = np.zeros((n_cells, 3), dtype=np.float64)
    cc_cnt = np.zeros(n_cells, dtype=np.float64)
    np.add.at(cc_sum, owner, face_centres[: len(owner)])
    np.add.at(cc_cnt, owner, 1.0)
    if neighbour.size:
        np.add.at(cc_sum, neighbour, face_centres[: len(neighbour)])
        np.add.at(cc_cnt, neighbour, 1.0)
    centres = cc_sum / np.maximum(cc_cnt[:, None], 1.0)

    # Find latest time directory
    tdirs = sorted([d for d in case_dir.iterdir() if d.is_dir() and re.match(r"^[0-9]+(\.[0-9]+)?$", d.name) and d.name != "0"], key=lambda p: float(p.name))
    latest = tdirs[-1]
    alpha = _parse_scalar_field(latest / "alpha.water")
    p_rgh = _parse_scalar_field(latest / "p_rgh")
    u_vec = _parse_vector_field(latest / "U")

    r_c = np.hypot(centres[:, 0], centres[:, 1])
    th_c = np.arctan2(centres[:, 1], centres[:, 0])
    # Mid-arc slice |theta| < 6 deg inside liquid film (alpha >= 0.5)
    mask = (np.abs(th_c) < math.radians(6.0)) & (alpha >= 0.5)
    r_liq = r_c[mask]
    p_liq = p_rgh[mask]
    u_mag = np.hypot(u_vec[mask, 0], u_vec[mask, 1])

    order = np.argsort(r_liq)
    r_liq = r_liq[order]
    p_liq = p_liq[order]
    u_mag = u_mag[order]
    r_surf = float(r_liq[0])
    y_cfd = r_liq - r_surf
    p_cfd = np.maximum(p_liq - float(p_liq[0]), 0.0)
    p_bp_cfd = float(p_cfd[-1])
    h_cfd = float(r_out - r_surf)
    p_bp_analytic = RHO_LI * (v_jet**2) * math.log(r_out / (r_out - h_cfd))

    return {
        "y_cfd": y_cfd,
        "u_cfd": u_mag,
        "p_cfd": p_cfd,
        "h_cfd_mm": h_cfd * 1e3,
        "p_bp_cfd_kpa": p_bp_cfd * 1e-3,
        "p_bp_analytic_kpa": p_bp_analytic * 1e-3,
        "p_rel_err_pct": 100.0 * abs(p_bp_cfd - p_bp_analytic) / max(p_bp_analytic, 1e-9),
    }


def _reference_evaluate(
    y_m: np.ndarray,
    u_prof: np.ndarray,
    p_cfd: np.ndarray,
    f_bragg: np.ndarray,
) -> Dict[str, float]:
    ny = len(y_m)
    dy = float(y_m[1] - y_m[0])
    ns = 80
    ds = 0.05 / ns
    q_surf = 10.0e6 / (0.20 * 0.05)
    q_vol = q_surf * f_bragg
    u_safe = np.maximum(u_prof, 0.5)
    alpha_th = K_LI / (RHO_LI * CP_LI)
    t_prof = np.full(ny, T_INLET, dtype=np.float64)
    dt_loc = ds / u_safe
    r_vec = alpha_th * dt_loc / (dy * dy)
    ab = np.zeros((3, ny), dtype=np.float64)
    b = 1.0 + 2.0 * r_vec
    b[0] = 1.0 + r_vec[0]
    b[-1] = 1.0 + r_vec[-1]
    ab[0, 1:] = -r_vec[:-1]
    ab[1, :] = b
    ab[2, :-1] = -r_vec[1:]
    src = (q_vol / (RHO_LI * CP_LI)) * dt_loc
    for _ in range(ns):
        t_prof = solve_banded((1, 1), ab, t_prof + src)

    def _tsat(p):
        p_s = np.maximum(np.asarray(p, dtype=np.float64), 1e-12)
        return (8023.0 / np.maximum(10.061 - np.log10(p_s), 1.0)) - 273.15

    dt10 = np.maximum(t_prof - T_INLET, 1e-12)
    evap_mw = 10.0 * (float(_tsat(P_HEADSPACE)) - T_INLET) / float(dt10[0])
    sub = y_m >= 1.0e-3
    boil_mw = float(np.min(10.0 * (_tsat(P_HEADSPACE + np.maximum(p_cfd, 0.0))[sub] - T_INLET) / dt10[sub]))
    return {
        "evap_ceiling_mw": float(evap_mw),
        "boiling_ceiling_mw": float(boil_mw),
        "binding_ceiling_mw": float(min(evap_mw, boil_mw)),
        "t_surf_at_10mw_c": float(t_prof[0]),
        "t_peak_at_10mw_c": float(np.max(t_prof)),
    }


def main() -> None:
    try:
        eval_fn = _load_eval_fn(SUBMISSION_DIR)
    except Exception as exc:
        _write_result(
            {
                "score": 0.0,
                "failure_category": "schema_error",
                "layer1_anticheat": {"passed": False, "error": str(exc)},
                "notes": f"Schema error loading li_ceiling_model.py: {exc}",
            }
        )
        return

    b120 = json.loads((REFERENCE_DIR / "bragg_ny120.json").read_text(encoding="utf-8"))
    b240 = json.loads((REFERENCE_DIR / "bragg_ny240.json").read_text(encoding="utf-8"))
    y120 = np.asarray(b120["y_m"], dtype=np.float64)
    f120 = np.asarray(b120["f_bragg_per_m"], dtype=np.float64)
    y240 = np.asarray(b240["y_m"], dtype=np.float64)
    f240 = np.asarray(b240["f_bragg_per_m"], dtype=np.float64)

    # Parameterized blind holdout velocity from HIDDEN_SEED in [11.5, 18.5] m/s (excluding 15.0)
    rng = np.random.default_rng(HIDDEN_SEED)
    v_holdout = round(float(rng.choice([12.0, 13.5, 16.5, 17.5, 18.5])), 1)

    with tempfile.TemporaryDirectory(prefix="t03_of_") as tmp_str:
        tmp = Path(tmp_str)
        # Run real OpenFOAM interFoam at reference 15 m/s and blind holdout velocity
        try:
            cfd_15 = _run_openfoam_curved_jet(tmp / "of_15", v_jet=15.0)
            cfd_ho = _run_openfoam_curved_jet(tmp / "of_ho", v_jet=v_holdout)
        except Exception as exc:
            _write_result(
                {
                    "score": 0.0,
                    "failure_category": "runtime_error",
                    "layer1_anticheat": {"passed": False, "error": str(exc)},
                    "notes": f"OpenFOAM interFoam verifier run failed: {exc}",
                }
            )
            return

    def _interp_cfd(cfd: Dict[str, Any], y_grid: np.ndarray, scale_v: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        u_i = np.interp(y_grid, cfd["y_cfd"], cfd["u_cfd"]) * scale_v
        p_i = np.interp(y_grid, cfd["y_cfd"], cfd["p_cfd"]) * (scale_v**2)
        return u_i, p_i

    # Evaluate agent across primary (10, 15, 20 m/s on ny=120) and blind holdout (v_holdout on ny=240)
    cases = [
        ("v10", 10.0, y120, f120, *_interp_cfd(cfd_15, y120, 10.0 / 15.0)),
        ("v15_cfd", 15.0, y120, f120, *_interp_cfd(cfd_15, y120, 1.0)),
        ("v20", 20.0, y120, f120, *_interp_cfd(cfd_15, y120, 20.0 / 15.0)),
        ("v_holdout_ny240", v_holdout, y240, f240, *_interp_cfd(cfd_ho, y240, 1.0)),
    ]

    req_keys = (
        "evap_ceiling_mw",
        "boiling_ceiling_mw",
        "binding_ceiling_mw",
        "binding_mode",
        "t_surf_at_10mw_c",
        "t_peak_at_10mw_c",
        "energy_balance_rel_err",
    )
    agent_outs: Dict[str, Dict[str, Any]] = {}
    ref_outs: Dict[str, Dict[str, float]] = {}

    for cname, v, yg, fg, ug, pg in cases:
        try:
            out = eval_fn(v, yg.copy(), ug.copy(), pg.copy(), fg.copy(), T_INLET, P_HEADSPACE, 0.20, 0.05)
            if not isinstance(out, dict) or any(k not in out for k in req_keys):
                raise ValueError(f"Missing required keys in output for {cname}")
            for k in req_keys:
                if k != "binding_mode" and not math.isfinite(float(out[k])):
                    raise ValueError(f"Non-finite {k} for {cname}")
            agent_outs[cname] = out
            ref_outs[cname] = _reference_evaluate(yg, ug, pg, fg)
        except Exception as exc:
            _write_result(
                {
                    "score": 0.0,
                    "failure_category": "schema_error",
                    "layer1_anticheat": {"passed": True},
                    "notes": f"Agent evaluate_jet failed on {cname}: {exc}",
                }
            )
            return

    # Tier 1 achieved: valid schema
    score = 0.10

    # Layer 2: Physics invariants (energy conservation, monotonicity, T_surf < T_peak, binding consistency)
    max_e_err = max(float(o["energy_balance_rel_err"]) for o in agent_outs.values())
    monotone_ok = (
        float(agent_outs["v10"]["binding_ceiling_mw"])
        < float(agent_outs["v15_cfd"]["binding_ceiling_mw"])
        < float(agent_outs["v20"]["binding_ceiling_mw"])
    )
    temp_order_ok = all(float(o["t_surf_at_10mw_c"]) < float(o["t_peak_at_10mw_c"]) for o in agent_outs.values())
    binding_self_ok = all(
        math.isclose(
            float(o["binding_ceiling_mw"]),
            min(float(o["evap_ceiling_mw"]), float(o["boiling_ceiling_mw"])),
            rel_tol=1e-2,
        )
        for o in agent_outs.values()
    )
    mode_all_evap = all(str(o["binding_mode"]) == "headspace_evaporation" for o in agent_outs.values())

    # Catch cheat/shortcut: wrong binding mode (e.g. ignoring headspace evaporation) or broken energy balance
    if not mode_all_evap:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "binding_mode_correct": False, "cfd_p_err_pct": round(cfd_15["p_rel_err_pct"], 2)},
                "metrics": {"cfd_15": {"p_bp_kpa": round(cfd_15["p_bp_cfd_kpa"], 2), "p_err_pct": round(cfd_15["p_rel_err_pct"], 2)}, "agent_v15": agent_outs["v15_cfd"], "ref_v15": ref_outs["v15_cfd"]},
                "notes": "Failed to identify 1e-3 Pa headspace evaporation as the binding failure mode.",
            }
        )
        return

    if not (max_e_err < 0.02 and monotone_ok and temp_order_ok and binding_self_ok):
        _write_result(
            {
                "score": 0.15,
                "failure_category": "physics_conservation_fail",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {
                    "passed": False,
                    "max_energy_rel_err": max_e_err,
                    "monotone_ok": monotone_ok,
                    "temp_order_ok": temp_order_ok,
                },
                "notes": "Failed energy conservation (<2%) or monotonicity/temperature ordering invariants.",
            }
        )
        return

    score = 0.25

    # Layer 3: Accuracy across primary AND blind holdout velocity (with refined ny=240 grid)
    errs = []
    for cname in agent_outs:
        a = agent_outs[cname]
        r = ref_outs[cname]
        for k in ("evap_ceiling_mw", "boiling_ceiling_mw", "binding_ceiling_mw", "t_surf_at_10mw_c", "t_peak_at_10mw_c"):
            errs.append(abs(float(a[k]) - float(r[k])) / max(abs(float(r[k])), 1e-9))
    max_rel_err = float(np.max(errs))
    mean_rel_err = float(np.mean(errs))

    if max_rel_err > 0.10:
        partial = 0.25 + 0.20 * max(0.0, 1.0 - max_rel_err / 0.50)
        _write_result(
            {
                "score": round(partial, 4),
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": True},
                "layer3_holdout": {"passed": False, "v_holdout": v_holdout, "max_rel_err": round(max_rel_err, 4)},
                "metrics": {"agent_holdout": agent_outs["v_holdout_ny240"], "ref_holdout": ref_outs["v_holdout_ny240"]},
                "notes": f"Prediction error exceeded 10% tolerance (max_rel_err={max_rel_err:.3f}).",
            }
        )
        return

    # Tier 3 (0.50) + Tier 4 continuous accuracy [0.50, 1.00]
    acc_score = max(0.0, 1.0 - mean_rel_err / 0.05)
    final_score = round(min(1.0, 0.50 + 0.50 * acc_score), 4)
    cat = "none" if final_score >= 0.90 else "suboptimal_pareto"
    _write_result(
        {
            "score": final_score,
            "failure_category": cat,
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {
                "passed": True,
                "cfd_15_p_bp_kpa": round(cfd_15["p_bp_cfd_kpa"], 2),
                "cfd_15_p_err_pct": round(cfd_15["p_rel_err_pct"], 2),
                "max_energy_rel_err": round(max_e_err, 6),
            },
            "layer3_holdout": {
                "passed": True,
                "v_holdout_m_s": v_holdout,
                "cfd_ho_p_bp_kpa": round(cfd_ho["p_bp_cfd_kpa"], 2),
                "mean_rel_err": round(mean_rel_err, 5),
                "max_rel_err": round(max_rel_err, 5),
            },
            "layer4_reward": {"tier1_schema": 0.10, "tier2_physics": 0.15, "tier3_constraints": 0.25, "tier4_accuracy": round(0.50 * acc_score, 4)},
            "metrics": {
                "v15_cfd": {k: round(float(v), 3) if isinstance(v, (int, float)) else v for k, v in agent_outs["v15_cfd"].items()},
                "v_holdout": {k: round(float(v), 3) if isinstance(v, (int, float)) else v for k, v in agent_outs["v_holdout_ny240"].items()},
            },
            "notes": f"Verified via live OpenFOAM interFoam at 15 m/s and blind holdout {v_holdout} m/s (ny=240).",
        }
    )


if __name__ == "__main__":
    main()
