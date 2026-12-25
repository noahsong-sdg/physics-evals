"""Oracle reference solution for t17_openfoam_dsmc_beamline."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

K_B = 1.380649e-23
AVOGADRO = 6.02214076e23
D_T2_M = 2.92e-10
MOLAR_MASS_T2 = 6.0321e-3  # kg/mol
M_T2_KG = MOLAR_MASS_T2 / AVOGADRO
R_T2 = 8.314462618 / MOLAR_MASS_T2
GAMMA = 1.4


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _choked_roots_ls(r_ap_m: float, p_stage0_pa: float, t_stage0_k: float = 200.0, c_d: float = 0.87) -> float:
    area = math.pi * (r_ap_m**2)
    mdot_isen = (
        p_stage0_pa * area / math.sqrt(R_T2 * t_stage0_k)
        * math.sqrt(GAMMA) * ((2.0 / (GAMMA + 1.0)) ** ((GAMMA + 1.0) / (2.0 * (GAMMA - 1.0))))
    )
    mdot = c_d * mdot_isen
    rho_s1 = 50.0 / (R_T2 * 300.0)
    return (mdot / rho_s1) * 1000.0


def solve_dsmc_aperture(
    r_ap_m: float,
    l_ap_m: float,
    p_plenum_pa: float,
    t_plenum_k: float,
    work_dir: Path,
) -> Dict[str, Any]:
    case_dir = Path(work_dir)
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    n_t2 = p_plenum_pa / (K_B * t_plenum_k)
    mfp = 1.0 / (math.sqrt(2.0) * math.pi * (D_T2_M**2) * n_t2)
    kn = mfp / (2.0 * r_ap_m)
    if kn < 0.05:
        raise ValueError(f"Kn={kn:.4f} < 0.05 outside rarefied DSMC regime")

    c_bar = math.sqrt(8.0 * K_B * t_plenum_k / (math.pi * M_T2_KG))
    tau_coll = mfp / c_bar

    w_side = math.sqrt(math.pi) * r_ap_m
    half_w = 0.5 * w_side

    dx_target = min(mfp / 2.2, half_w / 3.0, l_ap_m / 8.0)
    nx = max(3, int(math.ceil(half_w / dx_target)))
    ny = nx
    nz = max(8, int(math.ceil(l_ap_m / dx_target)))
    dx_eff = max(half_w / nx, l_ap_m / nz)

    dt_s = min(tau_coll / 3.5, 0.2 * dx_eff / c_bar)
    tau_transit = l_ap_m / c_bar
    end_time_s = max(12.0 * tau_transit, 240.0 * dt_s)
    write_interval_s = max(1.2 * tau_transit, 25.0 * dt_s)

    vol_quarter = half_w * half_w * l_ap_m
    n_cells = nx * ny * nz
    target_parcels = max(14 * n_cells, 20_000)
    n_equiv = max(1.0, (0.5 * n_t2 * vol_quarter) / float(target_parcels))

    _write(
        case_dir / "system" / "blockMeshDict",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
convertToMeters 1.0;
vertices (
    (0 0 0) ({half_w:.8e} 0 0) ({half_w:.8e} {half_w:.8e} 0) (0 {half_w:.8e} 0)
    (0 0 {l_ap_m:.8e}) ({half_w:.8e} 0 {l_ap_m:.8e}) ({half_w:.8e} {half_w:.8e} {l_ap_m:.8e}) (0 {half_w:.8e} {l_ap_m:.8e})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
edges ();
boundary (
    inlet {{ type patch; faces ( (0 3 2 1) ); }}
    outlet {{ type patch; faces ( (4 5 6 7) ); }}
    walls {{ type wall; faces ( (1 2 6 5) (2 3 7 6) ); }}
    symX {{ type symmetryPlane; faces ( (3 0 4 7) ); }}
    symY {{ type symmetryPlane; faces ( (0 1 5 4) ); }}
);
""",
    )
    _write(
        case_dir / "constant" / "dsmcProperties",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object dsmcProperties; }}
nEquivalentParticles {n_equiv:.6e};
typeIdList (T2);
moleculeProperties {{ T2 {{ mass {M_T2_KG:.8e}; diameter {D_T2_M:.6e}; internalDegreesOfFreedom 2; omega 0.67; }} }}
BinaryCollisionModel VariableHardSphere;
WallInteractionModel MaxwellianThermal;
InflowBoundaryModel FreeStream;
VariableHardSphereCoeffs {{ Tref 273.0; }}
MaxwellianThermalCoeffs {{}}
FreeStreamCoeffs {{ numberDensities {{ T2 {n_t2:.6e}; }} }}
""",
    )
    _write(
        case_dir / "system" / "dsmcInitialiseDict",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object dsmcInitialiseDict; }}
typeIdList (T2);
temperature {t_plenum_k:.2f};
velocity (0 0 {0.25 * c_bar:.4f});
numberDensities {{ T2 {0.25 * n_t2:.6e}; }}
""",
    )
    _write(
        case_dir / "0" / "boundaryU",
        f"""FoamFile {{ version 2.0; format ascii; class volVectorField; object boundaryU; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField {{
    inlet {{ type fixedValue; value uniform (0 0 0); }}
    outlet {{ type fixedValue; value uniform (0 0 {4.0 * c_bar:.2f}); }}
    walls {{ type fixedValue; value uniform (0 0 0); }}
    symX {{ type symmetryPlane; }}
    symY {{ type symmetryPlane; }}
}}
""",
    )
    _write(
        case_dir / "0" / "boundaryT",
        f"""FoamFile {{ version 2.0; format ascii; class volScalarField; object boundaryT; }}
dimensions [0 0 0 1 0 0 0];
internalField uniform {t_plenum_k:.2f};
boundaryField {{
    inlet {{ type fixedValue; value uniform {t_plenum_k:.2f}; }}
    outlet {{ type fixedValue; value uniform 5.0; }}
    walls {{ type fixedValue; value uniform {t_plenum_k:.2f}; }}
    symX {{ type symmetryPlane; }}
    symY {{ type symmetryPlane; }}
}}
""",
    )
    for fname, cls, dims, val in (
        ("q", "volScalarField", "[1 0 -3 0 0 0 0]", "0"),
        ("fD", "volVectorField", "[1 -1 -2 0 0 0 0]", "(0 0 0)"),
        ("rhoN", "volScalarField", "[0 -3 0 0 0 0 0]", "0"),
        ("dsmcRhoN", "volScalarField", "[0 -3 0 0 0 0 0]", "0"),
        ("rhoM", "volScalarField", "[1 -3 0 0 0 0 0]", "0"),
        ("momentum", "volVectorField", "[1 -2 -1 0 0 0 0]", "(0 0 0)"),
        ("linearKE", "volScalarField", "[1 -1 -2 0 0 0 0]", "0"),
        ("internalE", "volScalarField", "[1 -1 -2 0 0 0 0]", "0"),
        ("iDof", "volScalarField", "[0 -3 0 0 0 0 0]", "0"),
    ):
        _write(
            case_dir / "0" / fname,
            f"FoamFile {{ version 2.0; format ascii; class {cls}; object {fname}; }}\n"
            f"dimensions {dims}; internalField uniform {val};\n"
            "boundaryField { inlet { type zeroGradient; } outlet { type zeroGradient; } walls { type zeroGradient; } symX { type symmetryPlane; } symY { type symmetryPlane; } }\n",
        )
    _write(
        case_dir / "system" / "controlDict",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application dsmcFoam; startFrom startTime; startTime 0; stopAt endTime;
endTime {end_time_s:.6e}; deltaT {dt_s:.6e}; writeControl runTime; writeInterval {write_interval_s:.6e};
purgeWrite 6; writeFormat ascii; writePrecision 7; writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable true;
""",
    )
    _write(
        case_dir / "system" / "fvSchemes",
        "FoamFile{version 2.0; format ascii; class dictionary; object fvSchemes;}\n"
        "ddtSchemes{default Euler;}\ngradSchemes{default Gauss linear;}\ndivSchemes{default none;}\n"
        "laplacianSchemes{default Gauss linear corrected;}\ninterpolationSchemes{default linear;}\nsnGradSchemes{default corrected;}\n",
    )
    _write(case_dir / "system" / "fvSolution", "FoamFile{version 2.0; format ascii; class dictionary; object fvSolution;}\n")

    for cmd in (["blockMesh", "-case", str(case_dir)], ["dsmcInitialise", "-case", str(case_dir)], ["dsmcFoam", "-case", str(case_dir)]):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"{cmd[0]} failed: {res.stderr[-400:]}")

    times: List[Tuple[float, Path]] = []
    for ch in case_dir.iterdir():
        if ch.is_dir():
            try:
                tv = float(ch.name)
                if tv > 0:
                    times.append((tv, ch))
            except ValueError:
                pass
    times.sort(key=lambda x: x[0])
    steady = [d for tv, d in times if tv >= 0.45 * end_time_s] or [times[-1][1]]

    fluxes: List[float] = []
    counts: List[int] = []
    for tdir in steady:
        u_txt = (tdir / "lagrangian" / "dsmc" / "U").read_text(encoding="utf-8")
        m_u = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", u_txt, re.S)
        if not m_u:
            continue
        np_c = int(m_u.group(1))
        if np_c <= 0:
            continue
        u_arr = np.fromstring(m_u.group(2).replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64).reshape(np_c, 3)
        fluxes.append(max(0.0, 4.0 * (np_c * n_equiv / l_ap_m) * float(np.mean(u_arr[:, 2]))))
        counts.append(np_c)

    mol_leak_s = float(np.mean(fluxes))
    effusion = 0.25 * n_t2 * c_bar * math.pi * (r_ap_m**2)
    return {
        "mol_leak_s": mol_leak_s,
        "w_dsmc": mol_leak_s / max(effusion, 1e-30),
        "knudsen": kn,
        "dx_over_lambda": dx_eff / mfp,
        "dt_over_tau_coll": dt_s / tau_coll,
        "mean_parcels": int(round(float(np.mean(counts)))),
    }


def select_beamline_aperture(
    p_beam_kw: float = 50.0,
    sigma_beam_mm: float = 2.5,
    p_stage0_pa: float = 8000.0,
    p_stage2_pa: float = 5.0,
    work_dir: Path | None = None,
) -> Dict[str, Any]:
    # Minimum radius clearing P_scrape <= 0.5 kW with margin while keeping S_roots well below 35,000 L/s
    r_ap_m = 0.008
    p_scrape = p_beam_kw * math.exp(-((r_ap_m * 1e3) ** 2) / (2.0 * (sigma_beam_mm**2)))
    s_roots = _choked_roots_ls(r_ap_m, p_stage0_pa)
    dsmc = solve_dsmc_aperture(r_ap_m, 0.012, p_stage2_pa, 300.0, Path(work_dir or "/tmp/dsmc_sel"))
    return {"r_ap_m": r_ap_m, "p_scrape_kw": p_scrape, "s_roots_ls": s_roots, "dsmc": dsmc}
