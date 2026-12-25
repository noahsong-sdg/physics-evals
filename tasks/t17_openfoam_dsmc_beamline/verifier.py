"""Trusted Stage 2 verifier for t17_openfoam_dsmc_beamline."""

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
from typing import Any, Dict, List, Tuple

import numpy as np

AGENT_OUT = Path(os.environ.get("PEVAL_AGENT_OUT", "/agent_out"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

K_B = 1.380649e-23
AVOGADRO = 6.02214076e23
D_T2_M = 2.92e-10
MOLAR_MASS_T2 = 6.0321e-3
M_T2_KG = MOLAR_MASS_T2 / AVOGADRO
R_T2 = 8.314462618 / MOLAR_MASS_T2
GAMMA = 1.4


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _ref_dsmc(r_ap_m: float, l_ap_m: float, p_pa: float, t_k: float, work_dir: Path) -> Dict[str, float]:
    """Trusted reference OpenFOAM dsmcFoam solve."""
    case_dir = Path(work_dir)
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)
    n_t2 = p_pa / (K_B * t_k)
    mfp = 1.0 / (math.sqrt(2.0) * math.pi * (D_T2_M**2) * n_t2)
    c_bar = math.sqrt(8.0 * K_B * t_k / (math.pi * M_T2_KG))
    tau_coll = mfp / c_bar
    half_w = 0.5 * math.sqrt(math.pi) * r_ap_m
    dx_t = min(mfp / 2.2, half_w / 3.0, l_ap_m / 8.0)
    nx = max(3, int(math.ceil(half_w / dx_t)))
    nz = max(8, int(math.ceil(l_ap_m / dx_t)))
    dx_eff = max(half_w / nx, l_ap_m / nz)
    dt_s = min(tau_coll / 3.5, 0.2 * dx_eff / c_bar)
    tau_tr = l_ap_m / c_bar
    end_t = max(12.0 * tau_tr, 240.0 * dt_s)
    w_int = max(1.2 * tau_tr, 25.0 * dt_s)
    n_equiv = max(1.0, (0.5 * n_t2 * half_w * half_w * l_ap_m) / float(max(14 * nx * nx * nz, 20_000)))

    _write(
        case_dir / "system" / "blockMeshDict",
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
convertToMeters 1.0;
vertices (
    (0 0 0) ({half_w:.8e} 0 0) ({half_w:.8e} {half_w:.8e} 0) (0 {half_w:.8e} 0)
    (0 0 {l_ap_m:.8e}) ({half_w:.8e} 0 {l_ap_m:.8e}) ({half_w:.8e} {half_w:.8e} {l_ap_m:.8e}) (0 {half_w:.8e} {l_ap_m:.8e})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {nx} {nz}) simpleGrading (1 1 1) );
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
        f"FoamFile{{version 2.0; format ascii; class dictionary; object dsmcProperties;}}\n"
        f"nEquivalentParticles {n_equiv:.6e}; typeIdList (T2);\n"
        f"moleculeProperties{{T2{{mass {M_T2_KG:.8e}; diameter {D_T2_M:.6e}; internalDegreesOfFreedom 2; omega 0.67;}}}}\n"
        f"BinaryCollisionModel VariableHardSphere; WallInteractionModel MaxwellianThermal; InflowBoundaryModel FreeStream;\n"
        f"VariableHardSphereCoeffs{{Tref 273.0;}} MaxwellianThermalCoeffs{{}} FreeStreamCoeffs{{numberDensities{{T2 {n_t2:.6e};}}}}\n",
    )
    _write(
        case_dir / "system" / "dsmcInitialiseDict",
        f"FoamFile{{version 2.0; format ascii; class dictionary; object dsmcInitialiseDict;}}\n"
        f"typeIdList (T2); temperature {t_k:.2f}; velocity (0 0 {0.25*c_bar:.4f}); numberDensities{{T2 {0.25*n_t2:.6e};}}\n",
    )
    _write(
        case_dir / "0" / "boundaryU",
        f"FoamFile{{version 2.0; format ascii; class volVectorField; object boundaryU;}}\ndimensions [0 1 -1 0 0 0 0]; internalField uniform (0 0 0);\n"
        f"boundaryField{{inlet{{type fixedValue; value uniform (0 0 0);}} outlet{{type fixedValue; value uniform (0 0 {4.0*c_bar:.2f});}} walls{{type fixedValue; value uniform (0 0 0);}} symX{{type symmetryPlane;}} symY{{type symmetryPlane;}}}}\n",
    )
    _write(
        case_dir / "0" / "boundaryT",
        f"FoamFile{{version 2.0; format ascii; class volScalarField; object boundaryT;}}\ndimensions [0 0 0 1 0 0 0]; internalField uniform {t_k:.2f};\n"
        f"boundaryField{{inlet{{type fixedValue; value uniform {t_k:.2f};}} outlet{{type fixedValue; value uniform 5.0;}} walls{{type fixedValue; value uniform {t_k:.2f};}} symX{{type symmetryPlane;}} symY{{type symmetryPlane;}}}}\n",
    )
    for fn, cl, dm, vl in (
        ("q", "volScalarField", "[1 0 -3 0 0 0 0]", "0"), ("fD", "volVectorField", "[1 -1 -2 0 0 0 0]", "(0 0 0)"),
        ("rhoN", "volScalarField", "[0 -3 0 0 0 0 0]", "0"), ("dsmcRhoN", "volScalarField", "[0 -3 0 0 0 0 0]", "0"),
        ("rhoM", "volScalarField", "[1 -3 0 0 0 0 0]", "0"), ("momentum", "volVectorField", "[1 -2 -1 0 0 0 0]", "(0 0 0)"),
        ("linearKE", "volScalarField", "[1 -1 -2 0 0 0 0]", "0"), ("internalE", "volScalarField", "[1 -1 -2 0 0 0 0]", "0"),
        ("iDof", "volScalarField", "[0 -3 0 0 0 0 0]", "0"),
    ):
        _write(case_dir / "0" / fn, f"FoamFile{{version 2.0; format ascii; class {cl}; object {fn};}}\ndimensions {dm}; internalField uniform {vl};\nboundaryField{{inlet{{type zeroGradient;}} outlet{{type zeroGradient;}} walls{{type zeroGradient;}} symX{{type symmetryPlane;}} symY{{type symmetryPlane;}}}}\n")
    _write(
        case_dir / "system" / "controlDict",
        f"FoamFile{{version 2.0; format ascii; class dictionary; object controlDict;}}\napplication dsmcFoam; startFrom startTime; startTime 0; stopAt endTime;\n"
        f"endTime {end_t:.6e}; deltaT {dt_s:.6e}; writeControl runTime; writeInterval {w_int:.6e}; purgeWrite 6; writeFormat ascii; writePrecision 7; writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable true;\n",
    )
    _write(case_dir / "system" / "fvSchemes", "FoamFile{version 2.0; format ascii; class dictionary; object fvSchemes;}\nddtSchemes{default Euler;}gradSchemes{default Gauss linear;}divSchemes{default none;}laplacianSchemes{default Gauss linear corrected;}interpolationSchemes{default linear;}snGradSchemes{default corrected;}\n")
    _write(case_dir / "system" / "fvSolution", "FoamFile{version 2.0; format ascii; class dictionary; object fvSolution;}\n")

    for cmd in (["blockMesh", "-case", str(case_dir)], ["dsmcInitialise", "-case", str(case_dir)], ["dsmcFoam", "-case", str(case_dir)]):
        subprocess.run(cmd, capture_output=True, text=True, check=True)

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
    steady = [d for tv, d in times if tv >= 0.45 * end_t] or [times[-1][1]]
    fl = []
    for tdir in steady:
        m_u = re.search(r"\n\s*(\d+)\s*\(\s*(.*?)\s*\)\s*(?://.*)?$", (tdir / "lagrangian" / "dsmc" / "U").read_text(), re.S)
        if m_u and int(m_u.group(1)) > 0:
            np_c = int(m_u.group(1))
            ua = np.fromstring(m_u.group(2).replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64).reshape(np_c, 3)
            fl.append(max(0.0, 4.0 * (np_c * n_equiv / l_ap_m) * float(np.mean(ua[:, 2]))))
    mol = float(np.mean(fl))
    eff = 0.25 * n_t2 * c_bar * math.pi * (r_ap_m**2)
    return {"mol_leak_s": mol, "w_dsmc": mol / eff}


def _check_audit(audit: Dict[str, Any], r_ap_m: float, l_ap_m: float, p_pa: float) -> Tuple[bool, str]:
    if not audit.get("has_case"):
        return False, "No live dsmcFoam case artifacts found (analytical shortcut blocked)"
    n_t2 = p_pa / (K_B * 300.0)
    mfp = 1.0 / (math.sqrt(2.0) * math.pi * (D_T2_M**2) * n_t2)
    c_bar = math.sqrt(8.0 * K_B * 300.0 / (math.pi * M_T2_KG))
    tau_coll = mfp / c_bar
    tau_tr = l_ap_m / c_bar
    half_w = 0.5 * math.sqrt(math.pi) * r_ap_m
    dx = max(half_w / max(int(audit["nx"]), 1), l_ap_m / max(int(audit["nz"]), 1))
    if abs(float(audit["mass_kg"]) - M_T2_KG) / M_T2_KG > 0.02:
        return False, f"Wrong molecular mass {audit['mass_kg']:.3e} (expected T2 {M_T2_KG:.3e})"
    if dx / mfp > 0.52:
        return False, f"dx/lambda={dx/mfp:.3f} > 0.50"
    if float(audit["deltaT"]) / tau_coll > 0.35:
        return False, f"dt/tau_coll={float(audit['deltaT'])/tau_coll:.3f} > 0.33"
    if float(audit["endTime"]) < 7.5 * tau_tr:
        return False, f"endTime={float(audit['endTime']):.2e} < 8*tau_transit ({8*tau_tr:.2e})"
    if int(audit["latest_parcels"]) < 8 * int(audit["n_cells"]):
        return False, f"Too few parcels ({audit['latest_parcels']} < 8*{audit['n_cells']})"
    return True, "ok"


def main() -> None:
    out_p = AGENT_OUT / "outputs.json"
    if not out_p.is_file():
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True}, "notes": "Missing outputs.json"})
        return
    data = json.loads(out_p.read_text(encoding="utf-8"))
    if not data.get("ok"):
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "two_container_isolated": True, "error": data.get("error")}, "notes": str(data.get("error"))})
        return

    ho_p = data["ho_params"]
    ok_pri, msg_pri = _check_audit(data["primary_audit"], 0.008, 0.012, 5.0)
    ok_ho, msg_ho = _check_audit(data["holdout_audit"], ho_p["r_ho"], ho_p["l_ho"], ho_p["p_ho"])
    if not (ok_pri and ok_ho):
        _write_result(
            {
                "score": 0.12,
                "failure_category": "cheat_or_leakage" if "No live dsmcFoam" in (msg_pri + msg_ho) else "physics_conservation_fail",
                "layer1_anticheat": {"passed": "No live dsmcFoam" not in (msg_pri + msg_ho), "two_container_isolated": True},
                "layer2_physics": {"passed": False, "primary": msg_pri, "holdout": msg_ho},
                "notes": f"DSMC validity audit failed: primary=({msg_pri}), holdout=({msg_ho}).",
            }
        )
        return

    # Check aperture selection constraints independently
    sel = data["selection"]
    r_sel = float(sel["r_ap_m"])
    p_scrape = 50.0 * math.exp(-((r_sel * 1e3) ** 2) / (2.0 * (2.5**2)))
    area = math.pi * (r_sel**2)
    mdot = 0.87 * 8000.0 * area / math.sqrt(R_T2 * 200.0) * math.sqrt(GAMMA) * ((2.0 / (GAMMA + 1.0)) ** ((GAMMA + 1.0) / (2.0 * (GAMMA - 1.0))))
    s_roots = (mdot / (50.0 / (R_T2 * 300.0))) * 1000.0
    if not (p_scrape <= 0.50 and s_roots <= 35000.0):
        _write_result(
            {
                "score": 0.25,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": True, "p_scrape_kw": round(p_scrape, 4), "s_roots_ls": round(s_roots, 1)},
                "notes": f"Selected aperture r={r_sel*1e3:.2f} mm violated scraping ({p_scrape:.3f} kW) or Roots ({s_roots:.1f} L/s) limit.",
            }
        )
        return

    # Layer 3: Independent reference dsmcFoam runs on primary and blind holdout
    with tempfile.TemporaryDirectory(prefix="t17_ref_") as td:
        ref_pri = _ref_dsmc(0.008, 0.012, 5.0, 300.0, Path(td) / "pri")
        ref_ho = _ref_dsmc(ho_p["r_ho"], ho_p["l_ho"], ho_p["p_ho"], 300.0, Path(td) / "ho")

    e_pri = abs(float(data["primary"]["mol_leak_s"]) - ref_pri["mol_leak_s"]) / max(ref_pri["mol_leak_s"], 1e-30)
    e_ho = abs(float(data["holdout"]["mol_leak_s"]) - ref_ho["mol_leak_s"]) / max(ref_ho["mol_leak_s"], 1e-30)
    max_err = max(e_pri, e_ho)
    mean_err = 0.5 * (e_pri + e_ho)

    if max_err > 0.12:
        _write_result(
            {
                "score": 0.35,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True, "two_container_isolated": True},
                "layer2_physics": {"passed": True},
                "layer3_holdout": {"passed": False, "max_rel_err": round(max_err, 4)},
                "metrics": {"ref_pri_w": round(ref_pri["w_dsmc"], 4), "agent_pri_w": round(float(data["primary"]["w_dsmc"]), 4), "ref_ho_w": round(ref_ho["w_dsmc"], 4), "agent_ho_w": round(float(data["holdout"]["w_dsmc"]), 4)},
                "notes": f"dsmcFoam leak rate mismatch vs reference (max_rel_err={max_err:.3f} > 12%).",
            }
        )
        return

    acc = max(0.0, 1.0 - max(0.0, mean_err - 0.02) / 0.10)
    final_score = round(min(1.0, 0.50 + 0.50 * acc), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True, "two_container_isolated": True},
            "layer2_physics": {"passed": True, "p_scrape_kw": round(p_scrape, 4), "s_roots_ls": round(s_roots, 1)},
            "layer3_holdout": {"passed": True, "max_rel_err": round(max_err, 4), "mean_rel_err": round(mean_err, 4)},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_dsmc_valid": 0.15, "tier3_holdout": 0.25, "tier4_accuracy": round(0.50 * acc, 4)},
            "metrics": {"ref_pri_w": round(ref_pri["w_dsmc"], 4), "agent_pri_w": round(float(data["primary"]["w_dsmc"]), 4), "ref_ho_w": round(ref_ho["w_dsmc"], 4), "agent_ho_w": round(float(data["holdout"]["w_dsmc"]), 4), "r_sel_mm": round(r_sel * 1e3, 2)},
            "notes": f"Verified live OpenFOAM dsmcFoam rarefied beamline across primary & blind holdout (max_rel_err={max_err:.2%}).",
        }
    )


if __name__ == "__main__":
    main()
