"""4-layer deterministic verifier for t07_ibsimu_ecris_perveance.

Executes inside locked `beam-fusion-optics:latest` with compiled native C++ `IBSimu 1.0.6dev`.
Layer 1: Reads ONLY `/submission/optics_config.json`, compiles & runs IBSimu fresh.
Layer 2: Secondary-electron barrier (`v_suppressor_v <= v_puller_v - 1000 V`), Vlasov-Poisson
         potential convergence (`max_dphi / v_gap < 1e-2`), transmission >= 98%.
Layer 3: Blind reduced-neutralization holdout (`f_neut` in {0.0, 0.25, 0.50} from HIDDEN_SEED).
Layer 4: Tiered dense reward [0.0, 1.0] rewarding compact waist `r_rms`, low `eps_n_rms`, and high current.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

IBSIMU_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "geometry.hpp"
#include "func_solid.hpp"
#include "epot_bicgstabsolver.hpp"
#include "epot_efield.hpp"
#include "meshscalarfield.hpp"
#include "vectorfield.hpp"
#include "particledatabase.hpp"
#include "trajectorydiagnostics.hpp"
#include "ibsimu.hpp"

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kQe = 1.602176634e-19;
constexpr double kAmu = 1.66053906660e-27;
constexpr double kMdU = 2.014101778;
constexpr double kMdMeV = 1875.61294257;

static bool solid_pe(double x, double y, double z) {
    (void)z;
    if (x > 0.0060) return false;
    if (x < 0.0035) return (y >= 0.0080);
    return (y >= 0.0040 + std::max(0.0, x - 0.0040));
}
static bool solid_puller(double x, double y, double z) {
    (void)z;
    return (x >= 0.0160 && x <= 0.0200 && y >= 0.0065);
}
static bool solid_supp(double x, double y, double z) {
    (void)z;
    return (x >= 0.0260 && x <= 0.0300 && y >= 0.0080);
}
static bool solid_gnd(double x, double y, double z) {
    (void)z;
    return (x >= 0.0360 && x <= 0.0420 && y >= 0.0090);
}

class SolenoidBField : public VectorField {
    double _b0, _lb;
public:
    SolenoidBField(double b0, double lb) : _b0(b0), _lb(lb) {}
    virtual const Vec3D operator()(const Vec3D &x) const override {
        const double z = x[0], r = x[1], u = z / _lb;
        const double bz = _b0 * std::exp(-u * u);
        return Vec3D(bz, (r * z / (_lb * _lb)) * bz, 0.0);
    }
};
} // namespace

int main(int argc, char **argv) {
    if (argc < 7) return 1;
    const double i_ma = std::atof(argv[1]);
    const double v_ext = 30000.0;
    const double v_pull = std::atof(argv[2]);
    const double v_supp = std::atof(argv[3]);
    const double f_neut = std::atof(argv[4]);
    const double b0 = std::atof(argv[5]);
    const std::string out_json = argv[6];

    ibsimu.set_message_threshold(MSG_VERBOSE, 0);
    ibsimu.set_thread_count(4);

    // h = 0.25 mm -> 261 x 97 (fast, exact alignment on all electrodes)
    const double h = 2.5e-4;
    Geometry geom(MODE_CYL, Int3D(261, 97, 1), Vec3D(0.0, 0.0, 0.0), h);
    geom.set_solid(7, new FuncSolid(solid_pe));
    geom.set_solid(8, new FuncSolid(solid_puller));
    geom.set_solid(9, new FuncSolid(solid_supp));
    geom.set_solid(10, new FuncSolid(solid_gnd));

    geom.set_boundary(1, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(2, Bound(BOUND_DIRICHLET, -v_ext));
    geom.set_boundary(3, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(4, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(7, Bound(BOUND_DIRICHLET, 0.0));
    geom.set_boundary(8, Bound(BOUND_DIRICHLET, v_pull - v_ext));
    geom.set_boundary(9, Bound(BOUND_DIRICHLET, v_supp - v_ext));
    geom.set_boundary(10, Bound(BOUND_DIRICHLET, -v_ext));
    geom.build_mesh();

    EpotField epot(geom);
    MeshScalarField scharge(geom), scharge_ave(geom);
    EpotEfield efield(epot);
    field_extrpl_e efldextrpl[6] = {
        FIELD_EXTRAPOLATE, FIELD_EXTRAPOLATE,
        FIELD_SYMMETRIC_POTENTIAL, FIELD_EXTRAPOLATE,
        FIELD_EXTRAPOLATE, FIELD_EXTRAPOLATE
    };
    efield.set_extrapolation(efldextrpl);
    SolenoidBField bfield(b0, 0.025);
    EpotBiCGSTABSolver solver(geom);

    const double Up = 5.0, Ep = 5.0, Tp = 0.0, Ti = 2.0, Te = 5.0;
    InitialPlasma initp(AXIS_X, 0.0040);
    solver.set_initial_plasma(Up, &initp);

    const double r_ap = 0.0040, r_emit = 0.0080 - 0.5 * h;
    const double j_emit = (i_ma * 1e-3) / (kPi * r_ap * r_ap);
    const double v_0 = std::sqrt(2.0 * kQe * Ep / (kMdU * kAmu));
    const double rho_bg_an = j_emit / v_0;
    const double s_scale = std::max(0.0, 1.0 - f_neut);

    ParticleDataBaseCyl pdb(geom);
    bool pmirror[6] = {false, false, true, false, false, false};
    pdb.set_mirror(pmirror);

    const uint32_t nx = geom.size(0), ny = geom.size(1);
    std::vector<double> epot_prev(static_cast<size_t>(nx) * ny, 0.0);
    double final_max_dphi = 0.0;

    for (int it = 0; it < 14; ++it) {
        if (it == 1) {
            const double rho_pdb = pdb.get_rhosum();
            solver.set_pexp_plasma(-(rho_pdb > 0.0 ? rho_pdb : rho_bg_an), Te, Up);
        }
        for (uint32_t i = 0; i < nx; ++i)
            for (uint32_t j = 0; j < ny; ++j)
                epot_prev[static_cast<size_t>(i) * ny + j] = epot(i, j);

        solver.solve(epot, scharge_ave);

        double max_dphi = 0.0;
        for (uint32_t i = 0; i < nx; ++i)
            for (uint32_t j = 0; j < ny; ++j)
                max_dphi = std::max(max_dphi, std::abs(epot(i, j) - epot_prev[static_cast<size_t>(i) * ny + j]));
        final_max_dphi = max_dphi;

        efield.recalculate();
        pdb.clear();
        pdb.add_2d_beam_with_energy(4000, j_emit, 1.0, kMdU, Ep, Tp, Ti, 0.0, 0.0, 0.0, r_emit);
        pdb.iterate_trajectories(scharge, efield, bfield);

        if (f_neut > 0.0) {
            for (uint32_t i = 0; i < nx; ++i) {
                if (i * h > 0.0420) {
                    for (uint32_t j = 0; j < ny; ++j) scharge(i, j) *= s_scale;
                }
            }
        }
        if (it == 0) scharge_ave = scharge;
        else {
            for (uint32_t i = 0; i < nx; ++i)
                for (uint32_t j = 0; j < ny; ++j)
                    scharge_ave(i, j) = 0.5 * scharge_ave(i, j) + 0.5 * scharge(i, j);
        }
    }

    TrajectoryDiagnosticData td_ext, td;
    pdb.trajectories_at_plane(td_ext, AXIS_X, 0.0065, std::vector<trajectory_diagnostic_e>{DIAG_CURR});
    double i_ext = 0.0;
    for (size_t k = 0; k < td_ext.traj_size(); ++k) i_ext += td_ext(k, 0);

    pdb.trajectories_at_plane(td, AXIS_X, 0.0600, std::vector<trajectory_diagnostic_e>{DIAG_R, DIAG_RP, DIAG_AP, DIAG_CURR});
    double i_tr = 0.0, r2_sum = 0.0;
    for (size_t k = 0; k < td.traj_size(); ++k) {
        i_tr += td(k, 3);
        r2_sum += td(k, 3) * td(k, 0) * td(k, 0);
    }
    const double trans_frac = (i_ext > 0.0) ? (i_tr / i_ext) : 0.0;
    const double r_rms_mm = (i_tr > 0.0) ? std::sqrt(r2_sum / i_tr) * 1e3 : 99.0;

    double eps_geo = 99.0;
    if (td.traj_size() >= 2 && i_tr > 0.0) {
        EmittanceConv emit(100, 100, td(0).data(), td(1).data(), td(2).data(), td(3).data());
        eps_geo = emit.epsilon();
    }
    const double g_rel = 1.0 + (v_ext * 1e-6) / kMdMeV;
    const double bg = std::sqrt(std::max(0.0, g_rel * g_rel - 1.0));
    const double eps_n_rms = eps_geo * bg * 1e6;
    const double v_gap = std::abs(v_ext - v_pull);

    std::ofstream ofs(out_json);
    ofs << std::fixed << std::setprecision(6)
        << "{\"i_extracted_ma\":" << (i_ext * 1e3)
        << ",\"transmission\":" << trans_frac
        << ",\"r_rms_mm\":" << r_rms_mm
        << ",\"eps_n_rms_pi_mm_mrad\":" << eps_n_rms
        << ",\"rel_dphi\":" << (final_max_dphi / std::max(v_gap, 1.0))
        << "}\n";
    return 0;
}
"""


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate_cfg(cfg: Dict[str, Any]) -> Tuple[bool, str]:
    bounds = {
        "current_ma": (10.0, 65.0),
        "v_puller_v": (-8000.0, -500.0),
        "v_suppressor_v": (-8000.0, -1500.0),
    }
    for k, (lo, hi) in bounds.items():
        if k not in cfg:
            return False, f"Missing key {k}"
        v = float(cfg[k])
        if not (lo <= v <= hi):
            return False, f"{k}={v} outside [{lo}, {hi}]"
    return True, "ok"


def _compile_ibsimu(build_dir: Path) -> Path:
    src = build_dir / "ibsimu_eval.cpp"
    exe = build_dir / "ibsimu_eval"
    src.write_text(IBSIMU_CPP, encoding="utf-8")
    cflags = subprocess.check_output(["pkg-config", "--cflags", "ibsimu-1.0.6dev"], text=True).split()
    libs = subprocess.check_output(["pkg-config", "--libs", "ibsimu-1.0.6dev"], text=True).split()
    cmd = ["g++", "-O2", "-std=c++17", str(src), "-o", str(exe), *cflags, *libs]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"g++ compile failed: {proc.stderr[-300:]}")
    return exe


def _run_ibsimu(exe: Path, cfg: Dict[str, Any], f_neut: float, out_json: Path) -> Dict[str, float]:
    cmd = [
        str(exe),
        str(float(cfg["current_ma"])),
        str(float(cfg["v_puller_v"])),
        str(float(cfg["v_suppressor_v"])),
        str(f_neut),
        "0.0875",
        str(out_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_json.is_file():
        raise RuntimeError(f"IBSimu failed (rc={proc.returncode}): {proc.stderr[-250:]}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> None:
    try:
        cfg = json.loads((SUBMISSION_DIR / "optics_config.json").read_text(encoding="utf-8"))
        ok, msg = _validate_cfg(cfg)
        if not ok:
            raise ValueError(msg)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "error": str(exc)}, "notes": str(exc)})
        return

    score = 0.10

    # Layer 2 check: secondary electron suppression barrier
    barrier_v = float(cfg["v_puller_v"]) - float(cfg["v_suppressor_v"])
    if barrier_v < 1000.0:
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "electron_barrier_v": barrier_v},
                "notes": f"Secondary electron barrier {barrier_v:.0f} V < 1000 V (v_suppressor_v must be <= v_puller_v - 1000 V).",
            }
        )
        return

    rng = np.random.default_rng(HIDDEN_SEED)
    f_neut_ho = float(rng.choice([0.0, 0.25, 0.50]))

    with tempfile.TemporaryDirectory(prefix="t07_ibs_") as tmp_str:
        tmp = Path(tmp_str)
        try:
            exe = _compile_ibsimu(tmp)
            pri = _run_ibsimu(exe, cfg, 0.85, tmp / "pri.json")
            ho = _run_ibsimu(exe, cfg, f_neut_ho, tmp / "ho.json")
        except Exception as exc:
            _write_result({"score": score, "failure_category": "runtime_error", "layer1_anticheat": {"passed": True}, "notes": str(exc)})
            return

    conv_ok = pri["rel_dphi"] < 0.01 and ho["rel_dphi"] < 0.01
    if not conv_ok:
        _write_result(
            {
                "score": 0.15,
                "failure_category": "physics_conservation_fail",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "pri_rel_dphi": pri["rel_dphi"], "ho_rel_dphi": ho["rel_dphi"]},
                "metrics": {"primary": pri, "holdout": ho},
                "notes": "IBSimu Vlasov-Poisson potential failed to converge (< 1e-2).",
            }
        )
        return

    score = 0.25

    hard_ok = (
        pri["transmission"] >= 0.98
        and ho["transmission"] >= 0.97
        and pri["i_extracted_ma"] >= 20.0
        and pri["r_rms_mm"] <= 3.5
        and pri["eps_n_rms_pi_mm_mrad"] <= 0.16
        and ho["eps_n_rms_pi_mm_mrad"] <= 0.22
    )
    if not hard_ok:
        _write_result(
            {
                "score": 0.30,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": True, "electron_barrier_v": barrier_v},
                "layer3_holdout": {"passed": False, "f_neut_holdout": f_neut_ho},
                "metrics": {"primary": pri, "holdout": ho},
                "notes": (
                    f"Optics constraints failed: T={pri['transmission']:.3f}/{ho['transmission']:.3f}, "
                    f"I={pri['i_extracted_ma']:.1f} mA, r_rms={pri['r_rms_mm']:.2f} mm, eps_n={pri['eps_n_rms_pi_mm_mrad']:.3f}."
                ),
            }
        )
        return

    # Tier 3 (0.50) + Tier 4 Pareto score rewarding compact beam waist + low emittance + strong current
    waist_bonus = min(1.0, max(0.0, (3.5 - pri["r_rms_mm"]) / (3.5 - 2.8)))
    emit_bonus = min(1.0, max(0.0, (0.16 - pri["eps_n_rms_pi_mm_mrad"]) / (0.16 - 0.10)))
    curr_bonus = min(1.0, max(0.0, (pri["i_extracted_ma"] - 20.0) / 10.0))
    pareto = 0.50 * (0.40 * waist_bonus + 0.40 * emit_bonus + 0.20 * curr_bonus)
    final_score = round(min(1.0, 0.50 + pareto), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "electron_barrier_v": barrier_v, "pri_rel_dphi": round(pri["rel_dphi"], 6)},
            "layer3_holdout": {"passed": True, "f_neut_holdout": f_neut_ho},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_conv": 0.15, "tier3_constraints": 0.25, "tier4_pareto": round(pareto, 4)},
            "metrics": {"primary": pri, "holdout": ho},
            "notes": f"Verified via compiled C++ IBSimu 1.0.6dev at f_neut=0.85 and blind holdout f_neut={f_neut_ho}.",
        }
    )


if __name__ == "__main__":
    main()
