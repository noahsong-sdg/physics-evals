"""4-layer deterministic verifier for t08_openmc_hts_shielding.

Executes inside locked `marathon-neutronics:latest` with `/nuclear-data` mounted read-only.
Layer 1: Reads ONLY `/submission/shield_design.json` (pure declarative JSON, zero untrusted code).
Layer 2: Volume-fraction conservation (`sum == 1.0`), coupled n+gamma (`photon_transport=True`)
         MC convergence, and physical non-negative heating/flux.
Layer 3: Blind holdout on unseen `ENDF/B-VIII.0` library (`JENDL-5` primary):
         requires heating <= 5.0 mW/cm^3 AND REBCO fast-fluence lifetime >= 1.0 FPY on BOTH.
Layer 4: Tiered dense reward [0.0, 1.0] rewarding compact shield thickness (`total_thickness_cm`).
"""

from __future__ import annotations

import json
import math
import os
import resource
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import openmc

NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

R_CHAMBER_CM = 30.0
COIL_THICK_CM = 5.0
Z_HALF_CM = 50.0  # Reflective axial band of height 100 cm -> S_tot = S_LINE_N_CM_S * 100 cm
S_LINE_N_CM_S = 1.0e15
S_TOT_N_S = S_LINE_N_CM_S * (2.0 * Z_HALF_CM)
EV_TO_J = 1.602176634e-19
SEC_PER_YR = 365.25 * 86400.0
REBCO_FLUENCE_LIM_N_CM2 = 3.0e18


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate_cfg(cfg: Dict[str, Any]) -> Tuple[bool, str]:
    for k in ("total_thickness_cm", "wc_vol_frac", "b4c_vol_frac", "h2o_vol_frac", "pb_liner_cm"):
        if k not in cfg:
            return False, f"Missing key {k}"
    t = float(cfg["total_thickness_cm"])
    wc = float(cfg["wc_vol_frac"])
    b4c = float(cfg["b4c_vol_frac"])
    h2o = float(cfg["h2o_vol_frac"])
    pb = float(cfg["pb_liner_cm"])
    if not (15.0 <= t <= 50.0):
        return False, f"total_thickness_cm={t} outside [15, 50]"
    if not (0.0 <= pb <= 8.0 and pb < t - 1.0):
        return False, f"pb_liner_cm={pb} invalid"
    if any(x < 0.0 or x > 1.0 for x in (wc, b4c, h2o)):
        return False, "volume fractions must be in [0, 1]"
    if not math.isclose(wc + b4c + h2o, 1.0, abs_tol=1e-4):
        return False, f"volume fractions sum to {wc+b4c+h2o:.5f} != 1.0"
    return True, "ok"


def _run_shielding(cfg: Dict[str, Any], xs_xml: Path, work_dir: Path, seed: int) -> Dict[str, float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)

    t_tot = float(cfg["total_thickness_cm"])
    pb_cm = float(cfg["pb_liner_cm"])
    core_cm = t_tot - pb_cm
    wc_f = float(cfg["wc_vol_frac"])
    b4c_f = float(cfg["b4c_vol_frac"])
    h2o_f = float(cfg["h2o_vol_frac"])

    # Build composite shield via OpenMC Material.mix_materials (exact volume-fraction mixing)
    m_wc = openmc.Material(name="wc")
    m_wc.set_density("g/cm3", 15.63)
    m_wc.add_element("W", 1.0, "ao")
    m_wc.add_element("C", 1.0, "ao")

    m_b4c = openmc.Material(name="b4c")
    m_b4c.set_density("g/cm3", 2.52)
    m_b4c.add_element("B", 4.0, "ao")
    m_b4c.add_element("C", 1.0, "ao")

    m_h2o = openmc.Material(name="h2o")
    m_h2o.set_density("g/cm3", 1.00)
    m_h2o.add_element("H", 2.0, "ao")
    m_h2o.add_element("O", 1.0, "ao")

    parts, fracs = [], []
    for mat, f in ((m_wc, wc_f), (m_b4c, b4c_f), (m_h2o, h2o_f)):
        if f > 1e-6:
            parts.append(mat)
            fracs.append(f)
    m_shield = openmc.Material.mix_materials(parts, fracs, "vo", name="composite_shield") if len(parts) > 1 else parts[0]

    m_pb = openmc.Material(name="pb_liner")
    m_pb.set_density("g/cm3", 11.34)
    m_pb.add_element("Pb", 1.0, "ao")

    # Homogenized REBCO HTS winding pack (Cu/Hastelloy-C276/REBCO)
    m_hts = openmc.Material(name="hts_coil")
    m_hts.set_density("g/cm3", 8.4)
    m_hts.add_element("Cu", 0.55, "wo")
    m_hts.add_element("Ni", 0.25, "wo")
    m_hts.add_element("Cr", 0.10, "wo")
    m_hts.add_element("Mo", 0.08, "wo")
    m_hts.add_element("Fe", 0.02, "wo")

    r0 = openmc.ZCylinder(r=R_CHAMBER_CM)
    r1 = openmc.ZCylinder(r=R_CHAMBER_CM + core_cm)
    r2 = openmc.ZCylinder(r=R_CHAMBER_CM + t_tot)
    r3 = openmc.ZCylinder(r=R_CHAMBER_CM + t_tot + COIL_THICK_CM, boundary_type="vacuum")
    z_lo = openmc.ZPlane(z0=-Z_HALF_CM, boundary_type="reflective")
    z_hi = openmc.ZPlane(z0=Z_HALF_CM, boundary_type="reflective")
    zb = +z_lo & -z_hi

    cells = [openmc.Cell(name="plasma_void", region=-r0 & zb)]
    mats_list = [m_shield, m_hts]
    if pb_cm > 1e-4:
        cells.append(openmc.Cell(name="shield_core", region=+r0 & -r1 & zb, fill=m_shield))
        cells.append(openmc.Cell(name="pb_liner", region=+r1 & -r2 & zb, fill=m_pb))
        mats_list.append(m_pb)
    else:
        cells.append(openmc.Cell(name="shield_core", region=+r0 & -r2 & zb, fill=m_shield))
    c_coil = openmc.Cell(name="hts_coil", region=+r2 & -r3 & zb, fill=m_hts)
    cells.append(c_coil)

    coil_vol_cm3 = math.pi * ((R_CHAMBER_CM + t_tot + COIL_THICK_CM) ** 2 - (R_CHAMBER_CM + t_tot) ** 2) * (2.0 * Z_HALF_CM)

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.photon_transport = True
    settings.particles = 25000
    settings.batches = 10
    settings.seed = seed
    settings.temperature = {"method": "interpolation", "tolerance": 700.0}
    settings.output = {"tallies": False}

    src = openmc.IndependentSource()
    src.space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.Discrete([0.0], [1.0]),
        phi=openmc.stats.Uniform(0.0, 2.0 * math.pi),
        z=openmc.stats.Uniform(-Z_HALF_CM, Z_HALF_CM),
    )
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Discrete([14.1e6], [1.0])
    settings.source = src

    t_heat = openmc.Tally(name="coil_heating")
    t_heat.filters = [openmc.CellFilter([c_coil]), openmc.ParticleFilter(["neutron", "photon"])]
    t_heat.scores = ["heating"]

    t_fast = openmc.Tally(name="coil_fast_flux")
    t_fast.filters = [openmc.CellFilter([c_coil]), openmc.ParticleFilter(["neutron"]), openmc.EnergyFilter([0.1e6, 20.0e6])]
    t_fast.scores = ["flux"]

    model = openmc.Model(
        geometry=openmc.Geometry(cells),
        materials=openmc.Materials(mats_list),
        settings=settings,
        tallies=openmc.Tallies([t_heat, t_fast]),
    )
    cwd = os.getcwd()
    try:
        os.chdir(work_dir)
        sp_path = model.run(output=False)
        with openmc.StatePoint(str(sp_path)) as sp:
            df_h = sp.get_tally(name="coil_heating").get_pandas_dataframe()
            # heating is in eV / src_particle -> multiply by EV_TO_J * S_TOT_N_S * 1e3 / coil_vol_cm3 -> mW/cm^3
            scale_mw_cm3 = EV_TO_J * S_TOT_N_S * 1.0e3 / coil_vol_cm3
            heat_n = float(df_h[df_h["particle"] == "neutron"]["mean"].sum()) * scale_mw_cm3
            heat_g = float(df_h[df_h["particle"] == "photon"]["mean"].sum()) * scale_mw_cm3
            heat_tot = heat_n + heat_g
            heat_sd = float(math.sqrt((df_h["std. dev."] ** 2).sum())) * scale_mw_cm3

            df_f = sp.get_tally(name="coil_fast_flux").get_pandas_dataframe()
            # flux tally is track-length [cm / src_particle] -> * S_TOT_N_S / coil_vol_cm3 -> n/(cm^2*s)
            fast_flux = float(df_f["mean"].sum()) * S_TOT_N_S / coil_vol_cm3
            fast_sd = float(math.sqrt((df_f["std. dev."] ** 2).sum())) * S_TOT_N_S / coil_vol_cm3

        lifetime_fpy = REBCO_FLUENCE_LIM_N_CM2 / max(fast_flux * SEC_PER_YR, 1.0e-30)
        return {
            "heating_mw_cm3": round(heat_tot, 4),
            "heating_sd_mw_cm3": round(heat_sd, 4),
            "photon_heat_frac": round(heat_g / max(heat_tot, 1e-12), 4),
            "fast_flux_n_cm2_s": fast_flux,
            "lifetime_fpy": round(lifetime_fpy, 3),
            "heat_rel_err": round(heat_sd / max(heat_tot, 1e-12), 4),
            "fast_rel_err": round(fast_sd / max(fast_flux, 1e-12), 4),
        }
    finally:
        os.chdir(cwd)


def main() -> None:
    try:
        cfg = json.loads((SUBMISSION_DIR / "shield_design.json").read_text(encoding="utf-8"))
        ok, msg = _validate_cfg(cfg)
        if not ok:
            raise ValueError(msg)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "error": str(exc)}, "notes": str(exc)})
        return

    score = 0.10
    jendl_xs = NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml"
    endf_xs = NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml"

    with tempfile.TemporaryDirectory(prefix="t08_hts_") as tmp_str:
        tmp = Path(tmp_str)
        try:
            j5 = _run_shielding(cfg, jendl_xs, tmp / "j5", seed=HIDDEN_SEED)
            e8 = _run_shielding(cfg, endf_xs, tmp / "e8", seed=HIDDEN_SEED + 23)
        except Exception as exc:
            _write_result({"score": score, "failure_category": "runtime_error", "layer1_anticheat": {"passed": True}, "notes": str(exc)})
            return

    # Layer 2: Strict MC statistical convergence gate (rejects zero-hit thick shields!)
    mc_ok = (
        j5["heating_mw_cm3"] > 0.0
        and e8["heating_mw_cm3"] > 0.0
        and 0.0 < j5["heat_rel_err"] < 0.15
        and 0.0 < e8["heat_rel_err"] < 0.15
        and 0.0 < j5["fast_rel_err"] < 0.15
        and 0.0 < e8["fast_rel_err"] < 0.15
    )
    if not mc_ok:
        _write_result(
            {
                "score": 0.15,
                "failure_category": "physics_conservation_fail",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "mc_ok": False},
                "metrics": {"jendl5": j5, "endfb80_holdout": e8},
                "notes": "Coupled n+gamma MC tally failed convergence (<15% rel_err) or hit zero-score floor.",
            }
        )
        return

    score = 0.25
    max_heat = max(j5["heating_mw_cm3"], e8["heating_mw_cm3"])
    min_life = min(j5["lifetime_fpy"], e8["lifetime_fpy"])

    hard_ok = (max_heat <= 5.0) and (min_life >= 1.0)
    if not hard_ok:
        # Pure water / under-shielded fails hard (<= 0.12 if >10x over heating limit)
        partial = 0.12 if (max_heat > 50.0 or min_life < 0.1) else 0.30
        _write_result(
            {
                "score": partial,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": True},
                "layer3_holdout": {"passed": False, "max_heating_mw_cm3": max_heat, "min_lifetime_fpy": min_life},
                "metrics": {"jendl5": j5, "endfb80_holdout": e8},
                "notes": f"HTS shielding limits violated: max_heat={max_heat:.2f} mW/cm^3 (need <=5.0), min_life={min_life:.3f} FPY (need >=1.0).",
            }
        )
        return

    # Tier 3 (0.50) + Tier 4 Pareto score rewarding compact shield thickness (<= 36 cm saturates!)
    t_tot = float(cfg["total_thickness_cm"])
    compact_bonus = min(1.0, max(0.0, (50.0 - t_tot) / (50.0 - 36.0)))
    final_score = round(min(1.0, 0.50 + 0.50 * compact_bonus), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "j5_photon_heat_frac": j5["photon_heat_frac"]},
            "layer3_holdout": {"passed": True, "max_heating_mw_cm3": max_heat, "min_lifetime_fpy": min_life},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_mc": 0.15, "tier3_limits": 0.25, "tier4_compact": round(0.50 * compact_bonus, 4)},
            "metrics": {"jendl5": j5, "endfb80_holdout": e8, "total_thickness_cm": t_tot},
            "notes": f"Verified coupled n+gamma 20 T REBCO HTS shielding ({t_tot:.1f} cm, heat={max_heat:.2f} mW/cm^3, life={min_life:.2f} FPY).",
        }
    )


if __name__ == "__main__":
    main()
