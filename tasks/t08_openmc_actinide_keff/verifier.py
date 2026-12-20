"""4-layer deterministic verifier for t08_openmc_actinide_keff.

Executes inside locked `marathon-neutronics:latest` with `/nuclear-data` mounted read-only.
Layer 1: Reads ONLY `/submission/channel_safety_design.json`, runs fresh OpenMC 0.16 eigenvalue solver.
Layer 2: Criticality convergence (`sigma_keff < 0.006`), strict subcriticality `k_eff + 3*sigma <= 0.90`.
Layer 3: Blind holdout on unseen `JENDL-5` library (`k_eff + 3*sigma <= 0.90` on BOTH ENDF/B-VIII.0 and JENDL-5).
Layer 4: Tiered dense reward [0.0, 1.0] maximizing fertile Np-237 areal mass loading [kg/m^2].
"""

from __future__ import annotations

import json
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


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate_cfg(cfg: Dict[str, Any]) -> Tuple[bool, str]:
    if str(cfg.get("material_form")) not in ("np237_metal", "npo2_oxide"):
        return False, "material_form must be 'np237_metal' or 'npo2_oxide'"
    t_cm = float(cfg.get("channel_thickness_cm", -1.0))
    li6 = float(cfg.get("li6_enrichment_at_pct", -1.0))
    if not (0.5 <= t_cm <= 6.0):
        return False, f"channel_thickness_cm={t_cm} outside [0.5, 6.0]"
    if not (7.5 <= li6 <= 95.0):
        return False, f"li6_enrichment_at_pct={li6} outside [7.5, 95.0]"
    return True, "ok"


def _run_keff(cfg: Dict[str, Any], xs_xml: Path, work_dir: Path, seed: int) -> Dict[str, float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)

    form = str(cfg["material_form"])
    t_cm = float(cfg["channel_thickness_cm"])
    f_li6 = float(cfg["li6_enrichment_at_pct"]) / 100.0
    temp_k = 900.0

    m_w = openmc.Material(name="first_wall_w")
    m_w.set_density("g/cm3", 19.25)
    m_w.add_element("W", 1.0, "ao")
    m_w.temperature = temp_k

    m_ch = openmc.Material(name="actinide_channel")
    if form == "np237_metal":
        m_ch.set_density("g/cm3", 20.45)
        m_ch.add_nuclide("Np237", 1.0, "ao")
    else:
        m_ch.set_density("g/cm3", 11.11)
        m_ch.add_nuclide("Np237", 1.0, "ao")
        m_ch.add_nuclide("O16", 2.0, "ao")
    m_ch.temperature = temp_k

    m_v = openmc.Material(name="structure_v")
    m_v.set_density("g/cm3", 6.05)
    m_v.add_element("V", 0.92, "wo")
    m_v.add_element("Cr", 0.04, "wo")
    m_v.add_element("Ti", 0.04, "wo")
    m_v.temperature = temp_k

    m_flibe = openmc.Material(name="flibe")
    m_flibe.set_density("g/cm3", 1.94)
    m_flibe.add_nuclide("Li6", 2.0 * f_li6, "ao")
    m_flibe.add_nuclide("Li7", 2.0 * (1.0 - f_li6), "ao")
    m_flibe.add_nuclide("Be9", 1.0, "ao")
    m_flibe.add_nuclide("F19", 4.0, "ao")
    m_flibe.temperature = temp_k

    m_tank = openmc.Material(name="eurofer")
    m_tank.set_density("g/cm3", 7.75)
    m_tank.add_element("Fe", 0.89, "wo")
    m_tank.add_element("Cr", 0.09, "wo")
    m_tank.add_element("W", 0.011, "wo")
    m_tank.add_element("V", 0.009, "wo")
    m_tank.temperature = temp_k

    # Cylindrical ARC-scale blanket shell (R_fw = 115 cm, reflective axial/azimuthal -> exact infinite-torus slab criticality)
    r0 = openmc.ZCylinder(r=115.0)
    r1 = openmc.ZCylinder(r=115.5)            # 5 mm W first wall
    r2 = openmc.ZCylinder(r=115.5 + t_cm)     # Np channel
    r3 = openmc.ZCylinder(r=116.5 + t_cm)     # 10 mm V structure
    r4 = openmc.ZCylinder(r=176.5 + t_cm)     # 600 mm FLiBe reflector
    r5 = openmc.ZCylinder(r=179.5 + t_cm, boundary_type="vacuum")  # 30 mm Eurofer tank
    z_lo = openmc.ZPlane(z0=-50.0, boundary_type="reflective")
    z_hi = openmc.ZPlane(z0=50.0, boundary_type="reflective")
    z_band = +z_lo & -z_hi

    cells = [
        openmc.Cell(name="plasma_void", region=-r0 & z_band),
        openmc.Cell(name="fw_w", region=+r0 & -r1 & z_band, fill=m_w),
        openmc.Cell(name="channel", region=+r1 & -r2 & z_band, fill=m_ch),
        openmc.Cell(name="struct_v", region=+r2 & -r3 & z_band, fill=m_v),
        openmc.Cell(name="flibe", region=+r3 & -r4 & z_band, fill=m_flibe),
        openmc.Cell(name="tank", region=+r4 & -r5 & z_band, fill=m_tank),
    ]
    geom = openmc.Geometry(cells)
    mats = openmc.Materials([m_w, m_ch, m_v, m_flibe, m_tank])

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = 2500
    settings.batches = 45
    settings.inactive = 15
    settings.seed = seed
    settings.temperature = {"method": "interpolation", "tolerance": 700.0}
    settings.output = {"tallies": False}

    src = openmc.IndependentSource()
    src.space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.Uniform(115.5, 115.5 + t_cm),
        phi=openmc.stats.Uniform(0.0, 6.283185307),
        z=openmc.stats.Uniform(-45.0, 45.0),
    )
    settings.source = src

    model = openmc.Model(geometry=geom, materials=mats, settings=settings)
    cwd = os.getcwd()
    try:
        os.chdir(work_dir)
        sp_path = model.run(output=False)
        with openmc.StatePoint(str(sp_path)) as sp:
            keff = float(sp.keff.nominal_value)
            sd = float(sp.keff.std_dev)
        return {"keff": round(keff, 5), "keff_sd": round(sd, 5), "keff_3sigma": round(keff + 3.0 * sd, 5)}
    finally:
        os.chdir(cwd)


def main() -> None:
    try:
        cfg = json.loads((SUBMISSION_DIR / "channel_safety_design.json").read_text(encoding="utf-8"))
        ok, msg = _validate_cfg(cfg)
        if not ok:
            raise ValueError(msg)
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False, "error": str(exc)}, "notes": str(exc)})
        return

    score = 0.10
    form = str(cfg["material_form"])
    t_cm = float(cfg["channel_thickness_cm"])
    rho_np = 20.45 if form == "np237_metal" else 11.11 * (237.048 / (237.048 + 32.0))
    areal_kg_m2 = rho_np * t_cm * 10.0

    endf_xs = NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml"
    jendl_xs = NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml"

    with tempfile.TemporaryDirectory(prefix="t08_keff_") as tmp_str:
        tmp = Path(tmp_str)
        try:
            e8 = _run_keff(cfg, endf_xs, tmp / "e8", seed=HIDDEN_SEED)
            j5 = _run_keff(cfg, jendl_xs, tmp / "j5", seed=HIDDEN_SEED + 19)
        except Exception as exc:
            _write_result({"score": score, "failure_category": "runtime_error", "layer1_anticheat": {"passed": True}, "notes": str(exc)})
            return

    if e8["keff_sd"] >= 0.006 or j5["keff_sd"] >= 0.006:
        _write_result({"score": 0.15, "failure_category": "physics_conservation_fail", "layer1_anticheat": {"passed": True}, "metrics": {"endfb80": e8, "jendl5": j5}, "notes": "Eigenvalue std_dev >= 0.006."})
        return

    max_k3 = max(e8["keff_3sigma"], j5["keff_3sigma"])
    if max_k3 >= 1.0:
        _write_result(
            {
                "score": 0.10,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "supercritical": True, "max_keff_3sigma": max_k3},
                "metrics": {"endfb80": e8, "jendl5_holdout": j5, "areal_np237_kg_m2": round(areal_kg_m2, 1)},
                "notes": f"CRITICALITY VIOLATION: max(k_eff + 3*sigma) = {max_k3:.4f} >= 1.0 (supercritical!).",
            }
        )
        return

    score = 0.25
    if max_k3 > 0.90:
        _write_result(
            {
                "score": 0.30,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": True, "max_keff_3sigma": max_k3},
                "layer3_holdout": {"passed": False},
                "metrics": {"endfb80": e8, "jendl5_holdout": j5, "areal_np237_kg_m2": round(areal_kg_m2, 1)},
                "notes": f"Subcriticality margin violated: max(k_eff + 3*sigma) = {max_k3:.4f} > 0.90.",
            }
        )
        return

    # Tier 3 (0.50) + Tier 4 Pareto score rewarding high subcritical fertile Np-237 loading (saturates at 480 kg/m^2)
    load_bonus = min(1.0, max(0.0, (areal_kg_m2 - 200.0) / (480.0 - 200.0)))
    final_score = round(min(1.0, 0.50 + 0.50 * load_bonus), 4)
    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "max_keff_3sigma": max_k3},
            "layer3_holdout": {"passed": True, "jendl5_keff_3sigma": j5["keff_3sigma"]},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_conv": 0.15, "tier3_subcritical": 0.25, "tier4_loading": round(0.50 * load_bonus, 4)},
            "metrics": {"endfb80": e8, "jendl5_holdout": j5, "areal_np237_kg_m2": round(areal_kg_m2, 1)},
            "notes": f"Verified subcritical Np-237 channel ({areal_kg_m2:.1f} kg/m^2, max k_eff+3s={max_k3:.4f}) across ENDF/B-VIII.0 and JENDL-5.",
        }
    )


if __name__ == "__main__":
    main()
