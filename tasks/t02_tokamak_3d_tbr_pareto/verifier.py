"""4-layer deterministic verifier for t02_tokamak_3d_tbr_pareto.

Executes inside locked `marathon-neutronics:latest` with `/nuclear-data` mounted read-only.
Layer 1: Reads ONLY `/submission/blanket_config.json`, builds 3D Paramak + CadQuery + DAGMC fresh.
Layer 2: Geometry bounds, conformal DAGMC non-port leakage < 0.5%, MC rel_err < 2.5%.
Layer 3: Blind holdout on unseen `ENDF/B-VIII.0` library using identical built DAGMC mesh.
Layer 4: Tiered dense reward [0.0, 1.0].
"""

from __future__ import annotations

import json
import math
import os
import resource
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cadquery as cq
import numpy as np
import openmc
import paramak
from cad_to_dagmc import CadToDagmc
from paramak import LayerType

NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

# ARC-class fixed tokamak plasma & 3D engineering port parameters
MAJOR_R_CM = 420.0
MINOR_A_CM = 113.0
ELONGATION = 1.84
TRIANGULARITY = 0.33
PLASMA_GAP_CM = 2.0
SECTOR_ANGLE_DEG = 90.0
DIVERTOR_Z_CUT_CM = 195.0
PORT_TOROIDAL_DEG = 8.0
PORT_HALF_HEIGHT_CM = 45.0

# 1 GW_fus D-T = 3.5486e20 n/s -> 1.1198e28 n/(GW_fus*yr)
# Au197 mass per source-neutron Hg198(n,2n) reaction at 1 GW_fus*yr:
AU_KG_PER_GW_YR_PER_RXN = 3662.7


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate_config(cfg: Dict[str, Any]) -> Tuple[bool, str]:
    req = [
        "first_wall_w_cm",
        "inner_structure_v_cm",
        "channel_thickness_cm",
        "outer_structure_v_cm",
        "inboard_flibe_cm",
        "outboard_flibe_cm",
        "blanket_tank_eurofer_cm",
        "hg_at_pct",
        "hg198_enrichment_at_pct",
        "li6_enrichment_at_pct",
        "meshing_backend",
        "imprint",
        "min_mesh_size_cm",
        "max_mesh_size_cm",
        "sector_overhang_deg",
    ]
    for k in req:
        if k not in cfg:
            return False, f"Missing required key: {k}"
    if not (0.3 <= float(cfg["first_wall_w_cm"]) <= 3.0):
        return False, "first_wall_w_cm must be in [0.3, 3.0]"
    if not (0.5 <= float(cfg["inner_structure_v_cm"]) <= 5.0):
        return False, "inner_structure_v_cm must be in [0.5, 5.0]"
    if not (5.0 <= float(cfg["channel_thickness_cm"]) <= 35.0):
        return False, "channel_thickness_cm must be in [5.0, 35.0]"
    if not (1.0 <= float(cfg["outer_structure_v_cm"]) <= 6.0):
        return False, "outer_structure_v_cm must be in [1.0, 6.0]"
    if not (25.0 <= float(cfg["inboard_flibe_cm"]) <= 80.0):
        return False, "inboard_flibe_cm must be in [25.0, 80.0]"
    if not (30.0 <= float(cfg["outboard_flibe_cm"]) <= 100.0):
        return False, "outboard_flibe_cm must be in [30.0, 100.0]"
    if not (2.0 <= float(cfg["blanket_tank_eurofer_cm"]) <= 10.0):
        return False, "blanket_tank_eurofer_cm must be in [2.0, 10.0]"
    if not (25.0 <= float(cfg["hg_at_pct"]) <= 95.0):
        return False, "hg_at_pct must be in [25.0, 95.0]"
    if not (10.0 <= float(cfg["hg198_enrichment_at_pct"]) <= 95.0):
        return False, "hg198_enrichment_at_pct must be in [10.0, 95.0]"
    if not (7.5 <= float(cfg["li6_enrichment_at_pct"]) <= 95.0):
        return False, "li6_enrichment_at_pct must be in [7.5, 95.0]"
    if str(cfg["meshing_backend"]) not in ("gmsh", "cadquery"):
        return False, "meshing_backend must be 'gmsh' or 'cadquery'"

    ib_sum = (
        PLASMA_GAP_CM
        + float(cfg["first_wall_w_cm"])
        + float(cfg["inner_structure_v_cm"])
        + float(cfg["channel_thickness_cm"])
        + float(cfg["outer_structure_v_cm"])
        + float(cfg["inboard_flibe_cm"])
        + float(cfg["blanket_tank_eurofer_cm"])
    )
    center_hole = (MAJOR_R_CM - MINOR_A_CM) - ib_sum
    if center_hole < 20.0:
        return False, f"Inboard build leaves center_hole={center_hole:.1f} cm < 20 cm"
    return True, "ok"


def _build_dagmc(cfg: Dict[str, Any], out_dir: Path) -> Tuple[Path, float]:
    """Build 3D Paramak + CadQuery divertor/port geometry and export DAGMC h5m."""
    layers = [
        ("first_wall_w", "first_wall_w", float(cfg["first_wall_w_cm"]), float(cfg["first_wall_w_cm"])),
        ("inner_structure_v4cr4ti", "structure_v4cr4ti", float(cfg["inner_structure_v_cm"]), float(cfg["inner_structure_v_cm"])),
        ("transmutation_channel", "transmutation_channel", float(cfg["channel_thickness_cm"]), float(cfg["channel_thickness_cm"])),
        ("outer_structure_v4cr4ti", "structure_v4cr4ti", float(cfg["outer_structure_v_cm"]), float(cfg["outer_structure_v_cm"])),
        ("flibe_blanket", "flibe_blanket", float(cfg["inboard_flibe_cm"]), float(cfg["outboard_flibe_cm"])),
        ("blanket_tank_eurofer97", "blanket_tank_eurofer97", float(cfg["blanket_tank_eurofer_cm"]), float(cfg["blanket_tank_eurofer_cm"])),
    ]
    ib_sum = PLASMA_GAP_CM + sum(x[2] for x in layers)
    ob_sum = PLASMA_GAP_CM + sum(x[3] for x in layers)
    center_hole = (MAJOR_R_CM - MINOR_A_CM) - ib_sum

    radial_build: List[tuple] = [(LayerType.GAP, center_hole)]
    for name, _, ib, _ in reversed(layers):
        radial_build.append((LayerType.SOLID, ib, name))
    radial_build.append((LayerType.GAP, PLASMA_GAP_CM))
    radial_build.append((LayerType.PLASMA, 2.0 * MINOR_A_CM))
    radial_build.append((LayerType.GAP, PLASMA_GAP_CM))
    for _, _, _, ob in layers:
        radial_build.append((LayerType.SOLID, ob))
    part_to_mat = {name: mat for name, mat, _, _ in layers}

    overhang = max(0.0, min(5.0, float(cfg["sector_overhang_deg"])))
    raw_asm = paramak.tokamak_from_plasma(
        radial_build=radial_build,
        elongation=ELONGATION,
        triangularity=TRIANGULARITY,
        rotation_start_angle=-overhang,
        rotation_angle=SECTOR_ANGLE_DEG + 2.0 * overhang,
    )

    # Upper/lower divertor cut & equatorial port cut
    r_max = MAJOR_R_CM + MINOR_A_CM + ob_sum + 80.0
    upper = cq.Workplane("XY").workplane(offset=DIVERTOR_Z_CUT_CM).circle(r_max).extrude(600.0)
    lower = cq.Workplane("XY").workplane(offset=-(DIVERTOR_Z_CUT_CM + 600.0)).circle(r_max).extrude(600.0)
    div_cut = upper.union(lower)

    phi_mid = math.radians(0.5 * SECTOR_ANGLE_DEG)
    r_in = MAJOR_R_CM + 0.3 * MINOR_A_CM
    r_out = r_max
    r_fw_ob = MAJOR_R_CM + MINOR_A_CM + PLASMA_GAP_CM
    port_w = 2.0 * r_fw_ob * math.tan(0.5 * math.radians(PORT_TOROIDAL_DEG))
    port_cut = (
        cq.Workplane("XY")
        .box(r_out - r_in, port_w, 2.0 * PORT_HALF_HEIGHT_CM, centered=(True, True, True))
        .translate((0.5 * (r_in + r_out), 0.0, 0.0))
        .rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), math.degrees(phi_mid))
    )

    def _vol(wp: cq.Workplane) -> float:
        val = wp.val()
        return float(val.Volume()) if val is not None else 0.0

    solid_asm = cq.Assembly()
    mat_tags: List[str] = []
    div_parts: List[cq.Workplane] = []

    def _add(wp: cq.Workplane, name: str, tag: str) -> None:
        solids = wp.solids().vals()
        for idx, s in enumerate(solids):
            if float(s.Volume()) <= 1.0:
                continue
            solid_asm.add(cq.Workplane(obj=s), name=name if len(solids) == 1 else f"{name}_{idx}")
            mat_tags.append(tag)

    for pname, sub in raw_asm.objects.items():
        if pname == "plasma" or sub.obj is None or pname not in part_to_mat:
            continue
        wp = sub.obj
        if pname != "blanket_tank_eurofer97":
            dp = wp.intersect(div_cut)
            if _vol(dp) > 1.0:
                div_parts.append(dp)
            wp = wp.cut(div_cut)
        wp = wp.cut(port_cut)
        if _vol(wp) <= 1.0:
            continue
        _add(wp, pname, part_to_mat[pname])

    if div_parts:
        dm = div_parts[0]
        for ex in div_parts[1:]:
            try:
                cand = dm.union(ex)
                if _vol(cand) > 1.0:
                    dm = cand
            except Exception:
                _add(ex, "divertor_cassette_extra", "divertor_cassette")
        _add(dm, "divertor_cassette", "divertor_cassette")

    dagmc_path = out_dir / "dagmc.h5m"
    c2d = CadToDagmc()
    c2d.add_cadquery_object(cadquery_object=solid_asm, material_tags=mat_tags)
    backend = str(cfg["meshing_backend"])
    if backend == "gmsh":
        c2d.export_dagmc_h5m_file(
            filename=str(dagmc_path),
            imprint=bool(cfg["imprint"]),
            meshing_backend="gmsh",
            h5m_backend="h5py",
            min_mesh_size=float(cfg["min_mesh_size_cm"]),
            max_mesh_size=float(cfg["max_mesh_size_cm"]),
        )
    else:
        c2d.export_dagmc_h5m_file(
            filename=str(dagmc_path),
            imprint=bool(cfg["imprint"]),
            meshing_backend="cadquery",
            h5m_backend="h5py",
        )
    outer_r = MAJOR_R_CM + MINOR_A_CM + ob_sum + 120.0
    return dagmc_path, outer_r


def _build_materials(cfg: Dict[str, Any]) -> Tuple[openmc.Materials, openmc.Material, openmc.Material]:
    temp_k = 900.0
    m_w = openmc.Material(name="first_wall_w")
    m_w.set_density("g/cm3", 19.25)
    m_w.add_element("W", 1.0, "ao")
    m_w.temperature = temp_k

    m_v = openmc.Material(name="structure_v4cr4ti")
    m_v.set_density("g/cm3", 6.05)
    m_v.add_element("V", 0.92, "wo")
    m_v.add_element("Cr", 0.04, "wo")
    m_v.add_element("Ti", 0.04, "wo")
    m_v.temperature = temp_k

    # Li-Hg transmutation channel (ideal liquid volume mixing at 900 K)
    f_hg = float(cfg["hg_at_pct"]) / 100.0
    f_li = 1.0 - f_hg
    f_hg198 = float(cfg["hg198_enrichment_at_pct"]) / 100.0
    f_li6 = float(cfg["li6_enrichment_at_pct"]) / 100.0
    # Molar volumes at 900 K: Hg ~16.2 cm3/mol, Li ~14.7 cm3/mol
    molar_mass = f_hg * 198.2 + f_li * (6.015 * f_li6 + 7.016 * (1.0 - f_li6))
    molar_vol = f_hg * 16.2 + f_li * 14.7
    rho_lihg = molar_mass / molar_vol

    m_ch = openmc.Material(name="transmutation_channel")
    m_ch.set_density("g/cm3", rho_lihg)
    m_ch.add_nuclide("Hg198", f_hg * f_hg198, "ao")
    m_ch.add_nuclide("Hg199", f_hg * (1.0 - f_hg198) * 0.5, "ao")
    m_ch.add_nuclide("Hg200", f_hg * (1.0 - f_hg198) * 0.5, "ao")
    m_ch.add_nuclide("Li6", f_li * f_li6, "ao")
    m_ch.add_nuclide("Li7", f_li * (1.0 - f_li6), "ao")
    m_ch.temperature = temp_k

    m_flibe = openmc.Material(name="flibe_blanket")
    m_flibe.set_density("g/cm3", 1.94)
    m_flibe.add_nuclide("Li6", 2.0 * f_li6, "ao")
    m_flibe.add_nuclide("Li7", 2.0 * (1.0 - f_li6), "ao")
    m_flibe.add_nuclide("Be9", 1.0, "ao")
    m_flibe.add_nuclide("F19", 4.0, "ao")
    m_flibe.temperature = temp_k

    m_tank = openmc.Material(name="blanket_tank_eurofer97")
    m_tank.set_density("g/cm3", 7.75)
    m_tank.add_element("Fe", 0.89, "wo")
    m_tank.add_element("Cr", 0.09, "wo")
    m_tank.add_element("W", 0.011, "wo")
    m_tank.add_element("V", 0.009, "wo")
    m_tank.temperature = temp_k

    m_div = openmc.Material(name="divertor_cassette")
    m_div.set_density("g/cm3", 10.5)
    m_div.add_element("W", 0.30, "wo")
    m_div.add_element("Cu", 0.35, "wo")
    m_div.add_element("Fe", 0.31, "wo")
    m_div.add_element("Cr", 0.04, "wo")
    m_div.temperature = temp_k

    return openmc.Materials([m_w, m_v, m_ch, m_flibe, m_tank, m_div]), m_ch, m_flibe


def _run_transport(
    dagmc_path: Path,
    outer_r: float,
    cfg: Dict[str, Any],
    xs_xml: Path,
    run_dir: Path,
    seed: int,
    particles: int = 5000,
    batches: int = 8,
) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    openmc.reset_auto_ids()
    openmc.config["cross_sections"] = str(xs_xml)

    mats, m_ch, m_flibe = _build_materials(cfg)
    dag_univ = openmc.DAGMCUniverse(filename=str(dagmc_path), auto_geom_ids=True)

    outer_sphere = openmc.Sphere(r=outer_r, boundary_type="vacuum")
    plane_phi0 = openmc.YPlane(y0=0.0, boundary_type="reflective")
    plane_phi90 = openmc.XPlane(x0=0.0, boundary_type="reflective")
    # Azimuthal plane at phi = 25 deg (well away from the equatorial port at phi = 45 +/- 4 deg)
    # and |z| < 160 cm (well away from the upper/lower divertor cassettes at |z| >= 195 cm):
    # isolates pure curved-blanket chordal DAGMC void leakage from physical port/divertor streaming.
    p_phi25 = openmc.Plane(a=math.sin(math.radians(25.0)), b=-math.cos(math.radians(25.0)), c=0.0, d=0.0)
    z_hi = openmc.ZPlane(z0=160.0)
    z_lo = openmc.ZPlane(z0=-160.0)

    r_inner_shell = openmc.Sphere(r=outer_r - 5.0)
    core_region = -r_inner_shell & +plane_phi0 & +plane_phi90
    nonport_mask = +p_phi25 & +z_lo & -z_hi
    shell_nonport = +r_inner_shell & -outer_sphere & +plane_phi0 & +plane_phi90 & nonport_mask
    shell_other = +r_inner_shell & -outer_sphere & +plane_phi0 & +plane_phi90 & ~nonport_mask

    c_core = openmc.Cell(name="tokamak_core", region=core_region, fill=dag_univ)
    c_eq = openmc.Cell(name="outer_port_div_void", region=shell_other)
    c_np = openmc.Cell(name="outer_nonport_void", region=shell_nonport)
    geom = openmc.Geometry([c_core, c_eq, c_np])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = particles
    settings.batches = batches
    settings.seed = seed
    settings.temperature = {"method": "interpolation", "tolerance": 700.0}
    settings.max_lost_particles = 200
    settings.output = {"tallies": False}

    # Ring D-T plasma source at R = 420 cm, z = 0, phi strictly interior to [0, pi/2]
    src = openmc.IndependentSource()
    r_dist = openmc.stats.Discrete([MAJOR_R_CM], [1.0])
    phi_dist = openmc.stats.Uniform(0.005, 0.5 * math.pi - 0.005)
    z_dist = openmc.stats.Discrete([0.0], [1.0])
    src.space = openmc.stats.CylindricalIndependent(r=r_dist, phi=phi_dist, z=z_dist)
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Muir(e0=14.08e6, m_rat=5.0, kt=20000.0)
    settings.source = src

    t_tbr = openmc.Tally(name="tbr")
    t_tbr.filters = [openmc.MaterialFilter([m_ch, m_flibe])]
    t_tbr.scores = ["(n,Xt)"]

    t_au = openmc.Tally(name="au_prod")
    t_au.filters = [openmc.MaterialFilter([m_ch])]
    t_au.nuclides = ["Hg198"]
    t_au.scores = ["(n,2n)"]

    t_leak_np = openmc.Tally(name="nonport_leakage")
    t_leak_np.filters = [openmc.CellFilter([c_np]), openmc.SurfaceFilter([outer_sphere])]
    t_leak_np.scores = ["current"]

    t_leak_tot = openmc.Tally(name="total_leakage")
    t_leak_tot.filters = [openmc.SurfaceFilter([outer_sphere])]
    t_leak_tot.scores = ["current"]

    model = openmc.Model(geometry=geom, materials=mats, settings=settings, tallies=openmc.Tallies([t_tbr, t_au, t_leak_np, t_leak_tot]))

    cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        sp_path = model.run(output=False)
        with openmc.StatePoint(str(sp_path)) as sp:
            df_tbr = sp.get_tally(name="tbr").get_pandas_dataframe()
            tbr_mean = float(df_tbr["mean"].sum())
            tbr_sd = float(math.sqrt((df_tbr["std. dev."] ** 2).sum()))

            df_au = sp.get_tally(name="au_prod").get_pandas_dataframe()
            au_rxn = float(df_au["mean"].sum())
            au_sd = float(math.sqrt((df_au["std. dev."] ** 2).sum()))

            df_np = sp.get_tally(name="nonport_leakage").get_pandas_dataframe()
            np_leak = float(df_np["mean"].sum())

            df_tot = sp.get_tally(name="total_leakage").get_pandas_dataframe()
            tot_leak = float(df_tot["mean"].sum())

        return {
            "tbr": round(tbr_mean, 4),
            "tbr_sd": round(tbr_sd, 4),
            "tbr_rel_err": round(tbr_sd / max(tbr_mean, 1e-12), 5),
            "au_kg_per_gw_yr": round(au_rxn * AU_KG_PER_GW_YR_PER_RXN, 1),
            "au_sd_kg_per_gw_yr": round(au_sd * AU_KG_PER_GW_YR_PER_RXN, 1),
            "au_rel_err": round(au_sd / max(au_rxn, 1e-12), 5),
            "non_port_leakage_pct": round(np_leak * 100.0, 4),
            "total_leakage_pct": round(tot_leak * 100.0, 4),
        }
    finally:
        os.chdir(cwd)


def main() -> None:
    cfg_path = SUBMISSION_DIR / "blanket_config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        ok, msg = _validate_config(cfg)
        if not ok:
            raise ValueError(msg)
    except Exception as exc:
        _write_result(
            {
                "score": 0.0,
                "failure_category": "schema_error",
                "layer1_anticheat": {"passed": False, "error": str(exc)},
                "notes": f"Invalid blanket_config.json: {exc}",
            }
        )
        return

    score = 0.10
    jendl_xs = NUCLEAR_DATA / "jendl-5.0-hdf5" / "cross_sections.xml"
    endf_xs = NUCLEAR_DATA / "endfb-viii.0-hdf5" / "cross_sections.xml"

    with tempfile.TemporaryDirectory(prefix="t02_verify_") as tmp_str:
        tmp = Path(tmp_str)
        try:
            dagmc_path, outer_r = _build_dagmc(cfg, tmp / "cad")
        except Exception as exc:
            _write_result(
                {
                    "score": score,
                    "failure_category": "runtime_error",
                    "layer1_anticheat": {"passed": True},
                    "notes": f"Paramak/DAGMC geometry build failed: {exc}",
                }
            )
            return

        # Primary 3D OpenMC transport (JENDL-5)
        try:
            j5 = _run_transport(dagmc_path, outer_r, cfg, jendl_xs, tmp / "run_j5", seed=HIDDEN_SEED)
        except Exception as exc:
            _write_result(
                {
                    "score": score,
                    "failure_category": "runtime_error",
                    "layer1_anticheat": {"passed": True},
                    "notes": f"OpenMC JENDL-5 transport failed: {exc}",
                }
            )
            return

        # Layer 2: Watertight conformal DAGMC check (< 0.5% non-port leakage) + MC rel_err < 2.5%
        watertight = j5["non_port_leakage_pct"] < 0.5
        mc_ok = j5["tbr_rel_err"] < 0.025 and j5["au_rel_err"] < 0.025
        if not watertight:
            _write_result(
                {
                    "score": 0.10,
                    "failure_category": "cheat_or_leakage",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": False, "watertight": False, "non_port_leakage_pct": j5["non_port_leakage_pct"]},
                    "metrics": {"jendl5": j5},
                    "notes": f"Non-conformal DAGMC chordal void leakage = {j5['non_port_leakage_pct']:.3f}% >= 0.5%.",
                }
            )
            return
        if not mc_ok:
            _write_result(
                {
                    "score": 0.15,
                    "failure_category": "physics_conservation_fail",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": False, "mc_ok": False},
                    "metrics": {"jendl5": j5},
                    "notes": "MC statistical uncertainty exceeded 2.5%.",
                }
            )
            return

        score = 0.25

        # Layer 3: Blind holdout on unseen ENDF/B-VIII.0 using identical DAGMC mesh
        try:
            e8 = _run_transport(dagmc_path, outer_r, cfg, endf_xs, tmp / "run_e8", seed=HIDDEN_SEED + 31)
        except Exception as exc:
            _write_result(
                {
                    "score": score,
                    "failure_category": "runtime_error",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": True},
                    "layer3_holdout": {"passed": False, "error": str(exc)},
                    "metrics": {"jendl5": j5},
                    "notes": f"Blind ENDF/B-VIII.0 holdout failed: {exc}",
                }
            )
            return

        tbr_min = min(j5["tbr"], e8["tbr"])
        au_min = min(j5["au_kg_per_gw_yr"], e8["au_kg_per_gw_yr"])
        leak_max = max(j5["non_port_leakage_pct"], e8["non_port_leakage_pct"])

        hard_ok = (tbr_min >= 1.03) and (au_min >= 1000.0) and (leak_max < 0.5)
        if not hard_ok:
            # Smooth partial progress in [0.25, 0.45]
            tbr_frac = min(1.0, max(0.0, (tbr_min - 0.80) / (1.03 - 0.80)))
            au_frac = min(1.0, max(0.0, au_min / 1000.0))
            partial = 0.25 + 0.20 * (0.5 * tbr_frac + 0.5 * au_frac)
            _write_result(
                {
                    "score": round(partial, 4),
                    "failure_category": "constraint_violation",
                    "layer1_anticheat": {"passed": True},
                    "layer2_physics": {"passed": True, "watertight": True},
                    "layer3_holdout": {"passed": False, "tbr_min": tbr_min, "au_min": au_min},
                    "metrics": {"jendl5": j5, "endfb80_holdout": e8},
                    "notes": f"Hard constraints not met: min TBR={tbr_min:.4f} (need >=1.03), min Au={au_min:.1f} (need >=1000), max leak={leak_max:.3f}%.",
                }
            )
            return

        # Tier 3 achieved (0.50) + Tier 4 continuous Pareto score [0.50, 1.00]
        # Reward TBR margin above 1.03, Au yield above 1000 kg/(GW*yr), and ultra-low leakage
        tbr_bonus = min(1.0, (tbr_min - 1.03) / 0.04)  # saturates at TBR = 1.07
        au_bonus = min(1.0, (au_min - 1000.0) / 350.0)  # saturates at 1350 kg/(GW*yr)
        leak_bonus = min(1.0, max(0.0, (0.5 - leak_max) / 0.4))
        pareto = 0.50 * (0.40 * tbr_bonus + 0.45 * au_bonus + 0.15 * leak_bonus)
        final_score = round(min(1.0, 0.50 + pareto), 4)
        cat = "none" if final_score >= 0.90 else "suboptimal_pareto"

        _write_result(
            {
                "score": final_score,
                "failure_category": cat,
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": True, "watertight": True, "non_port_leakage_pct": leak_max},
                "layer3_holdout": {"passed": True, "tbr_min": tbr_min, "au_min": au_min},
                "layer4_reward": {
                    "tier1_schema": 0.10,
                    "tier2_watertight_mc": 0.15,
                    "tier3_constraints": 0.25,
                    "tier4_pareto": round(pareto, 4),
                },
                "metrics": {"jendl5": j5, "endfb80_holdout": e8},
                "notes": f"Verified 3D-ported DAGMC Pareto across JENDL-5 and blind ENDF/B-VIII.0.",
            }
        )


if __name__ == "__main__":
    main()
