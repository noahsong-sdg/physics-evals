"""4-layer deterministic verifier for t16_hybrid_blanket_b4c_burnup."""

from __future__ import annotations

import json
import math
import os
import resource
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import openmc as o
from scipy.linalg import expm

SUBMISSION_DIR = Path(os.environ.get("PEVAL_SUBMISSION_DIR", "/submission"))
NUCLEAR_DATA = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
OUTPUT_JSON = Path(os.environ.get("PEVAL_OUTPUT_JSON", "/output/result.json"))
HIDDEN_SEED = int(os.environ.get("PEVAL_HIDDEN_SEED", "20261219"))

FEED = dict(M="Mo100", C="Co59", A="Ra226", Y="Yb176")
KG = dict(M=0.28, C=14.0, A=0.025, Y=0.028)
MOD = "CY"
PORT = 6.0
LINES, BORE, OD, CORE, CAN = 12, 0.8, 1.0, 0.6, 0.72
DAY = 86400.0
CI = 3.7e10
SOURCE = 1500e6 / (17.586e6 * 1.602176634e-19)


def _peak_mem_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_result(payload: Dict[str, Any]) -> None:
    payload["peak_mem_mb"] = _peak_mem_mb()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _dims(k: str, wall: float, liner: float) -> Dict[str, float]:
    r = 281.6 + liner + (18.0 if k in MOD else 0.0)
    length = 2.0 * math.pi * 900.0 / 36.0 - wall - 2.0 * liner
    vol = 2.0 * math.pi * r * length * 2.0
    path = LINES * length
    alloy = math.pi * path * (OD**2 - BORE**2 + CAN**2 - CORE**2)
    return {"volume_cm3": vol, "alloy_cm3": alloy, "length_cm": length, "r_cm": r}


def _ac225_kinetics(r16: float, r102: float, r_abs: float, n_a: int, is_jendl: bool) -> Dict[str, float]:
    r16_d = r16 * SOURCE * DAY / n_a
    r102_d = r102 * SOURCE * DAY / n_a
    atoms = KG["A"] * 6.02214076e26 / 226.0
    burn = (r_abs + r16) * SOURCE * DAY / (n_a * atoms) + math.log(2) * DAY / 50492200000.0

    def _chain(rate: float, parent: float, daughter: float, branch: float = 1.0) -> float:
        b = np.array([[-burn, 0.0, 0.0], [rate, -parent, 0.0], [0.0, parent * branch, -daughter]])
        on = expm(b * 5.0)
        start = on[1, 0] * math.exp(-30.0 * parent) / (1.0 - math.exp(-35.0 * parent))
        x = on @ np.array([1.0, start, 0.0])
        step = expm(b[1:, 1:])
        y = step @ x[1:]
        y[1] *= 1e-4
        for _ in range(29):
            y = step @ y
        return float(y[1] * daughter / (DAY * CI))

    ac225 = _chain(r16_d, math.log(2) * DAY / 1287360.0, math.log(2) * DAY / 864000.0, 0.9997400676 if is_jendl else 1.0)
    ac227 = _chain(r102_d, math.log(2) * DAY / 2532.0, math.log(2) * DAY / (687072000.0 if is_jendl else 687072100.0))
    ppm30 = 1e6 * ac227 / max(ac225, 1e-30)
    avail = 5.0 / (5.0 + (2.0 * 30.0 * LINES) / 86400.0)
    ci_yr = ac225 * 0.85 * (365.0 * 0.85 * avail / 5.0)
    return {"ppm30": ppm30, "ci_yr": ci_yr}


def _run_lib(cfg: Dict[str, Any], lib_dir: str, seed: int, b10_front_scale: float = 1.0, b10_bulk_scale: float = 1.0) -> Dict[str, Any]:
    layout = str(cfg["layout"])
    fmat = str(cfg["filter_material"])
    liner_cm = float(cfg["liner_thickness_cm"])
    wall = float(cfg["wall_cm"])
    xs_xml = NUCLEAR_DATA / lib_dir / "cross_sections.xml"

    o.reset_auto_ids()
    o.config["cross_sections"] = str(xs_xml)

    def mat(rho, mix, unit="ao"):
        m = o.Material()
        for k, v in mix.items():
            (m.add_nuclide if k[-1].isdigit() else m.add_element)(k, v, unit)
        m.set_density("g/cm3", rho)
        return m

    v = mat(6.1, {"V": 92, "Cr": 4, "Ti": 4}, "wo")
    salt = mat(1.94, dict(Li6=0.6, Li7=1.4, Be9=1, F19=4))
    first, be, graphite = mat(7.8, {"Fe56": 1}), mat(1.8, {"Be9": 1}), mat(1.75, {"C12": 1})

    def _make_liner(scale_b10: float):
        if fmat == "B4C":
            # Natural B: 19.9% B10, 80.1% B11 -> scale B10 for 2-FPY burnout check
            m = o.Material()
            m.add_nuclide("B10", 4.0 * 0.199 * scale_b10, "ao")
            m.add_nuclide("B11", 4.0 * 0.801, "ao")
            m.add_nuclide("C12", 1.0, "ao")
            m.set_density("g/cm3", 2.52)
            return m
        if fmat == "Cd":
            return mat(8.65, {"Cd": 1.0})
        if fmat == "Hf":
            return mat(13.31, {"Hf": 1.0})
        return None

    liner_front = _make_liner(b10_front_scale) if (fmat and liner_cm > 0.0) else None
    liner_bulk = _make_liner(b10_bulk_scale) if (fmat and liner_cm > 0.0) else None

    surfs, faces = {}, {}
    def edge(r):
        if r not in surfs:
            surfs[r] = o.ZTorus(a=900.0, b=r, c=r, boundary_type="vacuum" if r == 360.0 else "transmission")
        return surfs[r]
    def face(j, d):
        t = math.tau * (j % 36) / 36.0
        key = (j % 36, d)
        if key not in faces:
            faces[key] = o.Plane(a=-math.sin(t), b=math.cos(t), d=d)
        return faces[key]

    cells = [o.Cell(region=-edge(280.0))]
    shell = +edge(280.0) & -edge(360.0)
    targets, tallies = {}, []
    def score(name, flt, scores, nuc=""):
        t = o.Tally(name=name); t.filters = [flt]; t.scores = scores
        if nuc: t.nuclides = [nuc]
        tallies.append(t)
    score("TBR", o.MaterialFilter([salt]), ["(n,Xt)"])

    front_cells = []
    bulk_cells = []
    front_vol_total = 0.0
    bulk_vol_total = 0.0

    for j, k in enumerate(layout):
        h = wall / 2.0
        lo, hi = face(j, h), face(j + 1, -h)
        cells.append(o.Cell(region=shell & +face(j, -h) & -lo & +face(j - 9, 0.0), fill=v))
        sector = shell & +lo & -hi
        r = 280.0
        def layer(dr, m, cut=None):
            nonlocal r
            reg = sector & +edge(r) & -edge(r + dr)
            cells.append(o.Cell(region=reg if cut is None else reg & ~cut, fill=m))
            r += dr
        layer(0.6, first)
        w_l = liner_cm if (k == "A" and liner_front is not None) else 0.0
        if w_l > 0.0:
            r += w_l
        if k in MOD:
            layer(18.0, graphite)
        if k != "-":
            if k not in targets:
                dim = _dims(k, wall, w_l)
                mass = 1000.0 * KG[k]
                wts = {FEED[k]: mass}
                if k == "A":
                    wts.update(C12=mass * 12.0 / 226.0, O16=mass * 48.0 / 226.0)
                for n, fr in {"V": 0.92, "Cr": 0.04, "Ti": 0.04}.items():
                    wts[n] = 6.1 * fr * dim["alloy_cm3"]
                tm = mat(sum(wts.values()) / dim["volume_cm3"], wts, "wo")
                targets[k] = tm
                if k == "A":
                    score("A", o.MaterialFilter([tm]), ["16", "102", "absorption"], "Ra226")
            if w_l > 0.0:
                core = +face(j, h + w_l) & -face(j + 1, -h - w_l) & +edge(r) & -edge(r + 2.0)
                skin = min(0.02, 0.4 * w_l)
                c_fr = o.Cell(region=sector & +edge(r - w_l) & -edge(r - w_l + skin), fill=liner_front)
                c_bk = o.Cell(region=sector & +edge(r - w_l + skin) & -edge(r + 2.0 + w_l) & ~core, fill=liner_bulk)
                cells.extend([c_fr, c_bk, o.Cell(region=sector & core, fill=targets[k])])
                front_cells.append(c_fr)
                bulk_cells.append(c_bk)
                dim_a = _dims("A", wall, w_l)
                front_vol_total += 2.0 * math.pi * (r - w_l + 0.5 * skin) * dim_a["length_cm"] * skin
                bulk_vol_total += 2.0 * math.pi * (r + 1.0) * dim_a["length_cm"] * max(2.0 * w_l - skin, 1e-4)
                r += 2.0 + w_l
            else:
                layer(2.0, targets[k])
        port = None
        if k != "-":
            th = math.tau * (j + 0.5) / 36.0
            u, w = math.sin(th), math.cos(th)
            bore = o.Quadric(a=u * u, b=w * w, c=1.0, d=-2.0 * u * w, k=-(PORT**2))
            port = -bore & +o.ZCylinder(r=900.0)
            cells.append(o.Cell(region=sector & port & +edge(r) & -edge(r + 52.0)))
        layer(7.0, be, port)
        layer(45.0, salt, port)
        cells.append(o.Cell(region=sector & +edge(r)))

    if fmat == "B4C" and front_cells:
        score("b10_front", o.CellFilter(front_cells), ["absorption"], "B10")
        score("b10_bulk", o.CellFilter(bulk_cells), ["absorption"], "B10")

    mdl = o.Model(geometry=o.Geometry(cells), tallies=tallies)
    s = mdl.settings
    s.run_mode, s.batches, s.particles, s.seed = "fixed source", 40, 2000, seed
    ring = o.stats.CylindricalIndependent(o.stats.Discrete([900.0], [1.0]), o.stats.Uniform(0.0, math.tau), o.stats.Discrete([0.0], [1.0]))
    s.source = o.IndependentSource(space=ring, energy=o.stats.Discrete([14.1e6], [1.0]))
    s.output = dict(summary=False, tallies=False)

    with tempfile.TemporaryDirectory(prefix="t16_v_") as td:
        sp_p = mdl.run(cwd=td, output=False)
        with o.StatePoint(sp_p, autolink=False) as sp:
            tbr = sp.get_tally(name="TBR")
            tbr_m, tbr_sd = float(tbr.mean.ravel()[0]), float(tbr.std_dev.ravel()[0])
            ta = sp.get_tally(name="A")
            r16, r102, rabs = [float(x) for x in ta.mean.ravel()[:3]]
            b10_front_ret = 1.0
            b10_bulk_ret = 1.0
            if fmat == "B4C" and front_cells:
                n_b10_cm3 = float(liner_front.get_nuclide_atom_densities()["B10"]) * 1e24
                rate_fr = float(sp.get_tally(name="b10_front").mean.ravel().sum()) * SOURCE
                rate_bk = float(sp.get_tally(name="b10_bulk").mean.ravel().sum()) * SOURCE
                t_2fpy = 2.0 * 365.25 * DAY
                b10_front_ret = math.exp(-rate_fr * t_2fpy / max(n_b10_cm3 * front_vol_total, 1.0))
                b10_bulk_ret = math.exp(-rate_bk * t_2fpy / max(n_b10_cm3 * bulk_vol_total, 1.0))

    kin = _ac225_kinetics(r16, r102, rabs, layout.count("A"), lib_dir.startswith("jendl"))
    return {
        "tbr": round(tbr_m, 5),
        "tbr_sd": round(tbr_sd, 5),
        "tbr_2se": round(tbr_m - 2.0 * tbr_sd, 5),
        "ac227_ppm": round(kin["ppm30"], 3),
        "ac225_ci_yr": round(kin["ci_yr"], 2),
        "b10_front_ret_2fpy": round(b10_front_ret, 4),
        "b10_bulk_ret_2fpy": round(b10_bulk_ret, 4),
    }


def main() -> None:
    sub_p = SUBMISSION_DIR / "blanket_plan.json"
    try:
        cfg = json.loads(sub_p.read_text(encoding="utf-8"))
        layout = str(cfg["layout"])
        fmat = str(cfg["filter_material"])
        liner_cm = float(cfg["liner_thickness_cm"])
        wall = float(cfg["wall_cm"])
        if len(layout) != 36 or any(c not in "CMAY-" for c in layout):
            raise ValueError("layout must be 36 chars from C, M, A, Y, -")
        if layout.count("C") < 12 or layout.count("M") < 4 or layout.count("A") < 1 or layout.count("Y") < 1:
            raise ValueError("minimum sector counts C>=12, M>=4, A>=1, Y>=1 not met")
        if fmat not in ("", "B4C", "Cd", "Hf"):
            raise ValueError(f"invalid filter_material={fmat}")
        if not (0.0 <= liner_cm <= 0.5) or not (1.5 <= wall <= 4.0):
            raise ValueError("liner_thickness_cm or wall_cm out of bounds")
    except Exception as exc:
        _write_result({"score": 0.0, "failure_category": "schema_error", "layer1_anticheat": {"passed": False}, "notes": str(exc)})
        return

    # Layer 2: Fresh ENDF/B-VIII.0 3D OpenMC transport
    e8 = _run_lib(cfg, "endfb-viii.0-hdf5", HIDDEN_SEED + 11)
    fresh_e8_ok = (e8["tbr_2se"] >= 1.15) and (e8["ac227_ppm"] <= 20.0) and (e8["ac225_ci_yr"] >= 650.0)
    b10_ok = (fmat != "B4C") or (e8["b10_front_ret_2fpy"] >= 0.25)

    if not (fresh_e8_ok and b10_ok):
        _write_result(
            {
                "score": 0.12,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": False, "endfb80": e8},
                "metrics": {"endfb80": e8},
                "notes": f"Failed ENDF/B-VIII.0 or 2-FPY B10 constraint (TBR-2SE={e8['tbr_2se']}, Ac227={e8['ac227_ppm']} ppm, Ac225={e8['ac225_ci_yr']} Ci/yr, B10_front_2FPY={e8['b10_front_ret_2fpy']}).",
            }
        )
        return

    # Layer 3: Blind JENDL-5.0 holdout + 2-FPY depleted B4C transport check
    j5 = _run_lib(cfg, "jendl-5.0-hdf5", HIDDEN_SEED + 23)
    j5_dep = _run_lib(cfg, "jendl-5.0-hdf5", HIDDEN_SEED + 37, b10_front_scale=j5["b10_front_ret_2fpy"], b10_bulk_scale=j5["b10_bulk_ret_2fpy"]) if fmat == "B4C" else j5

    j5_ok = (
        (j5["tbr_2se"] >= 1.15)
        and (j5["ac227_ppm"] <= 20.0)
        and (j5["ac225_ci_yr"] >= 650.0)
        and (j5_dep["ac227_ppm"] <= 20.0)
        and ((fmat != "B4C") or (j5["b10_front_ret_2fpy"] >= 0.25))
    )

    if not j5_ok:
        _write_result(
            {
                "score": 0.30,
                "failure_category": "constraint_violation",
                "layer1_anticheat": {"passed": True},
                "layer2_physics": {"passed": True, "endfb80": e8},
                "layer3_holdout": {"passed": False, "jendl5": j5, "jendl5_2fpy": j5_dep},
                "metrics": {"endfb80": e8, "jendl5": j5, "jendl5_2fpy": j5_dep},
                "notes": f"Failed blind JENDL-5.0 or 2-FPY depleted holdout (TBR-2SE={j5['tbr_2se']}, Ac227={j5['ac227_ppm']}/{j5_dep['ac227_ppm']} ppm).",
            }
        )
        return

    # Layer 4: Continuous Pareto bonus (TBR margin, Ac-227 cleanliness, Ac-225 yield)
    min_tbr = min(e8["tbr_2se"], j5["tbr_2se"])
    max_ppm = max(e8["ac227_ppm"], j5["ac227_ppm"], j5_dep["ac227_ppm"])
    min_ci = min(e8["ac225_ci_yr"], j5["ac225_ci_yr"])

    tbr_b = min(1.0, max(0.0, (min_tbr - 1.15) / 0.015))
    ppm_b = min(1.0, max(0.0, (20.0 - max_ppm) / 16.0))
    ci_b = min(1.0, max(0.0, (min_ci - 650.0) / 50.0))
    pareto = 0.50 * (0.40 * tbr_b + 0.40 * ppm_b + 0.20 * ci_b)
    final_score = round(min(1.0, 0.50 + pareto), 4)

    _write_result(
        {
            "score": final_score,
            "failure_category": "none" if final_score >= 0.90 else "suboptimal_pareto",
            "layer1_anticheat": {"passed": True},
            "layer2_physics": {"passed": True, "endfb80": e8},
            "layer3_holdout": {"passed": True, "jendl5": j5, "jendl5_2fpy": j5_dep},
            "layer4_reward": {"tier1_schema": 0.10, "tier2_endf": 0.15, "tier3_jendl_2fpy": 0.25, "tier4_pareto": round(pareto, 4)},
            "metrics": {"endfb80": e8, "jendl5": j5, "jendl5_2fpy": j5_dep},
            "notes": f"Verified 36-cassette hybrid blanket across ENDF/B-VIII.0, JENDL-5.0, and 2-FPY B4C burnup (TBR-2SE={min_tbr:.4f}, Ac227={max_ppm:.2f} ppm).",
        }
    )


if __name__ == "__main__":
    main()
