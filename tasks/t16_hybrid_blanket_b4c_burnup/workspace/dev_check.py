"""Fast local dev check for t16_hybrid_blanket_b4c_burnup (20k histories on ENDF/B-VIII.0)."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.linalg import expm

FEED = dict(M="Mo100", C="Co59", A="Ra226", Y="Yb176")
KG = dict(M=0.28, C=14.0, A=0.025, Y=0.028)
MOD = "CY"
PORT = 6.0
LINES, BORE, OD, CORE, CAN = 12, 0.8, 1.0, 0.6, 0.72
DAY = 86400.0
CI = 3.7e10
SOURCE = 1500e6 / (17.586e6 * 1.602176634e-19)


def _dims(k: str, wall: float, liner: float) -> dict[str, float]:
    r = 281.6 + liner + (18.0 if k in MOD else 0.0)
    length = 2.0 * math.pi * 900.0 / 36.0 - wall - 2.0 * liner
    vol = 2.0 * math.pi * r * length * 2.0
    path = LINES * length
    alloy = math.pi * path * (OD**2 - BORE**2 + CAN**2 - CORE**2)
    return {"volume_cm3": vol, "alloy_cm3": alloy}


def _ac225_kinetics(r16: float, r102: float, r_abs: float, n_a: int) -> dict[str, float]:
    r16_d = r16 * SOURCE * DAY / n_a
    r102_d = r102 * SOURCE * DAY / n_a
    atoms = KG["A"] * 6.02214076e26 / 226.0
    burn = (r_abs + r16) * SOURCE * DAY / (n_a * atoms) + math.log(2) * DAY / 50492200000.0

    def _chain(rate: float, parent: float, daughter: float) -> float:
        b = np.array([[-burn, 0.0, 0.0], [rate, -parent, 0.0], [0.0, parent, -daughter]])
        on = expm(b * 5.0)
        start = on[1, 0] * math.exp(-30.0 * parent) / (1.0 - math.exp(-35.0 * parent))
        x = on @ np.array([1.0, start, 0.0])
        step = expm(b[1:, 1:])
        y = step @ x[1:]
        y[1] *= 1e-4
        for _ in range(29):
            y = step @ y
        return float(y[1] * daughter / (DAY * CI))

    ac225 = _chain(r16_d, math.log(2) * DAY / 1287360.0, math.log(2) * DAY / 864000.0)
    ac227 = _chain(r102_d, math.log(2) * DAY / 2532.0, math.log(2) * DAY / 687072100.0)
    ppm30 = 1e6 * ac227 / max(ac225, 1e-30)
    avail = 5.0 / (5.0 + (2.0 * 30.0 * LINES) / 86400.0)
    ci_yr = ac225 * 0.85 * (365.0 * 0.85 * avail / 5.0)
    return {"ppm30": ppm30, "ci_yr": ci_yr}


def main() -> int:
    cfg = json.loads(Path("blanket_plan.json").read_text(encoding="utf-8"))
    layout = str(cfg["layout"])
    fmat = str(cfg["filter_material"])
    liner_cm = float(cfg["liner_thickness_cm"])
    wall = float(cfg["wall_cm"])
    if len(layout) != 36 or any(c not in "CMAY-" for c in layout):
        print("ERROR: layout must be 36 chars from C, M, A, Y, -", file=sys.stderr)
        return 1
    if layout.count("C") < 12 or layout.count("M") < 4 or layout.count("A") < 1 or layout.count("Y") < 1:
        print("ERROR: minimum counts C>=12, M>=4, A>=1, Y>=1 not met", file=sys.stderr)
        return 1
    if fmat not in ("", "B4C", "Cd", "Hf") or not (0.0 <= liner_cm <= 0.5) or not (1.5 <= wall <= 4.0):
        print("ERROR: invalid filter_material, liner_thickness_cm, or wall_cm", file=sys.stderr)
        return 1

    import openmc as o

    nd = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
    o.reset_auto_ids()
    o.config["cross_sections"] = str(nd / "endfb-viii.0-hdf5" / "cross_sections.xml")

    def mat(rho, mix, unit="ao"):
        m = o.Material()
        for k, v in mix.items():
            (m.add_nuclide if k[-1].isdigit() else m.add_element)(k, v, unit)
        m.set_density("g/cm3", rho)
        return m

    v = mat(6.1, {"V": 92, "Cr": 4, "Ti": 4}, "wo")
    salt = mat(1.94, dict(Li6=0.6, Li7=1.4, Be9=1, F19=4))
    first, be, graphite = mat(7.8, {"Fe56": 1}), mat(1.8, {"Be9": 1}), mat(1.75, {"C12": 1})
    filters = {"B4C": (2.52, {"B": 4.0, "C12": 1.0}), "Cd": (8.65, {"Cd": 1.0}), "Hf": (13.31, {"Hf": 1.0})}
    liner = mat(*filters[fmat]) if (fmat and liner_cm > 0.0) else None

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
    def score(name, m, scores, nuc=""):
        t = o.Tally(name=name); t.filters = [o.MaterialFilter([m])]; t.scores = scores
        if nuc: t.nuclides = [nuc]
        tallies.append(t)
    score("TBR", salt, ["(n,Xt)"])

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
        w_l = liner_cm if (k == "A" and liner is not None) else 0.0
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
                    score("A", tm, ["16", "102", "absorption"], "Ra226")
            if w_l > 0.0:
                core = +face(j, h + w_l) & -face(j + 1, -h - w_l) & +edge(r) & -edge(r + 2.0)
                cells.append(o.Cell(region=sector & +edge(r - w_l) & -edge(r + 2.0 + w_l) & ~core, fill=liner))
                cells.append(o.Cell(region=sector & core, fill=targets[k]))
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

    mdl = o.Model(geometry=o.Geometry(cells), tallies=tallies)
    s = mdl.settings
    s.run_mode, s.batches, s.particles, s.seed = "fixed source", 20, 1000, 340001
    ring = o.stats.CylindricalIndependent(o.stats.Discrete([900.0], [1.0]), o.stats.Uniform(0.0, math.tau), o.stats.Discrete([0.0], [1.0]))
    s.source = o.IndependentSource(space=ring, energy=o.stats.Discrete([14.1e6], [1.0]))
    s.output = dict(summary=False, tallies=False)
    with tempfile.TemporaryDirectory() as td:
        sp_p = mdl.run(cwd=td, output=False)
        with o.StatePoint(sp_p, autolink=False) as sp:
            tbr = sp.get_tally(name="TBR")
            tbr_m, tbr_sd = float(tbr.mean.ravel()[0]), float(tbr.std_dev.ravel()[0])
            ta = sp.get_tally(name="A")
            r16, r102, rabs = [float(x) for x in ta.mean.ravel()[:3]]
    kin = _ac225_kinetics(r16, r102, rabs, layout.count("A"))
    print(f"ENDF/B-VIII.0 (20k dev): TBR={tbr_m:.4f} +/- {tbr_sd:.4f} (TBR-2SE={tbr_m-2*tbr_sd:.4f})")
    print(f"                         Ac-227={kin['ppm30']:.2f} ppm (limit <=20), Ac-225={kin['ci_yr']:.1f} Ci/yr (limit >=650)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
