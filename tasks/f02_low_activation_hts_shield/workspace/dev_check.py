"""Fast local dev check for f02_low_activation_hts_shield (ENDF/B-VIII.0)."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path

import openmc as o
import openmc.data
import openmc.deplete as dep
import openmc.stats as s

S_LINE = 1.0e15  # n/(cm*s)
HEIGHT_CM = 100.0
R_INNER = 15.0
ELEM_DENSITY = {
    "H": 0.25, "He": 0.20, "Li": 0.54, "Be": 1.85, "B": 2.52, "C": 2.30, "N": 1.30, "O": 1.60, "F": 1.80,
    "Na": 0.97, "Mg": 1.74, "Al": 2.70, "Si": 2.33, "P": 1.82, "S": 2.07, "K": 0.86, "Ca": 1.55,
    "Ti": 4.55, "V": 6.15, "Cr": 7.20, "Mn": 7.45, "Fe": 7.90, "Co": 8.90, "Ni": 8.95, "Cu": 8.96,
    "Zn": 7.14, "Zr": 6.55, "Nb": 8.57, "Mo": 10.28, "Ag": 10.49, "Sn": 7.31, "Ba": 3.62, "Eu": 5.24,
    "Gd": 7.90, "Hf": 13.35, "Ta": 16.70, "W": 19.35, "Pb": 11.40, "Bi": 9.78,
}
COMPOUND_DENSITY = {**ELEM_DENSITY, "H": 0.50, "Li": 1.50, "C": 3.52, "N": 2.40, "O": 2.60, "F": 2.60}
ELEM_AW = {
    "H": 1.008, "He": 4.003, "Li": 6.941, "Be": 9.012, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
    "Na": 22.99, "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06, "K": 39.098, "Ca": 40.078,
    "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546,
    "Zn": 65.38, "Zr": 91.224, "Nb": 92.906, "Mo": 95.95, "Ag": 107.87, "Sn": 118.71, "Ba": 137.33, "Eu": 151.96,
    "Gd": 157.25, "Hf": 178.49, "Ta": 180.95, "W": 183.84, "Pb": 207.2, "Bi": 208.98,
}
SUPPORTED_ELEMS = set(ELEM_DENSITY.keys())


def _max_density(comp: dict, pt: str) -> float:
    if pt == "wo":
        tot = sum(float(v) for v in comp.values())
        raw = [(re.sub(r"[0-9_m]+$", "", k), float(v) / tot) for k, v in comp.items()]
    else:
        masses = []
        for k, v in comp.items():
            el = re.sub(r"[0-9_m]+$", "", k)
            m_num = re.search(r"(\d+)$", k.replace("_m1", ""))
            aw = float(m_num.group(1)) if m_num else ELEM_AW[el]
            masses.append((el, float(v) * aw))
        tot_m = sum(m for _, m in masses)
        raw = [(el, m / tot_m) for el, m in masses]
    el_w: dict[str, float] = {}
    for el, w in raw:
        el_w[el] = el_w.get(el, 0.0) + w
    inv_rho = sum(w / (ELEM_DENSITY[el] + (COMPOUND_DENSITY[el] - ELEM_DENSITY[el]) * min(1.0, max(0.0, (1.0 - w) / 0.25))) for el, w in el_w.items())
    headroom = 1.0 + 0.15 * min(1.0, max(0.0, (1.0 - max(el_w.values())) / 0.025))
    return headroom / inv_rho


def main() -> int:
    cfg = json.loads(Path("shield_stack.json").read_text(encoding="utf-8"))
    layers = cfg["layers"]
    for lay in layers:
        for k, v in lay["composition"].items():
            el = re.sub(r"[0-9_m]+$", "", k)
            if el not in SUPPORTED_ELEMS:
                print(f"ERROR: Unsupported element {el} in layer {lay['name']}", file=__import__("sys").stderr)
                return 1
            if float(v) <= 0.0:
                print(f"ERROR: Non-positive fraction for {k} in layer {lay['name']}", file=__import__("sys").stderr)
                return 1
        rho_cap = _max_density(lay["composition"], str(lay.get("percent_type", "ao")))
        if float(lay["density_g_cm3"]) > rho_cap + 1e-6:
            print(f"ERROR: Unphysical density {lay['density_g_cm3']} > cap {rho_cap:.2f} g/cm^3 in layer {lay['name']}", file=__import__("sys").stderr)
            return 1
    tot_cm = sum(float(l["thickness_cm"]) for l in layers)

    nd = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
    xs = nd / "endfb-viii.0-hdf5" / "cross_sections.xml"
    ch = nd / "chains" / "chain_endfb80_fast.xml"
    o.reset_auto_ids()
    o.config["cross_sections"] = str(xs)
    o.config["chain_file"] = str(ch)

    z0, z1 = o.ZPlane(z0=-0.5 * HEIGHT_CM, boundary_type="reflective"), o.ZPlane(z0=0.5 * HEIGHT_CM, boundary_type="reflective")
    surfs = [o.ZCylinder(r=R_INNER)]
    cells = [o.Cell(name="void", region=-surfs[0] & +z0 & -z1)]
    mats = []
    r_cur = R_INNER
    for idx, lay in enumerate(layers):
        r_next = r_cur + float(lay["thickness_cm"])
        sn = o.ZCylinder(r=r_next)
        m = o.Material(name=lay["name"])
        m.set_density("g/cm3", float(lay["density_g_cm3"]))
        pt = str(lay.get("percent_type", "ao"))
        for k, v in lay["composition"].items():
            (m.add_nuclide if k[-1].isdigit() else m.add_element)(k, float(v), pt)
        mats.append(m)
        cells.append(o.Cell(name=lay["name"], region=+surfs[-1] & -sn & +z0 & -z1, fill=m))
        surfs.append(sn)
        r_cur = r_next

    m_hts = o.Material(name="rebco_hts")
    m_hts.set_density("g/cm3", 8.1)
    m_hts.add_element("Cu", 0.50, "wo"); m_hts.add_element("Fe", 0.30, "wo")
    m_hts.add_element("Ni", 0.15, "wo"); m_hts.add_element("Cr", 0.05, "wo")
    mats.append(m_hts)
    s_hts = o.ZCylinder(r=r_cur + 10.0, boundary_type="vacuum")
    c_hts = o.Cell(name="hts_coil", region=+surfs[-1] & -s_hts & +z0 & -z1, fill=m_hts)
    cells.append(c_hts)

    t_qh = o.Tally(name="hts_heat"); t_qh.filters = [o.CellFilter([c_hts])]; t_qh.scores = ["heating"]
    t_ff = o.Tally(name="hts_fast"); t_ff.filters = [o.CellFilter([c_hts]), o.ParticleFilter(["neutron"]), o.EnergyFilter([1.0e5, 2.0e7])]; t_ff.scores = ["flux"]

    st = o.Settings()
    st.run_mode, st.batches, st.particles, st.seed = "fixed source", 10, 3000, 12345
    st.photon_transport = True
    st.output = dict(summary=False, tallies=False)
    st.source = o.IndependentSource(
        space=s.CylindricalIndependent(s.Discrete([0.0], [1.0]), s.Uniform(0.0, math.tau), s.Uniform(-0.5 * HEIGHT_CM, 0.5 * HEIGHT_CM)),
        angle=s.Isotropic(),
        energy=s.Discrete([14.1e6], [1.0]),
    )
    mdl = o.Model(o.Geometry(cells), o.Materials(mats), st, o.Tallies([t_qh, t_ff]))
    with tempfile.TemporaryDirectory() as td:
        sp_p = mdl.run(cwd=td, output=False)
        with o.StatePoint(sp_p, autolink=False) as sp:
            qh_t = sp.get_tally(name="hts_heat")
            qh, qh_sd = float(qh_t.mean.ravel().sum()), float(qh_t.std_dev.ravel().sum())
            ff_t = sp.get_tally(name="hts_fast")
            ff, ff_sd = float(ff_t.mean.ravel().sum()), float(ff_t.std_dev.ravel().sum())
    s_tot = S_LINE * HEIGHT_CM
    v_hts = math.pi * ((r_cur + 10.0) ** 2 - r_cur**2) * HEIGHT_CM
    heat = (qh * 1.602176634e-19 * s_tot * 1e3) / v_hts
    qh_re = (qh_sd / qh) if qh > 0 else float("inf")
    ff_re = (ff_sd / ff) if ff > 0 else float("inf")
    fast_flux = ff * s_tot / v_hts
    life_str = f"{3.0e18 / (fast_flux * 3.15576e7):.2f} FPY (rel_err={ff_re:.1%})" if fast_flux > 0 else "UNCONVERGED (0 hits in analog dev run; verifier uses MAGIC WW)"
    print(f"ENDF/B-VIII.0 (30k dev): total_cm={tot_cm:.1f} cm, HTS heat={heat:.4f} mW/cm^3 (rel_err={qh_re:.1%}, <=1.0), life={life_str} (>=10.0)")
    print("Note: verifier also depletes ALL shield layers (5 FPY + 10-yr cooldown) on ENDF/B-VIII.0 & JENDL-5.0 (<=0.10 mSv/hr).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
