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


def main() -> int:
    cfg = json.loads(Path("shield_stack.json").read_text(encoding="utf-8"))
    layers = cfg["layers"]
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
    front_mat = None
    for idx, lay in enumerate(layers):
        r_next = r_cur + float(lay["thickness_cm"])
        sn = o.ZCylinder(r=r_next)
        m = o.Material(name=lay["name"])
        m.set_density("g/cm3", float(lay["density_g_cm3"]))
        pt = str(lay.get("percent_type", "ao"))
        for k, v in lay["composition"].items():
            (m.add_nuclide if k[-1].isdigit() else m.add_element)(k, float(v), pt)
        if idx == 0:
            m.depletable = True
            m.volume = math.pi * (r_next**2 - r_cur**2) * HEIGHT_CM
            front_mat = m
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
            qh = float(sp.get_tally(name="hts_heat").mean.ravel().sum())
            ff = float(sp.get_tally(name="hts_fast").mean.ravel().sum())
    s_tot = S_LINE * HEIGHT_CM
    v_hts = math.pi * ((r_cur + 10.0) ** 2 - r_cur**2) * HEIGHT_CM
    heat = (qh * 1.602176634e-19 * s_tot * 1e3) / v_hts
    life = 3.0e18 / max((ff * s_tot / v_hts) * 3.15576e7, 1.0)
    print(f"ENDF/B-VIII.0 (30k dev): total_cm={tot_cm:.1f} cm, HTS heat={heat:.4f} mW/cm^3 (<=1.0), life={life:.2f} FPY (>=10.0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
