"""Fast local dev check for f01_net_gain_fusion_reactor (ENDF/B-VIII.0, 20k histories)."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

# Max physical room-temperature densities [g/cm^3] for common elements (blocks unobtainium)
ELEM_DENSITY = {
    "H": 0.15, "He": 0.2, "Li": 0.54, "Be": 1.85, "B": 2.46, "C": 2.27, "N": 1.2, "O": 1.5, "F": 1.7,
    "Na": 0.97, "Mg": 1.74, "Al": 2.70, "Si": 2.33, "P": 1.82, "S": 2.07, "K": 0.86, "Ca": 1.55,
    "Ti": 4.51, "V": 6.11, "Cr": 7.19, "Mn": 7.44, "Fe": 7.87, "Co": 8.90, "Ni": 8.91, "Cu": 8.96,
    "Zn": 7.14, "Zr": 6.52, "Sn": 7.31, "Ba": 3.62, "Gd": 7.90, "Hf": 13.31, "Ta": 16.65, "W": 19.35, "Pb": 11.34,
}
FORBIDDEN = {"Nb", "Mo", "Ag", "Eu", "Tb", "Bi", "U", "Th", "Pu", "Np", "Am"}


def _elem(sym: str) -> str:
    return re.sub(r"[0-9_m]+$", "", sym)


def _plasma_closure(R_cm: float, a_cm: float, B0: float, P_aux: float, delta_ib_cm: float):
    R, a = R_cm / 100.0, a_cm / 100.0
    kappa = 1.75
    V_p = 2.0 * (math.pi**2) * R * (a**2) * kappa
    S_fw = 4.0 * (math.pi**2) * R * a * math.sqrt(0.5 * (1.0 + kappa**2))
    r_coil = R_cm - a_cm - delta_ib_cm
    B_max = B0 * R_cm / max(r_coil, 1.0)
    # Realistic IPB98(y,2) + Troyon-beta fusion power scaling [MW]
    p_fus_raw = 0.0018 * V_p * (B0**3.6) * ((P_aux / 50.0) ** 0.35) * ((a / 1.2) ** 0.4)
    p_fus = min(p_fus_raw, 2500.0)
    nwl = 0.8 * p_fus / max(S_fw, 1e-6)
    return {"V_p": V_p, "S_fw": S_fw, "B_max": B_max, "r_coil": r_coil, "P_fus": p_fus, "nwl": nwl}


def main() -> int:
    cfg = json.loads(Path("reactor_design.json").read_text(encoding="utf-8"))
    R_cm, a_cm = float(cfg["major_radius_cm"]), float(cfg["minor_radius_cm"])
    B0, P_aux = float(cfg["b0_t"]), float(cfg["p_aux_mw"])
    if not (5.0 <= B0 <= 14.0 and 10.0 <= P_aux <= 120.0):
        print(f"ERROR: b0_t={B0} must be in [5.0, 14.0] and p_aux_mw={P_aux} must be in [10.0, 120.0]", file=sys.stderr)
        return 1
    layers = cfg["layers"]
    delta_ib = sum(float(l["thickness_cm"]) for l in layers)
    pl = _plasma_closure(R_cm, a_cm, B0, P_aux, delta_ib)
    print(f"Geometry: R={R_cm:.0f} cm, a={a_cm:.0f} cm, R/a={R_cm/a_cm:.2f}, thick={delta_ib:.1f} cm, r_coil={pl['r_coil']:.1f} cm")
    print(f"Plasma:   B0={B0:.2f} T, B_max={pl['B_max']:.2f} T (<=21), P_fus={pl['P_fus']:.1f} MW, NWL={pl['nwl']:.2f} MW/m^2 (<=3.0)")

    import openmc as o

    nd = Path(os.environ.get("OPENMC_NUCLEAR_DATA", "/nuclear-data"))
    o.reset_auto_ids()
    o.config["cross_sections"] = str(nd / "endfb-viii.0-hdf5" / "cross_sections.xml")

    surfs = [o.ZTorus(a=R_cm, b=a_cm, c=a_cm)]
    cells = [o.Cell(name="plasma", region=-surfs[0])]
    mats, blank_mats = [], []
    r_cur = a_cm
    for idx, lay in enumerate(layers):
        r_next = r_cur + float(lay["thickness_cm"])
        s_next = o.ZTorus(a=R_cm, b=r_next, c=r_next)
        m = o.Material(name=lay["name"])
        m.set_density("g/cm3", float(lay["density_g_cm3"]))
        pt = str(lay.get("percent_type", "ao"))
        for k, v in lay["composition"].items():
            if _elem(k) in FORBIDDEN and float(v) > 5e-4:
                print(f"ERROR: Forbidden GTCC precursor {k} in {lay['name']}", file=sys.stderr)
                return 1
            (m.add_nuclide if k[-1].isdigit() else m.add_element)(k, float(v), pt)
        mats.append(m)
        if lay["role"] in ("first_wall", "multiplier", "blanket"):
            blank_mats.append(m)
        cells.append(o.Cell(name=lay["name"], region=+surfs[-1] & -s_next, fill=m))
        surfs.append(s_next)
        r_cur = r_next

    # 20 cm REBCO HTS coil pack outside shield
    m_hts = o.Material(name="rebco_hts")
    m_hts.set_density("g/cm3", 8.1)
    m_hts.add_element("Cu", 0.50, "wo"); m_hts.add_element("Fe", 0.30, "wo")
    m_hts.add_element("Ni", 0.15, "wo"); m_hts.add_element("Cr", 0.05, "wo")
    mats.append(m_hts)
    s_hts = o.ZTorus(a=R_cm, b=r_cur + 20.0, c=r_cur + 20.0, boundary_type="vacuum")
    c_hts = o.Cell(name="hts_coil", region=+surfs[-1] & -s_hts, fill=m_hts)
    cells.append(c_hts)

    t_tbr = o.Tally(name="TBR"); t_tbr.scores = ["(n,Xt)"]
    t_m = o.Tally(name="M_heat"); t_m.filters = [o.MaterialFilter(blank_mats)]; t_m.scores = ["heating"]
    t_qh = o.Tally(name="hts_heat"); t_qh.filters = [o.CellFilter([c_hts])]; t_qh.scores = ["heating"]
    t_ff = o.Tally(name="hts_fast"); t_ff.filters = [o.CellFilter([c_hts]), o.ParticleFilter(["neutron"]), o.EnergyFilter([1.0e5, 2.0e7])]; t_ff.scores = ["flux"]

    st = o.Settings()
    st.run_mode, st.batches, st.particles, st.seed = "fixed source", 10, 2000, 12345
    st.photon_transport = True
    st.output = dict(summary=False, tallies=False)
    st.source = o.IndependentSource(
        space=o.stats.CylindricalIndependent(o.stats.Discrete([R_cm], [1.0]), o.stats.Uniform(0.0, math.tau), o.stats.Discrete([0.0], [1.0])),
        energy=o.stats.Discrete([14.1e6], [1.0]),
    )
    mdl = o.Model(o.Geometry(cells), o.Materials(mats), st, o.Tallies([t_tbr, t_m, t_qh, t_ff]))
    with tempfile.TemporaryDirectory() as td:
        sp_p = mdl.run(cwd=td, output=False)
        with o.StatePoint(sp_p, autolink=False) as sp:
            tbr_m = float(sp.get_tally(name="TBR").mean.ravel().sum())
            tbr_sd = float(sp.get_tally(name="TBR").std_dev.ravel().sum())
            m_ev = float(sp.get_tally(name="M_heat").mean.ravel().sum())
            qh_t = sp.get_tally(name="hts_heat")
            qh_ev, qh_sd = float(qh_t.mean.ravel().sum()), float(qh_t.std_dev.ravel().sum())
            ff_t = sp.get_tally(name="hts_fast")
            ff_val, ff_sd = float(ff_t.mean.ravel().sum()), float(ff_t.std_dev.ravel().sum())

    s_n = (pl["P_fus"] * 1e6) / (17.586e6 * 1.602176634e-19)
    M_mult = m_ev / 14.1e6
    v_hts_cm3 = 2.0 * (math.pi**2) * R_cm * ((r_cur + 20.0) ** 2 - r_cur**2)
    q_hts_mw_cm3 = (qh_ev * 1.602176634e-19 * s_n * 1e3) / v_hts_cm3
    qh_re = (qh_sd / qh_ev) if qh_ev > 0 else float("inf")
    q_cryo_kw = (qh_ev * 1.602176634e-19 * s_n) * 1e-3
    fast_flux = (ff_val * s_n) / v_hts_cm3
    ff_re = (ff_sd / ff_val) if ff_val > 0 else float("inf")
    life_str = f"{3.0e18 / (fast_flux * 3.15576e7):.2f} FPY (rel_err={ff_re:.1%})" if fast_flux > 0 else "UNCONVERGED (0 hits in analog dev run; verifier uses MAGIC WW)"

    p_th = M_mult * 0.8 * pl["P_fus"] + 0.2 * pl["P_fus"] + P_aux
    p_egross = 0.40 * p_th
    p_cryo_mw = 35.0 * q_cryo_kw * 1e-3
    p_recirc = P_aux / 0.45 + p_cryo_mw + 0.06 * p_egross + 15.0
    q_eng = p_egross / p_recirc
    print(f"OpenMC:   TBR={tbr_m:.4f}+/-{tbr_sd:.4f} (TBR-2SE={tbr_m-2*tbr_sd:.4f}), M={M_mult:.3f}")
    print(f"HTS:      heat={q_hts_mw_cm3:.4f} mW/cm^3 (rel_err={qh_re:.1%}, <=2.0), life={life_str} (>=5.0), P_cryo={p_cryo_mw:.2f} MW")
    print(f"Plant:    P_gross={p_egross:.1f} MWe, P_recirc={p_recirc:.1f} MWe, Q_eng={q_eng:.3f} (>1.0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
