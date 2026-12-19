"""Oracle reference solution for t01_openmc_chain_audit."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import openmc.deplete


def _add_reaction_if_missing(
    nuc_elem: ET.Element,
    rtype: str,
    target: str,
    q_ev: float,
    branching_ratio: float = 1.0,
) -> None:
    existing = [r for r in nuc_elem.findall("reaction") if r.attrib.get("type") == rtype]
    if existing:
        return
    attrib = {
        "type": rtype,
        "Q": f"{q_ev:.1f}",
        "target": target,
    }
    if not math.isclose(branching_ratio, 1.0, rel_tol=1e-9):
        attrib["branching_ratio"] = f"{branching_ratio:.4f}"
    ET.SubElement(nuc_elem, "reaction", attrib)
    if "reactions" in nuc_elem.attrib:
        nuc_elem.attrib["reactions"] = str(len(nuc_elem.findall("reaction")))


def _split_isomer_branch(
    nuc_elem: ET.Element,
    rtype: str,
    ground_target: str,
    isomer_target: str,
    isomer_frac: float,
    delta_e_ev: float,
) -> None:
    rxns = [r for r in nuc_elem.findall("reaction") if r.attrib.get("type") == rtype]
    if any(r.attrib.get("target") == isomer_target for r in rxns):
        return
    ground_rxns = [r for r in rxns if r.attrib.get("target") == ground_target]
    if len(ground_rxns) != 1:
        return
    g_elem = ground_rxns[0]
    g_elem.attrib["branching_ratio"] = f"{1.0 - isomer_frac:.4f}"
    m1_attrib = dict(g_elem.attrib)
    m1_attrib["target"] = isomer_target
    if "Q" in m1_attrib:
        m1_attrib["Q"] = f"{float(m1_attrib['Q']) - delta_e_ev:.1f}"
    m1_attrib["branching_ratio"] = f"{isomer_frac:.4f}"
    ET.SubElement(nuc_elem, "reaction", m1_attrib)
    if "reactions" in nuc_elem.attrib:
        nuc_elem.attrib["reactions"] = str(len(nuc_elem.findall("reaction")))


def patch_chain(stock_chain_path: Path, out_xml_path: Path) -> Path:
    """Patch stock OpenMC fast chain for 14-MeV (n,t) tritium breeding and Np236_m1/Nb92_m1 isomers."""
    stock_chain_path = Path(stock_chain_path)
    out_xml_path = Path(out_xml_path)
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(stock_chain_path)
    root = tree.getroot()

    # 1. Omitted (n,t) tritium-breeding reactions (OpenMC automatically adds secondary H3 for (n,t))
    li6 = root.find("nuclide[@name='Li6']")
    if li6 is not None:
        _add_reaction_if_missing(li6, "(n,t)", "He4", 4783470.0)

    be9 = root.find("nuclide[@name='Be9']")
    if be9 is not None:
        _add_reaction_if_missing(be9, "(n,t)", "Li7", -10439000.0)

    # 2. Evaluated 14-MeV Np237(n,2n) -> Np236_m1 (0.74) / Np236 (0.26) (arXiv:2608.12963 Table VI)
    np237 = root.find("nuclide[@name='Np237']")
    if np237 is not None:
        _split_isomer_branch(np237, "(n,2n)", "Np236", "Np236_m1", 0.74, 60000.0)

    # 3. Evaluated 14-MeV Nb93(n,2n) -> Nb92_m1 (0.3385) and Mo92(n,p) -> Nb92_m1 (0.5456)
    nb93 = root.find("nuclide[@name='Nb93']")
    if nb93 is not None:
        _split_isomer_branch(nb93, "(n,2n)", "Nb92", "Nb92_m1", 0.3385, 135500.0)

    mo92 = root.find("nuclide[@name='Mo92']")
    if mo92 is not None:
        _split_isomer_branch(mo92, "(n,p)", "Nb92", "Nb92_m1", 0.5456, 135500.0)

    tree.write(out_xml_path, encoding="utf-8", xml_declaration=True)

    # Parser self-verification
    loaded = openmc.deplete.Chain.from_xml(str(out_xml_path))
    for nuc, rtype in [("Np237", "(n,2n)"), ("Nb93", "(n,2n)"), ("Mo92", "(n,p)")]:
        rxns = [r for r in loaded[nuc].reactions if r.type == rtype]
        br_sum = sum(r.branching_ratio for r in rxns)
        if not math.isclose(br_sum, 1.0, rel_tol=1e-4):
            raise RuntimeError(f"{nuc}{rtype} branching_ratio sum={br_sum} != 1.0")
    return out_xml_path
