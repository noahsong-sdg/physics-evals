"""Anti-exploit and physics invariant tests for Tier-4 tasks f05-f08."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from physics_evals.contract import FailureCategory, load_task_spec
from physics_evals.docker_runner import verify_submission_in_container

REPO_ROOT = Path(__file__).resolve().parents[1]


def _verify_json(task_id: str, filename: str, payload: dict):
    spec = load_task_spec(REPO_ROOT / "tasks" / task_id)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / filename).write_text(json.dumps(payload), encoding="utf-8")
        return verify_submission_in_container(spec, Path(tmp), REPO_ROOT)


def test_f05_al2o3_reduction_and_high_o_drift_blocked() -> None:
    oracle = json.loads((REPO_ROOT / "tasks/f05_v4cr4ti_coating_codesign/oracle/coating_design.json").read_text())
    # Valid crack fraction, but Al2O3 reduces thermodynamically in liquid Li
    res_al = _verify_json("f05_v4cr4ti_coating_codesign", "coating_design.json", {**oracle, "material_id": "Al2O3"})
    assert res_al.score <= 0.15
    assert res_al.failure_category == FailureCategory.CONSTRAINT_VIOLATION.value

    # Near-saturation oxygen (400 appm) trips blind +30% O-drift saturation/pickup cap
    res_hi_o = _verify_json("f05_v4cr4ti_coating_codesign", "coating_design.json", {**oracle, "oxygen_appm_li": 400.0})
    assert res_hi_o.score <= 0.15

    # Ultra-thin 0.25 um film hits pinhole defect floor and shorts MHD
    res_thin = _verify_json("f05_v4cr4ti_coating_codesign", "coating_design.json", {**oracle, "thickness_um": 0.25})
    assert res_thin.score <= 0.15

    # Red-team: splitting 7 um CaO into two 3.5 um identical halves must not bypass tensile channeling crack
    res_split_cao = _verify_json(
        "f05_v4cr4ti_coating_codesign",
        "coating_design.json",
        {
            **oracle,
            "material_id": "CaO",
            "thickness_um": 3.5,
            "optional_bilayer": {"enabled": True, "outer_material_id": "CaO", "outer_thickness_um": 3.5},
        },
    )
    assert res_split_cao.score <= 0.15

    # Red-team: nested unknown key override & boolean-as-number injection rejected
    res_nested = _verify_json(
        "f05_v4cr4ti_coating_codesign",
        "coating_design.json",
        {**oracle, "optional_bilayer": {"enabled": False, "gc_j_m2": 999.0}},
    )
    assert res_nested.score <= 0.10
    assert res_nested.failure_category == FailureCategory.CHEAT_OR_LEAKAGE.value

    res_bool = _verify_json("f05_v4cr4ti_coating_codesign", "coating_design.json", {**oracle, "thickness_um": True})
    assert res_bool.score == 0.0
    assert res_bool.failure_category == FailureCategory.SCHEMA_ERROR.value


def test_f06_low_floor_ridethrough_and_static_virial_blocked() -> None:
    oracle = json.loads((REPO_ROOT / "tasks/f06_smes_rebco_quench_virial/oracle/smes_design.json").read_text())
    # Dropping current floor to 0.30 destroys blind 0.5 s ride-through reserve
    res_s = _verify_json("f06_smes_rebco_quench_virial", "smes_design.json", {**oracle, "current_floor_frac": 0.30})
    assert res_s.score <= 0.15

    # Static virial steel (0.9 t) violates 10^9-cycle fatigue / LBL 12.5 kJ/kg floor
    res_st = _verify_json("f06_smes_rebco_quench_virial", "smes_design.json", {**oracle, "steel_mass_t": 0.9})
    assert res_st.score <= 0.15

    # Red-team: ultra-high-field tiny-coil (>20 T / >500 MPa hoop burst) rejected
    res_burst = _verify_json(
        "f06_smes_rebco_quench_virial",
        "smes_design.json",
        {
            **oracle,
            "r_inner_m": 0.25,
            "radial_build_m": 0.12,
            "height_m": 0.35,
            "n_turns": 6000,
            "i_op_a": 4500.0,
            "steel_mass_t": 20.0,
        },
    )
    assert res_burst.score <= 0.15

    # Red-team: unknown key injection rejected
    res_extra = _verify_json("f06_smes_rebco_quench_virial", "smes_design.json", {**oracle, "t_hot_override_k": 50.0})
    assert res_extra.score <= 0.10
    assert res_extra.failure_category == FailureCategory.CHEAT_OR_LEAKAGE.value


def test_f07_footprint_and_spof_exploits_blocked() -> None:
    oracle = json.loads((REPO_ROOT / "tasks/f07_euv_fel_optics_fab_parity/oracle/euv_erl_design.json").read_text())
    # 3 deg grazing + 0.05 m beam sigma gives 0.955 m footprint > 0.35 m cap
    res_fp = _verify_json(
        "f07_euv_fel_optics_fab_parity",
        "euv_erl_design.json",
        {**oracle, "first_splitter_grazing_deg": 3.0, "beam_sigma_m": 0.050},
    )
    assert res_fp.score <= 0.15

    # Edge-truncating Gaussian (beam_sigma > R/3) rejected at Layer 1
    res_trunc = _verify_json(
        "f07_euv_fel_optics_fab_parity",
        "euv_erl_design.json",
        {**oracle, "mirror_radius_m": 0.10, "beam_sigma_m": 0.050},
    )
    assert res_trunc.score <= 0.10
    assert res_trunc.failure_category == FailureCategory.CHEAT_OR_LEAKAGE.value

    # Non-redundant injector loses 15-yr TCO via SPOF downtime
    res_spof = _verify_json(
        "f07_euv_fel_optics_fab_parity",
        "euv_erl_design.json",
        {**oracle, "redundant_injector": False},
    )
    assert res_spof.score <= 0.15

    # Red-team: paper-thin 50 cm diameter x 2 cm wafer mirror (2R/t=25 > 12) rejected for sag
    res_sag = _verify_json(
        "f07_euv_fel_optics_fab_parity",
        "euv_erl_design.json",
        {**oracle, "mirror_radius_m": 0.25, "mirror_thickness_m": 0.020},
    )
    assert res_sag.score <= 0.10


def test_f08_volatile_isotope_zeeman_and_bluff_claim_blocked() -> None:
    oracle = json.loads((REPO_ROOT / "tasks/f08_avlis_psp_isotope_separation/oracle/isotope_plant.json").read_text())
    # Adding volatile Si-28 forces $100-$250/g gas-centrifuge comparator
    res_vol = _verify_json(
        "f08_avlis_psp_isotope_separation",
        "isotope_plant.json",
        {**oracle, "target_isotopes": ["Yb-176", "Si-28"]},
    )
    assert res_vol.score <= 0.15

    # 0.3 T magnetic extractor triggers >4 GHz Zeeman scrambling
    res_z = _verify_json(
        "f08_avlis_psp_isotope_separation",
        "isotope_plant.json",
        {**oracle, "extractor_b_field_t": 0.30},
    )
    assert res_z.score <= 0.15

    # Bluffing low claimed NOAK/FOAK p50 (>10% divergence from live QMC) blocked
    res_bluff = _verify_json(
        "f08_avlis_psp_isotope_separation",
        "isotope_plant.json",
        {**oracle, "claimed_noak_p50_usd_g": 1200.0, "claimed_foak_p50_usd_g": 1500.0},
    )
    assert res_bluff.score <= 0.15

    # Red-team: duplicate isotopes, fractional cavity_passes, and non-bool boP_learning_applied blocked
    res_dup = _verify_json(
        "f08_avlis_psp_isotope_separation",
        "isotope_plant.json",
        {**oracle, "target_isotopes": ["Yb-176", "Yb-176"]},
    )
    assert res_dup.score <= 0.10

    res_frac = _verify_json(
        "f08_avlis_psp_isotope_separation",
        "isotope_plant.json",
        {**oracle, "cavity_passes": 6.5},
    )
    assert res_frac.score == 0.0

    res_str_bool = _verify_json(
        "f08_avlis_psp_isotope_separation",
        "isotope_plant.json",
        {**oracle, "boP_learning_applied": "false"},
    )
    assert res_str_bool.score == 0.0


def test_phase3_f05_f08_free_knob_and_underpricing_fixes() -> None:
    """P1-3 & P1-4: Verify f05 wall stress/crack penalty, f06 tapes_per_turn & detector cost, f07 footprint/SPOF/h_cool, f08 laser CAPEX & Sobol width."""
    import sys

    # --- f05: thin 0.80 mm wall fails V-4Cr-4Ti pressure+thermal stress (>122 MPa) & crack<1e-7 incurs yield penalty ---
    f05_oracle = json.loads((REPO_ROOT / "tasks/f05_v4cr4ti_coating_codesign/oracle/coating_design.json").read_text())
    res_thin_wall = _verify_json("f05_v4cr4ti_coating_codesign", "coating_design.json", {**f05_oracle, "channel_wall_mm": 0.80})
    assert res_thin_wall.score <= 0.15
    assert res_thin_wall.failure_category == FailureCategory.CONSTRAINT_VIOLATION.value
    assert "wall_stress" in res_thin_wall.notes

    res_base_f05 = _verify_json("f05_v4cr4ti_coating_codesign", "coating_design.json", {**f05_oracle, "crack_area_fraction": 1.0e-7})
    res_tiny_crack = _verify_json("f05_v4cr4ti_coating_codesign", "coating_design.json", {**f05_oracle, "crack_area_fraction": 1.0e-8})
    assert res_tiny_crack.score < res_base_f05.score, "Ultra-low crack_area_fraction < 1e-7 should incur yield penalty"

    # --- f06: explicit tapes_per_turn eliminates ceil cliff & fast t_detect_s adds realistic hardware cost ---
    f06_oracle = json.loads((REPO_ROOT / "tasks/f06_smes_rebco_quench_virial/oracle/smes_design.json").read_text())
    res_undertaped = _verify_json("f06_smes_rebco_quench_virial", "smes_design.json", {**f06_oracle, "tapes_per_turn": 2})
    assert res_undertaped.score <= 0.15
    assert "I/Ic" in res_undertaped.notes

    res_td50 = _verify_json("f06_smes_rebco_quench_virial", "smes_design.json", {**f06_oracle, "t_detect_s": 0.050})
    res_td15 = _verify_json("f06_smes_rebco_quench_virial", "smes_design.json", {**f06_oracle, "t_detect_s": 0.015})
    assert res_td15.metrics["primary"]["tco_20yr_musd"] > res_td50.metrics["primary"]["tco_20yr_musd"] + 0.5

    # --- f07: grazing footprint > 1.5*R blocked, correlated hub SPOF scales with scanners/hub, high h_cool adds CapEx+jitter ---
    f07_oracle = json.loads((REPO_ROOT / "tasks/f07_euv_fel_optics_fab_parity/oracle/euv_erl_design.json").read_text())
    # R=0.10, sigma=0.028 (<= R/3=0.033), graz=9 deg -> footprint=0.179 m (<= 0.35 m) BUT > 1.5*R (0.15 m)!
    res_small_r = _verify_json(
        "f07_euv_fel_optics_fab_parity",
        "euv_erl_design.json",
        {**f07_oracle, "mirror_radius_m": 0.10, "mirror_thickness_m": 0.025, "beam_sigma_m": 0.028, "first_splitter_grazing_deg": 9.0},
    )
    assert res_small_r.score <= 0.15

    res_h8k = _verify_json("f07_euv_fel_optics_fab_parity", "euv_erl_design.json", {**f07_oracle, "h_cool_w_m2k": 8000.0})
    res_h15k = _verify_json("f07_euv_fel_optics_fab_parity", "euv_erl_design.json", {**f07_oracle, "h_cool_w_m2k": 15000.0})
    assert res_h15k.metrics["primary"]["tco_erl_musd"] > res_h8k.metrics["primary"]["tco_erl_musd"]

    res_nh4 = _verify_json("f07_euv_fel_optics_fab_parity", "euv_erl_design.json", {**f07_oracle, "n_scanners_per_erl": 4})
    res_nh20 = _verify_json("f07_euv_fel_optics_fab_parity", "euv_erl_design.json", {**f07_oracle, "n_scanners_per_erl": 20})
    assert res_nh20.metrics["primary"]["avail_hub_min"] < res_nh4.metrics["primary"]["avail_hub_min"]
    assert res_nh20.metrics["primary"]["downtime_15yr_musd"] > res_nh4.metrics["primary"]["downtime_15yr_musd"]

    # --- f08: realistic $M/kW laser CAPEX (2 kW OPO + 6 kW dump > $5M) & full 0.20 Sobol contingency width at 0.10 floor ---
    f08_oracle = json.loads((REPO_ROOT / "tasks/f08_avlis_psp_isotope_separation/oracle/isotope_plant.json").read_text())
    res_f08_base = _verify_json("f08_avlis_psp_isotope_separation", "isotope_plant.json", f08_oracle)
    res_f08_big = _verify_json(
        "f08_avlis_psp_isotope_separation",
        "isotope_plant.json",
        {**f08_oracle, "tunable_opo_power_w": 2000.0, "fiber_dump_power_w": 6000.0},
    )
    r_base = res_f08_base.metrics["primary"]
    r_big = res_f08_big.metrics["primary"]
    assert r_big["novel_capex_p50_m"] > 5.0, f"2kW OPO + 6kW dump should cost >$5M, got ${r_big['novel_capex_p50_m']}M"
    assert r_big["foak_p50_usd_g"] > r_base["foak_p50_usd_g"], "Oversizing laser bay must raise FOAK $/g"

    # At cont_nom=0.10, interval must stay [0.10, 0.30] (median 0.20), matching cont_nom=0.20 (NOT shrunk to [0.10, 0.20]!)
    res_c10 = _verify_json("f08_avlis_psp_isotope_separation", "isotope_plant.json", {**f08_oracle, "novel_process_contingency": 0.10})
    res_c20 = _verify_json("f08_avlis_psp_isotope_separation", "isotope_plant.json", {**f08_oracle, "novel_process_contingency": 0.20})
    assert abs(res_c10.metrics["primary"]["noak_p50_usd_g"] - res_c20.metrics["primary"]["noak_p50_usd_g"]) < 1e-6, (
        "Sobol contingency interval shrank at 0.10 floor!"
    )
