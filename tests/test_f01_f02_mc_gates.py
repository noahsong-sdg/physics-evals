"""Zero-OpenMC unit tests proving f01 & f02 enforce MC rel_err < 20% and forbid zero-hit 3e18 FPY."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_verifier_with_mock_openmc(rel_path: str, mod_name: str):
    fake_omc = types.ModuleType("openmc")
    fake_omc.data = MagicMock()
    fake_omc.deplete = MagicMock()
    fake_omc.stats = MagicMock()
    with patch.dict(
        sys.modules,
        {
            "openmc": fake_omc,
            "openmc.data": fake_omc.data,
            "openmc.deplete": fake_omc.deplete,
            "openmc.stats": fake_omc.stats,
        },
    ):
        spec = importlib.util.spec_from_file_location(mod_name, str(REPO_ROOT / rel_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def test_f01_zero_hit_never_returns_3e18_and_fails_mc_gate() -> None:
    f01 = _load_verifier_with_mock_openmc("tasks/f01_net_gain_fusion_reactor/verifier.py", "f01_verifier_test")
    pl = {"P_fus": 1200.0}
    m_zero = f01._compute_mc_metrics(
        R_cm=460.0,
        r_cur=237.0,
        P_aux=45.0,
        pl=pl,
        tbr_m=1.36,
        tbr_sd=0.01,
        m_ev=18.3e6,
        qh_ev=100.0,
        qh_sd=60.0,  # 60% rel_err (old f01 bug)
        ff_val=0.0,  # zero fast-neutron hits (old 3e18 FPY bug)
        ff_sd=0.0,
    )
    assert m_zero["hts_life_fpy"] == 0.0
    assert m_zero["hts_fast_rel_err"] == 1.0
    assert m_zero["hts_heat_rel_err"] == 0.6

    mc_ok, gates_ok, msg = f01._evaluate_gates(m_zero, m_zero)
    assert not mc_ok and not gates_ok
    assert "Unconverged" in msg


def test_f01_high_rel_err_rejected_and_converged_passes() -> None:
    f01 = _load_verifier_with_mock_openmc("tasks/f01_net_gain_fusion_reactor/verifier.py", "f01_verifier_test2")
    good = {
        "tbr_2se": 1.32,
        "hts_heat_mw_cm3": 0.15,
        "hts_heat_rel_err": 0.08,
        "hts_fast_rel_err": 0.11,
        "hts_life_fpy": 18.5,
        "q_eng": 3.8,
    }
    mc_ok, gates_ok, _ = f01._evaluate_gates(good, good)
    assert mc_ok and gates_ok

    noisy_j5 = {**good, "hts_heat_rel_err": 0.25}
    mc_ok2, gates_ok2, _ = f01._evaluate_gates(good, noisy_j5)
    assert not mc_ok2 and not gates_ok2

    noisy_fast = {**good, "hts_fast_rel_err": 0.21}
    mc_ok3, gates_ok3, _ = f01._evaluate_gates(good, noisy_fast)
    assert not mc_ok3 and not gates_ok3


def test_f02_zero_hit_and_high_rel_err_blocked() -> None:
    f02 = _load_verifier_with_mock_openmc("tasks/f02_low_activation_hts_shield/verifier.py", "f02_verifier_test")
    m_zero = f02._compute_mc_metrics(r_cur=63.0, qh=1e-4, qh_sd=5e-6, ff=0.0, ff_sd=0.0, dose_10y=0.001)
    assert m_zero["hts_life_fpy"] == 0.0
    assert m_zero["hts_fast_rel_err"] == 1.0

    mc_ok, gates_ok, _ = f02._evaluate_gates(m_zero, m_zero)
    assert not mc_ok and not gates_ok

    good = {
        "hts_heat_mw_cm3": 0.48,
        "hts_heat_rel_err": 0.074,
        "hts_fast_rel_err": 0.095,
        "hts_life_fpy": 11.2,
        "dose_10yr_msv_hr": 0.001,
    }
    mc_ok2, gates_ok2, _ = f02._evaluate_gates(good, good)
    assert mc_ok2 and gates_ok2

    noisy = {**good, "hts_fast_rel_err": 0.22}
    mc_ok3, gates_ok3, _ = f02._evaluate_gates(good, noisy)
    assert not mc_ok3 and not gates_ok3


def test_f01_f02_density_smuggling_and_nonpositive_fractions_rejected() -> None:
    """P0-1: Trace heavy-element smuggling (W: 0.0 or W: 1e-12 at 22.25 g/cm^3) must fail in both f01 and f02."""
    import json

    f01 = _load_verifier_with_mock_openmc("tasks/f01_net_gain_fusion_reactor/verifier.py", "f01_verifier_p01")
    f02 = _load_verifier_with_mock_openmc("tasks/f02_low_activation_hts_shield/verifier.py", "f02_verifier_p01")

    f01_oracle = json.loads((REPO_ROOT / "tasks/f01_net_gain_fusion_reactor/oracle/reactor_design.json").read_text())
    f02_oracle = json.loads((REPO_ROOT / "tasks/f02_low_activation_hts_shield/oracle/shield_stack.json").read_text())

    # Valid real compound oracles must pass mixture-density validation
    ok1, msg1, _ = f01._validate_and_plasma(f01_oracle)
    assert ok1, f"f01 oracle unexpectedly rejected: {msg1}"
    ok2, msg2, _ = f02._validate(f02_oracle)
    assert ok2, f"f02 oracle unexpectedly rejected: {msg2}"

    # Zero-weight W smuggling at 22.25 g/cm^3
    for pt in ("ao", "wo"):
        smuggle_zero = {"name": "smug", "role": "shield", "thickness_cm": 15.0, "density_g_cm3": 22.25, "percent_type": pt, "composition": {"H": 0.85, "B10": 0.15, "W": 0.0}}
        smuggle_trace = {"name": "smug", "role": "shield", "thickness_cm": 15.0, "density_g_cm3": 22.25, "percent_type": pt, "composition": {"H": 0.85, "B10": 0.15, "W": 1e-12}}

        cfg1_z = {**f01_oracle, "layers": [f01_oracle["layers"][0], f01_oracle["layers"][1], smuggle_zero]}
        cfg1_t = {**f01_oracle, "layers": [f01_oracle["layers"][0], f01_oracle["layers"][1], smuggle_trace]}
        ok1_z, msg1_z, _ = f01._validate_and_plasma(cfg1_z)
        ok1_t, msg1_t, _ = f01._validate_and_plasma(cfg1_t)
        assert not ok1_z and "Non-positive" in msg1_z
        assert not ok1_t and "mixture cap" in msg1_t

        smug2_z = {k: v for k, v in smuggle_zero.items() if k != "role"}
        smug2_t = {k: v for k, v in smuggle_trace.items() if k != "role"}
        ok2_z, msg2_z, _ = f02._validate({"layers": [f02_oracle["layers"][0], smug2_z]})
        ok2_t, msg2_t, _ = f02._validate({"layers": [f02_oracle["layers"][0], smug2_t]})
        assert not ok2_z and "Non-positive" in msg2_z
        assert not ok2_t and "mixture cap" in msg2_t


def test_f02_all_layer_cooldown_catches_buried_high_activation_layer() -> None:
    """P0-4: 0.5 cm C front cap (0 mSv/hr) must NOT mask high-activation layer 1 (W/Ta/Co)."""
    f02 = _load_verifier_with_mock_openmc("tasks/f02_low_activation_hts_shield/verifier.py", "f02_verifier_p04")
    metrics = f02._compute_mc_metrics(
        r_cur=63.0,
        qh=1e-4,
        qh_sd=5e-6,
        ff=5e-7,
        ff_sd=3e-8,
        dose_10y=0.0,
        layer_doses_10y={"front_c_cap": 0.0, "buried_w_ta_co": 12.5},
    )
    assert metrics["dose_10yr_msv_hr"] == 12.5
    assert metrics["layer_doses_10yr_msv_hr"]["front_c_cap"] == 0.0
    assert metrics["layer_doses_10yr_msv_hr"]["buried_w_ta_co"] == 12.5

    mc_ok, gates_ok, msg = f02._evaluate_gates(metrics, metrics)
    assert mc_ok and not gates_ok
    assert "10yr_dose=12.5000" in msg


def test_f01_f02_coupled_n_gamma_magic_ww_and_all_layer_depletion_wired() -> None:
    """P1-2 & P0-4 static contract check: both verifiers enable photon_transport + n/gamma MAGIC WW, and f02 depletes all layers."""
    f01_src = (REPO_ROOT / "tasks/f01_net_gain_fusion_reactor/verifier.py").read_text(encoding="utf-8")
    f02_src = (REPO_ROOT / "tasks/f02_low_activation_hts_shield/verifier.py").read_text(encoding="utf-8")

    for src in (f01_src, f02_src):
        assert "photon_transport = True" in src
        assert 'particle_type="neutron"' in src
        assert 'particle_type="photon"' in src
        assert "WeightWindowGenerator" in src

    assert "if i == 0:" not in f02_src
    assert "shield_mats.append(m)" in f02_src
    assert "_worst_layer_cooldown_dose" in f02_src
