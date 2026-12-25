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
