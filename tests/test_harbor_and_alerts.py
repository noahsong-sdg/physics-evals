"""Zero-network tests for Harbor v1 export (`scripts/export_harbor.py`) and `scripts/check_and_alert.py`."""

from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_and_alert  # noqa: E402
import export_harbor  # noqa: E402
from physics_evals.contract import FailureCategory, VerificationResult, discover_tasks  # noqa: E402


def test_export_harbor_all_16_tasks(tmp_path: Path) -> None:
    specs = discover_tasks(REPO_ROOT)
    assert len(specs) == 16
    for spec in specs:
        bundle = export_harbor.export_task_to_harbor(spec, tmp_path)
        toml_data = tomllib.loads((bundle / "task.toml").read_text(encoding="utf-8"))
        assert toml_data["version"] == "1.0"
        assert toml_data["metadata"]["task_id"] == spec.task_id
        assert toml_data["metadata"]["task_hash"] == spec.task_hash
        assert toml_data["metadata"]["submission_artifacts"] == spec.submission_artifacts
        assert toml_data["environment"]["docker_image"] == spec.image
        assert toml_data["environment"]["allow_internet"] is False
        assert (bundle / "instruction.md").is_file()
        assert (bundle / "tests" / "verifier.py").is_file()
        assert os.access(bundle / "tests" / "test.sh", os.X_OK)
        assert os.access(bundle / "solution" / "solve.sh", os.X_OK)
        assert (bundle / "environment" / "workspace").is_dir()


def test_check_and_alert_all_16_tasks_respects_tier4_thresholds(tmp_path: Path, capsys) -> None:
    specs = discover_tasks(REPO_ROOT)
    res_file = tmp_path / "results.json"

    def fake_run(model: str, spec, seed: int, retries: int = 1):
        sc = max(spec.oracle_min_score + 0.04, 0.52) if model == "oracle" else 0.10
        return VerificationResult(
            task_id=spec.task_id,
            task_hash=spec.task_hash,
            score=sc,
            failure_category=FailureCategory.NONE.value if model == "oracle" else FailureCategory.CONSTRAINT_VIOLATION.value,
        )

    # 1. Cold run populates all 16 tasks -> emits NEW EVALUATIONS, exits 0 (Tier-4 oracle ~0.52 >= 0.45/0.50!)
    with (
        patch.object(check_and_alert, "ensure_image"),
        patch.object(check_and_alert, "_run_model_on_task", side_effect=fake_run),
        patch.object(sys, "argv", ["check_and_alert.py", "--models", "oracle", "cheat", "--tasks", "all", "--results", str(res_file)]),
    ):
        rc1 = check_and_alert.main()
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "NEW EVALUATIONS (32)" in out1

    # 2. Second run with identical hashes -> completely silent, exit 0
    with (
        patch.object(check_and_alert, "ensure_image"),
        patch.object(check_and_alert, "_run_model_on_task", side_effect=AssertionError("should be cached")),
        patch.object(sys, "argv", ["check_and_alert.py", "--models", "oracle", "cheat", "--tasks", "all", "--results", str(res_file)]),
    ):
        rc2 = check_and_alert.main()
    assert rc2 == 0
    assert capsys.readouterr().out == ""

    # 3. Oracle health break on Tier-4 f05 (< 0.45) -> exit 1 + alert
    def broken_oracle(model: str, spec, seed: int, retries: int = 1):
        sc = 0.20 if (model == "oracle" and spec.task_id == "f05_v4cr4ti_coating_codesign") else max(spec.oracle_min_score + 0.04, 0.52)
        return VerificationResult(task_id=spec.task_id, task_hash=spec.task_hash, score=sc, failure_category="none")

    with (
        patch.object(check_and_alert, "ensure_image"),
        patch.object(check_and_alert, "_run_model_on_task", side_effect=broken_oracle),
        patch.object(sys, "argv", ["check_and_alert.py", "--models", "oracle", "--tasks", "f05_v4cr4ti_coating_codesign", "--check-oracles", "--results", str(res_file)]),
    ):
        rc3 = check_and_alert.main()
    assert rc3 == 1
    assert "ORACLE HEALTH BREAKS" in capsys.readouterr().out

    # 4. Cheat leak (> cheat_max_score 0.15) -> exit 1 + alert
    data = json.loads(res_file.read_text(encoding="utf-8"))
    data["models"]["cheat"].pop("f06_smes_rebco_quench_virial", None)
    res_file.write_text(json.dumps(data), encoding="utf-8")

    def leaky_cheat(model: str, spec, seed: int, retries: int = 1):
        return VerificationResult(task_id=spec.task_id, task_hash=spec.task_hash, score=0.42, failure_category="none")

    with (
        patch.object(check_and_alert, "ensure_image"),
        patch.object(check_and_alert, "_run_model_on_task", side_effect=leaky_cheat),
        patch.object(sys, "argv", ["check_and_alert.py", "--models", "cheat", "--tasks", "f06_smes_rebco_quench_virial", "--results", str(res_file)]),
    ):
        rc4 = check_and_alert.main()
    assert rc4 == 1
    assert "CHEAT GATE BREAKS" in capsys.readouterr().out
