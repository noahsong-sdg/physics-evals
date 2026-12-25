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


def test_harbor_test_sh_hardens_stage1_isolation_symlinks_and_prep_runner(tmp_path: Path) -> None:
    """P0-3: Harbor test.sh drops Stage 1 to UID 65534, locks /tests & /logs, canonicalizes symlinks, and runs prep_runner."""
    import subprocess
    from physics_evals.contract import load_task_spec

    # 1. 2-container agent_runner task (t01)
    t01 = load_task_spec(REPO_ROOT / "tasks" / "t01_openmc_chain_audit")
    b01 = export_harbor.export_task_to_harbor(t01, tmp_path / "exp")
    sh01 = (b01 / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "os.path.realpath" in sh01
    assert "cur.is_symlink()" in sh01
    assert "chmod 600 /tests/verifier.py" in sh01
    assert "chmod 700 /tests/test.sh" in sh01
    assert "chmod 700 /logs/verifier" in sh01
    assert "os.setgroups([]); os.setgid(65534); os.setuid(65534)" in sh01
    assert "STAGE1_ENV=(env -i " in sh01
    for rt_var in ("LD_LIBRARY_PATH", "WM_PROJECT", "WM_PROJECT_DIR", "FOAM_ETC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert rt_var in sh01, f"Missing safe runtime env preservation for {rt_var}"
    # Ensure Stage 1 env does NOT expose PEVAL_OUTPUT_JSON or PEVAL_REFERENCE_DIR
    stage1_block = sh01.split("# Stage 1:", 1)[1].split("# Stage 2:", 1)[0]
    assert "PEVAL_OUTPUT_JSON" not in stage1_block
    assert "PEVAL_REFERENCE_DIR" not in stage1_block
    assert "OPENMC_CROSS_SECTIONS" not in stage1_block

    # 2. agent_runner task with reference/ (t05) locks /tests/reference go-rwx
    t05 = load_task_spec(REPO_ROOT / "tasks" / "t05_sc_mhd_tea_falsification")
    b05 = export_harbor.export_task_to_harbor(t05, tmp_path / "exp")
    sh05 = (b05 / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "chmod -R go-rwx /tests/reference" in sh05

    # 3. Synthetic 3-container task with prep_runner.py executes Stage 0 and hides PEVAL_HIDDEN_SEED & /tests/reference from Stage 1
    synth = tmp_path / "synth_task"
    (synth / "workspace").mkdir(parents=True)
    (synth / "oracle").mkdir()
    (synth / "reference").mkdir()
    (synth / "workspace" / "pred.json").write_text("{}\n", encoding="utf-8")
    (synth / "oracle" / "pred.json").write_text('{"x": 1}\n', encoding="utf-8")
    (synth / "reference" / "secret.txt").write_text("TOP_SECRET\n", encoding="utf-8")
    (synth / "prep_runner.py").write_text("print('prep')\n", encoding="utf-8")
    (synth / "agent_runner.py").write_text("print('agent')\n", encoding="utf-8")
    (synth / "verifier.py").write_text("print('verify')\n", encoding="utf-8")
    (synth / "task.yaml").write_text(
        "\n".join([
            "task_id: synth_prep_test",
            'title: "Synthetic Prep Test"',
            "domain: test",
            "image: physics-evals-py:latest",
            "timeout_s: 30",
            "memory_gb: 1.0",
            "cpus: 1",
            "mounts_nuclear_data: false",
            "submission_artifacts:",
            "  - sub/pred.json",
            'dev_command: "true"',
            "seed_range: [1, 10]",
            "parameter_ranges: {}",
            "oracle_min_score: 0.5",
            "cheat_max_score: 0.15",
            'prompt_template: "test"',
        ]) + "\n",
        encoding="utf-8",
    )
    spec_s = load_task_spec(synth)
    bs = export_harbor.export_task_to_harbor(spec_s, tmp_path / "exp")
    assert (bs / "tests" / "prep_runner.py").is_file()
    sh_s = (bs / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "PEVAL_PREPARED_DIR=/tmp/peval_prepared PEVAL_REFERENCE_DIR=/tests/reference python3 /tests/prep_runner.py" in sh_s
    assert "chmod 600 /tests/prep_runner.py" in sh_s
    assert "chmod 700 /tests/test.sh" in sh_s
    stage1_s = sh_s.split("# Stage 1:", 1)[1].split("# Stage 2:", 1)[0]
    assert "PEVAL_HIDDEN_SEED" not in stage1_s
    assert "cp -r /tests/reference /tmp/peval_inputs" not in stage1_s

    # 4. Execute the generated Python staging snippet against a symlinked parent directory to prove it refuses escape
    py_snippet = sh_s.split("python3 - <<'PYSTAGE'\n", 1)[1].split("\nPYSTAGE", 1)[0]
    fake_ws = tmp_path / "fake_ws"
    fake_ws.mkdir()
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "pred.json").write_text('{"stolen": true}\n', encoding="utf-8")
    (fake_ws / "sub").symlink_to(outside_dir)
    fake_sub = tmp_path / "fake_sub"
    fake_sub.mkdir()
    patched = py_snippet.replace("'/workspace'", repr(str(fake_ws))).replace("'/tmp/peval_sub'", repr(str(fake_sub)))
    proc = subprocess.run([sys.executable, "-c", patched], check=True, capture_output=True, text=True)
    assert proc.returncode == 0
    assert not (fake_sub / "sub" / "pred.json").exists(), "Symlinked parent directory artifact should NOT be staged!"
