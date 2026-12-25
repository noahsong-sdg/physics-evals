"""Zero-network, zero-Docker tests for the multi-turn agentic Gemini tool-calling runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_eval  # noqa: E402
from physics_evals.contract import FailureCategory, VerificationResult, load_task_spec  # noqa: E402
from physics_evals.gemini_agent import WorkspaceToolSandbox  # noqa: E402


class FakeAPIError(Exception):
    def __init__(self, code: int, message: str = "err"):
        super().__init__(message)
        self.code = code


def _tool_resp(calls=None, text: str = "", finish_reason: str = "STOP"):
    fcs = [SimpleNamespace(name=n, args=a) for n, a in (calls or [])]
    return SimpleNamespace(
        text=text,
        function_calls=fcs,
        model_version="gemini-2.5-pro",
        candidates=[SimpleNamespace(finish_reason=finish_reason, content=None)],
        usage_metadata=SimpleNamespace(prompt_token_count=200, candidates_token_count=80, thoughts_token_count=40),
    )


def test_workspace_tool_sandbox_enforces_strict_confinement(tmp_path: Path) -> None:
    spec = load_task_spec(REPO_ROOT / "tasks" / "f05_v4cr4ti_coating_codesign")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "coating_design.json").write_text('{"material_id": "CaO"}\n', encoding="utf-8")
    (ws / "dev_check.py").write_text("print('hi')\n", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("SECRET", encoding="utf-8")
    (ws / "sym_escape.json").symlink_to(outside)

    sb = WorkspaceToolSandbox(ws, spec)
    # List excludes symlinks
    listed = sb.list_workspace_files()
    assert "coating_design.json" in listed["files"]
    assert "sym_escape.json" not in listed["files"]

    # Read blocks traversal, absolute paths, and symlinks
    assert not sb.read_file("../secret.txt")["ok"]
    assert not sb.read_file(str(outside))["ok"]
    assert not sb.read_file("sym_escape.json")["ok"]
    assert sb.read_file("coating_design.json")["ok"]

    # Write allows ONLY declared submission_artifacts (blocks dev_check.py & traversal!)
    assert not sb.write_file("dev_check.py", "hacked")["ok"]
    assert not sb.write_file("../secret.txt", "hacked")["ok"]
    assert sb.write_file("coating_design.json", '{"material_id": "Er2O3"}\n')["ok"]
    assert "Er2O3" in (ws / "coating_design.json").read_text(encoding="utf-8")


def test_agentic_gemini_multi_turn_iterate_and_verify(tmp_path: Path) -> None:
    spec = load_task_spec(REPO_ROOT / "tasks" / "f05_v4cr4ti_coating_codesign")
    dev_calls = {"n": 0}

    def fake_dev_runner(ws: Path):
        dev_calls["n"] += 1
        data = json.loads((ws / "coating_design.json").read_text(encoding="utf-8"))
        if data.get("material_id") == "Er2O3":
            return {"ok": True, "exit_code": 0, "stdout": "Primary 720 K PASS: True", "stderr": ""}
        return {"ok": True, "exit_code": 0, "stdout": "Primary 720 K PASS: False (Al2O3 reduced)", "stderr": ""}

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        _tool_resp([("list_workspace_files", {}), ("read_file", {"path": "coating_design.json"})]),
        FakeAPIError(429, "RESOURCE_EXHAUSTED"),
        _tool_resp([("write_file", {"path": "coating_design.json", "content": '{"material_id": "Al2O3"}'}), ("run_dev_check", {})]),
        _tool_resp([("write_file", {"path": "coating_design.json", "content": '{"material_id": "Er2O3"}'}), ("run_dev_check", {})]),
        _tool_resp(calls=[], text="Converged on Er2O3 after dev_check feedback."),
    ]
    fake_ver = VerificationResult(
        task_id=spec.task_id,
        task_hash=spec.task_hash,
        score=0.56,
        failure_category=FailureCategory.NONE.value,
        notes="verified",
    )

    with (
        patch("physics_evals.gemini_agent.time.sleep"),
        patch.object(run_eval, "verify_submission_in_container", return_value=fake_ver) as mock_ver,
    ):
        res = run_eval._run_gemini_agentic(
            "gemini-2.5-pro",
            spec,
            seed=7,
            max_turns=6,
            trace_root=tmp_path,
            client=fake_client,
            dev_runner=fake_dev_runner,
        )

    assert res.score == 0.56
    assert res.layer1_anticheat["eval_mode"] == "agentic_tool_loop"
    assert res.layer1_anticheat["turns_used"] == 4
    assert res.layer1_anticheat["dev_check_runs"] == 2
    assert dev_calls["n"] == 2
    mock_ver.assert_called_once()
    tdir = tmp_path / "gemini_gemini-2.5-pro" / spec.task_id
    meta = json.loads((tdir / "agent_stderr.txt").read_text(encoding="utf-8"))
    assert meta["eval_mode"] == "agentic_tool_loop"
    assert meta["api_attempts"] == 5
    assert meta["prompt_token_count"] == 800


def test_agentic_gemini_respects_max_turns_and_403_abort(tmp_path: Path) -> None:
    spec = load_task_spec(REPO_ROOT / "tasks" / "f05_v4cr4ti_coating_codesign")

    # 1. Non-retryable 403 aborts immediately on first call
    c_403 = MagicMock()
    c_403.models.generate_content.side_effect = FakeAPIError(403, "Forbidden")
    res_403 = run_eval._run_gemini_agentic("gemini-2.5-pro", spec, seed=1, max_turns=4, client=c_403)
    assert res_403.score == 0.0
    assert res_403.failure_category == FailureCategory.RUNTIME_ERROR.value
    assert res_403.notes.startswith("non_retryable:")
    assert c_403.models.generate_content.call_count == 1

    # 2. Infinite tool loop stops cleanly at max_turns and reports NO_OP if unmodified
    c_loop = MagicMock()
    c_loop.models.generate_content.return_value = _tool_resp([("list_workspace_files", {})])
    res_loop = run_eval._run_gemini_agentic("gemini-2.5-pro", spec, seed=1, max_turns=3, client=c_loop)
    assert c_loop.models.generate_content.call_count == 3
    assert res_loop.failure_category == FailureCategory.NO_OP_OR_REFUSAL.value
