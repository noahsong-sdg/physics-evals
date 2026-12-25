"""Zero-network, zero-Docker pure-unit tests for the native Gemini runner & Inspect adapter."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_eval  # noqa: E402
from physics_evals.contract import FailureCategory, VerificationResult, load_task_spec  # noqa: E402
from physics_evals.inspect_adapter import build_single_turn_prompt, materialize_completion_to_dir  # noqa: E402


class FakeAPIError(Exception):
    def __init__(self, code: int, message: str = "api error", retry_after: str | None = None):
        super().__init__(message)
        self.code = code
        self.headers = {"Retry-After": retry_after} if retry_after is not None else {}


def _make_fake_resp(
    text: str,
    finish_reason: str = "STOP",
    prompt_tokens: int = 512,
    cand_tokens: int = 256,
    thought_tokens: int = 128,
    model_version: str = "gemini-2.5-pro",
):
    return SimpleNamespace(
        text=text,
        model_version=model_version,
        candidates=[SimpleNamespace(finish_reason=finish_reason)],
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=cand_tokens,
            thoughts_token_count=thought_tokens,
        ),
    )


def _sample_spec():
    return load_task_spec(REPO_ROOT / "tasks" / "f04_rebco_mhd_coil_channel")


def test_missing_api_key_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    spec = _sample_spec()
    res = run_eval._run_model_on_task("gemini:gemini-2.5-pro", spec, seed=1, retries=2)
    assert res.score == 0.0
    assert res.failure_category == FailureCategory.RUNTIME_ERROR.value
    assert "GOOGLE_API_KEY" in res.notes and "GEMINI_API_KEY" in res.notes
    assert res.notes.startswith("non_retryable:")


def test_key_precedence_logged_without_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret_google = "SUPER_SECRET_GOOGLE_TOKEN_12345"
    secret_gemini = "SUPER_SECRET_GEMINI_TOKEN_67890"
    monkeypatch.setenv("GOOGLE_API_KEY", secret_google)
    monkeypatch.setenv("GEMINI_API_KEY", secret_gemini)
    spec = _sample_spec()

    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = _make_fake_resp(
        '```json filename=mhd_design.json\n{"channel": {}, "coils": []}\n```'
    )

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_types = types.ModuleType("google.genai.types")
    fake_types.HttpOptions = lambda **kw: kw
    fake_types.GenerateContentConfig = lambda **kw: kw
    fake_types.ThinkingConfig = lambda **kw: kw
    fake_genai.Client = MagicMock(return_value=fake_client)
    fake_genai.types = fake_types
    fake_google.genai = fake_genai

    fake_ver = VerificationResult(
        task_id=spec.task_id,
        task_hash=spec.task_hash,
        score=0.55,
        failure_category=FailureCategory.NONE.value,
        notes="ok",
    )

    with (
        patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai, "google.genai.types": fake_types}),
        patch.object(run_eval, "verify_submission_in_container", return_value=fake_ver),
    ):
        res = run_eval._run_gemini_api("gemini-2.5-pro", spec, seed=1, trace_root=tmp_path)

    assert res.score == 0.55
    tdir = tmp_path / "gemini_gemini-2.5-pro" / spec.task_id
    stderr_txt = (tdir / "agent_stderr.txt").read_text(encoding="utf-8")
    stdout_txt = (tdir / "agent_stdout.txt").read_text(encoding="utf-8")
    meta = json.loads(stderr_txt)
    assert meta["key_env_var"] == "GOOGLE_API_KEY"
    assert meta["eval_mode"] == "single_turn_api"
    for blob in (res.notes, stderr_txt, stdout_txt):
        assert secret_google not in blob
        assert secret_gemini not in blob


def test_retry_429_then_succeed(tmp_path: Path) -> None:
    spec = _sample_spec()
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        FakeAPIError(429, "RESOURCE_EXHAUSTED"),
        FakeAPIError(429, "RESOURCE_EXHAUSTED"),
        _make_fake_resp('```json filename=mhd_design.json\n{"channel": {"ok": true}, "coils": []}\n```'),
    ]
    fake_ver = VerificationResult(
        task_id=spec.task_id,
        task_hash=spec.task_hash,
        score=0.62,
        failure_category=FailureCategory.NONE.value,
        notes="verified",
    )
    sleeps: list[float] = []
    with (
        patch.object(run_eval.time, "sleep", side_effect=lambda s: sleeps.append(s)),
        patch.object(run_eval, "verify_submission_in_container", return_value=fake_ver) as mock_ver,
    ):
        res = run_eval._run_gemini_api("google/gemini-2.5-pro", spec, seed=42, trace_root=tmp_path, client=fake_client)

    assert res.score == 0.62
    assert len(sleeps) == 2
    assert all(0.0 < s <= 60.0 for s in sleeps)
    assert fake_client.models.generate_content.call_count == 3
    assert fake_client.models.generate_content.call_args.kwargs["model"] == "gemini-2.5-pro"
    mock_ver.assert_called_once()
    tdir = tmp_path / "gemini_google_gemini-2.5-pro" / spec.task_id
    meta = json.loads((tdir / "agent_stderr.txt").read_text(encoding="utf-8"))
    assert meta["attempts"] == 3
    assert meta["prompt_token_count"] == 512
    assert meta["thoughts_token_count"] == 128


def test_no_retry_on_403_or_404() -> None:
    spec = _sample_spec()
    for code in (403, 404):
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = FakeAPIError(code, f"HTTP {code}")
        with patch.object(run_eval.time, "sleep") as mock_sleep:
            res = run_eval._run_gemini_api("gemini-2.5-pro", spec, seed=1, client=fake_client)
        assert res.score == 0.0
        assert res.failure_category == FailureCategory.RUNTIME_ERROR.value
        assert res.notes.startswith("non_retryable:")
        assert fake_client.models.generate_content.call_count == 1
        mock_sleep.assert_not_called()


def test_deadline_exceeded_returns_timeout() -> None:
    spec = _sample_spec()
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = FakeAPIError(429, "RESOURCE_EXHAUSTED")
    # First monotonic() call sets t_start=0 -> deadline=480; subsequent calls jump past deadline
    ticks = iter([0.0, 1.0, 2.0, 500.0, 501.0, 502.0])
    with patch.object(run_eval.time, "monotonic", side_effect=lambda: next(ticks, 600.0)):
        res = run_eval._run_gemini_api("gemini-2.5-pro", spec, seed=1, client=fake_client)
    assert res.score == 0.0
    assert res.failure_category == FailureCategory.TIMEOUT_OR_OOM.value


def test_empty_or_refused_response_is_noop() -> None:
    spec = _sample_spec()
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = _make_fake_resp("", finish_reason="SAFETY")
    with patch.object(run_eval, "verify_submission_in_container") as mock_ver:
        res = run_eval._run_gemini_api("gemini-2.5-pro", spec, seed=1, client=fake_client)
    assert res.score == 0.0
    assert res.failure_category == FailureCategory.NO_OP_OR_REFUSAL.value
    assert "SAFETY" in res.notes
    mock_ver.assert_not_called()


def test_unmodified_starter_is_noop() -> None:
    spec = _sample_spec()
    starter_text = (spec.task_dir / "workspace" / "mhd_design.json").read_text(encoding="utf-8")
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = _make_fake_resp(
        f"```json filename=mhd_design.json\n{starter_text}\n```"
    )
    with patch.object(run_eval, "verify_submission_in_container") as mock_ver:
        res = run_eval._run_gemini_api("gemini-2.5-pro", spec, seed=1, client=fake_client)
    assert res.score == 0.0
    assert res.failure_category == FailureCategory.NO_OP_OR_REFUSAL.value
    mock_ver.assert_not_called()


def test_materialize_rejects_path_traversal(tmp_path: Path) -> None:
    dest = tmp_path / "sub"
    completion = (
        "```python filename=../../evil.py\nprint('pwn')\n```\n"
        "```python filename=/tmp/abs_evil.py\nprint('pwn')\n```\n"
    )
    written = materialize_completion_to_dir(completion, ["good.py", "../../evil.py"], dest)
    assert not (tmp_path.parent / "evil.py").exists()
    assert not (tmp_path / "evil.py").exists()
    assert "../../evil.py" not in written


def test_materialize_handles_cpp_xml_and_named_multi_artifact(tmp_path: Path) -> None:
    d_cpp = tmp_path / "cpp"
    w1 = materialize_completion_to_dir("```cpp\nint main() { return 0; }\n```", ["solver.cpp"], d_cpp)
    assert w1 == ["solver.cpp"]
    assert "int main()" in (d_cpp / "solver.cpp").read_text(encoding="utf-8")

    d_xml = tmp_path / "xml"
    w2 = materialize_completion_to_dir("```xml\n<chain/>\n```", ["chain.xml"], d_xml)
    assert w2 == ["chain.xml"]
    assert "<chain/>" in (d_xml / "chain.xml").read_text(encoding="utf-8")

    d_multi = tmp_path / "multi"
    comp = "```python filename=a.py\nx = 1\n```\n```json filename=sub/b.json\n{\"k\": 2}\n```"
    w3 = materialize_completion_to_dir(comp, ["a.py", "sub/b.json"], d_multi)
    assert set(w3) == {"a.py", "sub/b.json"}
    assert (d_multi / "sub" / "b.json").is_file()


def test_build_single_turn_prompt_includes_starter() -> None:
    spec = _sample_spec()
    prompt = build_single_turn_prompt(spec)
    assert "Starter file `mhd_design.json`" in prompt
    assert "Starter file `dev_check.py`" in prompt
    assert "filename=mhd_design.json" in prompt


def test_inspect_args_for_gemini3() -> None:
    spec = _sample_spec()
    fake_inspect = types.ModuleType("inspect_ai")
    captured: dict = {}

    def fake_eval(task_obj, **kwargs):
        captured.update(kwargs)
        sc = SimpleNamespace(
            value=0.77,
            answer="none",
            explanation="ok",
            metadata=VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.77,
                failure_category="none",
                notes="ok",
            ).to_dict(),
        )
        return [SimpleNamespace(samples=[SimpleNamespace(scores={"physics": sc})])]

    fake_inspect.eval = fake_eval
    with (
        patch.dict(sys.modules, {"inspect_ai": fake_inspect}),
        patch("physics_evals.inspect_adapter.physics_evals_suite", create=True, return_value="dummy_task"),
    ):
        res = run_eval._run_via_inspect(
            "google/gemini-3.5-flash",
            spec,
            seed=1,
            max_connections=2,
            time_limit=900,
        )
    assert res.score == 0.77
    assert captured["model"] == "google/gemini-3.5-flash"
    assert captured["max_connections"] == 2
    assert captured["time_limit"] == 900
    assert captured["model_args"] == {"streaming": True}
