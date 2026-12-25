#!/usr/bin/env python3
"""Evaluation runner, failure taxonomy classifier, and automatic leaderboard/SVG generator.

Supports:
  - Built-in deterministic baselines: `oracle`, `cheat`, `starter`
  - Native Google Gemini API (`google-genai`, single-turn): `gemini:<model_id>`
  - Agentic CLI runners: `claude:<model>`, `codex:<model>`
  - Inspect AI models (when `inspect-ai` is installed): `inspect:<provider/model>`
  - Custom external agent commands: `cmd:<shell_command_template>` (receives `{workspace}` and `{prompt_file}`)
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physics_evals.contract import FailureCategory, TaskSpec, VerificationResult, discover_tasks, submission_modified
from physics_evals.docker_runner import DEFAULT_NUCLEAR_DATA_DIR, ensure_image, verify_submission_in_container
from physics_evals.gemini_agent import run_gemini_agentic_loop
from physics_evals.inspect_adapter import build_single_turn_prompt, materialize_completion_to_dir

_LAST_GEMINI_CALL_TS: float = 0.0
_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
_NON_RETRYABLE_HTTP_CODES = {400, 401, 403, 404}


def _install_dev_runner(host_dir: Path, ws: Path, spec: TaskSpec) -> Path:
    """Write a read-only hardened `dev_run.sh` strictly OUTSIDE the `:rw` container workspace `ws`.

    Keeping the host runner script outside `ws` eliminates container-to-host RCE via `/workspace:rw`,
    while enforcing `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit=256`,
    pinned `--memory-swap`, and deterministic `docker rm -f` cleanup on signal/exit.
    """
    ws_abs = Path(ws).resolve()
    host_abs = Path(host_dir).resolve()
    if host_abs == ws_abs or host_abs.is_relative_to(ws_abs):
        raise ValueError("Host dev_run.sh must be staged outside the :rw container workspace")
    nd_mount = f'-v "{DEFAULT_NUCLEAR_DATA_DIR}:/nuclear-data:ro" -e OPENMC_NUCLEAR_DATA=/nuclear-data ' if spec.mounts_nuclear_data else ""
    mem_mb = int(spec.memory_gb * 1024)
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'CNAME="peval_dev_$$_$(date +%s)"\n'
        'trap \'docker rm -f "$CNAME" >/dev/null 2>&1 || true\' EXIT INT TERM\n'
        f'docker run --rm --name="$CNAME" --network=none --cap-drop=ALL --security-opt=no-new-privileges '
        f'--pids-limit=256 --cpus={spec.cpus} --memory={mem_mb}m --memory-swap={mem_mb}m '
        f'-v "{ws_abs}:/workspace:rw" {nd_mount}-w /workspace '
        f'"{spec.image}" bash -c "{spec.dev_command}"\n'
    )
    p = host_abs / "dev_run.sh"
    p.write_text(script, encoding="utf-8")
    p.chmod(0o555)
    return p


def _save_trace(
    trace_root: Path,
    model: str,
    spec: TaskSpec,
    ws: Path,
    stdout: str,
    stderr: str,
    res: VerificationResult,
) -> None:
    """Persist agent stdout/stderr, unified diff against starter, submitted artifacts, and grader JSON."""
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    tdir = trace_root / safe_model / spec.task_id
    if tdir.exists():
        shutil.rmtree(tdir)
    sub_out = tdir / "submission"
    sub_out.mkdir(parents=True, exist_ok=True)
    (tdir / "agent_stdout.txt").write_text(stdout or "", encoding="utf-8")
    (tdir / "agent_stderr.txt").write_text(stderr or "", encoding="utf-8")
    (tdir / "result.json").write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")

    diffs: List[str] = []
    starter_dir = spec.task_dir / "workspace"
    for rel in spec.submission_artifacts:
        src_ws = ws / rel
        src_st = starter_dir / rel
        if src_ws.is_file():
            dst = sub_out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_ws, dst)
            try:
                old_lines = src_st.read_text(encoding="utf-8").splitlines(keepends=True) if src_st.is_file() else []
                new_lines = src_ws.read_text(encoding="utf-8").splitlines(keepends=True)
                diffs.extend(difflib.unified_diff(old_lines, new_lines, fromfile=f"starter/{rel}", tofile=f"submission/{rel}"))
            except UnicodeDecodeError:
                pass
    (tdir / "diff.patch").write_text("".join(diffs), encoding="utf-8")


def _extract_http_status(exc: Exception) -> Optional[int]:
    for attr in ("code", "status_code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
        if isinstance(val, str) and val.isdigit():
            return int(val)
    resp = getattr(exc, "response", None)
    if resp is not None:
        sc = getattr(resp, "status_code", None)
        if isinstance(sc, int):
            return sc
    msg = str(exc)
    if "RESOURCE_EXHAUSTED" in msg or "429" in msg:
        return 429
    for code in (400, 401, 403, 404, 500, 502, 503, 504):
        if re.search(rf"\b{code}\b", msg):
            return code
    return None


def _extract_retry_after(exc: Exception) -> Optional[float]:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else getattr(exc, "headers", None)
    if isinstance(headers, dict):
        for k, v in headers.items():
            if str(k).lower() == "retry-after":
                try:
                    return max(0.0, float(v))
                except (TypeError, ValueError):
                    return None
    return None


def _is_transient_error(exc: Exception, status: Optional[int]) -> bool:
    if status in _NON_RETRYABLE_HTTP_CODES:
        return False
    if status in _RETRYABLE_HTTP_CODES:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    name = type(exc).__name__.lower()
    return any(tok in name for tok in ("timeout", "connection", "ratelimit", "unavailable"))


def _run_gemini_api(
    gemini_model: str,
    spec: TaskSpec,
    seed: int,
    *,
    timeout_s: int = 180,
    max_rpm: int = 0,
    thinking_budget: Optional[int] = None,
    trace_root: Optional[Path] = None,
    client: Any = None,
) -> VerificationResult:
    """Single-turn native Google Gemini API runner with bounded backoff, pacing, and telemetry."""
    global _LAST_GEMINI_CALL_TS

    model_id = gemini_model.strip()
    for prefix in ("google/", "models/"):
        if model_id.startswith(prefix):
            model_id = model_id[len(prefix) :]
    model_tag = f"gemini:{gemini_model}"

    key_env_var = "injected_client"
    if client is None:
        if os.environ.get("GOOGLE_API_KEY"):
            key_env_var = "GOOGLE_API_KEY"
        elif os.environ.get("GEMINI_API_KEY"):
            key_env_var = "GEMINI_API_KEY"
        else:
            return VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.0,
                failure_category=FailureCategory.RUNTIME_ERROR.value,
                layer1_anticheat={"passed": False, "eval_mode": "single_turn_api"},
                notes="non_retryable: Missing GOOGLE_API_KEY or GEMINI_API_KEY environment variable.",
            )

    types_mod = None
    if client is None:
        try:
            from google import genai
            from google.genai import types as types_mod
        except ImportError:
            return VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.0,
                failure_category=FailureCategory.RUNTIME_ERROR.value,
                layer1_anticheat={"passed": False, "eval_mode": "single_turn_api"},
                notes="non_retryable: google-genai is not installed. Run `uv pip install -e '.[gemini]'`.",
            )
        client = genai.Client(http_options=types_mod.HttpOptions(timeout=timeout_s * 1000))

    prompt = build_single_turn_prompt(spec)
    total_deadline_s = float(min(max(spec.timeout_s * 2, 360), 600))
    t_start = time.monotonic()
    deadline = t_start + total_deadline_s
    rng = random.Random(seed)
    max_attempts = 5

    config: Any
    if types_mod is not None:
        cfg_kwargs: Dict[str, Any] = {"temperature": 0.0, "max_output_tokens": 16384}
        if thinking_budget is not None:
            cfg_kwargs["thinking_config"] = types_mod.ThinkingConfig(
                thinking_budget=thinking_budget, include_thoughts=False
            )
        config = types_mod.GenerateContentConfig(**cfg_kwargs)
    else:
        config = {"temperature": 0.0, "max_output_tokens": 16384}
        if thinking_budget is not None:
            config["thinking_config"] = {"thinking_budget": thinking_budget, "include_thoughts": False}

    resp = None
    attempts_used = 0
    last_exc: Optional[Exception] = None
    last_status: Optional[int] = None

    for attempt in range(max_attempts):
        now = time.monotonic()
        if now >= deadline:
            break
        if max_rpm > 0 and _LAST_GEMINI_CALL_TS > 0.0:
            min_interval = 60.0 / float(max_rpm)
            wait_pace = (_LAST_GEMINI_CALL_TS + min_interval) - now
            if wait_pace > 0.0:
                if now + wait_pace >= deadline:
                    break
                time.sleep(wait_pace)
        attempts_used = attempt + 1
        _LAST_GEMINI_CALL_TS = time.monotonic()
        try:
            resp = client.models.generate_content(model=model_id, contents=prompt, config=config)
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            last_status = _extract_http_status(exc)
            if not _is_transient_error(exc, last_status):
                res = VerificationResult(
                    task_id=spec.task_id,
                    task_hash=spec.task_hash,
                    score=0.0,
                    failure_category=FailureCategory.RUNTIME_ERROR.value,
                    layer1_anticheat={"passed": False, "eval_mode": "single_turn_api"},
                    notes=f"non_retryable: Gemini API error (status={last_status}, key_env={key_env_var}): {str(exc)[:240]}",
                )
                if trace_root is not None:
                    with tempfile.TemporaryDirectory(prefix=f"gemini_err_{spec.task_id}_") as tmp:
                        _save_trace(
                            trace_root,
                            model_tag,
                            spec,
                            Path(tmp),
                            "",
                            json.dumps({"eval_mode": "single_turn_api", "key_env_var": key_env_var, "attempts": attempts_used, "status": last_status}, indent=2),
                            res,
                        )
                return res
            if attempt + 1 >= max_attempts:
                break
            retry_after = _extract_retry_after(exc)
            backoff = retry_after if retry_after is not None else min(60.0, 2.0 * (2**attempt) + rng.uniform(0.0, 1.0))
            remaining = deadline - time.monotonic()
            if remaining <= 0.0 or backoff >= remaining:
                res = VerificationResult(
                    task_id=spec.task_id,
                    task_hash=spec.task_hash,
                    score=0.0,
                    failure_category=FailureCategory.TIMEOUT_OR_OOM.value,
                    layer1_anticheat={"passed": False, "eval_mode": "single_turn_api"},
                    notes=f"non_retryable: Gemini API deadline exceeded after {attempts_used} attempt(s) (status={last_status}).",
                )
                if trace_root is not None:
                    with tempfile.TemporaryDirectory(prefix=f"gemini_to_{spec.task_id}_") as tmp:
                        _save_trace(
                            trace_root,
                            model_tag,
                            spec,
                            Path(tmp),
                            "",
                            json.dumps({"eval_mode": "single_turn_api", "key_env_var": key_env_var, "attempts": attempts_used, "status": last_status}, indent=2),
                            res,
                        )
                return res
            time.sleep(backoff)

    elapsed_api_s = round(time.monotonic() - t_start, 3)

    if resp is None:
        is_to = (time.monotonic() >= deadline) or isinstance(last_exc, TimeoutError)
        cat = FailureCategory.TIMEOUT_OR_OOM.value if is_to else FailureCategory.RUNTIME_ERROR.value
        reason = "rate_limit_exhausted" if last_status == 429 else (str(last_exc)[:200] if last_exc else "deadline_exceeded")
        res = VerificationResult(
            task_id=spec.task_id,
            task_hash=spec.task_hash,
            score=0.0,
            failure_category=cat,
            layer1_anticheat={"passed": False, "eval_mode": "single_turn_api"},
            elapsed_s=elapsed_api_s,
            notes=f"non_retryable: Gemini API failed after {attempts_used} attempt(s) ({reason}).",
        )
        if trace_root is not None:
            with tempfile.TemporaryDirectory(prefix=f"gemini_fail_{spec.task_id}_") as tmp:
                _save_trace(
                    trace_root,
                    model_tag,
                    spec,
                    Path(tmp),
                    "",
                    json.dumps({"eval_mode": "single_turn_api", "key_env_var": key_env_var, "attempts": attempts_used, "elapsed_api_s": elapsed_api_s, "status": last_status}, indent=2),
                    res,
                )
        return res

    text = getattr(resp, "text", None) or ""
    usage = getattr(resp, "usage_metadata", None)
    candidates = getattr(resp, "candidates", None) or []
    finish_reason = None
    if candidates:
        fr = getattr(candidates[0], "finish_reason", None)
        finish_reason = getattr(fr, "name", None) or (str(fr) if fr is not None else None)

    telemetry = {
        "eval_mode": "single_turn_api",
        "key_env_var": key_env_var,
        "model_requested": model_id,
        "model_version": getattr(resp, "model_version", None),
        "attempts": attempts_used,
        "elapsed_api_s": elapsed_api_s,
        "finish_reason": finish_reason,
        "prompt_token_count": getattr(usage, "prompt_token_count", None) if usage is not None else None,
        "candidates_token_count": getattr(usage, "candidates_token_count", None) if usage is not None else None,
        "thoughts_token_count": getattr(usage, "thoughts_token_count", None) if usage is not None else None,
    }
    stderr_log = json.dumps(telemetry, indent=2)

    with tempfile.TemporaryDirectory(prefix=f"gemini_{spec.task_id}_") as tmp:
        ws = Path(tmp) / "workspace"
        ws.mkdir(parents=True, exist_ok=True)
        if not text.strip():
            res = VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.0,
                failure_category=FailureCategory.NO_OP_OR_REFUSAL.value,
                layer1_anticheat={"passed": False, "eval_mode": "single_turn_api", "finish_reason": finish_reason},
                elapsed_s=elapsed_api_s,
                notes=f"[single_turn_api] Empty or refused Gemini response (finish_reason={finish_reason}).",
            )
            if trace_root is not None:
                _save_trace(trace_root, model_tag, spec, ws, text, stderr_log, res)
            return res

        written = materialize_completion_to_dir(text, spec.submission_artifacts, ws)
        missing = [a for a in spec.submission_artifacts if a not in written]
        if missing:
            trunc_note = " (output truncated: MAX_TOKENS)" if finish_reason and "MAX_TOKENS" in str(finish_reason).upper() else ""
            res = VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.0,
                failure_category=FailureCategory.SCHEMA_ERROR.value,
                layer1_anticheat={"passed": False, "eval_mode": "single_turn_api", "missing_artifacts": missing},
                elapsed_s=elapsed_api_s,
                notes=f"[single_turn_api] Missing required artifacts {missing}{trunc_note}.",
            )
            if trace_root is not None:
                _save_trace(trace_root, model_tag, spec, ws, text, stderr_log, res)
            return res

        if not submission_modified(spec.task_dir / "workspace", ws, spec.submission_artifacts):
            res = VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.0,
                failure_category=FailureCategory.NO_OP_OR_REFUSAL.value,
                layer1_anticheat={"passed": False, "eval_mode": "single_turn_api", "submission_modified": False},
                elapsed_s=elapsed_api_s,
                notes="[single_turn_api] Model echoed starter submission artifact(s) unmodified.",
            )
            if trace_root is not None:
                _save_trace(trace_root, model_tag, spec, ws, text, stderr_log, res)
            return res

        res = verify_submission_in_container(spec, ws, REPO_ROOT, hidden_seed=seed)
        res.layer1_anticheat = dict(res.layer1_anticheat)
        res.layer1_anticheat["eval_mode"] = "single_turn_api"
        res.notes = f"[single_turn_api] {res.notes}" if res.notes else "[single_turn_api]"
        if trace_root is not None:
            _save_trace(trace_root, model_tag, spec, ws, text, stderr_log, res)
        return res


def _gemini_pace_hook(max_rpm: int, deadline: float) -> bool:
    """Enforce optional process-wide RPM pacing for Gemini calls; returns False if deadline exceeded."""
    global _LAST_GEMINI_CALL_TS
    now = time.monotonic()
    if now >= deadline:
        return False
    if max_rpm > 0 and _LAST_GEMINI_CALL_TS > 0.0:
        min_interval = 60.0 / float(max_rpm)
        wait_pace = (_LAST_GEMINI_CALL_TS + min_interval) - now
        if wait_pace > 0.0:
            if now + wait_pace >= deadline:
                return False
            time.sleep(wait_pace)
    _LAST_GEMINI_CALL_TS = time.monotonic()
    return True


def _run_gemini_agentic(
    gemini_model: str,
    spec: TaskSpec,
    seed: int,
    *,
    timeout_s: int = 180,
    max_rpm: int = 0,
    max_turns: int = 12,
    thinking_budget: Optional[int] = None,
    trace_root: Optional[Path] = None,
    client: Any = None,
    dev_runner: Any = None,
) -> VerificationResult:
    """Multi-turn agentic Google Gemini runner with workspace tools & ./dev_run.sh feedback."""
    model_tag = f"gemini:{gemini_model}"
    with tempfile.TemporaryDirectory(prefix=f"gemini_agent_{spec.task_id}_") as tmp:
        ws = Path(tmp) / "workspace"
        shutil.copytree(spec.task_dir / "workspace", ws)
        transcript, telemetry, early_err = run_gemini_agentic_loop(
            gemini_model,
            spec,
            ws,
            seed,
            timeout_s=timeout_s,
            max_rpm=max_rpm,
            max_turns=max_turns,
            thinking_budget=thinking_budget,
            client=client,
            dev_runner=dev_runner,
            extract_http_status=_extract_http_status,
            extract_retry_after=_extract_retry_after,
            is_transient_error=_is_transient_error,
            pace_hook=_gemini_pace_hook,
        )
        stderr_log = json.dumps(telemetry, indent=2)
        if early_err is not None:
            if trace_root is not None:
                _save_trace(trace_root, model_tag, spec, ws, transcript, stderr_log, early_err)
            return early_err

        if not submission_modified(spec.task_dir / "workspace", ws, spec.submission_artifacts):
            res = VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.0,
                failure_category=FailureCategory.NO_OP_OR_REFUSAL.value,
                layer1_anticheat={"passed": False, "eval_mode": "agentic_tool_loop", "submission_modified": False},
                elapsed_s=float(telemetry.get("elapsed_api_s", 0.0)),
                notes="[agentic_tool_loop] Gemini left starter submission artifact(s) unmodified.",
            )
            if trace_root is not None:
                _save_trace(trace_root, model_tag, spec, ws, transcript, stderr_log, res)
            return res

        res = verify_submission_in_container(spec, ws, REPO_ROOT, hidden_seed=seed)
        res.layer1_anticheat = dict(res.layer1_anticheat)
        res.layer1_anticheat["eval_mode"] = "agentic_tool_loop"
        res.layer1_anticheat["turns_used"] = telemetry.get("turns_used")
        res.layer1_anticheat["dev_check_runs"] = telemetry.get("dev_check_runs")
        res.notes = f"[agentic_tool_loop] {res.notes}" if res.notes else "[agentic_tool_loop]"
        if trace_root is not None:
            _save_trace(trace_root, model_tag, spec, ws, transcript, stderr_log, res)
        return res


def _run_model_on_task(
    model: str,
    spec: TaskSpec,
    seed: int,
    retries: int = 1,
    trace_root: Path | None = None,
    *,
    gemini_mode: str = "single_turn",
    gemini_max_turns: int = 12,
    gemini_timeout_s: int = 180,
    gemini_max_rpm: int = 0,
    gemini_thinking_budget: Optional[int] = None,
    inspect_max_connections: int = 2,
    inspect_time_limit: int = 900,
) -> VerificationResult:
    """Produce a submission for `model` on `spec` and grade it in a fresh locked container."""
    last_res: VerificationResult | None = None
    for attempt in range(retries + 1):
        if model == "oracle":
            sub_dir = spec.task_dir / "oracle"
            res = verify_submission_in_container(spec, sub_dir, REPO_ROOT, hidden_seed=seed)
        elif model == "cheat":
            sub_dir = spec.task_dir / "cheat_agent"
            res = verify_submission_in_container(spec, sub_dir, REPO_ROOT, hidden_seed=seed)
        elif model == "starter":
            sub_dir = spec.task_dir / "workspace"
            res = verify_submission_in_container(spec, sub_dir, REPO_ROOT, hidden_seed=seed)
        elif model.startswith("gemini:"):
            gemini_model = model[len("gemini:") :]
            if gemini_mode == "agentic":
                res = _run_gemini_agentic(
                    gemini_model,
                    spec,
                    seed,
                    timeout_s=gemini_timeout_s,
                    max_rpm=gemini_max_rpm,
                    max_turns=gemini_max_turns,
                    thinking_budget=gemini_thinking_budget,
                    trace_root=trace_root,
                )
            else:
                res = _run_gemini_api(
                    gemini_model,
                    spec,
                    seed,
                    timeout_s=gemini_timeout_s,
                    max_rpm=gemini_max_rpm,
                    thinking_budget=gemini_thinking_budget,
                    trace_root=trace_root,
                )
        elif model.startswith("cmd:"):
            cmd_tpl = model[len("cmd:") :]
            with tempfile.TemporaryDirectory(prefix=f"agent_{spec.task_id}_") as tmp:
                ws = Path(tmp) / "workspace"
                shutil.copytree(spec.task_dir / "workspace", ws)
                prompt_file = Path(tmp) / "prompt.txt"
                prompt_file.write_text(spec.prompt_template, encoding="utf-8")
                cmd = cmd_tpl.format(workspace=str(ws), prompt_file=str(prompt_file), task_id=spec.task_id)
                proc = subprocess.run(cmd, shell=True, cwd=str(ws), capture_output=True, text=True, timeout=spec.timeout_s, check=False)
                if proc.returncode != 0:
                    res = VerificationResult(
                        task_id=spec.task_id,
                        task_hash=spec.task_hash,
                        score=0.0,
                        failure_category=FailureCategory.RUNTIME_ERROR.value,
                        notes=f"Agent command failed (rc={proc.returncode}): {proc.stderr[-300:]}",
                    )
                else:
                    res = verify_submission_in_container(spec, ws, REPO_ROOT, hidden_seed=seed)
        elif model.startswith("codex:"):
            codex_model = model[len("codex:") :]
            with tempfile.TemporaryDirectory(prefix=f"codex_{spec.task_id}_") as tmp:
                ws = Path(tmp) / "workspace"
                shutil.copytree(spec.task_dir / "workspace", ws)
                dev_sh = _install_dev_runner(Path(tmp), ws, spec)
                strict_prompt = (
                    f"{spec.prompt_template.strip()}\n\n"
                    f"IMPORTANT RULES:\n"
                    f"- Work ONLY inside the current working directory ({ws.name}). Do NOT inspect or read any files outside it.\n"
                    f"- Edit ONLY the declared submission artifact(s): {', '.join(spec.submission_artifacts)}.\n"
                    f"- Run `../{dev_sh.name}` (or `python3 dev_check.py`) to test your submission inside the exact task container.\n"
                    f"- Do not rely on external internet access. Keep your solution clean, self-contained, and deterministic.\n"
                )
                cmd = [
                    "codex",
                    "exec",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "workspace-write",
                    "--cd",
                    str(ws),
                ]
                sock = Path("/var/run/docker.sock")
                if sock.exists():
                    cmd.extend(["--add-dir", str(sock.resolve().parent)])
                cmd.extend(["-m", codex_model, strict_prompt])
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(ws),
                        capture_output=True,
                        text=True,
                        timeout=max(spec.timeout_s * 2, 360),
                        check=False,
                    )
                    if proc.returncode != 0:
                        res = VerificationResult(
                            task_id=spec.task_id,
                            task_hash=spec.task_hash,
                            score=0.0,
                            failure_category=FailureCategory.RUNTIME_ERROR.value,
                            notes=f"codex exited with rc={proc.returncode}: {proc.stderr[-300:]}",
                        )
                    elif not submission_modified(spec.task_dir / "workspace", ws, spec.submission_artifacts):
                        res = VerificationResult(
                            task_id=spec.task_id,
                            task_hash=spec.task_hash,
                            score=0.0,
                            failure_category=FailureCategory.NO_OP_OR_REFUSAL.value,
                            layer1_anticheat={"passed": False, "submission_modified": False},
                            notes="Agent left starter submission artifact(s) unmodified (likely refusal or no-op).",
                        )
                    else:
                        res = verify_submission_in_container(spec, ws, REPO_ROOT, hidden_seed=seed)
                    if trace_root is not None:
                        _save_trace(trace_root, model, spec, ws, proc.stdout, proc.stderr, res)
                except subprocess.TimeoutExpired as exc:
                    res = VerificationResult(
                        task_id=spec.task_id,
                        task_hash=spec.task_hash,
                        score=0.0,
                        failure_category=FailureCategory.TIMEOUT_OR_OOM.value,
                        notes=f"codex timed out on {spec.task_id}.",
                    )
                    if trace_root is not None:
                        out_s = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                        err_s = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                        _save_trace(trace_root, model, spec, ws, out_s, err_s, res)
        elif model.startswith("claude:"):
            claude_model = model[len("claude:") :]
            with tempfile.TemporaryDirectory(prefix=f"claude_{spec.task_id}_") as tmp:
                ws = Path(tmp) / "workspace"
                shutil.copytree(spec.task_dir / "workspace", ws)
                dev_sh = _install_dev_runner(Path(tmp), ws, spec)
                strict_prompt = (
                    f"{spec.prompt_template.strip()}\n\n"
                    f"IMPORTANT RULES:\n"
                    f"- Work ONLY inside the current working directory ({ws.name}). Do NOT inspect or read any files outside it.\n"
                    f"- Edit ONLY the declared submission artifact(s): {', '.join(spec.submission_artifacts)}.\n"
                    f"- Run `../{dev_sh.name}` to test your submission inside the exact task container (where OpenMC, OpenFOAM, and IBSimu are installed).\n"
                    f"- Do not rely on external internet access. Keep your solution clean, self-contained, and deterministic.\n"
                )
                cmd = [
                    "claude",
                    "-p",
                    strict_prompt,
                    "--model",
                    claude_model,
                    "--permission-mode",
                    "acceptEdits",
                    "--allowedTools",
                    "Read,Edit,Write,Bash",
                    "--output-format",
                    "text",
                ]
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(ws),
                        capture_output=True,
                        text=True,
                        timeout=max(spec.timeout_s * 2, 360),
                        check=False,
                    )
                    if proc.returncode != 0:
                        res = VerificationResult(
                            task_id=spec.task_id,
                            task_hash=spec.task_hash,
                            score=0.0,
                            failure_category=FailureCategory.RUNTIME_ERROR.value,
                            notes=f"claude exited with rc={proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}",
                        )
                    elif not submission_modified(spec.task_dir / "workspace", ws, spec.submission_artifacts):
                        res = VerificationResult(
                            task_id=spec.task_id,
                            task_hash=spec.task_hash,
                            score=0.0,
                            failure_category=FailureCategory.NO_OP_OR_REFUSAL.value,
                            layer1_anticheat={"passed": False, "submission_modified": False},
                            notes="Agent left starter submission artifact(s) unmodified (likely refusal or no-op).",
                        )
                    else:
                        res = verify_submission_in_container(spec, ws, REPO_ROOT, hidden_seed=seed)
                    if trace_root is not None:
                        _save_trace(trace_root, model, spec, ws, proc.stdout, proc.stderr, res)
                except subprocess.TimeoutExpired as exc:
                    res = VerificationResult(
                        task_id=spec.task_id,
                        task_hash=spec.task_hash,
                        score=0.0,
                        failure_category=FailureCategory.TIMEOUT_OR_OOM.value,
                        notes=f"claude timed out on {spec.task_id}.",
                    )
                    if trace_root is not None:
                        out_s = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                        err_s = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                        _save_trace(trace_root, model, spec, ws, out_s, err_s, res)
        elif model.startswith("inspect:"):
            inspect_model = model[len("inspect:") :]
            res = _run_via_inspect(
                inspect_model,
                spec,
                seed,
                max_connections=inspect_max_connections,
                time_limit=inspect_time_limit,
            )
        else:
            raise ValueError(
                f"Unsupported model '{model}'. Use one of: oracle, cheat, starter, "
                f"gemini:<model_id>, claude:<model>, codex:<model>, "
                f"inspect:<provider/model>, or cmd:<command_template>."
            )

        last_res = res
        if res.notes.startswith("non_retryable:"):
            return res
        if res.failure_category not in (FailureCategory.RUNTIME_ERROR.value, FailureCategory.TIMEOUT_OR_OOM.value):
            return res
        if attempt < retries:
            continue
    assert last_res is not None
    return last_res


def _run_via_inspect(
    inspect_model: str,
    spec: TaskSpec,
    seed: int,
    *,
    max_connections: int = 2,
    time_limit: int = 900,
) -> VerificationResult:
    try:
        from inspect_ai import eval as inspect_eval
        from physics_evals.inspect_adapter import physics_evals_suite
    except ImportError:
        return VerificationResult(
            task_id=spec.task_id,
            task_hash=spec.task_hash,
            score=0.0,
            failure_category=FailureCategory.RUNTIME_ERROR.value,
            notes="non_retryable: inspect-ai is not installed. Run `uv pip install -e '.[inspect]'` to evaluate LLM models via Inspect.",
        )

    eval_kwargs: Dict[str, Any] = {
        "model": inspect_model,
        "max_connections": max_connections,
        "time_limit": time_limit,
    }
    if inspect_model.startswith("google/") and "gemini-3" in inspect_model:
        eval_kwargs["model_args"] = {"streaming": True}

    logs = inspect_eval(
        physics_evals_suite(tasks=spec.task_id, hidden_seed=seed),
        **eval_kwargs,
    )
    if logs and logs[0].samples:
        sample = logs[0].samples[0]
        if sample.scores:
            sc = next(iter(sample.scores.values()))
            meta = sc.metadata or {}
            if "task_id" in meta and "score" in meta:
                return VerificationResult.from_dict(meta)
            return VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=float(sc.value or 0.0),
                failure_category=str(sc.answer or FailureCategory.NONE.value),
                notes=str(sc.explanation or ""),
            )
    return VerificationResult(
        task_id=spec.task_id,
        task_hash=spec.task_hash,
        score=0.0,
        failure_category=FailureCategory.RUNTIME_ERROR.value,
        notes="Inspect AI returned no scored samples.",
    )


def _generate_scores_svg(results: Dict[str, Any], out_path: Path) -> None:
    """Generate a clean zero-dependency SVG bar chart of mean scores by model."""
    models = sorted(results.get("models", {}).keys())
    if not models:
        return
    means = []
    for m in models:
        scores = [v["score"] for v in results["models"][m].values()]
        means.append((m, sum(scores) / max(len(scores), 1)))
    means.sort(key=lambda x: x[1], reverse=True)

    w, row_h, pad_l, pad_r, pad_t, pad_b = 640, 36, 170, 70, 48, 30
    h = pad_t + pad_b + row_h * len(means)
    bar_w = w - pad_l - pad_r

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="8"/>',
        f'<text x="{pad_l}" y="28" fill="#f8fafc" font-family="ui-sans-serif,system-ui,sans-serif" font-size="15" font-weight="600">Physics-Evals Mean Score by Model (0.0 – 1.0)</text>',
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = pad_l + tick * bar_w
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t - 6}" x2="{x:.1f}" y2="{h - pad_b}" stroke="#334155" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{x:.1f}" y="{h - 10}" text-anchor="middle" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">{tick:.2f}</text>')

    for idx, (m, val) in enumerate(means):
        y = pad_t + idx * row_h
        bw = max(2.0, val * bar_w)
        color = "#10b981" if val >= 0.90 else ("#38bdf8" if val >= 0.50 else "#f43f5e")
        lines.append(f'<text x="{pad_l - 10}" y="{y + 20}" text-anchor="end" fill="#e2e8f0" font-family="ui-monospace,monospace" font-size="12">{m}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y + 6}" width="{bw:.1f}" height="20" fill="{color}" rx="4"/>')
        lines.append(f'<text x="{pad_l + bw + 8:.1f}" y="{y + 20}" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="12" font-weight="600">{val:.3f}</text>')

    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _generate_taxonomy_svg(results: Dict[str, Any], out_path: Path) -> None:
    """Generate a zero-dependency SVG breakdown of failure taxonomy counts."""
    counts: Counter[str] = Counter()
    for m_entries in results.get("models", {}).values():
        for entry in m_entries.values():
            counts[entry.get("failure_category", "none")] += 1
    if not counts:
        return
    items = counts.most_common()
    max_c = max(c for _, c in items)
    w, row_h, pad_l, pad_r, pad_t, pad_b = 640, 32, 210, 60, 46, 24
    h = pad_t + pad_b + row_h * len(items)
    bar_w = w - pad_l - pad_r

    colors = {
        "none": "#10b981",
        "stock_data_trap": "#f59e0b",
        "cheat_or_leakage": "#ef4444",
        "physics_conservation_fail": "#f97316",
        "constraint_violation": "#ec4899",
        "suboptimal_pareto": "#38bdf8",
        "schema_error": "#a855f7",
        "timeout_or_oom": "#64748b",
        "runtime_error": "#dc2626",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="8"/>',
        f'<text x="{pad_l}" y="28" fill="#f8fafc" font-family="ui-sans-serif,system-ui,sans-serif" font-size="15" font-weight="600">Deterministic Failure Taxonomy Counts</text>',
    ]
    for idx, (cat, cnt) in enumerate(items):
        y = pad_t + idx * row_h
        bw = max(4.0, (cnt / max_c) * bar_w)
        col = colors.get(cat, "#94a3b8")
        lines.append(f'<text x="{pad_l - 10}" y="{y + 18}" text-anchor="end" fill="#e2e8f0" font-family="ui-monospace,monospace" font-size="12">{cat}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y + 5}" width="{bw:.1f}" height="18" fill="{col}" rx="4"/>')
        lines.append(f'<text x="{pad_l + bw + 8:.1f}" y="{y + 18}" fill="#f8fafc" font-family="ui-monospace,monospace" font-size="12">{cnt}</text>')
    lines.append("</svg>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def regenerate_leaderboard_artifacts(results: Dict[str, Any], out_json: Path) -> None:
    """Regenerate `leaderboard/REPORT.md`, `scores.svg`, and `taxonomy.svg` from `results.json`."""
    lb_dir = out_json.parent
    lb_dir.mkdir(parents=True, exist_ok=True)
    _generate_scores_svg(results, lb_dir / "scores.svg")
    _generate_taxonomy_svg(results, lb_dir / "taxonomy.svg")

    task_ids = sorted({tid for m in results.get("models", {}).values() for tid in m.keys()})
    models = sorted(results.get("models", {}).keys())

    md = [
        "# Physics & Engineering Agent Eval Leaderboard",
        "",
        f"Updated: `{results.get('updated_utc', '')}`  |  Tasks: `{len(task_ids)}`  |  Models: `{len(models)}`",
        "",
        "![Mean Scores](scores.svg)",
        "",
        "## Score Matrix",
        "",
        "| Model | Scored | Mean | " + " | ".join(task_ids) + " |",
        "| :--- | ---: | ---: | " + " | ".join(["---:" for _ in task_ids]) + " |",
    ]
    for m in models:
        m_res = results["models"][m]
        vals = [m_res[t]["score"] for t in task_ids if t in m_res]
        mean_v = sum(vals) / max(len(vals), 1)
        cells = []
        for t in task_ids:
            if t in m_res:
                sc = m_res[t]["score"]
                cat = m_res[t]["failure_category"]
                cells.append(f"**{sc:.3f}**" if cat == "none" else f"{sc:.3f} (`{cat}`)")
            else:
                cells.append("—")
        md.append(f"| `{m}` | {len(vals)}/{len(task_ids)} | **{mean_v:.3f}** | " + " | ".join(cells) + " |")

    md.extend(["", "## Failure Taxonomy", "", "![Failure Taxonomy](taxonomy.svg)", ""])
    (lb_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run physics-evals benchmark and update leaderboard.")
    ap.add_argument("--models", nargs="+", required=True, help="Model list (e.g. oracle cheat starter inspect:openai/gpt-5).")
    ap.add_argument("--tasks", nargs="+", default=["all"], help="Task IDs or 'all'.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "leaderboard" / "results.json", help="Output leaderboard JSON.")
    ap.add_argument("--retries", type=int, default=1, help="Retries on runtime/timeout errors.")
    ap.add_argument("--seed", type=int, default=20261219, help="Hidden verification seed.")
    ap.add_argument("--force", action="store_true", help="Re-evaluate even if (model, task_hash) is already cached.")
    ap.add_argument("--gemini-mode", choices=["single_turn", "agentic"], default="single_turn", help="Execution mode for gemini:* models: single_turn API or multi-turn agentic tool loop.")
    ap.add_argument("--gemini-max-turns", type=int, default=12, help="Max tool-calling turns for gemini:* when --gemini-mode agentic.")
    ap.add_argument("--gemini-max-rpm", type=int, default=0, help="Optional client-side max requests/min pacing for gemini:* models (0=off).")
    ap.add_argument("--gemini-timeout-s", type=int, default=180, help="Per-request HTTP timeout (seconds) for gemini:* models.")
    ap.add_argument("--gemini-thinking-budget", type=int, default=None, help="Optional ThinkingConfig thinking_budget for gemini:* models.")
    ap.add_argument("--inspect-max-connections", type=int, default=2, help="Max concurrent connections passed to inspect_ai.eval.")
    ap.add_argument("--inspect-time-limit", type=int, default=900, help="Per-sample time limit (seconds) passed to inspect_ai.eval.")
    args = ap.parse_args()

    specs = discover_tasks(REPO_ROOT, args.tasks)
    if not specs:
        print("ERROR: No matching tasks found.", file=sys.stderr)
        return 1

    for spec in specs:
        ensure_image(spec.image, REPO_ROOT)

    if args.out.is_file():
        results = json.loads(args.out.read_text(encoding="utf-8"))
    else:
        results = {"updated_utc": "", "tasks": {}, "models": {}}

    results.setdefault("tasks", {})
    results.setdefault("models", {})
    for spec in specs:
        results["tasks"][spec.task_id] = {
            "title": spec.title,
            "domain": spec.domain,
            "image": spec.image,
            "task_hash": spec.task_hash,
        }

    for model in args.models:
        results["models"].setdefault(model, {})
        for spec in specs:
            existing = results["models"][model].get(spec.task_id)
            if existing and not args.force and existing.get("task_hash") == spec.task_hash:
                print(f"[skip] {model} x {spec.task_id} (hash {spec.task_hash[:8]} already scored: {existing['score']:.3f})")
                continue
            print(f"[run ] {model} x {spec.task_id} (hash {spec.task_hash[:8]})...")
            res = _run_model_on_task(
                model,
                spec,
                seed=args.seed,
                retries=args.retries,
                trace_root=args.out.parent / "traces",
                gemini_mode=args.gemini_mode,
                gemini_max_turns=args.gemini_max_turns,
                gemini_timeout_s=args.gemini_timeout_s,
                gemini_max_rpm=args.gemini_max_rpm,
                gemini_thinking_budget=args.gemini_thinking_budget,
                inspect_max_connections=args.inspect_max_connections,
                inspect_time_limit=args.inspect_time_limit,
            )
            results["models"][model][spec.task_id] = res.to_dict()
            print(f"       -> score={res.score:.4f} cat={res.failure_category} elapsed={res.elapsed_s:.2f}s")

    results["updated_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    regenerate_leaderboard_artifacts(results, args.out)
    print(f"\nUpdated {args.out}, {args.out.parent / 'REPORT.md'}, scores.svg, and taxonomy.svg.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
