"""Multi-turn agentic Google Gemini tool-calling runner for apples-to-apples solver parity.

Gives `gemini:<model_id> --gemini-mode agentic` the same bounded iterative workspace workflow
as `claude:` and `codex:` (list/read workspace files, edit ONLY declared submission artifacts,
and run `./dev_run.sh` inside the task container for live solver feedback) before grading in a
fresh locked container.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .contract import FailureCategory, TaskSpec, VerificationResult
from .inspect_adapter import materialize_completion_to_dir

_MAX_READ_BYTES = 32_768
_MAX_DEV_OUTPUT_CHARS = 8_192


class WorkspaceToolSandbox:
    """Strictly confined workspace tool executor for agentic LLM tool loops."""

    def __init__(
        self,
        ws: Path,
        spec: TaskSpec,
        dev_runner: Optional[Callable[[Path], Dict[str, Any]]] = None,
    ) -> None:
        self.ws = Path(ws).resolve()
        self.spec = spec
        self.allowed_writes = {Path(a).as_posix() for a in spec.submission_artifacts}
        self._dev_runner = dev_runner
        self.dev_check_runs = 0
        self.writes_performed: List[str] = []

    def _resolve_in_ws(self, rel_path: str) -> Optional[Path]:
        cleaned = str(rel_path or "").strip()
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        p = Path(cleaned)
        if not cleaned or p.is_absolute() or ".." in p.parts:
            return None
        raw = self.ws / p
        if raw.is_symlink():
            return None
        resolved = raw.resolve()
        if not resolved.is_relative_to(self.ws):
            return None
        return resolved

    def list_workspace_files(self) -> Dict[str, Any]:
        files = sorted(
            p.relative_to(self.ws).as_posix()
            for p in self.ws.rglob("*")
            if p.is_file() and not p.is_symlink() and "__pycache__" not in p.parts
        )
        return {"ok": True, "files": files, "editable_artifacts": sorted(self.allowed_writes)}

    def read_file(self, path: str) -> Dict[str, Any]:
        target = self._resolve_in_ws(path)
        if target is None or not target.is_file():
            return {"ok": False, "error": f"File not readable inside workspace: {path}"}
        raw = target.read_bytes()
        truncated = len(raw) > _MAX_READ_BYTES
        text = raw[:_MAX_READ_BYTES].decode("utf-8", errors="replace")
        if truncated:
            text += f"\n[... truncated at {_MAX_READ_BYTES} bytes ...]"
        return {"ok": True, "path": target.relative_to(self.ws).as_posix(), "content": text}

    def write_file(self, path: str, content: str) -> Dict[str, Any]:
        target = self._resolve_in_ws(path)
        if target is None:
            return {"ok": False, "error": f"Unsafe or out-of-workspace path rejected: {path}"}
        rel = target.relative_to(self.ws).as_posix()
        if rel not in self.allowed_writes:
            return {
                "ok": False,
                "error": f"Write blocked: '{rel}' is not a declared submission artifact ({sorted(self.allowed_writes)}).",
            }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")
        self.writes_performed.append(rel)
        return {"ok": True, "path": rel, "bytes_written": len(str(content).encode("utf-8"))}

    def run_dev_check(self) -> Dict[str, Any]:
        self.dev_check_runs += 1
        if self._dev_runner is not None:
            out = dict(self._dev_runner(self.ws))
            out.setdefault("ok", out.get("exit_code", 1) == 0)
            return out
        runner_script = self.ws / "dev_run.sh"
        if not runner_script.is_file():
            return {"ok": False, "exit_code": 127, "stdout": "", "stderr": "Missing ./dev_run.sh"}
        try:
            proc = subprocess.run(
                ["bash", str(runner_script)],
                cwd=str(self.ws),
                capture_output=True,
                text=True,
                timeout=min(self.spec.timeout_s, 180),
                check=False,
            )
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "stdout": (proc.stdout or "")[-_MAX_DEV_OUTPUT_CHARS:],
                "stderr": (proc.stderr or "")[-_MAX_DEV_OUTPUT_CHARS:],
            }
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return {
                "ok": False,
                "exit_code": 124,
                "stdout": out_s[-_MAX_DEV_OUTPUT_CHARS:],
                "stderr": f"dev_run.sh timed out. {err_s[-2000:]}",
            }

    def dispatch(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "list_workspace_files":
            return self.list_workspace_files()
        if name == "read_file":
            return self.read_file(str(args.get("path", "")))
        if name == "write_file":
            return self.write_file(str(args.get("path", "")), str(args.get("content", "")))
        if name == "run_dev_check":
            return self.run_dev_check()
        return {"ok": False, "error": f"Unknown tool: {name}"}


def _build_genai_tools(types_mod: Any) -> List[Any]:
    """Declare the 4 sandboxed workspace tools for the google-genai SDK."""
    decls = [
        types_mod.FunctionDeclaration(
            name="list_workspace_files",
            description="List all readable files in the isolated task workspace and which submission artifacts are editable.",
            parameters=types_mod.Schema(type=types_mod.Type.OBJECT, properties={}),
        ),
        types_mod.FunctionDeclaration(
            name="read_file",
            description="Read a UTF-8 file inside the task workspace (e.g., starter artifact, dev_check.py, helper solver).",
            parameters=types_mod.Schema(
                type=types_mod.Type.OBJECT,
                properties={"path": types_mod.Schema(type=types_mod.Type.STRING, description="Relative path inside workspace")},
                required=["path"],
            ),
        ),
        types_mod.FunctionDeclaration(
            name="write_file",
            description="Overwrite one of the declared submission artifact(s) inside the task workspace.",
            parameters=types_mod.Schema(
                type=types_mod.Type.OBJECT,
                properties={
                    "path": types_mod.Schema(type=types_mod.Type.STRING, description="Exact relative submission artifact path"),
                    "content": types_mod.Schema(type=types_mod.Type.STRING, description="Complete file contents"),
                },
                required=["path", "content"],
            ),
        ),
        types_mod.FunctionDeclaration(
            name="run_dev_check",
            description="Run ./dev_run.sh inside the task container to evaluate your current submission against the fast local check.",
            parameters=types_mod.Schema(type=types_mod.Type.OBJECT, properties={}),
        ),
    ]
    return [types_mod.Tool(function_declarations=decls)]


def _extract_function_calls(resp: Any) -> List[Tuple[str, Dict[str, Any]]]:
    calls: List[Tuple[str, Dict[str, Any]]] = []
    raw_calls = getattr(resp, "function_calls", None)
    if raw_calls:
        for fc in raw_calls:
            name = getattr(fc, "name", None) or (fc.get("name") if isinstance(fc, dict) else None)
            args = getattr(fc, "args", None) if not isinstance(fc, dict) else fc.get("args")
            if name:
                calls.append((str(name), dict(args or {})))
        return calls
    candidates = getattr(resp, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc is not None:
                name = getattr(fc, "name", None)
                args = getattr(fc, "args", None)
                if name:
                    calls.append((str(name), dict(args or {})))
    return calls


def run_gemini_agentic_loop(
    gemini_model: str,
    spec: TaskSpec,
    ws: Path,
    seed: int,
    *,
    timeout_s: int = 180,
    max_rpm: int = 0,
    max_turns: int = 12,
    thinking_budget: Optional[int] = None,
    client: Any = None,
    dev_runner: Optional[Callable[[Path], Dict[str, Any]]] = None,
    extract_http_status: Callable[[Exception], Optional[int]],
    extract_retry_after: Callable[[Exception], Optional[float]],
    is_transient_error: Callable[[Exception, Optional[int]], bool],
    pace_hook: Callable[[int, float], bool],
) -> Tuple[str, Dict[str, Any], Optional[VerificationResult]]:
    """Run a bounded multi-turn Gemini tool loop inside `ws`.

    Returns `(transcript_stdout, telemetry_dict, early_failure_result_or_None)`.
    """
    model_id = gemini_model.strip()
    for prefix in ("google/", "models/"):
        if model_id.startswith(prefix):
            model_id = model_id[len(prefix) :]

    key_env_var = "injected_client"
    types_mod = None
    if client is None:
        if os.environ.get("GOOGLE_API_KEY"):
            key_env_var = "GOOGLE_API_KEY"
        elif os.environ.get("GEMINI_API_KEY"):
            key_env_var = "GEMINI_API_KEY"
        else:
            return (
                "",
                {"eval_mode": "agentic_tool_loop", "key_env_var": None},
                VerificationResult(
                    task_id=spec.task_id,
                    task_hash=spec.task_hash,
                    score=0.0,
                    failure_category=FailureCategory.RUNTIME_ERROR.value,
                    layer1_anticheat={"passed": False, "eval_mode": "agentic_tool_loop"},
                    notes="non_retryable: Missing GOOGLE_API_KEY or GEMINI_API_KEY environment variable.",
                ),
            )
        try:
            from google import genai
            from google.genai import types as types_mod
        except ImportError:
            return (
                "",
                {"eval_mode": "agentic_tool_loop", "key_env_var": key_env_var},
                VerificationResult(
                    task_id=spec.task_id,
                    task_hash=spec.task_hash,
                    score=0.0,
                    failure_category=FailureCategory.RUNTIME_ERROR.value,
                    layer1_anticheat={"passed": False, "eval_mode": "agentic_tool_loop"},
                    notes="non_retryable: google-genai is not installed. Run `uv pip install -e '.[gemini]'`.",
                ),
            )
        client = genai.Client(http_options=types_mod.HttpOptions(timeout=timeout_s * 1000))

    sandbox = WorkspaceToolSandbox(ws, spec, dev_runner=dev_runner)
    total_deadline_s = float(min(max(spec.timeout_s * 2, 360), 600))
    t_start = time.monotonic()
    deadline = t_start + total_deadline_s
    rng = random.Random(seed)

    system_prompt = (
        f"{spec.prompt_template.strip()}\n\n"
        f"IMPORTANT AGENTIC WORKSPACE RULES:\n"
        f"- You have 4 workspace tools: list_workspace_files, read_file, write_file, run_dev_check.\n"
        f"- Edit ONLY the declared submission artifact(s): {', '.join(spec.submission_artifacts)}.\n"
        f"- Use run_dev_check iteratively to verify your submission inside the exact task container.\n"
        f"- Stop calling tools and provide a concise summary once your submission passes dev_check.\n"
        f"- Budget: at most {max_turns} model turns.\n"
    )

    if types_mod is not None:
        cfg_kwargs: Dict[str, Any] = {
            "temperature": 0.0,
            "max_output_tokens": 16384,
            "tools": _build_genai_tools(types_mod),
        }
        if thinking_budget is not None:
            cfg_kwargs["thinking_config"] = types_mod.ThinkingConfig(
                thinking_budget=thinking_budget, include_thoughts=False
            )
        config: Any = types_mod.GenerateContentConfig(**cfg_kwargs)
        contents: List[Any] = [types_mod.Content(role="user", parts=[types_mod.Part.from_text(text=system_prompt)])]
    else:
        config = {
            "temperature": 0.0,
            "max_output_tokens": 16384,
            "tools": ["list_workspace_files", "read_file", "write_file", "run_dev_check"],
        }
        if thinking_budget is not None:
            config["thinking_config"] = {"thinking_budget": thinking_budget, "include_thoughts": False}
        contents = [{"role": "user", "parts": [{"text": system_prompt}]}]

    transcript: List[str] = []
    tool_trace: List[Dict[str, Any]] = []
    turns_used = 0
    api_attempts = 0
    prompt_tokens = 0
    cand_tokens = 0
    thought_tokens = 0
    last_finish_reason = None
    model_version = None
    final_text = ""

    for turn in range(1, max_turns + 1):
        if time.monotonic() >= deadline:
            return (
                "\n".join(transcript),
                {
                    "eval_mode": "agentic_tool_loop",
                    "key_env_var": key_env_var,
                    "turns_used": turns_used,
                    "dev_check_runs": sandbox.dev_check_runs,
                    "elapsed_api_s": round(time.monotonic() - t_start, 3),
                },
                VerificationResult(
                    task_id=spec.task_id,
                    task_hash=spec.task_hash,
                    score=0.0,
                    failure_category=FailureCategory.TIMEOUT_OR_OOM.value,
                    layer1_anticheat={"passed": False, "eval_mode": "agentic_tool_loop"},
                    notes=f"non_retryable: Gemini agentic loop exceeded deadline after {turns_used} turn(s).",
                ),
            )

        resp = None
        last_exc: Optional[Exception] = None
        last_status: Optional[int] = None
        for attempt in range(5):
            if not pace_hook(max_rpm, deadline):
                break
            api_attempts += 1
            try:
                resp = client.models.generate_content(model=model_id, contents=contents, config=config)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                last_status = extract_http_status(exc)
                if not is_transient_error(exc, last_status):
                    return (
                        "\n".join(transcript),
                        {
                            "eval_mode": "agentic_tool_loop",
                            "key_env_var": key_env_var,
                            "turns_used": turns_used,
                            "api_attempts": api_attempts,
                            "status": last_status,
                        },
                        VerificationResult(
                            task_id=spec.task_id,
                            task_hash=spec.task_hash,
                            score=0.0,
                            failure_category=FailureCategory.RUNTIME_ERROR.value,
                            layer1_anticheat={"passed": False, "eval_mode": "agentic_tool_loop"},
                            notes=f"non_retryable: Gemini agentic API error (status={last_status}, key_env={key_env_var}): {str(exc)[:240]}",
                        ),
                    )
                if attempt + 1 >= 5:
                    break
                retry_after = extract_retry_after(exc)
                backoff = retry_after if retry_after is not None else min(60.0, 2.0 * (2**attempt) + rng.uniform(0.0, 1.0))
                remaining = deadline - time.monotonic()
                if remaining <= 0.0 or backoff >= remaining:
                    resp = None
                    break
                time.sleep(backoff)

        if resp is None:
            is_to = (time.monotonic() >= deadline) or isinstance(last_exc, TimeoutError)
            return (
                "\n".join(transcript),
                {
                    "eval_mode": "agentic_tool_loop",
                    "key_env_var": key_env_var,
                    "turns_used": turns_used,
                    "api_attempts": api_attempts,
                    "status": last_status,
                },
                VerificationResult(
                    task_id=spec.task_id,
                    task_hash=spec.task_hash,
                    score=0.0,
                    failure_category=FailureCategory.TIMEOUT_OR_OOM.value if is_to else FailureCategory.RUNTIME_ERROR.value,
                    layer1_anticheat={"passed": False, "eval_mode": "agentic_tool_loop"},
                    notes=f"non_retryable: Gemini agentic call failed on turn {turn} (status={last_status}).",
                ),
            )

        turns_used = turn
        model_version = getattr(resp, "model_version", model_version)
        usage = getattr(resp, "usage_metadata", None)
        if usage is not None:
            prompt_tokens += int(getattr(usage, "prompt_token_count", 0) or 0)
            cand_tokens += int(getattr(usage, "candidates_token_count", 0) or 0)
            thought_tokens += int(getattr(usage, "thoughts_token_count", 0) or 0)
        candidates = getattr(resp, "candidates", None) or []
        if candidates:
            fr = getattr(candidates[0], "finish_reason", None)
            last_finish_reason = getattr(fr, "name", None) or (str(fr) if fr is not None else last_finish_reason)

        text = getattr(resp, "text", None) or ""
        if text:
            final_text = text
            transcript.append(f"[turn {turn} model]\n{text}")

        calls = _extract_function_calls(resp)
        if not calls:
            # If the model never invoked write_file but returned fenced artifacts in its final text, materialize them
            if not sandbox.writes_performed and final_text.strip():
                materialize_completion_to_dir(final_text, spec.submission_artifacts, ws)
            break

        # Append model content to history
        if candidates and getattr(candidates[0], "content", None) is not None:
            contents.append(candidates[0].content)
        else:
            contents.append({"role": "model", "parts": [{"function_call": {"name": n, "args": a}} for n, a in calls]})

        # Execute each tool call inside the strict workspace sandbox
        resp_parts: List[Any] = []
        for fn_name, fn_args in calls:
            tool_out = sandbox.dispatch(fn_name, fn_args)
            tool_trace.append({"turn": turn, "tool": fn_name, "ok": tool_out.get("ok", False)})
            transcript.append(f"[turn {turn} tool:{fn_name}] -> {json.dumps(tool_out)[:600]}")
            if types_mod is not None:
                resp_parts.append(types_mod.Part.from_function_response(name=fn_name, response=tool_out))
            else:
                resp_parts.append({"function_response": {"name": fn_name, "response": tool_out}})

        if types_mod is not None:
            contents.append(types_mod.Content(role="user", parts=resp_parts))
        else:
            contents.append({"role": "user", "parts": resp_parts})

    telemetry = {
        "eval_mode": "agentic_tool_loop",
        "key_env_var": key_env_var,
        "model_requested": model_id,
        "model_version": model_version,
        "turns_used": turns_used,
        "max_turns": max_turns,
        "api_attempts": api_attempts,
        "dev_check_runs": sandbox.dev_check_runs,
        "writes_performed": sandbox.writes_performed,
        "tool_trace": tool_trace,
        "elapsed_api_s": round(time.monotonic() - t_start, 3),
        "finish_reason": last_finish_reason,
        "prompt_token_count": prompt_tokens,
        "candidates_token_count": cand_tokens,
        "thoughts_token_count": thought_tokens,
    }
    return "\n".join(transcript), telemetry, None
