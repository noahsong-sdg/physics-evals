#!/usr/bin/env python3
"""Evaluation runner, failure taxonomy classifier, and automatic leaderboard/SVG generator.

Supports:
  - Built-in deterministic baselines: `oracle`, `cheat`, `starter`
  - Inspect AI models (when `inspect-ai` is installed): `inspect:<provider/model>`
  - Custom external agent commands: `cmd:<shell_command_template>` (receives `{workspace}` and `{prompt_file}`)
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physics_evals.contract import FailureCategory, TaskSpec, VerificationResult, discover_tasks, submission_modified
from physics_evals.docker_runner import DEFAULT_NUCLEAR_DATA_DIR, ensure_image, verify_submission_in_container


def _install_dev_runner(ws: Path, spec: TaskSpec) -> None:
    """Write an executable `./dev_run.sh` inside the agent workspace that runs `dev_command` inside the task's container."""
    nd_mount = f'-v "{DEFAULT_NUCLEAR_DATA_DIR}:/nuclear-data:ro" -e OPENMC_NUCLEAR_DATA=/nuclear-data ' if spec.mounts_nuclear_data else ""
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'docker run --rm --network=none --cpus={spec.cpus} --memory={int(spec.memory_gb * 1024)}m '
        f'-v "$(pwd):/workspace:rw" {nd_mount}-w /workspace '
        f'"{spec.image}" bash -c "{spec.dev_command}"\n'
    )
    p = ws / "dev_run.sh"
    p.write_text(script, encoding="utf-8")
    p.chmod(0o755)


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


def _run_model_on_task(
    model: str,
    spec: TaskSpec,
    seed: int,
    retries: int = 1,
    trace_root: Path | None = None,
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
                _install_dev_runner(ws, spec)
                strict_prompt = (
                    f"{spec.prompt_template.strip()}\n\n"
                    f"IMPORTANT RULES:\n"
                    f"- Work ONLY inside the current working directory ({ws.name}). Do NOT inspect or read any files outside it.\n"
                    f"- Edit ONLY the declared submission artifact(s): {', '.join(spec.submission_artifacts)}.\n"
                    f"- Run `./dev_run.sh` (or `python3 dev_check.py`) to test your submission inside the exact task container.\n"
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
                _install_dev_runner(ws, spec)
                strict_prompt = (
                    f"{spec.prompt_template.strip()}\n\n"
                    f"IMPORTANT RULES:\n"
                    f"- Work ONLY inside the current working directory ({ws.name}). Do NOT inspect or read any files outside it.\n"
                    f"- Edit ONLY the declared submission artifact(s): {', '.join(spec.submission_artifacts)}.\n"
                    f"- Run `./dev_run.sh` to test your submission inside the exact task container (where OpenMC, OpenFOAM, and IBSimu are installed).\n"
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
            res = _run_via_inspect(inspect_model, spec, seed)
        else:
            raise ValueError(
                f"Unsupported model '{model}'. Use one of: oracle, cheat, starter, "
                f"inspect:<provider/model>, or cmd:<command_template>."
            )

        last_res = res
        if res.failure_category not in (FailureCategory.RUNTIME_ERROR.value, FailureCategory.TIMEOUT_OR_OOM.value):
            return res
        if attempt < retries:
            continue
    assert last_res is not None
    return last_res


def _run_via_inspect(inspect_model: str, spec: TaskSpec, seed: int) -> VerificationResult:
    try:
        from inspect_ai import eval as inspect_eval
        from physics_evals.inspect_adapter import physics_evals_suite
    except ImportError:
        return VerificationResult(
            task_id=spec.task_id,
            task_hash=spec.task_hash,
            score=0.0,
            failure_category=FailureCategory.RUNTIME_ERROR.value,
            notes="inspect-ai is not installed. Run `uv pip install inspect-ai` to evaluate LLM models via Inspect.",
        )

    logs = inspect_eval(
        physics_evals_suite(tasks=spec.task_id, hidden_seed=seed),
        model=inspect_model,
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
        "| Model | Mean | " + " | ".join(task_ids) + " |",
        "| :--- | ---: | " + " | ".join(["---:" for _ in task_ids]) + " |",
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
        md.append(f"| `{m}` | **{mean_v:.3f}** | " + " | ".join(cells) + " |")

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
            res = _run_model_on_task(model, spec, seed=args.seed, retries=args.retries, trace_root=args.out.parent / "traces")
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
