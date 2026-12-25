#!/usr/bin/env python3
"""Export physics-evals tasks into Harbor / Kaggle Benchmarks v1 task directory format.

Generates `<out>/<task_id>/{task.toml,instruction.md,environment/workspace/,tests/,solution/solve.sh}`
dynamically from `tasks/*/task.yaml` with zero duplication inside `tasks/`.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physics_evals.contract import TaskSpec, discover_tasks


def _toml_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _render_task_toml(spec: TaskSpec) -> str:
    artifacts_toml = ", ".join(f'"{_toml_escape(a)}"' for a in spec.submission_artifacts)
    lines = [
        'version = "1.0"',
        "",
        "[metadata]",
        f'task_id = "{_toml_escape(spec.task_id)}"',
        f'title = "{_toml_escape(spec.title)}"',
        f'domain = "{_toml_escape(spec.domain)}"',
        f'task_hash = "{spec.task_hash}"',
        f"submission_artifacts = [{artifacts_toml}]",
        f"oracle_min_score = {spec.oracle_min_score:.4f}",
        f"cheat_max_score = {spec.cheat_max_score:.4f}",
        "",
        "[verifier]",
        f"timeout_sec = {float(spec.timeout_s):.1f}",
        "",
        "[agent]",
        f"timeout_sec = {float(max(spec.timeout_s * 2, 360)):.1f}",
        "",
        "[environment]",
        f'docker_image = "{_toml_escape(spec.image)}"',
        f"cpus = {spec.cpus}",
        f"memory_mb = {int(spec.memory_gb * 1024)}",
        "allow_internet = false",
        f"mounts_nuclear_data = {'true' if spec.mounts_nuclear_data else 'false'}",
        f'dev_command = "{_toml_escape(spec.dev_command)}"',
        "",
    ]
    return "\n".join(lines)


def _render_test_sh(spec: TaskSpec) -> str:
    has_agent_runner = (spec.task_dir / "agent_runner.py").is_file()
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'mkdir -p /logs/verifier /tmp/peval_sub /tmp/peval_out',
        'export PEVAL_OUTPUT_JSON=/logs/verifier/result.json',
        'export PEVAL_REFERENCE_DIR=/tests/reference',
        'export PEVAL_HIDDEN_SEED="${PEVAL_HIDDEN_SEED:-20261219}"',
        'export PYTHONDONTWRITEBYTECODE=1',
        "",
        "# Stage ONLY declared submission artifacts from /workspace",
    ]
    for rel in spec.submission_artifacts:
        lines.append(f'if [ -f "/workspace/{rel}" ] && [ ! -L "/workspace/{rel}" ]; then')
        lines.append(f'  mkdir -p "/tmp/peval_sub/$(dirname "{rel}")"')
        lines.append(f'  cp "/workspace/{rel}" "/tmp/peval_sub/{rel}"')
        lines.append("fi")
    lines.append('export PEVAL_SUBMISSION_DIR=/tmp/peval_sub')
    if has_agent_runner:
        lines.extend([
            "mkdir -p /tmp/peval_agent_out",
            "export PEVAL_AGENT_OUT=/tmp/peval_agent_out",
            "export PEVAL_INPUTS_DIR=/tests/reference",
            "python3 /tests/agent_runner.py",
        ])
    lines.extend([
        "python3 /tests/verifier.py",
        "python3 -c 'import json; d=json.loads(open(\"/logs/verifier/result.json\").read()); open(\"/logs/verifier/reward.txt\",\"w\").write(f\"{float(d.get(\\\"score\\\",0.0)):.6f}\\n\")'",
        "",
    ])
    return "\n".join(lines)


def _render_solve_sh(spec: TaskSpec) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
    ]
    for rel in spec.submission_artifacts:
        lines.append(f'mkdir -p "/workspace/$(dirname "{rel}")"')
        lines.append(f'cp "$SCRIPT_DIR/oracle/{rel}" "/workspace/{rel}"')
    lines.append("")
    return "\n".join(lines)


def export_task_to_harbor(spec: TaskSpec, out_root: Path) -> Path:
    """Export one TaskSpec into `<out_root>/<task_id>/` in Harbor v1 layout."""
    dst = out_root / spec.task_id
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "environment").mkdir(parents=True, exist_ok=True)
    (dst / "tests").mkdir(parents=True, exist_ok=True)
    (dst / "solution").mkdir(parents=True, exist_ok=True)

    (dst / "task.toml").write_text(_render_task_toml(spec), encoding="utf-8")
    (dst / "instruction.md").write_text(spec.prompt_template.strip() + "\n", encoding="utf-8")

    # Copy starter workspace without __pycache__
    shutil.copytree(
        spec.task_dir / "workspace",
        dst / "environment" / "workspace",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    # Copy verifier & optional reference/runner scripts
    shutil.copy2(spec.task_dir / "verifier.py", dst / "tests" / "verifier.py")
    for opt in ("agent_runner.py", "prep_runner.py"):
        src_opt = spec.task_dir / opt
        if src_opt.is_file():
            shutil.copy2(src_opt, dst / "tests" / opt)
    ref_dir = spec.task_dir / "reference"
    if ref_dir.is_dir():
        shutil.copytree(ref_dir, dst / "tests" / "reference", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    test_sh = dst / "tests" / "test.sh"
    test_sh.write_text(_render_test_sh(spec), encoding="utf-8")
    test_sh.chmod(0o755)

    # Copy oracle artifacts & solve.sh
    shutil.copytree(
        spec.task_dir / "oracle",
        dst / "solution" / "oracle",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    solve_sh = dst / "solution" / "solve.sh"
    solve_sh.write_text(_render_solve_sh(spec), encoding="utf-8")
    solve_sh.chmod(0o755)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description="Export physics-evals tasks into Harbor v1 / Kaggle Benchmarks format.")
    ap.add_argument("--tasks", nargs="+", default=["all"], help="Task IDs to export, or 'all'.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for Harbor task bundles.")
    args = ap.parse_args()

    specs: List[TaskSpec] = discover_tasks(REPO_ROOT, args.tasks)
    if not specs:
        print("ERROR: No matching tasks found.", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        bundle = export_task_to_harbor(spec, args.out)
        print(f"[exported] {spec.task_id} -> {bundle}")
    print(f"\nExported {len(specs)} Harbor v1 task bundle(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
