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
    has_prep_runner = (spec.task_dir / "prep_runner.py").is_file()
    has_agent_runner = (spec.task_dir / "agent_runner.py").is_file()
    has_ref = (spec.task_dir / "reference").is_dir()
    artifacts_json = ", ".join(f'"{_toml_escape(a)}"' for a in spec.submission_artifacts)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'mkdir -p /logs/verifier /tmp/peval_sub /tmp/peval_out',
        'export PEVAL_HIDDEN_SEED="${PEVAL_HIDDEN_SEED:-20261219}"',
        'export PYTHONDONTWRITEBYTECODE=1',
        "",
        "# Canonicalize and stage ONLY declared submission artifacts (rejects symlinks in file OR parent dirs)",
        "python3 - <<'PYSTAGE'",
        "import os, shutil",
        "from pathlib import Path",
        "ws_root = Path(os.path.realpath('/workspace'))",
        "dst_root = Path('/tmp/peval_sub')",
        f"for rel in [{artifacts_json}]:",
        "    rel_p = Path(rel)",
        "    if rel_p.is_absolute() or '..' in rel_p.parts:",
        "        raise SystemExit(f'Unsafe artifact path: {rel}')",
        "    cur = ws_root",
        "    symlink_found = False",
        "    for part in rel_p.parts:",
        "        cur = cur / part",
        "        if cur.is_symlink():",
        "            symlink_found = True",
        "            break",
        "    if symlink_found:",
        "        continue",
        "    real_src = Path(os.path.realpath(str(ws_root / rel_p)))",
        "    if real_src.is_file() and real_src.is_relative_to(ws_root):",
        "        out = dst_root / rel_p",
        "        out.parent.mkdir(parents=True, exist_ok=True)",
        "        shutil.copy2(real_src, out)",
        "PYSTAGE",
        "chmod -R a+rX /tmp/peval_sub",
    ]

    if has_prep_runner:
        lines.extend([
            "",
            "# Stage 0: Trusted prep runner (root)",
            "mkdir -p /tmp/peval_prepared",
            "PEVAL_PREPARED_DIR=/tmp/peval_prepared PEVAL_REFERENCE_DIR=/tests/reference python3 /tests/prep_runner.py",
            "chmod -R a+rX /tmp/peval_prepared",
        ])

    if has_agent_runner:
        lines.extend([
            "",
            "# Stage 1: Hardened privilege-dropped untrusted agent execution (UID/GID 65534 nobody)",
            "chown -R 0:0 /tests /logs/verifier 2>/dev/null || true",
            "chmod 600 /tests/verifier.py",
            "chmod 700 /tests/test.sh",
            "chmod 700 /logs/verifier",
        ])
        if has_prep_runner:
            lines.append("chmod 600 /tests/prep_runner.py")
        if has_ref:
            lines.append("chmod -R go-rwx /tests/reference")
            if not has_prep_runner:
                lines.extend([
                    "rm -rf /tmp/peval_inputs && cp -r /tests/reference /tmp/peval_inputs",
                    "chmod -R a+rX /tmp/peval_inputs",
                ])
        lines.extend([
            "mkdir -p /tmp/peval_agent_out && chown 65534:65534 /tmp/peval_agent_out && chmod 0700 /tmp/peval_agent_out",
            "chmod 755 /tests && chmod 644 /tests/agent_runner.py",
            'STAGE1_ENV=(env -i PATH="$PATH" HOME=/tmp PYTHONDONTWRITEBYTECODE=1 '
            'PEVAL_SUBMISSION_DIR=/tmp/peval_sub PEVAL_AGENT_OUT=/tmp/peval_agent_out '
            'PEVAL_INPUTS_DIR=/tmp/peval_inputs PEVAL_PREPARED_DIR=/tmp/peval_prepared '
            'OPENMC_NUCLEAR_DATA="${OPENMC_NUCLEAR_DATA:-/nuclear-data}")',
            'for _v in LD_LIBRARY_PATH WM_PROJECT WM_PROJECT_DIR FOAM_ETC OMP_NUM_THREADS OPENBLAS_NUM_THREADS LANG LC_ALL; do',
            '    if [ -n "${!_v:-}" ]; then STAGE1_ENV+=("${_v}=${!_v}"); fi',
            'done',
        ])
        if not has_prep_runner:
            lines.append('STAGE1_ENV+=("PEVAL_HIDDEN_SEED=$PEVAL_HIDDEN_SEED")')
        lines.extend([
            '"${STAGE1_ENV[@]}" python3 -c \'import os, runpy; '
            'os.setgroups([]); os.setgid(65534); os.setuid(65534); '
            'runpy.run_path("/tests/agent_runner.py", run_name="__main__")\' || true',
        ])

    lines.extend([
        "",
        "# Stage 2: Trusted verifier (root)",
        "export PEVAL_SUBMISSION_DIR=/tmp/peval_sub",
        "export PEVAL_AGENT_OUT=/tmp/peval_agent_out",
        "export PEVAL_PREPARED_DIR=/tmp/peval_prepared",
        "export PEVAL_REFERENCE_DIR=/tests/reference",
        "export PEVAL_OUTPUT_JSON=/logs/verifier/result.json",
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
