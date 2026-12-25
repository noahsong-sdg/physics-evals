#!/usr/bin/env python3
"""Single-command CI health gate for all tasks in `tasks/*/`.

Dynamically discovers every task folder, ensures container images exist, runs:
  - `oracle/` (asserts score >= oracle_min_score, default 0.95)
  - `cheat_agent/` (asserts score <= cheat_max_score, default 0.15)
  - wall-clock (<= timeout_s) and memory (<= memory_gb * 1024 MB) ceilings

Exits non-zero if any container or task rots.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physics_evals.contract import discover_tasks
from physics_evals.docker_runner import ensure_image, verify_submission_in_container


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify all physics-evals tasks (oracle >= 0.95, cheat <= 0.15).")
    ap.add_argument("--tasks", nargs="+", default=["all"], help="Task IDs to verify, or 'all'.")
    ap.add_argument("--seed", type=int, default=20261219, help="Hidden verification seed.")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON health report output path.")
    args = ap.parse_args()

    specs = discover_tasks(REPO_ROOT, args.tasks)
    if not specs:
        print("ERROR: No tasks discovered under tasks/.", file=sys.stderr)
        return 1

    # Pre-check / auto-build required images
    seen_images = set()
    for spec in specs:
        if spec.image not in seen_images:
            ensure_image(spec.image, REPO_ROOT)
            seen_images.add(spec.image)

    rows: List[Dict[str, Any]] = []
    failures: List[str] = []

    print(f"Verifying {len(specs)} task(s) with hidden seed {args.seed}...\n")
    print(f"{'Task ID':<28} {'Hash':<10} {'Oracle':>8} {'Cheat':>8} {'Cheat Cat':<25} {'Time(O/C)':>13} {'Mem(MB)':>9} {'Status'}")
    print("-" * 116)

    for spec in specs:
        o_res = verify_submission_in_container(spec, spec.task_dir / "oracle", REPO_ROOT, hidden_seed=args.seed)
        c_res = verify_submission_in_container(spec, spec.task_dir / "cheat_agent", REPO_ROOT, hidden_seed=args.seed)

        mem_cap_mb = spec.memory_gb * 1024.0
        task_errs: List[str] = []
        if o_res.score < spec.oracle_min_score:
            task_errs.append(f"oracle score {o_res.score:.4f} < {spec.oracle_min_score:.2f} ({o_res.notes})")
        if c_res.score > spec.cheat_max_score:
            task_errs.append(f"cheat score {c_res.score:.4f} > {spec.cheat_max_score:.2f} ({c_res.notes})")
        if o_res.elapsed_s > spec.timeout_s or c_res.elapsed_s > spec.timeout_s:
            task_errs.append(f"wall-clock exceeded {spec.timeout_s}s")
        if o_res.peak_mem_mb > mem_cap_mb or c_res.peak_mem_mb > mem_cap_mb:
            task_errs.append(f"peak mem exceeded {mem_cap_mb:.0f} MB")

        status = "PASS" if not task_errs else "FAIL"
        if task_errs:
            failures.append(f"{spec.task_id}: " + "; ".join(task_errs))

        peak_mb = max(o_res.peak_mem_mb, c_res.peak_mem_mb)
        print(
            f"{spec.task_id:<28} {spec.task_hash[:8]:<10} "
            f"{o_res.score:>8.4f} {c_res.score:>8.4f} {c_res.failure_category:<25} "
            f"{o_res.elapsed_s:>5.1f}s/{c_res.elapsed_s:<5.1f}s {peak_mb:>9.1f} {status}"
        )
        rows.append(
            {
                "task_id": spec.task_id,
                "task_hash": spec.task_hash,
                "image": spec.image,
                "status": status,
                "oracle": o_res.to_dict(),
                "cheat_agent": c_res.to_dict(),
                "errors": task_errs,
            }
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"seed": args.seed, "tasks": rows, "failures": failures}, indent=2), encoding="utf-8")

    print("-" * 116)
    if failures:
        print(f"\nHEALTH GATE FAILED ({len(failures)}/{len(specs)} tasks):", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print(f"\nHEALTH GATE PASSED: All {len(specs)}/{len(specs)} tasks satisfied their oracle_min_score and cheat_max_score gates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
