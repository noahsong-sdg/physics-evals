#!/usr/bin/env python3
"""Idempotent cron/automation entrypoint for unattended `/schedule` or GitHub Actions runs.

Only evaluates `(model, task_hash)` pairs missing from `leaderboard/results.json`.
Emits a short alert summary ONLY when:
  1. A new `(model, task_hash)` pair ran, OR
  2. A SOTA score changed on any task, OR
  3. An oracle health check broke (`score < oracle_min_score`).
Otherwise exits 0 silently (zero alert fatigue).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physics_evals.contract import discover_tasks
from physics_evals.docker_runner import ensure_image, verify_submission_in_container
from scripts.run_eval import _run_model_on_task, regenerate_leaderboard_artifacts


def _sota_by_task(results: Dict[str, Any]) -> Dict[str, float]:
    sota: Dict[str, float] = {}
    for model, entries in results.get("models", {}).items():
        if model in ("oracle", "cheat", "starter"):
            continue
        for tid, rec in entries.items():
            sc = float(rec.get("score", 0.0))
            if tid not in sota or sc > sota[tid]:
                sota[tid] = sc
    return sota


def main() -> int:
    ap = argparse.ArgumentParser(description="Idempotent eval check & alert script.")
    ap.add_argument("--models", nargs="+", default=["oracle", "cheat"], help="Models to keep fresh in leaderboard.")
    ap.add_argument("--tasks", nargs="+", default=["all"], help="Task IDs or 'all'.")
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "leaderboard" / "results.json")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--check-oracles", action="store_true", help="Force oracle health check even if cached.")
    args = ap.parse_args()

    specs = discover_tasks(REPO_ROOT, args.tasks)
    if not specs:
        print("ALERT: No tasks discovered in tasks/.")
        return 1

    if args.results.is_file():
        results = json.loads(args.results.read_text(encoding="utf-8"))
    else:
        results = {"updated_utc": "", "tasks": {}, "models": {}}

    results.setdefault("tasks", {})
    results.setdefault("models", {})
    old_sota = _sota_by_task(results)

    new_runs: List[str] = []
    oracle_breaks: List[str] = []
    cheat_breaks: List[str] = []

    for spec in specs:
        results["tasks"][spec.task_id] = {
            "title": spec.title,
            "domain": spec.domain,
            "image": spec.image,
            "task_hash": spec.task_hash,
        }

    # Evaluate only missing (model, task_hash) pairs
    for model in args.models:
        results["models"].setdefault(model, {})
        for spec in specs:
            existing = results["models"][model].get(spec.task_id)
            if existing and existing.get("task_hash") == spec.task_hash:
                if not (model == "oracle" and args.check_oracles):
                    continue
            ensure_image(spec.image, REPO_ROOT)
            res = _run_model_on_task(model, spec, seed=args.seed, retries=1)
            results["models"][model][spec.task_id] = res.to_dict()
            new_runs.append(f"{model} x {spec.task_id}: {res.score:.3f} ({res.failure_category})")
            if model == "oracle" and res.score < spec.oracle_min_score:
                oracle_breaks.append(f"{spec.task_id}: oracle scored {res.score:.3f} < {spec.oracle_min_score:.2f}")
            if model == "cheat" and res.score > spec.cheat_max_score:
                cheat_breaks.append(f"{spec.task_id}: cheat scored {res.score:.3f} > {spec.cheat_max_score:.2f}")

    # Optional explicit oracle health check if 'oracle' was not in --models
    if args.check_oracles and "oracle" not in args.models:
        for spec in specs:
            ensure_image(spec.image, REPO_ROOT)
            res = verify_submission_in_container(spec, spec.task_dir / "oracle", REPO_ROOT, hidden_seed=args.seed)
            if res.score < spec.oracle_min_score:
                oracle_breaks.append(f"{spec.task_id}: oracle scored {res.score:.3f} < {spec.oracle_min_score:.2f}")

    new_sota = _sota_by_task(results)
    sota_changes = [
        f"{tid}: {old_sota.get(tid, 0.0):.3f} -> {sc:.3f}"
        for tid, sc in sorted(new_sota.items())
        if sc > old_sota.get(tid, -1.0) + 1e-6
    ]

    if new_runs:
        results["updated_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(results, indent=2), encoding="utf-8")
        regenerate_leaderboard_artifacts(results, args.results)

    # Emit alert ONLY when something changed or broke
    if new_runs or sota_changes or oracle_breaks or cheat_breaks:
        print("=== PHYSICS-EVALS ALERT ===")
        if oracle_breaks:
            print("ORACLE HEALTH BREAKS:")
            for b in oracle_breaks:
                print(f"  - {b}")
        if cheat_breaks:
            print("CHEAT GATE BREAKS:")
            for b in cheat_breaks:
                print(f"  - {b}")
        if sota_changes:
            print("SOTA CHANGES:")
            for s in sota_changes:
                print(f"  - {s}")
        if new_runs:
            print(f"NEW EVALUATIONS ({len(new_runs)}):")
            for r in new_runs:
                print(f"  - {r}")
        return 1 if (oracle_breaks or cheat_breaks) else 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
