"""Inspect AI-compatible task & scorer definitions with standalone CLI fallback."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .contract import TaskSpec, discover_tasks
from .docker_runner import verify_submission_in_container

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    from inspect_ai import Task, task as inspect_task
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.scorer import Score, Target, mean, scorer
    from inspect_ai.solver import TaskState, generate

    HAS_INSPECT_AI = True
except ImportError:
    HAS_INSPECT_AI = False


def build_inspect_samples(specs: List[TaskSpec]) -> List[Dict[str, Any]]:
    """Build portable sample records usable by both Inspect AI and the standalone CLI."""
    samples: List[Dict[str, Any]] = []
    for spec in specs:
        prompt = spec.prompt_template.strip()
        samples.append(
            {
                "id": spec.task_id,
                "input": prompt,
                "target": json.dumps(
                    {
                        "task_id": spec.task_id,
                        "task_hash": spec.task_hash,
                        "submission_artifacts": spec.submission_artifacts,
                    }
                ),
                "metadata": {
                    "task_id": spec.task_id,
                    "title": spec.title,
                    "domain": spec.domain,
                    "image": spec.image,
                    "task_hash": spec.task_hash,
                    "dev_command": spec.dev_command,
                    "submission_artifacts": spec.submission_artifacts,
                },
            }
        )
    return samples


if HAS_INSPECT_AI:

    @scorer(metrics=[mean()])
    def physics_container_scorer(hidden_seed: int = 20261219):
        """4-layer deterministic locked-container scorer for Inspect AI."""

        async def _score(state: TaskState, target: Target) -> Score:
            meta = state.metadata or {}
            task_id = meta.get("task_id", state.sample_id)
            specs = discover_tasks(REPO_ROOT, [str(task_id)])
            if not specs:
                return Score(value=0.0, explanation=f"Unknown task_id: {task_id}")
            spec = specs[0]

            # Extract fenced file blocks or JSON submission from model completion into an isolated dir
            completion = state.output.completion if state.output else ""
            with tempfile.TemporaryDirectory(prefix=f"inspect_{task_id}_") as tmp:
                sub_dir = Path(tmp)
                _materialize_completion_to_dir(completion, spec.submission_artifacts, sub_dir)
                res = verify_submission_in_container(spec, sub_dir, REPO_ROOT, hidden_seed=hidden_seed)
            return Score(
                value=res.score,
                answer=res.failure_category,
                explanation=res.notes or json.dumps(res.metrics),
                metadata=res.to_dict(),
            )

        return _score

    @inspect_task
    def physics_evals_suite(tasks: str = "all", hidden_seed: int = 20261219) -> Task:
        """Inspect AI entrypoint: `inspect eval physics_evals/inspect_adapter.py@physics_evals_suite`."""
        task_list = None if tasks == "all" else [t.strip() for t in tasks.split(",") if t.strip()]
        specs = discover_tasks(REPO_ROOT, task_list)
        samples = [
            Sample(id=s["id"], input=s["input"], target=s["target"], metadata=s["metadata"])
            for s in build_inspect_samples(specs)
        ]
        return Task(
            dataset=MemoryDataset(samples=samples, name="physics_evals"),
            solver=[generate()],
            scorer=physics_container_scorer(hidden_seed=hidden_seed),
        )


def _materialize_completion_to_dir(completion: str, artifacts: List[str], dest_dir: Path) -> None:
    """Extract code/JSON blocks from an LLM completion into the declared submission artifact path(s).

    Supports either:
    - Named fenced blocks: ```python filename=patch_chain.py ... ```
    - Single fenced block when there is one declared artifact.
    """
    import re

    dest_dir.mkdir(parents=True, exist_ok=True)
    # 1. Named blocks: ```lang filename=<path>
    named = re.findall(r"```[^\n]*filename=([^\s`]+)\n(.*?)```", completion, flags=re.DOTALL)
    written = set()
    for fname, body in named:
        fname = fname.strip().lstrip("./")
        if fname in artifacts:
            out = dest_dir / fname
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(body.strip() + "\n", encoding="utf-8")
            written.add(fname)

    # 2. Fallback: if single artifact not yet written, take last fenced code block
    if len(artifacts) == 1 and artifacts[0] not in written:
        blocks = re.findall(r"```(?:python|json|yaml|py)?\n(.*?)```", completion, flags=re.DOTALL)
        if blocks:
            out = dest_dir / artifacts[0]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(blocks[-1].strip() + "\n", encoding="utf-8")
