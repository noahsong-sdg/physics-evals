"""Inspect AI-compatible task & scorer definitions with standalone CLI fallback."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from .contract import FailureCategory, TaskSpec, discover_tasks, submission_modified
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


_SINGLE_FENCE_RE = re.compile(
    r"```(?:cpp|c\+\+|c|xml|yaml|yml|json|python|py|bash|sh|text|txt)?[ \t]*\n(.*?)```",
    flags=re.DOTALL | re.IGNORECASE,
)


def _guess_fence_lang(rel_path: str) -> str:
    ext = Path(rel_path).suffix.lower().lstrip(".")
    return {
        "py": "python",
        "json": "json",
        "yaml": "yaml",
        "yml": "yaml",
        "xml": "xml",
        "cpp": "cpp",
        "cc": "cpp",
        "c": "c",
        "sh": "bash",
    }.get(ext, "text")


def build_single_turn_prompt(spec: TaskSpec, max_file_bytes: int = 32_768) -> str:
    """Build a self-contained prompt including starter workspace artifacts for single-turn API models."""
    parts: List[str] = [spec.prompt_template.strip()]
    ws_dir = spec.task_dir / "workspace"
    rel_files: List[str] = list(spec.submission_artifacts)
    if (ws_dir / "dev_check.py").is_file() and "dev_check.py" not in rel_files:
        rel_files.append("dev_check.py")

    attached: List[str] = []
    for rel in rel_files:
        p = ws_dir / rel
        if not p.is_file():
            continue
        raw = p.read_bytes()
        truncated = len(raw) > max_file_bytes
        text = raw[:max_file_bytes].decode("utf-8", errors="replace")
        if truncated:
            text += f"\n[... truncated at {max_file_bytes} bytes ...]"
        lang = _guess_fence_lang(rel)
        attached.append(f"### Starter file `{rel}`\n```{lang}\n{text.rstrip()}\n```")

    if attached:
        parts.append("## Starter Workspace Context (Read-Only)\n\n" + "\n\n".join(attached))

    contract_lines = [
        "## Output Format Contract",
        "Return complete file contents (no diffs, no ellipses) for EVERY declared submission artifact using fenced blocks with `filename=<exact_rel_path>`:",
    ]
    for rel in spec.submission_artifacts:
        lang = _guess_fence_lang(rel)
        contract_lines.append(f"```{lang} filename={rel}\n<complete file content>\n```")
    parts.append("\n".join(contract_lines))
    return "\n\n".join(parts) + "\n"


def materialize_completion_to_dir(completion: str, artifacts: List[str], dest_dir: Path) -> List[str]:
    """Extract code/JSON blocks from an LLM completion into the declared submission artifact path(s).

    Supports:
    - Named fenced blocks: ```lang filename=<exact_rel_path> ... ```
    - Single fenced block fallback when there is one declared artifact.

    Rejects unsafe relative/absolute path traversal segments (`..` or leading `/`).
    Returns the list of materialized artifact relative paths.
    """
    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    allowed = set(artifacts)

    named = re.findall(r"```[^\n]*filename=([^\s`]+)[ \t]*\n(.*?)```", completion or "", flags=re.DOTALL)
    written: List[str] = []
    written_set = set()
    for raw_name, body in named:
        fname = raw_name.strip().strip("\"'")
        while fname.startswith("./"):
            fname = fname[2:]
        p_rel = Path(fname)
        if not fname or p_rel.is_absolute() or ".." in p_rel.parts:
            continue
        if fname not in allowed:
            continue
        out = (dest_root / p_rel).resolve()
        if not out.is_relative_to(dest_root):
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body.strip() + "\n", encoding="utf-8")
        if fname not in written_set:
            written.append(fname)
            written_set.add(fname)

    # Fallback: if single artifact not yet written, take last fenced code block
    if len(artifacts) == 1 and artifacts[0] not in written_set:
        blocks = _SINGLE_FENCE_RE.findall(completion or "")
        if blocks:
            rel = artifacts[0]
            p_rel = Path(rel)
            if not p_rel.is_absolute() and ".." not in p_rel.parts:
                out = (dest_root / p_rel).resolve()
                if out.is_relative_to(dest_root):
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(blocks[-1].strip() + "\n", encoding="utf-8")
                    written.append(rel)
                    written_set.add(rel)

    return written


# Backwards-compatible alias
_materialize_completion_to_dir = materialize_completion_to_dir


def build_inspect_samples(specs: List[TaskSpec], include_workspace: bool = True) -> List[Dict[str, Any]]:
    """Build portable sample records usable by both Inspect AI and the standalone CLI."""
    samples: List[Dict[str, Any]] = []
    for spec in specs:
        prompt = build_single_turn_prompt(spec) if include_workspace else spec.prompt_template.strip()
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

            completion = state.output.completion if state.output else ""
            with tempfile.TemporaryDirectory(prefix=f"inspect_{task_id}_") as tmp:
                sub_dir = Path(tmp)
                written = materialize_completion_to_dir(completion, spec.submission_artifacts, sub_dir)
                missing = [a for a in spec.submission_artifacts if a not in written]
                if missing:
                    return Score(
                        value=0.0,
                        answer=FailureCategory.SCHEMA_ERROR.value,
                        explanation=f"Missing required submission artifacts in completion: {missing}",
                    )
                if not submission_modified(spec.task_dir / "workspace", sub_dir, spec.submission_artifacts):
                    return Score(
                        value=0.0,
                        answer=FailureCategory.NO_OP_OR_REFUSAL.value,
                        explanation="Model left starter submission artifact(s) unmodified (no-op or refusal).",
                    )
                res = verify_submission_in_container(spec, sub_dir, REPO_ROOT, hidden_seed=hidden_seed)
            return Score(
                value=res.score,
                answer=res.failure_category,
                explanation=res.notes or json.dumps(res.metrics),
                metadata=res.to_dict(),
            )

        return _score

    @inspect_task
    def physics_evals_suite(
        tasks: str = "all",
        hidden_seed: int = 20261219,
        include_workspace: bool = True,
    ) -> Task:
        """Inspect AI entrypoint: `inspect eval physics_evals/inspect_adapter.py@physics_evals_suite`."""
        task_list = None if tasks == "all" else [t.strip() for t in tasks.split(",") if t.strip()]
        specs = discover_tasks(REPO_ROOT, task_list)
        samples = [
            Sample(id=s["id"], input=s["input"], target=s["target"], metadata=s["metadata"])
            for s in build_inspect_samples(specs, include_workspace=include_workspace)
        ]
        return Task(
            dataset=MemoryDataset(samples=samples, name="physics_evals"),
            solver=[generate()],
            scorer=physics_container_scorer(hidden_seed=hidden_seed),
        )
