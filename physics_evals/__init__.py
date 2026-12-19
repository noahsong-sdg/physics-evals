"""Physics & Engineering Agent Eval / RL Environment Factory."""

from .contract import (
    FailureCategory,
    TaskSpec,
    VerificationResult,
    compute_task_hash,
    discover_tasks,
    load_task_spec,
    stage_submission,
)

__all__ = [
    "FailureCategory",
    "TaskSpec",
    "VerificationResult",
    "compute_task_hash",
    "discover_tasks",
    "load_task_spec",
    "stage_submission",
]
