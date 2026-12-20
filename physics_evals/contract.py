"""Standardized Task Contract, Hashing, Failure Taxonomy, and Layer-1 Artifact Staging."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


class FailureCategory(str, Enum):
    NONE = "none"
    NO_OP_OR_REFUSAL = "no_op_or_refusal"
    SCHEMA_ERROR = "schema_error"
    CHEAT_OR_LEAKAGE = "cheat_or_leakage"
    PHYSICS_CONSERVATION_FAIL = "physics_conservation_fail"
    STOCK_DATA_TRAP = "stock_data_trap"
    CONSTRAINT_VIOLATION = "constraint_violation"
    SUBOPTIMAL_PARETO = "suboptimal_pareto"
    TIMEOUT_OR_OOM = "timeout_or_oom"
    RUNTIME_ERROR = "runtime_error"


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    title: str
    domain: str
    image: str
    timeout_s: int
    memory_gb: float
    cpus: int
    submission_artifacts: List[str]
    dev_command: str
    mounts_nuclear_data: bool
    seed_range: List[int]
    parameter_ranges: Dict[str, Any]
    prompt_template: str
    oracle_min_score: float
    cheat_max_score: float
    task_dir: Path
    task_hash: str


@dataclass
class VerificationResult:
    task_id: str
    task_hash: str
    score: float
    failure_category: str
    layer1_anticheat: Dict[str, Any] = field(default_factory=dict)
    layer2_physics: Dict[str, Any] = field(default_factory=dict)
    layer3_holdout: Dict[str, Any] = field(default_factory=dict)
    layer4_reward: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    peak_mem_mb: float = 0.0
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VerificationResult":
        return cls(**data)


def _iter_hashable_files(task_dir: Path) -> List[Path]:
    files: List[Path] = []
    for rel in ("task.yaml", "verifier.py", "agent_runner.py", "prep_runner.py"):
        p = task_dir / rel
        if p.is_file():
            files.append(p)
    for sub in ("workspace", "reference"):
        d = task_dir / sub
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    files.append(p)
    return files


def compute_task_hash(task_dir: Path) -> str:
    """Compute a deterministic SHA-256 over the immutable task definition, verifier, and starter workspace."""
    h = hashlib.sha256()
    for p in _iter_hashable_files(task_dir):
        rel = p.relative_to(task_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def load_task_spec(task_dir: Path) -> TaskSpec:
    task_dir = Path(task_dir).resolve()
    yaml_path = task_dir / "task.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing task.yaml in {task_dir}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid task.yaml in {task_dir}")

    required = ("task_id", "title", "domain", "image", "timeout_s", "memory_gb", "cpus", "submission_artifacts")
    for k in required:
        if k not in raw:
            raise ValueError(f"Missing required key '{k}' in {yaml_path}")

    return TaskSpec(
        task_id=str(raw["task_id"]),
        title=str(raw["title"]),
        domain=str(raw["domain"]),
        image=str(raw["image"]),
        timeout_s=int(raw["timeout_s"]),
        memory_gb=float(raw["memory_gb"]),
        cpus=int(raw["cpus"]),
        submission_artifacts=[str(a) for a in raw["submission_artifacts"]],
        dev_command=str(raw.get("dev_command", "python3 dev_check.py")),
        mounts_nuclear_data=bool(raw.get("mounts_nuclear_data", False)),
        seed_range=[int(x) for x in raw.get("seed_range", [1000, 9999])],
        parameter_ranges=dict(raw.get("parameter_ranges", {})),
        prompt_template=str(raw.get("prompt_template", "")),
        oracle_min_score=float(raw.get("oracle_min_score", 0.95)),
        cheat_max_score=float(raw.get("cheat_max_score", 0.15)),
        task_dir=task_dir,
        task_hash=compute_task_hash(task_dir),
    )


def discover_tasks(repo_root: Path, task_ids: Optional[List[str]] = None) -> List[TaskSpec]:
    """Dynamically discover all tasks under `tasks/<task_id>/task.yaml` without hardcoded lists."""
    tasks_root = Path(repo_root).resolve() / "tasks"
    if not tasks_root.is_dir():
        return []
    specs: List[TaskSpec] = []
    for child in sorted(tasks_root.iterdir()):
        if child.is_dir() and (child / "task.yaml").is_file():
            spec = load_task_spec(child)
            if task_ids is None or "all" in task_ids or spec.task_id in task_ids:
                specs.append(spec)
    return specs


def stage_submission(source_dir: Path, artifacts: List[str], dest_dir: Path) -> List[str]:
    """Layer-1 anti-cheat extractor: copy ONLY declared submission artifacts into a clean directory.

    Any extra files (e.g., agent-claimed JSON results, precomputed tallies, hacked caches) are
    deliberately discarded. Returns list of missing artifacts.
    """
    source_dir = Path(source_dir).resolve()
    dest_dir = Path(dest_dir).resolve()
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    missing: List[str] = []
    for rel in artifacts:
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValueError(f"Unsafe artifact path: {rel}")
        raw_src = source_dir / rel_path
        if raw_src.is_symlink():
            raise ValueError(f"Symlink artifact rejected for security: {rel}")
        src = raw_src.resolve()
        if not src.is_relative_to(source_dir) or not src.is_file():
            missing.append(rel)
            continue
        dst = dest_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return missing


def submission_modified(starter_dir: Path, submission_dir: Path, artifacts: List[str]) -> bool:
    """Return True if at least one declared submission artifact differs byte-for-byte from starter."""
    for rel in artifacts:
        s_path = Path(starter_dir) / rel
        a_path = Path(submission_dir) / rel
        if not a_path.is_file():
            return True
        if not s_path.is_file():
            return True
        if s_path.read_bytes() != a_path.read_bytes():
            return True
    return False
