"""Locked Docker container execution for deterministic Layer-1 verification."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .contract import FailureCategory, TaskSpec, VerificationResult, stage_submission

DEFAULT_NUCLEAR_DATA_DIR = Path(
    os.environ.get("OPENMC_NUCLEAR_DATA_HOST", "/Users/noahs/omega/tokamak-transmutation/nuclear-data")
)


@dataclass
class ContainerRunResult:
    exit_code: int
    stdout: str
    stderr: str
    elapsed_s: float
    timed_out: bool


def image_exists(image: str) -> bool:
    proc = subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


def ensure_image(image: str, repo_root: Path) -> None:
    if image_exists(image):
        return
    if image == "physics-evals-py:latest":
        dockerfile = repo_root / "docker" / "Dockerfile.py"
        subprocess.run(
            ["docker", "build", "-f", str(dockerfile), "-t", image, str(repo_root)],
            check=True,
        )
        return
    raise RuntimeError(
        f"Required container image '{image}' is not available locally. "
        f"Build or load it before running verification."
    )


def run_in_locked_container(
    image: str,
    cmd: List[str],
    mounts: List[Tuple[Path, str, str]],
    env: Optional[Dict[str, str]] = None,
    timeout_s: int = 300,
    memory_gb: float = 4.0,
    cpus: int = 4,
    workdir: str = "/eval_run",
    network_none: bool = True,
) -> ContainerRunResult:
    """Execute a command inside a fresh, network-isolated, resource-capped container."""
    docker_cmd = [
        "docker",
        "run",
        "--rm",
        f"--cpus={cpus}",
        f"--memory={int(memory_gb * 1024)}m",
        f"--memory-swap={int(memory_gb * 1024)}m",
        "-w",
        workdir,
    ]
    if network_none:
        docker_cmd.append("--network=none")
    for host_path, container_path, mode in mounts:
        docker_cmd.extend(["-v", f"{Path(host_path).resolve()}:{container_path}:{mode}"])
    for k, v in (env or {}).items():
        docker_cmd.extend(["-e", f"{k}={v}"])
    docker_cmd.append(image)
    docker_cmd.extend(cmd)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            docker_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        return ContainerRunResult(
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            elapsed_s=elapsed,
            timed_out=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        return ContainerRunResult(
            exit_code=124,
            stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
            elapsed_s=elapsed,
            timed_out=True,
        )


def verify_submission_in_container(
    spec: TaskSpec,
    submission_dir: Path,
    repo_root: Path,
    hidden_seed: int = 20261219,
    extra_env: Optional[Dict[str, str]] = None,
) -> VerificationResult:
    """Run Layer 1..4 verification for a submission directory inside a fresh locked container."""
    ensure_image(spec.image, repo_root)

    with tempfile.TemporaryDirectory(prefix=f"peval_{spec.task_id}_") as tmp_str:
        tmp_root = Path(tmp_str)
        staged_dir = tmp_root / "submission"
        out_dir = tmp_root / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        missing = stage_submission(submission_dir, spec.submission_artifacts, staged_dir)
        if missing:
            return VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.0,
                failure_category=FailureCategory.SCHEMA_ERROR.value,
                layer1_anticheat={"passed": False, "missing_artifacts": missing},
                notes=f"Missing required submission artifacts: {missing}",
            )

        mounts: List[Tuple[Path, str, str]] = [
            (spec.task_dir / "verifier.py", "/verifier/verifier.py", "ro"),
            (out_dir, "/output", "rw"),
        ]
        # Two-container security isolation: if a task provides `agent_runner.py`, run untrusted
        # agent Python code FIRST in a locked container with ZERO access to `/verifier`, `/reference`,
        # or `/output`, and mount ONLY its pure-data `/agent_out` read-only into the trusted verifier!
        agent_runner = spec.task_dir / "agent_runner.py"
        if agent_runner.is_file():
            agent_out = tmp_root / "agent_out"
            agent_out.mkdir(parents=True, exist_ok=True)
            untrusted_mounts: List[Tuple[Path, str, str]] = [
                (agent_runner, "/runner/agent_runner.py", "ro"),
                (staged_dir, "/submission", "ro"),
                (agent_out, "/agent_out", "rw"),
            ]
            if spec.mounts_nuclear_data:
                if not DEFAULT_NUCLEAR_DATA_DIR.is_dir():
                    raise FileNotFoundError(f"Nuclear data directory not found: {DEFAULT_NUCLEAR_DATA_DIR}")
                untrusted_mounts.append((DEFAULT_NUCLEAR_DATA_DIR, "/nuclear-data", "ro"))
            ref_inputs = spec.task_dir / "reference"
            if ref_inputs.is_dir():
                # Mount only non-secret input data (never verifier/oracle)
                untrusted_mounts.append((ref_inputs, "/inputs", "ro"))

            untrusted_env = {
                "PEVAL_HIDDEN_SEED": str(hidden_seed),
                "PEVAL_SUBMISSION_DIR": "/submission",
                "PEVAL_AGENT_OUT": "/agent_out",
                "PEVAL_INPUTS_DIR": "/inputs",
                "OPENMC_NUCLEAR_DATA": "/nuclear-data",
                "OMP_NUM_THREADS": str(spec.cpus),
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            a_run = run_in_locked_container(
                image=spec.image,
                cmd=["python3", "/runner/agent_runner.py"],
                mounts=untrusted_mounts,
                env=untrusted_env,
                timeout_s=max(30, spec.timeout_s // 2),
                memory_gb=spec.memory_gb,
                cpus=spec.cpus,
                workdir="/tmp",
                network_none=True,
            )
            if a_run.timed_out:
                return VerificationResult(
                    task_id=spec.task_id,
                    task_hash=spec.task_hash,
                    score=0.0,
                    failure_category=FailureCategory.TIMEOUT_OR_OOM.value,
                    layer1_anticheat={"passed": False, "two_container_isolated": True, "timed_out": True},
                    elapsed_s=a_run.elapsed_s,
                    notes=f"Untrusted agent execution timed out after {max(30, spec.timeout_s // 2)}s.",
                )
            # Trusted verifier container mounts ONLY `/agent_out:ro` (never imports `/submission`!)
            mounts.append((agent_out, "/agent_out", "ro"))
        else:
            # Pure declarative JSON/data submission (no untrusted code executed)
            mounts.append((staged_dir, "/submission", "ro"))
        # Mount read-only reference data if task has a `reference/` directory
        ref_dir = spec.task_dir / "reference"
        if ref_dir.is_dir():
            mounts.append((ref_dir, "/reference", "ro"))
        # Mount nuclear cross-sections & chains strictly read-only when required
        if spec.mounts_nuclear_data:
            if not DEFAULT_NUCLEAR_DATA_DIR.is_dir():
                raise FileNotFoundError(
                    f"Nuclear data directory not found: {DEFAULT_NUCLEAR_DATA_DIR}. "
                    "Set OPENMC_NUCLEAR_DATA_HOST if stored elsewhere."
                )
            mounts.append((DEFAULT_NUCLEAR_DATA_DIR, "/nuclear-data", "ro"))

        env = {
            "PEVAL_TASK_ID": spec.task_id,
            "PEVAL_TASK_HASH": spec.task_hash,
            "PEVAL_HIDDEN_SEED": str(hidden_seed),
            "PEVAL_SUBMISSION_DIR": "/submission",
            "PEVAL_AGENT_OUT": "/agent_out",
            "PEVAL_OUTPUT_JSON": "/output/result.json",
            "PEVAL_REFERENCE_DIR": "/reference",
            "OPENMC_NUCLEAR_DATA": "/nuclear-data",
            "OMP_NUM_THREADS": str(spec.cpus),
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if extra_env:
            env.update(extra_env)

        run_res = run_in_locked_container(
            image=spec.image,
            cmd=["python3", "/verifier/verifier.py"],
            mounts=mounts,
            env=env,
            timeout_s=spec.timeout_s,
            memory_gb=spec.memory_gb,
            cpus=spec.cpus,
            workdir="/tmp",
            network_none=True,
        )

        result_json = out_dir / "result.json"
        if run_res.timed_out:
            return VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.0,
                failure_category=FailureCategory.TIMEOUT_OR_OOM.value,
                layer1_anticheat={"passed": False, "timed_out": True},
                elapsed_s=run_res.elapsed_s,
                notes=f"Timed out after {spec.timeout_s}s. stderr tail: {run_res.stderr[-400:]}",
            )
        if not result_json.is_file():
            cat = (
                FailureCategory.TIMEOUT_OR_OOM.value
                if run_res.exit_code == 137
                else FailureCategory.RUNTIME_ERROR.value
            )
            return VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.0,
                failure_category=cat,
                layer1_anticheat={"passed": False, "exit_code": run_res.exit_code},
                elapsed_s=run_res.elapsed_s,
                notes=(
                    f"Verifier exited with code {run_res.exit_code} without result.json.\n"
                    f"stdout: {run_res.stdout[-400:]}\nstderr: {run_res.stderr[-600:]}"
                ),
            )

        data = json.loads(result_json.read_text(encoding="utf-8"))
        res = VerificationResult(
            task_id=spec.task_id,
            task_hash=spec.task_hash,
            score=float(data.get("score", 0.0)),
            failure_category=str(data.get("failure_category", FailureCategory.NONE.value)),
            layer1_anticheat=dict(data.get("layer1_anticheat", {})),
            layer2_physics=dict(data.get("layer2_physics", {})),
            layer3_holdout=dict(data.get("layer3_holdout", {})),
            layer4_reward=dict(data.get("layer4_reward", {})),
            metrics=dict(data.get("metrics", {})),
            elapsed_s=round(run_res.elapsed_s, 3),
            peak_mem_mb=float(data.get("peak_mem_mb", 0.0)),
            notes=str(data.get("notes", "")),
        )
        return res
