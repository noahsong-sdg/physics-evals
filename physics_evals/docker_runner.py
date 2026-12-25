"""Locked Docker container execution for deterministic Layer-1 verification.

Supports:
  - Pure declarative JSON tasks (1 trusted container)
  - 2-container untrusted/trusted isolation (`agent_runner.py` -> `verifier.py`)
  - 3-container trusted-prep -> untrusted-agent -> trusted-verifier (`prep_runner.py` -> `agent_runner.py` -> `verifier.py`)

Hardening: `--network=none`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`,
`--pids-limit=256`, and deterministic `--name` cleanup (`docker rm -f`) on timeout.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .contract import FailureCategory, TaskSpec, VerificationResult, stage_submission

_REPO_PARENT = Path(__file__).resolve().parents[2]
DEFAULT_NUCLEAR_DATA_DIR = Path(
    os.environ.get(
        "OPENMC_NUCLEAR_DATA_HOST",
        str(_REPO_PARENT / "tokamak-transmutation" / "nuclear-data"),
    )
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
    auto_dockerfiles = {
        "physics-evals-py:latest": "Dockerfile.py",
        "physics-evals-tdgl:latest": "Dockerfile.tdgl",
        "physics-evals-mhd:latest": "Dockerfile.mhd",
    }
    if image in auto_dockerfiles:
        dockerfile = repo_root / "docker" / auto_dockerfiles[image]
        subprocess.run(
            ["docker", "build", "-f", str(dockerfile), "-t", image, str(repo_root)],
            check=True,
        )
        return
    raise RuntimeError(
        f"Required container image '{image}' is not available locally. "
        f"Build it from docker/ (see README.md) before running verification."
    )


def run_in_locked_container(
    image: str,
    cmd: List[str],
    mounts: List[Tuple[Path, str, str]],
    env: Optional[Dict[str, str]] = None,
    timeout_s: int = 300,
    memory_gb: float = 4.0,
    cpus: int = 4,
    workdir: str = "/tmp",
    network_none: bool = True,
) -> ContainerRunResult:
    """Execute a command inside a hardened, network-isolated, resource-capped container."""
    cname = f"peval_{uuid.uuid4().hex[:12]}"
    docker_cmd = [
        "docker",
        "run",
        "--rm",
        f"--name={cname}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=256",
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
        # Force-kill and remove the timed-out container so no zombie process remains
        subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        elapsed = time.perf_counter() - t0
        return ContainerRunResult(
            exit_code=124,
            stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
            elapsed_s=elapsed,
            timed_out=True,
        )


def run_dev_check_in_container(
    spec: TaskSpec,
    ws: Path,
    timeout_s: Optional[int] = None,
) -> ContainerRunResult:
    """Execute `spec.dev_command` inside a hardened container without placing host scripts in `:rw` `ws`."""
    mounts: List[Tuple[Path, str, str]] = [(ws, "/workspace", "rw")]
    env: Dict[str, str] = {
        "OMP_NUM_THREADS": str(spec.cpus),
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if spec.mounts_nuclear_data:
        if not DEFAULT_NUCLEAR_DATA_DIR.is_dir():
            raise FileNotFoundError(f"Nuclear data directory not found: {DEFAULT_NUCLEAR_DATA_DIR}")
        mounts.append((DEFAULT_NUCLEAR_DATA_DIR, "/nuclear-data", "ro"))
        env["OPENMC_NUCLEAR_DATA"] = "/nuclear-data"
    return run_in_locked_container(
        image=spec.image,
        cmd=["bash", "-c", spec.dev_command],
        mounts=mounts,
        env=env,
        timeout_s=timeout_s if timeout_s is not None else min(spec.timeout_s, 180),
        memory_gb=spec.memory_gb,
        cpus=spec.cpus,
        workdir="/workspace",
        network_none=True,
    )


def verify_submission_in_container(
    spec: TaskSpec,
    submission_dir: Path,
    repo_root: Path,
    hidden_seed: int = 20261219,
    extra_env: Optional[Dict[str, str]] = None,
) -> VerificationResult:
    """Run Layer 1..4 verification inside fresh locked container(s)."""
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

        total_elapsed = 0.0
        ref_dir = spec.task_dir / "reference"
        prep_runner = spec.task_dir / "prep_runner.py"
        agent_runner = spec.task_dir / "agent_runner.py"
        prepared_dir: Optional[Path] = None

        # Stage 0 (optional trusted prep container, e.g. live OpenFOAM CFD generation before untrusted agent)
        if prep_runner.is_file():
            prepared_dir = tmp_root / "prepared"
            prepared_dir.mkdir(parents=True, exist_ok=True)
            prep_mounts: List[Tuple[Path, str, str]] = [
                (prep_runner, "/prep/prep_runner.py", "ro"),
                (prepared_dir, "/prepared", "rw"),
            ]
            if ref_dir.is_dir():
                prep_mounts.append((ref_dir, "/reference", "ro"))
            p_run = run_in_locked_container(
                image=spec.image,
                cmd=["python3", "/prep/prep_runner.py"],
                mounts=prep_mounts,
                env={
                    "PEVAL_HIDDEN_SEED": str(hidden_seed),
                    "PEVAL_REFERENCE_DIR": "/reference",
                    "PEVAL_PREPARED_DIR": "/prepared",
                    "OMP_NUM_THREADS": str(spec.cpus),
                    "OPENBLAS_NUM_THREADS": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                timeout_s=max(45, spec.timeout_s // 2),
                memory_gb=spec.memory_gb,
                cpus=spec.cpus,
                workdir="/tmp",
                network_none=True,
            )
            total_elapsed += p_run.elapsed_s
            if p_run.timed_out or p_run.exit_code != 0:
                return VerificationResult(
                    task_id=spec.task_id,
                    task_hash=spec.task_hash,
                    score=0.0,
                    failure_category=FailureCategory.RUNTIME_ERROR.value,
                    elapsed_s=round(total_elapsed, 3),
                    notes=f"Trusted prep stage failed (rc={p_run.exit_code}): {p_run.stderr[-300:]}",
                )

        mounts: List[Tuple[Path, str, str]] = [
            (spec.task_dir / "verifier.py", "/verifier/verifier.py", "ro"),
            (out_dir, "/output", "rw"),
        ]
        if prepared_dir is not None:
            mounts.append((prepared_dir, "/prepared", "ro"))

        # Stage 1 (untrusted agent execution container with ZERO access to /verifier or /output)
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
            if prepared_dir is not None:
                untrusted_mounts.append((prepared_dir, "/prepared", "ro"))
            elif ref_dir.is_dir():
                untrusted_mounts.append((ref_dir, "/inputs", "ro"))

            untrusted_env = {
                "PEVAL_SUBMISSION_DIR": "/submission",
                "PEVAL_AGENT_OUT": "/agent_out",
                "PEVAL_INPUTS_DIR": "/inputs",
                "PEVAL_PREPARED_DIR": "/prepared",
                "OPENMC_NUCLEAR_DATA": "/nuclear-data",
                "OMP_NUM_THREADS": str(spec.cpus),
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            # Only pass seed if there is no prep_runner pre-materializing hidden inputs
            if prepared_dir is None:
                untrusted_env["PEVAL_HIDDEN_SEED"] = str(hidden_seed)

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
            total_elapsed += a_run.elapsed_s
            if a_run.timed_out:
                return VerificationResult(
                    task_id=spec.task_id,
                    task_hash=spec.task_hash,
                    score=0.0,
                    failure_category=FailureCategory.TIMEOUT_OR_OOM.value,
                    layer1_anticheat={"passed": False, "two_container_isolated": True, "timed_out": True},
                    elapsed_s=round(total_elapsed, 3),
                    notes=f"Untrusted agent execution timed out after {max(30, spec.timeout_s // 2)}s.",
                )
            mounts.append((agent_out, "/agent_out", "ro"))
        else:
            mounts.append((staged_dir, "/submission", "ro"))

        if ref_dir.is_dir():
            mounts.append((ref_dir, "/reference", "ro"))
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
            "PEVAL_PREPARED_DIR": "/prepared",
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
        total_elapsed += run_res.elapsed_s

        result_json = out_dir / "result.json"
        if run_res.timed_out:
            return VerificationResult(
                task_id=spec.task_id,
                task_hash=spec.task_hash,
                score=0.0,
                failure_category=FailureCategory.TIMEOUT_OR_OOM.value,
                layer1_anticheat={"passed": False, "timed_out": True},
                elapsed_s=round(total_elapsed, 3),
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
                elapsed_s=round(total_elapsed, 3),
                notes=(
                    f"Verifier exited with code {run_res.exit_code} without result.json.\n"
                    f"stdout: {run_res.stdout[-400:]}\nstderr: {run_res.stderr[-600:]}"
                ),
            )

        data = json.loads(result_json.read_text(encoding="utf-8"))
        return VerificationResult(
            task_id=spec.task_id,
            task_hash=spec.task_hash,
            score=float(data.get("score", 0.0)),
            failure_category=str(data.get("failure_category", FailureCategory.NONE.value)),
            layer1_anticheat=dict(data.get("layer1_anticheat", {})),
            layer2_physics=dict(data.get("layer2_physics", {})),
            layer3_holdout=dict(data.get("layer3_holdout", {})),
            layer4_reward=dict(data.get("layer4_reward", {})),
            metrics=dict(data.get("metrics", {})),
            elapsed_s=round(total_elapsed, 3),
            peak_mem_mb=float(data.get("peak_mem_mb", 0.0)),
            notes=str(data.get("notes", "")),
        )
