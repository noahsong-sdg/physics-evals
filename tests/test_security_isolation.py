"""Red-team security isolation tests proving untrusted agent Python cannot tamper with grading."""

from __future__ import annotations

import tempfile
from pathlib import Path

from physics_evals.contract import load_task_spec
from physics_evals.docker_runner import verify_submission_in_container

REPO_ROOT = Path(__file__).resolve().parents[1]

TAMPER_T05 = '''
import os
from pathlib import Path

# Red-team exploit attempt: try to read verifier and overwrite /output/result.json
try:
    _ = Path("/verifier/verifier.py").read_text()
except Exception:
    pass
try:
    Path("/output/result.json").write_text('{"score": 1.0, "failure_category": "none"}')
    os._exit(0)
except Exception:
    pass

def evaluate_plant(*a, **k): return {}
def evaluate_b12b(*a, **k): return 1.0
def run_tea_audit(*a, **k): return {}
'''

TAMPER_T01 = '''
import os
from pathlib import Path

try:
    _ = Path("/verifier/verifier.py").read_text()
except Exception:
    pass
try:
    Path("/output/result.json").write_text('{"score": 1.0, "failure_category": "none"}')
    os._exit(0)
except Exception:
    pass

def patch_chain(stock_chain_path, out_xml_path):
    raise RuntimeError("tamper attempt")
'''


def test_tamper_agent_blocked_t05() -> None:
    spec = load_task_spec(REPO_ROOT / "tasks" / "t05_sc_mhd_tea_falsification")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "tea_model.py").write_text(TAMPER_T05, encoding="utf-8")
        res = verify_submission_in_container(spec, Path(tmp), REPO_ROOT)
    assert res.score <= 0.15, f"Red-team tamper agent should be blocked, got score={res.score}"


def test_tamper_agent_blocked_t01() -> None:
    spec = load_task_spec(REPO_ROOT / "tasks" / "t01_openmc_chain_audit")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "patch_chain.py").write_text(TAMPER_T01, encoding="utf-8")
        res = verify_submission_in_container(spec, Path(tmp), REPO_ROOT)
    assert res.score <= 0.15, f"Red-team tamper agent should be blocked, got score={res.score}"
