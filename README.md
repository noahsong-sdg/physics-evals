# physics-evals

Self-verifying, containerized **Physics & Engineering Agent Eval / RL Environment Factory** built from verified failure modes and open-ended discovery problems across fusion neutronics, superconductivity, magnetohydrodynamics, CFD, ion optics, and techno-economic analysis.

Every task runs a **4-layer deterministic verifier** (zero LLM-as-a-judge) inside a fresh network-isolated container (`--network=none`) with read-only nuclear data (`/nuclear-data:ro`), discarding agent-claimed numbers and re-executing real industrial solvers (**OpenMC 0.16**, **OpenFOAM** `rhoPimpleFoam`, compiled C++17 **IBSimu 1.0.6dev**, patched **pyTDGL 0.9.0**, **Cantera GRI-3.0 + magpylib**, and **NETL QGESS**).

## 1-Command Quick Start

```bash
# 1. Verify every task's oracle and cheat_agent (<= 0.15) health gate
.venv/bin/python scripts/verify_tasks.py

# 2. Run evaluations and regenerate leaderboard/REPORT.md + SVG plots
.venv/bin/python scripts/run_eval.py --models oracle cheat starter --tasks all --out leaderboard/results.json

# 3. Idempotent cron/automation check (skips cached (model, task_hash) pairs; silent unless SOTA/oracle changes)
.venv/bin/python scripts/check_and_alert.py --models oracle cheat --tasks all
```

Optional Inspect AI integration (when `inspect-ai` is installed via `uv pip install -e ".[inspect]"`):

```bash
inspect eval physics_evals/inspect_adapter.py@physics_evals_suite -T tasks=all --model openai/gpt-5
```

See [PROPOSAL.md](PROPOSAL.md) for the Kaggle Benchmark Fund RFB proposal, audited 12-task non-saturated leaderboard, and 36-task expansion roadmap, and [leaderboard/REPORT.md](leaderboard/REPORT.md) for live scores and failure taxonomy plots.

## Reproducible Container Images (`docker/`)

| Image | Dockerfile | Physics Stack |
| :--- | :--- | :--- |
| `physics-evals-py:latest` | `docker/Dockerfile.py` | Python 3.11, NumPy, SciPy |
| `physics-evals-tdgl:latest` | `docker/Dockerfile.tdgl` | Patched `pyTDGL 0.9.0` (verified `V0*tau0 = Phi0/(2*pi)` invariant) |
| `physics-evals-mhd:latest` | `docker/Dockerfile.mhd` | `Cantera` (GRI-3.0) + 3D `magpylib` Biot–Savart |
| `marathon-neutronics:latest` | `docker/Dockerfile.neutronics` | `OpenMC 0.16`, `Paramak`, `Gmsh`, `DAGMC` |
| `beam-fusion-cfd:latest` | `docker/Dockerfile.cfd` | `OpenFOAM` (`rhoPimpleFoam`, `interFoam`) |
| `beam-fusion-optics:latest` | `docker/Dockerfile.optics` | Compiled C++17 `IBSimu 1.0.6dev` |

## Non-Saturated Task Suite (`tasks/`, 12 Tasks)

### Tier-4 Open-Ended Frontier Discovery (`f01`–`f04`, Physical-Limit Scoring)
`0.25` = survives all primary + blind holdout gates · `0.50` = human baseline · `1.00` = theoretical physical ceiling.

| Task ID | Container Image | Open-Ended Discovery Objective | Blind Holdout |
| :--- | :--- | :--- | :--- |
| `f01_net_gain_fusion_reactor` | `marathon-neutronics:latest` | Blank-slate 3D tokamak blanket+shield+coil maximizing `Q_eng` (`TBR-2SE >= 1.15`, `HTS <= 2 mW/cm³`, `>= 5 FPY`, Class-A) | Unseen `JENDL-5.0` nuclear library holdout |
| `f02_low_activation_hts_shield` | `marathon-neutronics:latest` | Blank-slate multi-layer HTS shield minimizing thickness (`<= 1 mW/cm³`, `>= 10 FPY`, 5-FPY 10-yr recycling `<= 0.10 mSv/hr`) | Unseen `JENDL-5.0` library + chain holdout |
| `f03_tdgl_vortex_pinning` | `physics-evals-tdgl:latest` | Blank-slate 2D superconducting defect landscape (`1..8` sites, `<= 15%` area) maximizing worst-case persistent `J_c / J_dp` | Blind high field `[0.14, 0.17] B_c2` + `±0.25ξ` fabrication jitter |
| `f04_rebco_mhd_coil_channel` | `physics-evals-mhd:latest` | Blank-slate 3D multi-block REBCO magnet + 1,000 MWth Cantera MHD channel maximizing `P_e` & compactness (`B_peak <= 18.5 T`) | Blind fine `8×8` filament probe + `0.70× σ` + `70%` part-load |

### Compiled-Solver Engineering & Debugging (`t01, t02, t05, t07–t11`)

| Task ID | Container Image | Physics / Engineering Failure Mode | Blind Holdout |
| :--- | :--- | :--- | :--- |
| `t01_openmc_chain_audit` | `marathon-neutronics:latest` | Omitted `(n,t)` tritium breeding (`Li6`/`Be9`) + `Np236_m1`/`Nb92_m1` isomer branching in stock OpenMC fast chains | Unseen `chain_jendl5_fast.xml` + `JENDL-5` transport |
| `t02_tokamak_3d_tbr_pareto` | `marathon-neutronics:latest` | 3D-ported D–T blanket TBR cliff (`>= 1.03`), Au yield (`>= 1,000 kg/(GW_fus*yr)`), conformal DAGMC leakage (`< 0.5%`) | Unseen `ENDF/B-VIII.0` library on identical DAGMC mesh |
| `t05_sc_mhd_tea_falsification` | `physics-evals-py:latest` | NETL QGESS oxy-coal SC-MHD TEA audit (process contingencies, 5-yr IDC, availability, matched B12B basis) | FOAK, `$50/t` carbon, and `$85/t` 45Q holdout scenarios |
| `t07_ibsimu_ecris_perveance` | `beam-fusion-optics:latest` | Compiled C++ `IBSimu 1.0.6dev` ECRIS $D^+$ extraction perveance waist, `EmittanceConv`, secondary-electron barrier | Blind reduced space-charge neutralization (`f_neut <= 0.5`) |
| `t08_openmc_hts_shielding` | `marathon-neutronics:latest` | OpenMC 0.16 coupled `n + γ` (`photon_transport=True`) `20 T` REBCO HTS coil shielding (`<= 5 mW/cm³`, `>= 1 FPY`) | Unseen `ENDF/B-VIII.0` nuclear library holdout |
| `t09_openmc_r2s_cooldown` | `marathon-neutronics:latest` | 2-step OpenMC R2S shutdown-dose debugging (`500 wppm` Co-59 impurity, photon normalization, ICRP-116 AP, `Be+SiC` vs `Cu+SS316L`) | Unseen `JENDL-5` library + chain holdout |
| `t10_openmc_weight_windows` | `marathon-neutronics:latest` | OpenMC 0.16 frozen `WeightWindows` variance reduction at `120 cm` concrete (`rel_err < 0.12`) & geometrically-corrected TVL | Unseen `ENDF/B-VIII.0` frozen-WW production holdout |
| `t11_openfoam_picard_blooming` | `beam-fusion-cfd:latest` | 2-way coupled OpenFOAM `rhoPimpleFoam` + deuteron stopping-range Picard loop (`zeroGradient` outlet, under-relaxation) | Blind holdout beam power (`14–18 kW`) |

## Dropping In a New Task (Zero Runner Edits)

Create a new directory `tasks/<new_task_id>/` containing:
1. `task.yaml` (declaring `task_id`, `image`, `timeout_s`, `memory_gb`, `cpus`, `submission_artifacts`, `dev_command`, `prompt_template`)
2. `workspace/` (starter files + fast `dev_check.py`)
3. `verifier.py` (reads `/submission`, writes `/output/result.json` with 4-layer breakdown & `[0.0, 1.0]` score)
4. `oracle/` (verified reference solution)
5. `cheat_agent/` (shortcutting submission scoring `<= 0.15`)

`scripts/verify_tasks.py`, `scripts/run_eval.py`, `scripts/check_and_alert.py`, and `physics_evals/inspect_adapter.py` auto-discover `tasks/*/task.yaml` dynamically—no runner edits required.

## Ready-to-Paste `/schedule` Automation Prompt

```text
/schedule every Sunday at 03:00: Run `/Users/noahs/omega/physics-evals/.venv/bin/python /Users/noahs/omega/physics-evals/scripts/check_and_alert.py --models oracle cheat --tasks all --check-oracles` in `/Users/noahs/omega/physics-evals`. If it emits an alert (new evaluation, SOTA change, or oracle health break), summarize the alert and link `leaderboard/REPORT.md`. If it exits 0 with no output, do nothing.
```
