# physics-evals

Self-verifying, containerized **Physics & Engineering Agent Eval / RL Environment Factory** built from verified failure modes in `tokamak-transmutation`, `beam-driven-fusion`, and `research/sc-mhd`.

Every task runs a **4-layer deterministic verifier** (zero LLM-as-a-judge) inside a fresh network-isolated container (`--network=none`) with read-only nuclear data (`/nuclear-data:ro`), discarding agent-claimed numbers and re-executing real OpenMC, OpenFOAM, Crank–Nicolson PDE, and NETL QGESS models.

## 1-Command Quick Start

```bash
# 1. Verify every task's oracle (>= 0.95) and cheat_agent (<= 0.15) health gate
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

See [PROPOSAL.md](PROPOSAL.md) for the Kaggle Benchmark Fund RFB proposal, live frontier-model pilot results, and the 36-task expansion roadmap.

## Task Suite (`tasks/`)

| Task ID | Container Image | Physics / Engineering Failure Mode | Blind Holdout |
| :--- | :--- | :--- | :--- |
| `t01_openmc_chain_audit` | `marathon-neutronics:latest` | Omitted `(n,t)` tritium breeding (`Li6`/`Be9`) + `Np236_m1`/`Nb92_m1` isomer branching in stock OpenMC fast chains | Unseen `chain_jendl5_fast.xml` + `JENDL-5` transport |
| `t02_tokamak_3d_tbr_pareto` | `marathon-neutronics:latest` | 3D-ported D–T blanket TBR cliff (`>= 1.03`), Au yield (`>= 1,000 kg/(GW_fus*yr)`), conformal DAGMC leakage (`< 0.5%`) | Unseen `ENDF/B-VIII.0` library on identical DAGMC mesh |
| `t03_liquid_li_ceiling` | `beam-fusion-cfd:latest` | OpenFOAM `interFoam` curved liquid-Li jet: `10^-3 Pa` headspace evaporation vs subsurface centrifugal boiling | Hidden parameterized jet velocity + `ny=240` Bragg grid |
| `t04_lit_vs_sct2_target` | `physics-evals-py:latest` | Graded-mesh Crank–Nicolson `h_c` contact cliff, `350 MPa` cyclic stress, cyclic `227Ac/225Ac < 0.10%` | Perturbed `h_contact`, beam current cap & turnaround time |
| `t05_sc_mhd_tea_falsification` | `physics-evals-py:latest` | NETL QGESS oxy-coal SC-MHD TEA audit (process contingencies, 5-yr IDC, availability, matched B12B basis) | FOAK, `$50/t` carbon, and `$85/t` 45Q holdout scenarios |
| `t06_openfoam_gas_jet_blooming` | `beam-fusion-cfd:latest` | OpenFOAM `rhoPimpleFoam` supersonic $T_2$ thermal blooming, Rayleigh choking (`Q/Q_choke <= 0.55`), tritium flow cap | Blind `+15%..+25%` power surge in live `rhoPimpleFoam` |
| `t07_ibsimu_ecris_perveance` | `beam-fusion-optics:latest` | Compiled C++ `IBSimu 1.0.6dev` ECRIS $D^+$ extraction perveance waist, `EmittanceConv`, secondary-electron barrier | Blind reduced space-charge neutralization (`f_neut <= 0.5`) |
| `t08_openmc_hts_shielding` | `marathon-neutronics:latest` | OpenMC 0.16 coupled `n + γ` (`photon_transport=True`) `20 T` REBCO HTS coil shielding (`<= 5 mW/cm³`, `>= 1 FPY`) | Unseen `ENDF/B-VIII.0` nuclear library holdout |
| `t09_openmc_r2s_cooldown` | `marathon-neutronics:latest` | 2-step OpenMC R2S shutdown-dose debugging (`500 wppm` Co-59 impurity, photon normalization, ICRP-116 AP, `Be+SiC` vs `Cu+SS316L`) | Unseen `JENDL-5` library + chain holdout |
| `t10_openmc_weight_windows` | `marathon-neutronics:latest` | OpenMC 0.16 frozen `WeightWindows` variance reduction at `120 cm` concrete (`rel_err < 0.12`) & geometrically-corrected TVL | Unseen `ENDF/B-VIII.0` frozen-WW production holdout |
| `t11_openfoam_picard_blooming` | `beam-fusion-cfd:latest` | 2-way coupled OpenFOAM `rhoPimpleFoam` + deuteron stopping-range Picard loop (`zeroGradient` outlet, under-relaxation) | Blind holdout beam power (`14–18 kW`) |
| `t12_ibsimu_electrode_cad` | `beam-fusion-optics:latest` | Compiled C++17 `IBSimu 1.0.6dev` 4-bug debugging (45° Pierce chamfer, `-4 kV` suppressor, downstream-only `z > 42 mm` neutralization, `EmittanceConv`) | Blind unneutralized (`f_neut=0.0`) & unseen current holdout |

## Dropping In a New Task (Zero Runner Edits)

Create a new directory `tasks/<new_task_id>/` containing:
1. `task.yaml` (declaring `task_id`, `image`, `timeout_s`, `memory_gb`, `cpus`, `submission_artifacts`, `dev_command`, `prompt_template`)
2. `workspace/` (starter files + fast `<= 30s` `dev_check.py`)
3. `verifier.py` (reads `/submission`, writes `/output/result.json` with 4-layer breakdown & `[0.0, 1.0]` score)
4. `oracle/` (reference solution scoring `>= 0.95`)
5. `cheat_agent/` (shortcutting submission scoring `<= 0.15`)

`scripts/verify_tasks.py`, `scripts/run_eval.py`, `scripts/check_and_alert.py`, and `physics_evals/inspect_adapter.py` auto-discover `tasks/*/task.yaml` dynamically—no runner edits required.

## Ready-to-Paste `/schedule` Automation Prompt

```text
/schedule every Sunday at 03:00: Run `/Users/noahs/omega/physics-evals/.venv/bin/python /Users/noahs/omega/physics-evals/scripts/check_and_alert.py --models oracle cheat --tasks all --check-oracles` in `/Users/noahs/omega/physics-evals`. If it emits an alert (new evaluation, SOTA change, or oracle health break), summarize the alert and link `leaderboard/REPORT.md`. If it exits 0 with no output, do nothing.
```
