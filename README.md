# physics-evals

Self-verifying, containerized **Physics & Engineering Agent Eval / RL Environment Factory** built from verified failure modes and open-ended discovery problems across fusion neutronics, superconductivity, magnetohydrodynamics, CFD, ion & EUV optics, materials co-design, and techno-economic analysis.

Every task runs a **4-layer deterministic verifier** (zero LLM-as-a-judge) inside a fresh network-isolated, capability-dropped container (`--network=none --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=256`) with read-only nuclear data (`/nuclear-data:ro`), discarding agent-claimed numbers and re-executing real industrial solvers (**OpenMC 0.16**, **OpenFOAM** `rhoPimpleFoam`, compiled C++17 **IBSimu 1.0.6dev**, patched **pyTDGL 0.9.0**, **Cantera GRI-3.0 + magpylib**, axisymmetric Q2 thermo-elastic FE, and **NETL QGESS**).

## 1-Command Quick Start

```bash
# 1. Verify every task's oracle_min_score and cheat_max_score health gate
.venv/bin/python scripts/verify_tasks.py

# 2. Run security, anti-exploit, and zero-network Gemini runner unit tests
.venv/bin/pytest tests/ -v

# 3. Run evaluations and regenerate leaderboard/REPORT.md + SVG plots
.venv/bin/python scripts/run_eval.py --models oracle cheat starter --tasks all --out leaderboard/results.json

# 4. Run native Google Gemini evaluation (single-turn OR multi-turn agentic tool loop; requires `uv pip install -e ".[gemini]"`)
GEMINI_API_KEY=... .venv/bin/python scripts/run_eval.py \
  --models gemini:gemini-2.5-pro --gemini-mode agentic --gemini-max-turns 12 \
  --tasks f05_v4cr4ti_coating_codesign --gemini-max-rpm 10

# 5. Export all 16 tasks into Harbor v1 / Kaggle Benchmarks bundles
.venv/bin/python scripts/export_harbor.py --tasks all --out /tmp/physics_evals_harbor

# 6. Idempotent cron/automation check (skips cached (model, task_hash) pairs; silent unless SOTA/oracle/cheat changes)
.venv/bin/python scripts/check_and_alert.py --models oracle cheat --tasks all
```

Optional Inspect AI integration (when `inspect-ai` is installed via `uv pip install -e ".[inspect]"`):

```bash
inspect eval physics_evals/inspect_adapter.py@physics_evals_suite -T tasks=all --model google/gemini-2.5-pro
```

See [PROPOSAL.md](PROPOSAL.md) for the Kaggle Benchmark Fund RFB proposal, audited 16-task parity-verified leaderboard, and 36-task expansion roadmap, and [leaderboard/REPORT.md](leaderboard/REPORT.md) for live scores (`16/16` `codex:gpt-6.3-astra` `0.786`, `oracle` `0.761`, `claude:sonnet` `0.537`, `starter` `0.117`, `cheat` `0.111`; Tier-4 `f01–f08`: `0.620` / `0.532` / `0.327`; `32/32` verified traces, 0 stale hashes).

## Reproducible Container Images (`docker/`)

| Image | Dockerfile | Physics Stack |
| :--- | :--- | :--- |
| `physics-evals-py:latest` | `docker/Dockerfile.py` | Python 3.11, NumPy, SciPy, PyYAML |
| `physics-evals-tdgl:latest` | `docker/Dockerfile.tdgl` | Patched `pyTDGL 0.9.0` (verified `V0*tau0 = Phi0/(2*pi)` invariant) |
| `physics-evals-mhd:latest` | `docker/Dockerfile.mhd` | `Cantera` (GRI-3.0) + 3D `magpylib` Biot–Savart |
| `marathon-neutronics:latest` | `docker/Dockerfile.neutronics` | `OpenMC 0.16`, `Paramak`, `Gmsh`, `DAGMC` |
| `beam-fusion-cfd:latest` | `docker/Dockerfile.cfd` | `OpenFOAM` (`rhoPimpleFoam`, `interFoam`) |
| `beam-fusion-optics:latest` | `docker/Dockerfile.optics` | Compiled C++17 `IBSimu 1.0.6dev` |

## Public Dev Task Suite (`tasks/`, 16 Non-Saturated Tasks)

### Tier-4 Open-Ended Frontier Discovery (`f01`–`f08`, Physical-Limit Scoring)
`0.25` = survives all primary + blind holdout gates · `0.49–0.58` = audited human baseline · `1.00` = theoretical physical ceiling.

| Task ID | Container Image | Open-Ended Discovery Objective | Blind Holdout |
| :--- | :--- | :--- | :--- |
| `f01_net_gain_fusion_reactor` | `marathon-neutronics:latest` | Blank-slate 3D tokamak blanket+shield+coil maximizing `Q_eng` (`TBR-2SE >= 1.15`, `HTS <= 2 mW/cm³`, `>= 5 FPY`, Class-A) | Unseen `JENDL-5.0` nuclear library holdout |
| `f02_low_activation_hts_shield` | `marathon-neutronics:latest` | Blank-slate multi-layer HTS shield minimizing thickness (`<= 1 mW/cm³`, `>= 10 FPY`, all-layer 5-FPY 10-yr recycling `<= 0.10 mSv/hr`) | Unseen `JENDL-5.0` library + chain holdout |
| `f03_tdgl_vortex_pinning` | `physics-evals-tdgl:latest` | Blank-slate 2D superconducting defect landscape (`1..8` sites, `<= 15%` area, `< 0.005 V0` persistent voltage) maximizing worst-case `J_c / J_dp` | Blind high field `[0.14, 0.18] B_c2` + `±0.25ξ` fabrication jitter |
| `f04_rebco_mhd_coil_channel` | `physics-evals-mhd:latest` | Blank-slate 3D multi-block REBCO magnet + 1,000 MWth Cantera MHD channel maximizing `P_e` & compactness (symmetric exact-wall `B_peak <= 18.5 T`) | Blind symmetric exact-wall `8×8` filament probe + `0.70× σ` + `70%` part-load |
| `f05_v4cr4ti_coating_codesign` | `physics-evals-py:latest` | Liquid-Li insulator × tritium barrier ceramic coating on V-4Cr-4Ti (Ellingham `Al2O3` kill, RIC + wet-crack `c_w <= 1e-3`, wall stress `<= 122 MPa`, M1 RPBE `PRF >= 100`, Hutchinson–Suo fracture) | Blind `550 °C` / `G_dot` RIC / `±30%` O-drift / `2×` crack / `373 K` cool-down |
| `f06_smes_rebco_quench_virial` | `physics-evals-py:latest` | 20 K REBCO SMES solenoid minimizing 20-yr PV & stray field under elliptic-integral EM (`tapes_per_turn`), V10 local-hotspot quench + detector CapEx (`<= 150 K`), and `10^9`-cycle fatigue virial (`<= 12.5 kJ/kg`) | Blind `1.5×` quench delay, `-20% I_c` derating, `0.5 s` sag ride-through |
| `f07_euv_fel_optics_fab_parity` | `physics-evals-py:latest` | Modular 13.5 nm SRF-ERL EUV-FEL switchyard & axisymmetric Q2 FE thermo-elastic mirrors (`Strehl >= 0.80`, footprint `<= min(0.35, 1.5*R)`, BBU `>= 2.0`, correlated hub SPOF 15-yr TCO) | Blind `N_fab`, High-NA power surge, `1.35×` Cryo-Si CTE drift, downtime & `Nb3Sn` premium |
| `f08_avlis_psp_isotope_separation` | `physics-evals-py:latest` | Non-volatile lanthanide/metal `AVLIS_QLADDER` vs `PSP_ICRH` co-design under 8,192-draw Sobol QMC, Zeeman/`R^30`/centrifuge traps, `$M/kW` laser CapEx, 7 `sc-mhd §6` invariants, and `<= 10%` claim honesty | Blind post-shortage incumbent cut, physics stress, FOAK WACC & `2 kg/yr` demand cap |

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
