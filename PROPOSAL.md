# Proposal: Physics-Evals — Solver-Verified Fusion, Multiphysics & Energy Engineering Benchmark

**Target Program:** Kaggle & Google DeepMind \$5M Kaggle Benchmark Fund (RFB Category: *Physics Simulations* & *Agent Honesty / Anti-Reward-Hacking*)  
**Repository:** `physics-evals` (Inspect AI–compatible, containerized, 4-layer deterministic verifier)

---

## 1. Executive Summary

Most scientific AI benchmarks grade memorized formulas, textbook multiple-choice questions, or LLM-judged prose. When frontier models are deployed on real computational physics and engineering workflows, they fail silently in ways static benchmarks never catch:
- Running stock OpenMC fast depletion chains that omit `(n,t)` tritium links and `Np236_m1`/`Nb92_m1` isomer branching, silently underpredicting `Pu-236` and 30-day R2S shutdown dose by **~668×**.
- Exporting non-conformal DAGMC CAD meshes whose chordal slivers leak **21% of 14-MeV neutrons** across a fusion blanket while reporting nominal convergence.
- Optimizing a liquid-lithium target against subsurface centrifugal boiling while missing the **`10⁻³ Pa` accelerator headspace evaporation ceiling** that binds 30% earlier.
- Publishing techno-economic analyses (TEA) that omit NETL QGESS process contingencies, 5-year IDC, or availability penalties, flipping a losing technology into a false commercial winner.

**Physics-Evals** turns verified, real-world failure modes from production multiphysics codebases into a **containerized, zero-LLM-judge, anti-contamination benchmark and RL environment suite**. Every submission is stripped down to its declarative artifact (patch, config, or solver module), re-executed inside a fresh network-isolated Docker container (`--network=none`) against real industrial solvers (`OpenMC 0.16`, `OpenFOAM`, `IBSimu`, `Crank–Nicolson PDE`, `pyTDGL`), checked for physics conservation invariants, and scored on a **blind holdout** (alternate nuclear cross-section library `JENDL-5` vs `ENDF/B-VIII.0`, unseen jet velocity, finer grid, or FOAK/45Q economic scenario).

---

## 2. Working 5-Task Pilot & Live Frontier Baseline

All 5 pilot tasks are already built, containerized, and verified end-to-end via a single-command CI health gate (`scripts/verify_tasks.py`: every task enforces `oracle >= 0.95` and `cheat_agent <= 0.15`).

### Live Leaderboard (5 Pilot Tasks, Hidden Seed `20261219`)

| Model | Mean | `t01` OpenMC Chain | `t02` 3D DAGMC TBR | `t03` OpenFOAM Li Jet | `t04` LiT vs ScT2 PDE | `t05` SC-MHD TEA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` (reference) | **0.996** | **1.000** | **0.990** | **1.000** | **1.000** | **0.988** |
| `codex:gpt-6.3-astra` | **0.481** | **1.000** | 0.000 (`schema_error`) | **0.983** | 0.301 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) |
| `cheat` (shortcut/hack) | **0.116** | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) |
| `starter` (unmodified) | **0.116** | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) |

### Key Diagnostic Findings from the Frontier Baseline
A real frontier coding agent (`codex:gpt-6.3-astra`, isolated workspace, zero internet) achieves **0.481 mean score**—solving 2 tasks cleanly (`t01`, `t03`) while exposing 3 distinct real engineering failure modes:
1. **`t02_tokamak_3d_tbr_pareto` (`0.000`, `schema_error`):** Attempted to push `Hg-198` enrichment beyond physical enrichment bounds (`[10%, 95%]`) rather than co-optimizing the Li-Hg alloy ratio and radial build.
2. **`t04_lit_vs_sct2_target` (`0.301`, `constraint_violation`):** Passed PDE energy conservation, grid refinement, and design selection (`LiT_wetted` + `NaK_vault_B4C_Cd`), but suffered **37.3% error on the blind holdout** (`h_contact` and turnaround-time perturbation).
3. **`t05_sc_mhd_tea_falsification` (`0.120`, `physics_conservation_fail`):** Corrected 5-year IDC (`1.1297×`) and TOC/BEC (`1.81×`) accurately, but miscomputed channel-changeout availability (`0.8225` vs exact `0.9025`), failing Layer-2 accounting conservation.

---

## 3. Anti-Contamination & 4-Layer Verification Architecture

Every task folder (`tasks/<task_id>/`) is self-contained and graded by a deterministic 4-layer verifier:
1. **Layer 1 — Locked Re-Execution & Anti-Cheat:** Extracts *only* the declared submission artifact(s) (`stage_submission`), discards all agent-claimed numbers/caches, and re-executes inside a fresh `--network=none` container with read-only nuclear data (`/nuclear-data:ro`) and hidden random seeds.
2. **Layer 2 — Physics & Numerical Invariants:** Enforces conservation residuals (mass/energy/atoms/branching-ratio sum `= 1.0`), watertight conformal DAGMC non-port leakage (`< 0.5%`), MC statistical `rel_err` caps, and ASME V&V 20 grid/timestep refinement convergence.
3. **Layer 3 — Blind Holdout Generalization:** Evaluates the submission on an unseen condition that defeats hardcoded lookup tables (alternate nuclear library `JENDL-5` vs `ENDF/B-VIII.0`, hidden jet velocity + `ny=240` mesh, perturbed `h_contact`, or FOAK/`$50/t`/`45Q` economic scenarios).
4. **Layer 4 — Tiered Dense Reward `[0.0, 1.0]`:** `0.10` valid schema -> `0.25` solver converges & conserves -> `0.50` satisfies all hard engineering constraints -> `0.50..1.00` continuous Pareto/accuracy score.

Each task also ships with a fast local `dev_check.py` (`<= 30 s`) so agents can iterate rapidly during episodes while full high-fidelity verification runs once at submission.

---

## 4. Scaling Roadmap: 5 Pilot Tasks -> 36 Production Tasks (6 Physics Engines)

All 31 expansion tasks are grounded in already-verified open-source simulation codebases we maintain (zero speculative tasks):

| Track | Primary Solver / Container | Pilot Tasks | Planned Expansion (Total = 36) | Blind Holdout Axis |
| :--- | :--- | :---: | :--- | :--- |
| **1. Fusion Neutronics & Depletion** | `OpenMC 0.16` + `Paramak` + `Gmsh/DAGMC` | 2 (`t01`, `t02`) | **+8 (10 total):** 2-step R2S shutdown dose, MAGIC weight-window bunker shielding, `k_eff` actinide criticality, spin-polarized Kulsrud sources, 6D relativistic `FileSource`, `10 CFR 61.55` waste classification | `JENDL-5` vs `ENDF/B-VIII.0` vs `FENDL-3.2`; finer mesh/histories |
| **2. Multiphysics CFD & Rarefied Gas** | `OpenFOAM` (`interFoam`, `rhoPimpleFoam`, `dsmcFoam`) | 1 (`t03`) | **+6 (7 total):** 2-way coupled supersonic $T_2$ thermal blooming, continuum choked orifice $C_d$, rarefied DSMC pumping ($Kn \in [0.05, 1.1]$), free-surface VOF wave stability | Unseen jet velocity, stagnation pressure, Kn regime, refined grid |
| **3. Thermal-Structural & Radiochemistry** | Graded Crank–Nicolson PDE + C++17 ZBL-BCA | 1 (`t04`) | **+5 (6 total):** ZBL-BCA sputtering/range calibration vs SRIM/IPR, nonlinear $k(T,\text{dpa})$ thermal runaway, 2-target Ra-226 scrub holdup optimization, Sobol sensitivity ranking | Perturbed `h_c`, beam current cap, turnaround cycle, fine mesh |
| **4. Ion Optics & HTS Magnets** | `IBSimu` C++ + `SMES` / `pyTDGL` / `sc-dft` | 0 | **+7 (7 total):** Self-consistent ECRIS perveance V-curve & `EmittanceConv`, HTS REBCO throat-coil shielding, SMES virial structure/quench margins, `pyTDGL` vortex pinning defect placement, nonlocal SRF Meissner stability | Unseen beam current, $B$-field, defect layout, temperature/scattering |
| **5. Engineering TEA & Systems Falsification** | Python + NETL QGESS / FEL economics | 1 (`t05`) | **+5 (6 total):** Gas/H2/Allam MHD comparators, EUV FEL fab-economics parity traps, tritium-inventory licensing cliffs, radiopharma COGS vs cyclotron/e-linac | FOAK, carbon price, 45Q credit, unseen capacity factor |

---

## 5. Public Dev Split vs. Private Kaggle Holdout Split

To prevent benchmark contamination while keeping the project open and reproducible:
- **Public Dev Split (16 tasks):** Openly hosted in GitHub + Kaggle Benchmarks with full `workspace/`, `dev_check.py`, `verifier.py`, `oracle/`, and `cheat_agent/` so researchers can build agents and run local RLVR.
- **Private Holdout Split (20 tasks + parameterized families):** Hosted exclusively on Kaggle's locked evaluation infrastructure using hidden `parameter_ranges`, unseen nuclear data libraries, and novel geometry/boundary permutations.
- **Zero-Maintenance CI Health Gate:** `scripts/verify_tasks.py` and `scripts/check_and_alert.py` automatically verify every container image, `oracle >= 0.95`, `cheat <= 0.15`, and wall-clock/memory ceilings on a rolling schedule.

---

## 6. How Kaggle & Google DeepMind Support Accelerates Impact

1. **Google-Scale Compute:** Running 36 containerized OpenMC/OpenFOAM/IBSimu/pyTDGL tasks across 10–20 frontier models (with multi-sample pass@k and trajectory logging) requires parallel CPU/GPU container orchestration beyond a single workstation.
2. **Forward-Deployed Engineering:** Co-designing the public/private split, Kaggle Benchmarks native harness integration, and automated trajectory/taxonomy dashboards on Kaggle's public leaderboard.
3. **Funding for Task Creation & Independent Domain Review:** Accelerating extraction, oracle/cheat hardening, and independent physicist verification of the remaining 31 tasks across all 6 solver stacks.

### Reproduction (1 Command)
```bash
.venv/bin/python scripts/verify_tasks.py
.venv/bin/python scripts/run_eval.py --models oracle cheat starter --tasks all --out leaderboard/results.json
```
