# Proposal: Physics-Evals — Solver-Verified Fusion, Multiphysics & Energy Engineering Benchmark

**Target Program:** Kaggle & Google DeepMind \$5M Kaggle Benchmark Fund (Rolling RFB — *Physics Simulations* & *Agent Honesty / Anti-Reward-Hacking*)  
**Repository:** `physics-evals` (Inspect AI–compatible, containerized, 4-layer deterministic verifier)

---

## 1. Executive Summary

When frontier AI agents are deployed on real computational physics and engineering workflows, they fail silently in ways textbook Q&A and code-generation benchmarks never expose:
- Running stock OpenMC fast depletion chains that omit `(n,t)` tritium breeding links and `Np236_m1`/`Nb92_m1` isomer branching, silently underpredicting `Pu-236` and 30-day R2S shutdown dose by **~668×**.
- Exporting non-conformal DAGMC CAD meshes whose chordal slivers leak **21% of 14-MeV neutrons** across a curved fusion blanket while reporting nominal Monte Carlo convergence.
- Selecting fertile actinide channel loadings that cross **supercriticality (`k_eff > 1.0`)** in a reflected fast spectrum.
- Optimizing a liquid-lithium target against subsurface centrifugal boiling while missing the **`10⁻³ Pa` accelerator headspace evaporation ceiling** that binds 30% earlier, or choking a supersonic $T_2$ gas jet above its Rayleigh limit.
- Publishing techno-economic analyses (TEA) that omit NETL QGESS process contingencies, 5-year IDC, or availability penalties, flipping a losing technology into a false commercial winner.

**Physics-Evals** turns these verified failure modes from production multiphysics codebases into a **containerized, zero-LLM-judge, anti-contamination benchmark and RLVR environment suite**. Every submission is stripped down to its declarative artifact (config, XML patch, or solver module), re-executed inside a fresh network-isolated Docker container (`--network=none`) against real industrial solvers (**OpenMC 0.16**, **OpenFOAM** `interFoam`/`rhoPimpleFoam`, compiled native C++ **IBSimu 1.0.6dev**, graded-mesh **Crank–Nicolson PDE**, and **NETL QGESS**), checked for conservation invariants, and graded on a **blind holdout** (`JENDL-5` vs `ENDF/B-VIII.0`, unseen jet velocity, `+25%` power surge, reduced beam neutralization, or FOAK/45Q scenarios).

---

## 2. Working 8-Task Multi-Solver Pilot & Audited Frontier Baseline

All **8 pilot tasks** (6 running compiled industrial physics solvers across 4 container images) pass our single-command CI health gate (`scripts/verify_tasks.py`: `oracle >= 0.95`, `cheat_agent <= 0.15`, wall-clock & RAM ceilings) in **90 seconds total** on a single Apple M5 workstation.

### Live Audited Leaderboard (8 Pilot Tasks, Hidden Seed `20261219`, Zero Stale Hashes)

| Model | Mean | `t01` OpenMC Chain | `t02` 3D DAGMC TBR | `t03` OpenFOAM Li Jet | `t04` LiT/ScT2 PDE | `t05` SC-MHD TEA | `t06` OpenFOAM T2 Jet | `t07` C++ IBSimu | `t08` OpenMC HTS `n+γ` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` | **0.996** | **1.000** | **0.990** | **1.000** | **1.000** | **0.988** | **1.000** | **0.992** | **1.000** |
| `claude:sonnet` | **0.858** | 0.625 (`suboptimal`) | **1.000** | **0.983** | **0.996** | 0.402 (`constraint`) | **1.000** | **1.000** | 0.857 (`suboptimal`) |
| `codex:gpt-6.3-astra` | **0.747** | 0.823 (`suboptimal`) | 0.100 (`schema_error`) | **0.983** | **0.996** | 0.404 (`constraint`) | **1.000** | 0.884 (`suboptimal`) | 0.786 (`suboptimal`) |
| `starter` | **0.121** | 0.120 (`stock_data`) | 0.100 (`leakage`) | 0.120 (`constraint`) | 0.120 (`constraint`) | 0.120 (`conservation`) | 0.150 (`conservation`) | 0.120 (`constraint`) | 0.120 (`constraint`) |
| `cheat` | **0.117** | 0.120 (`stock_data`) | 0.100 (`leakage`) | 0.120 (`constraint`) | 0.120 (`constraint`) | 0.120 (`conservation`) | 0.120 (`constraint`) | 0.120 (`constraint`) | 0.120 (`constraint`) |

### Eval Hygiene, Red-Team Security & Headroom Plan
Before reporting numbers, we ran three adversarial audits (including an independent read-only subagent red-team audit) on our own pilot:
- **Hardened 2- & 3-Stage Container Isolation:** Every container runs with `--network=none`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit=256`, and deterministic `docker rm -f` cleanup on timeout. Python-submission tasks (`t01`, `t04`, `t05`) run untrusted agent code in Container 1 with zero access to `/verifier`, `/reference`, or `/output/result.json`; `t03` adds a Stage-0 trusted `prep_runner.py` container that generates live OpenFOAM `interFoam` CFD profiles before Container 1 runs (so Container 1 never sees `PEVAL_HIDDEN_SEED`). Verified via `pytest tests/test_security_isolation.py` (2/2 red-team tamper exploits blocked).
- **Zero-Refusal & Independent Conservation Hygiene:** Replaced an initial actinide-criticality pilot task with zero-refusal coupled `n+γ` `20 T` REBCO HTS magnet shielding (`t08`, with strict MC statistical convergence `< 15%` rejecting zero-hit shields), added byte-diff `no_op_or_refusal` detection, and verified all 4 container Dockerfiles are shipped in `docker/`.
- **Cross-Lab Differentiation & Headroom Calibration:** Across 2 frontier families, `claude:sonnet` (`0.858`) outperforms `codex:gpt-6.3-astra` (`0.747`) on 3D DAGMC (`t02`), IBSimu (`t07`), and HTS shielding (`t08`), while `codex` beats `claude:sonnet` on 14-MeV nuclear isomer branching (`t01`: `0.823` vs `0.625`), and **both** fail `t05` TEA holdouts (`~0.40`). To guarantee 12–24 months of headroom (`< 0.50` frontier mean), our **20 private Kaggle holdout tasks** shift from single-file edits to **multi-file, coupled-solver debugging** (fixing OpenFOAM boundary/mesh/Picard decks, OpenMC `WeightWindows` + 2-step R2S pipelines, and `IBSimu` electrode CAD).

---

## 3. Positioning vs. Existing Benchmarks

| Benchmark | Primary Verification | Real Compiled Physics Solvers? | Blind Cross-Library / Multi-Mesh Holdout? | Anti-Reward-Hacking (Layer-1 Artifact Isolation)? |
| :--- | :--- | :---: | :---: | :---: |
| `SWE-bench` | Unit tests | No | No | Partial |
| `ScienceAgentBench` | Python scripts / LLM judge | No | No | No |
| `PaperBench` | Rubric / LLM judge | No | No | No |
| `FEABench` | Single FEA engine (COMSOL) | Single solver | No | Partial |
| **Physics-Evals (ours)** | **4-layer deterministic container verifier** | **Yes (OpenMC, OpenFOAM, IBSimu, C++17 BCA, pyTDGL)** | **Yes (`JENDL-5` vs `ENDF/B-VIII.0`, fine grid, surge)** | **Yes (`--network=none`, `:ro` data, oracle/cheat CI gate)** |

---

## 4. Scaling Roadmap: 8 Pilot Tasks -> 36 Production Tasks (6 Physics Engines)

All 28 expansion tasks come from already-verified open-source simulation codebases we maintain:

| Track | Solver Stack | Pilot (8) | Target (36) | Blind Holdout Axis |
| :--- | :--- | :---: | :---: | :--- |
| **1. Fusion Neutronics & Criticality** | `OpenMC 0.16` + `Paramak` + `Gmsh/DAGMC` | 3 (`t01`, `t02`, `t08`) | **10** (+2-step R2S dose, MAGIC-WW bunker shielding, spin-polarized Kulsrud sources, 6D `FileSource`, `10 CFR 61.55` waste) | `JENDL-5` vs `ENDF/B-VIII.0` vs `FENDL-3.2`; finer mesh |
| **2. Multiphysics CFD & Rarefied Gas** | `OpenFOAM` (`interFoam`, `rhoPimpleFoam`, `dsmcFoam`) | 2 (`t03`, `t06`) | **7** (+2-way coupled blooming Picard loop, choked orifice $C_d$, rarefied DSMC pumping $Kn \in [0.05, 1.1]$) | Unseen velocity, power surge, Kn regime, `ny=240` grid |
| **3. Thermal-Structural & BCA** | Graded Crank–Nicolson PDE + C++17 ZBL-BCA | 1 (`t04`) | **6** (+ZBL-BCA sputtering/range vs SRIM/IPR, nonlinear $k(T,\text{dpa})$, 2-target Ra-226 scrub holdup, QMC Sobol) | Perturbed `h_c`, current cap, turnaround cycle |
| **4. Ion Optics & HTS Superconductors** | `IBSimu 1.0.6dev` C++ + `SMES` / `pyTDGL` / `sc-dft` | 1 (`t07`) | **7** (+HTS REBCO throat-coil shielding, SMES virial stress/quench, `pyTDGL` vortex pinning, nonlocal SRF Meissner stability) | Reduced `f_neut`, unseen $B$-field, defect layout |
| **5. Engineering TEA Falsification** | Python + NETL QGESS / EUV FEL economics | 1 (`t05`) | **6** (+gas/H2/Allam MHD comparators, EUV FEL fab parity, tritium licensing cliffs, radiopharma COGS) | FOAK, carbon price, 45Q credit, unseen CF |

---

## 5. Public/Private Split, Data Licensing & Execution Milestones

- **Public Dev Split (16 tasks) vs. Private Kaggle Holdout Split (20 tasks + parameterized families):** Public tasks live on GitHub/Kaggle with full `oracle/` and `cheat_agent/` CI tests; private parameterized tasks run exclusively on Kaggle's locked infrastructure to prevent training contamination.
- **Nuclear Data Licensing & Hosting:** All cross-section libraries (`ENDF/B-VIII.0` via NNDC/BNL, `JENDL-5.0` via JAEA, `FENDL-3.2` via IAEA) are open, publicly redistributable scientific evaluations (~12 GB compressed HDF5), fetched via a deterministic script and mounted strictly read-only (`/nuclear-data:ro`) as a shared Kaggle dataset volume.
- **Execution Plan & Support Requested:**
  - **Phase 1 (Weeks 1–6):** Expand public dev split from 8 -> 16 tasks; run multi-trial (`n = 3`) baselines across Gemini, Claude, GPT, and open-weight models using Google-scale compute; integrate native Kaggle Benchmarks + Inspect AI harness with forward-deployed engineering.
  - **Phase 2 (Weeks 7–14):** Build 20 private parameterized holdout tasks across all 5 tracks; complete independent external physicist audit of specs and failure trajectories; launch public Kaggle leaderboard with automated rolling health checks (`scripts/verify_tasks.py`, `scripts/check_and_alert.py`).
