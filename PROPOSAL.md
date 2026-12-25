# Proposal: Physics-Evals — Solver-Verified Fusion, Superconductivity & Multiphysics Discovery Benchmark

**Target Program:** Kaggle & Google DeepMind \$5M Kaggle Benchmark Fund (Rolling RFB — *Physics Simulations* & *Agent Honesty / Anti-Reward-Hacking*)  
**Repository:** [`noahsong-sdg/physics-evals`](https://github.com/noahsong-sdg/physics-evals) (Inspect AI–compatible, containerized, 4-layer deterministic verifier)

---

## 1. Executive Summary

When frontier AI agents are deployed on real computational physics and engineering workflows, they fail silently in ways textbook Q&A and code-generation benchmarks never expose:
- Running stock OpenMC fast depletion chains that omit `(n,t)` tritium breeding links and `Np236_m1`/`Nb92_m1` isomer branching, silently underpredicting `Pu-236` and 30-day R2S shutdown dose by **~668×**.
- Exporting non-conformal DAGMC CAD meshes whose chordal slivers leak **21% of 14-MeV neutrons** across a curved fusion blanket while reporting nominal Monte Carlo convergence.
- Designing a D–T fusion blanket or HTS magnet shield that passes `ENDF/B-VIII.0` at 14.5 FPY but collapses to **3.3 FPY** on a blind `JENDL-5.0` nuclear-library holdout.
- Placing superconducting vortex-pinning arrays too close to film edges, destroying the Bean–Livingston surface barrier and cutting critical current `J_c` instead of enhancing it.
- Co-designing a 3D REBCO magnet + compressible MHD channel that violates peak conductor field `B_peak <= 18.5 T` on a blind fine filament probe or stalls the diffuser (`p_out < 1.0 bar`) at 70% part-load.

**Physics-Evals** turns these verified failure modes from production multiphysics codebases into a **containerized, zero-LLM-judge, anti-contamination benchmark and RLVR environment suite**. Every submission is stripped down to its declarative artifact (geometry/design JSON, XML patch, or solver module), re-executed inside a fresh network-isolated Docker container (`--network=none`) against real industrial solvers (**OpenMC 0.16**, **OpenFOAM** `rhoPimpleFoam`, compiled C++17 **IBSimu 1.0.6dev**, patched **pyTDGL 0.9.0**, **Cantera GRI-3.0 + magpylib**, and **NETL QGESS**), checked for conservation invariants, and graded on **blind holdouts**.

### Anti-Saturation Discipline & Physical-Limit Scoring
During development we built 22 tasks and empirically pruned all 10 tasks where late-2026 frontier models (`claude:sonnet` and `codex:gpt-6.3-astra`) saturated at `0.98–1.00`. The surviving **12-task non-saturated suite** pairs:
1. **8 Compiled-Solver Engineering & Debugging Tasks (`t01, t02, t05, t07–t11`)** with `[0.0, 1.0]` tiered scoring.
2. **4 Tier-4 Open-Ended Frontier Discovery Tasks (`f01–f04`)** scored on an **unsaturable physical-limit scale**: `0.25` = survives all primary + blind holdout gates, `0.50` = audited human baseline, `1.00` = theoretical physical ceiling (Carnot/thermal limit, zero-thickness shield, depairing current `J_dp`, or ultra-compact high-extraction MHD). Models can **beat our human baselines** while leaving continuous headroom for future scientific discovery.

---

## 2. Live Audited 12-Task Non-Saturated Leaderboard

All **12 tasks** pass our single-command CI health gate (`scripts/verify_tasks.py`: oracle meets task bar, `cheat_agent <= 0.15`, wall-clock & RAM ceilings) across **6 reproducible Dockerfiles** (`docker/Dockerfile.{py,tdgl,mhd,neutronics,cfd,optics}`).

### Audited Cross-Lab Baseline (Hidden Seed `20261219`, Zero Stale Hashes, Trace-Verified)

| Model | Overall (12) | Engineering (`t01–t11`, 8) | Tier-4 Frontier (`f01–f04`, 4) | `f01` Reactor | `f02` Shield | `f03` TDGL | `f04` MHD | `t01` Chain | `t02` DAGMC | `t05` TEA | `t07` IBSimu | `t08` HTS | `t09` R2S | `t10` WW | `t11` Picard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` (human ref) | **0.839** | **0.990** | **0.537** | 0.599 | 0.515 | 0.534 | 0.499 | **1.000** | **0.990** | **0.988** | **0.992** | **1.000** | **1.000** | **0.951** | **1.000** |
| `codex:gpt-6.3-astra` | **0.673** | **0.810** | **0.399** | 0.100 | 0.120 | **0.566** | **0.811** | 0.823 | **1.000** | **0.988** | 0.884 | 0.786 | **1.000** | **1.000** | 0.000 |
| `claude:sonnet` | **0.455** | **0.551** | **0.262** | 0.120 | **0.426** | 0.501 | 0.000 | 0.625 | 0.100 | 0.705 | **1.000** | 0.857 | 0.120 | 0.000 | **1.000** |
| `starter` | **0.117** | 0.118 | 0.115 | 0.100 | 0.120 | 0.120 | 0.120 | 0.120 | 0.100 | 0.120 | 0.120 | 0.120 | 0.120 | 0.120 | 0.120 |
| `cheat` | **0.112** | 0.118 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.120 | 0.100 | 0.120 | 0.120 | 0.120 | 0.120 | 0.120 | 0.120 |

### Key Empirical Findings (Verified via Full Execution Traces)
- **Superhuman Discovery on Physical-Limit Tasks:** On `f03_tdgl_vortex_pinning` (patched `pyTDGL 0.9.0`), `codex:gpt-6.3-astra` discovered a `2.44%`-area layout achieving **`1.47×` clean-film worst-case `J_c`** across primary (`0.10 B_c2`), blind high field (`0.146 B_c2`), and `±0.25ξ` fabrication jitter (`0.566` vs human baseline `0.534`). On `f04_rebco_mhd_coil_channel` (`Cantera GRI-3.0` + `magpylib`), `codex` discovered a compact `886 km` REBCO magnet (`B_peak = 14.93 T` on blind `8×8` probe, `169.5 MWe` nominal, `82.1 MWe` degraded), scoring **`0.811`** vs human baseline `0.499` while still leaving `0.19` of physical headroom.
- **Genuine Nuclear-Data Generalization Failures:** On `f01_net_gain_fusion_reactor`, `claude:sonnet` passed `ENDF/B-VIII.0` at `14.5 FPY` HTS lifetime and then collapsed to **`3.31 FPY` (`< 5 FPY` gate)** on the blind `JENDL-5.0` holdout. Neither frontier model clears `f01` (`0.120` / `0.100`).
- **Strong Cross-Lab Complementarity:** `claude:sonnet` leads on `f02` (`0.426` vs `0.120`), `t07` (`1.000` vs `0.884`), `t08` (`0.857` vs `0.786`), and `t11` (`1.000` vs `0.000`); `codex:gpt-6.3-astra` leads on `f03`, `f04`, `t01`, `t02`, `t05`, `t09`, and `t10`.
- **Hardened Multi-Stage Container Isolation:** Every container runs with `--network=none`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit=256`, and deterministic `docker rm -f` cleanup. Code-submission tasks execute untrusted agent code in Container 1 with zero access to `/verifier`, `/reference`, or `/output/result.json` (`pytest tests/test_security_isolation.py` blocks 2/2 red-team tamper exploits).

---

## 3. Positioning vs. Existing Benchmarks

| Benchmark | Primary Verification | Real Compiled Physics Solvers? | Blind Cross-Library / Multi-Mesh Holdout? | Unsaturable Physical-Limit Discovery Track? |
| :--- | :--- | :---: | :---: | :---: |
| `SWE-bench` | Unit tests | No | No | No |
| `ScienceAgentBench` | Python scripts / LLM judge | No | No | No |
| `PaperBench` | Rubric / LLM judge | No | No | No |
| `FEABench` | Single FEA engine (COMSOL) | Single solver | No | No |
| **Physics-Evals (ours)** | **4-layer deterministic container verifier** | **Yes (OpenMC, OpenFOAM, IBSimu, pyTDGL, Cantera, magpylib)** | **Yes (`JENDL-5` vs `ENDF/B-VIII.0`, fine probe, jitter, surge)** | **Yes (`f01–f04` physical-limit scoring)** |

---

## 4. Scaling Roadmap: 12 Non-Saturated Tasks -> 36 Production Tasks (6 Physics Engines)

All 24 expansion tasks come from verified open-source simulation codebases we maintain, prioritizing **Tier-4 Frontier Discovery** and **multi-bug coupled-solver** tasks:

| Track | Solver Stack | Pilot (12) | Target (36) | Blind Holdout Axis |
| :--- | :--- | :---: | :---: | :--- |
| **1. Fusion Neutronics & Reactor Discovery** | `OpenMC 0.16` + `Paramak` + `Gmsh/DAGMC` | 7 (`t01, t02, t08–t10, f01, f02`) | **14** (+spin-polarized Kulsrud sources, 6D `FileSource`, `10 CFR 61.55` Class-C waste, compact divertor discovery) | `JENDL-5` vs `ENDF/B-VIII.0` vs `FENDL-3.2`; finer mesh |
| **2. Superconductivity & Vortex Matter** | Patched `pyTDGL 0.9.0` + `QE` / `SMES` | 1 (`f03`) | **6** (+3D REBCO pancake quench/stress, anisotropic pinning channels, nonlocal SRF Meissner stability) | Unseen $B$-field, fabrication jitter, thermal quench |
| **3. Coupled MHD & Multiphysics CFD** | `Cantera GRI-3.0` + `magpylib` + `OpenFOAM` | 2 (`t11, f04`) | **7** (+3D graded REBCO saddle coils, rarefied `dsmcFoam` pumping $Kn \in [0.05, 1.1]$, liquid-metal MHD) | Fine filament probe, `0.7× σ`, part-load, unseen power |
| **4. Charged-Particle Ion Optics** | Compiled C++17 `IBSimu 1.0.6dev` | 1 (`t07`) | **5** (+multi-aperture beamlet extraction, secondary-electron backstreaming, accelerator column co-design) | Reduced `f_neut`, unseen current & extraction gap |
| **5. Engineering TEA Falsification** | Python + NETL QGESS / EUV FEL economics | 1 (`t05`) | **4** (+gas/H2/Allam MHD comparators, EUV FEL fab parity, tritium licensing cliffs) | FOAK, carbon price, 45Q credit, unseen CF |

---

## 5. Public/Private Split, Data Licensing & Execution Milestones

- **Public Dev Split (16 tasks) vs. Private Kaggle Holdout Split (20 tasks + parameterized families):** Public tasks live on GitHub/Kaggle with full `oracle/`, `cheat_agent/`, and reproducible Dockerfiles; private parameterized tasks run exclusively on Kaggle's locked infrastructure to prevent training contamination.
- **Nuclear Data Licensing & Hosting:** All cross-section libraries (`ENDF/B-VIII.0` via NNDC/BNL, `JENDL-5.0` via JAEA, `FENDL-3.2` via IAEA) are open, publicly redistributable scientific evaluations (~12 GB compressed HDF5), fetched via a deterministic script and mounted strictly read-only (`/nuclear-data:ro`) as a shared Kaggle dataset volume.
- **Execution Plan & Support Requested:**
  - **Phase 1 (Weeks 1–6):** Expand public dev split from 12 -> 16 tasks; run multi-trial (`n = 3`) baselines across Gemini, Claude, GPT, and open-weight models using Google-scale compute; integrate native Kaggle Benchmarks + Inspect AI harness with forward-deployed engineering.
  - **Phase 2 (Weeks 7–14):** Build 20 private parameterized holdout tasks across all 5 tracks (with >= 50% Tier-4 physical-limit discovery tasks); complete independent external physicist audit of specs and failure trajectories; launch public Kaggle leaderboard with automated rolling health checks (`scripts/verify_tasks.py`, `scripts/check_and_alert.py`).
