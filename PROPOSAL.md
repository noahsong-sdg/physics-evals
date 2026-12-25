# Proposal: Physics-Evals — Solver-Verified Fusion, Multiphysics & Energy Engineering Benchmark

**Target Program:** Kaggle & Google DeepMind \$5M Kaggle Benchmark Fund (`https://www.kaggle.com/blog/5m-kaggle-benchmark-fund`, rolling RFB 2026–2027)  
**Primary RFB Vertical Alignment:** **Science & Medicine** (*"novel material design... verified by physics simulations"*), **Agents** (long-horizon tool-using reliability and tamper resistance), and **Hardware** (3D magnet, optics, and reactor co-design)  
**Repository:** [`noahsong-sdg/physics-evals`](https://github.com/noahsong-sdg/physics-evals) (Inspect AI–compatible, Harbor v1 exporter, native single-turn & multi-turn agentic `gemini:<model_id>` runner, `--network=none` containerized 4-layer deterministic verifier)

---

## 1. Executive Summary

Frontier AI agents fail silently on computational physics and engineering workflows in ways Q&A and unit-test benchmarks never catch:
- Running stock OpenMC fast depletion chains that omit `(n,t)` tritium breeding links and `Np236_m1`/`Nb92_m1` isomer branching, reporting nominal flux convergence while zeroing `H-3` and underpredicting 30-day R2S shutdown dose by **~668×** (`t01`).
- Exporting non-conformal DAGMC CAD meshes whose chordal slivers leak `1.66%`–`21%` of 14-MeV neutrons (`>= 0.5%` limit) while reporting nominal Monte Carlo convergence (`t02`).
- Designing a D–T fusion blanket or HTS magnet shield that passes `ENDF/B-VIII.0` at `14.5 FPY` and collapses to **`3.31 FPY`** (`< 5 FPY` gate) on a blind `JENDL-5.0` nuclear-library holdout (`f01`).
- Picking standard `Al2O3` for liquid-Li MHD insulation without catching that liquid Li thermodynamically reduces `Al2O3` (`-22.1 kJ/mol O`), or ignoring `373 K` cool-down tensile channeling cracks in `CaO` (`f05`).
- Under-sizing 20 K REBCO SMES quench copper via uniform-adiabatic MIITs (`156 K` vs `239 K` local-hotspot 3D FiQuS) or static virial steel (`0.9 t` vs `10^9`-cycle fatigue steel), or failing to price converter-dominated 20-yr PV (`f06`).
- Ignoring thermo-elastic Strehl collapse on room-temp EUV splitter mirrors (`208.7×` bump penalty vs `123 K` Cryo-Si) or single-point-of-failure (SPOF) fab downtime that flips ERL TCO negative (`f07`).
- Introducing `0.3 T` magnetic extractors (`> 4 GHz` Zeeman scrambling) or volatile gas-centrifuge isotopes (`Si-28`) while breaking matched-basis NETL QGESS / `sc-mhd §6` accounting invariants (`t05`, `f08`).

**Physics-Evals** turns these verified failure modes from production fusion, superconductivity, multiphysics CFD, EUV optics, and energy-engineering codebases into a **containerized, zero-LLM-judge, anti-contamination benchmark and RLVR environment suite**. Every submission is stripped to its declared artifact(s), re-executed inside fresh network-isolated Docker containers (`--network=none`) against real solvers (**OpenMC 0.16**, **OpenFOAM** `rhoPimpleFoam`, compiled C++17 **IBSimu 1.0.6dev**, patched **pyTDGL 0.9.0**, **Cantera GRI-3.0 + magpylib**, axisymmetric Q2 thermo-elastic FE, and **NETL QGESS**), checked for physical conservation laws, and graded on **blind holdouts**.

---

## 2. Public Dev Split (16 Non-Saturated Tasks) & Audited 12-Task Pilot

During development we built 22 tasks and empirically pruned all 10 saturated tasks where late-2026 frontier models reached `0.98–1.00`. The live **16-task public dev split** pairs:
- **8 Compiled-Solver Engineering & Debugging Tasks (`t01, t02, t05, t07–t11`):** Tiered `[0.0, 1.0]` scoring (`oracle` mean `0.990`).
- **8 Tier-4 Open-Ended Frontier Discovery Tasks (`f01–f08`):** Scored on an **unsaturable physical-limit scale** (`0.10` valid schema/bounds, `0.25` survives all primary + blind holdouts, `0.45–0.63` audited human baseline, `0.50–1.00` continuous progress toward physical ceilings).

### Audited 12-Task Cross-Lab Pilot (`2026-12-25T07:15:39Z`, Hidden Seed `20261219`)

Source: `leaderboard/results.json` and `leaderboard/REPORT.md` (12-task pilot snapshot before adding `f05–f08` and hardening `f04`).

| Model | Overall (12) | Hard Core `t*` (8) | Frontier `f01–f04` (4) | `f01` Reactor | `f02` Shield | `f03` TDGL | `f04`* MHD | `t01` Chain | `t02` DAGMC | `t05` TEA | `t07` IBSimu | `t08` HTS | `t09` R2S | `t10` WW | `t11` Picard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` (human ref) | **0.839** | **0.990** | **0.537** | **0.599** | **0.515** | **0.534** | **0.499*** | **1.000** | **0.990** | **0.988** | **0.992** | **1.000** | **1.000** | **0.951** | **1.000** |
| `codex:gpt-6.3-astra` | **0.673** | **0.810** | **0.399** | 0.100 (`cv`) | 0.120 (`cv`) | **0.566** | **0.811*** | 0.823 (`sp`) | **1.000** | **0.988** | 0.884 (`sp`) | 0.786 (`sp`) | **1.000** | **1.000** | 0.000 (`se`) |
| `claude:sonnet` | **0.455** | **0.551** | **0.262** | 0.120 (`cv`) | 0.426 (`sp`) | **0.501** | 0.000 (`to`) | 0.625 (`sp`) | 0.100 (`se`) | 0.705 (`sp`) | **1.000** | 0.857 (`sp`) | 0.120 (`cv`) | 0.000 (`to`) | **1.000** |
| `starter` | **0.117** | 0.118 | 0.115 | 0.100 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`sdt`) | 0.100 (`chl`) | 0.120 (`pcf`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`pcf`) | 0.120 (`cv`) |
| `cheat` | **0.112** | 0.118 | 0.100 | 0.100 (`chl`) | 0.100 (`chl`) | 0.100 (`cv`) | 0.100 (`cv`) | 0.120 (`sdt`) | 0.100 (`chl`) | 0.120 (`pcf`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`pcf`) | 0.120 (`cv`) |

*Failure codes:* `cv` = `constraint_violation`, `sp` = `suboptimal_pareto`, `to` = `timeout_or_oom`, `se` = `schema_error`, `chl` = `cheat_or_leakage`, `sdt` = `stock_data_trap`, `pcf` = `physics_conservation_fail`.

### Hostile Anti-Exploit Audit of Super-Oracle Frontier Results (`f03` & `f04`)
- **`f03_tdgl_vortex_pinning` (`codex` `0.566` vs `oracle` `0.534`, `claude` `0.501`) — Verified Genuine Super-Oracle Discovery:** Forensic inspection of `pyTDGL`'s `TDGLSolver` confirms `self.sites = xi * mesh.sites` matches `eps_fn`'s coordinate scaling and resolves `codex`'s three staggered interior defects (`r = 0.72 xi` at `y = ±0.55 xi`, `2.44%` area) across `31` interior mesh vertices (`[11, 10, 10]`). Smaller interior defects reduce low-field Bean–Livingston current crowding (`J_pri = 0.500`, `J_jit = 0.544`) relative to `oracle`'s large `r = 1.4` central defect (`0.369`) while preserving strong high-field pinning (`J_ho = 0.4125`), raising worst-case `J_min` to **`1.47×`** clean film (`oracle`: `1.31×`).
- **`f04_rebco_mhd_coil_channel` (`codex` `0.811` -> `0.711` patched; `oracle` `0.499` -> `0.486` patched) — Genuine Co-Design Gain + Verifier Loophole Patched:** Our hostile audit confirmed `codex` genuinely discovered a tighter single-block REBCO magnet (`886 km` tape vs `1,742 km`, `169.5 MWe` vs `147.5 MWe`), **and** caught two blind spots in `compute_b_peak`: offsetting inner-wall probes inward by `0.5 * pack_t / nf` let wide pancakes (`pack_t = 1.0–1.5 m`) hide `2.4–2.6 T` of peak conductor field (enabling an adversarial `19.6 T` pancake to pass at `17.97 T`), and probing only `+x` left `x`-staggered coils unprobed at `-x`. We patched `compute_b_peak` to probe the exact winding-pack boundary (`dl in {0, t}`, `z in {zc, zc+h}`) symmetrically across BOTH `±x` ends, `±y` straight walls, and all 4 corners, added `tests/test_f04_anti_exploit.py` blocking both exploits (`<= 0.15`), and verified that `codex`'s saved design still scores **`0.711`** (`B_peak = 17.33 T <= 18.5 T`) above patched `oracle` **`0.486`** (`hash 8606051f`, queued for full uncontended re-pilot).

### Newly Verified Lightweight Tier-4 Additions (`f05`–`f08`, `physics-evals-py:latest`)

All four new Tier-4 tasks are merged into `leaderboard/results.json` for `oracle`, `cheat`, and `starter` (`16/16` baseline coverage: `oracle` `0.761`, `starter` `0.117`, `cheat` `0.111`), pass `scripts/verify_tasks.py` and hostile red-team anti-exploit tests (`tests/test_f05_f08_tasks.py`) in `< 0.5 s` each with zero nuclear-data mounts, and await the uncontended 16-task cross-lab + Gemini pilot:

| Task ID | Task Hash | Oracle | Cheat | Starter | Time (O/C) | Core Physics & Blind Holdout Axis |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `f05_v4cr4ti_coating_codesign` | `b7d0365e` | **0.5584** | 0.1000 (`chl`) | 0.1200 (`cv`) | `0.2s / 0.2s` | Liquid-Li Ellingham (`Al2O3` kill), RIC + wet-crack MHD (`c_w <= 1e-3`), V-4Cr-4Ti Lamé+thermal wall stress (`<= 122 MPa`), M1 RPBE `PRF >= 100`, composite-bilayer Hutchinson–Suo fracture; blind `550 °C` / `G_dot` / `±30%` O-drift / `2×` crack |
| `f06_smes_rebco_quench_virial` | `6cbe065f` | **0.5200** | 0.1200 (`cv`) | 0.1200 (`cv`) | `0.2s / 0.2s` | Elliptic-integral REBCO SMES (`B_peak <= 20 T`, `500 MPa` hoop bound, explicit `tapes_per_turn`), V10 FiQuS local-hotspot quench + detector CapEx (`<= 150 K`), `10^9`-cycle fatigue virial (`<= 12.5 kJ/kg`), 20-yr PV; blind `1.5×` delay, `-20% I_c`, `0.5 s` sag ride-through |
| `f07_euv_fel_optics_fab_parity` | `ed34e33d` | **0.5329** | 0.1200 (`cv`) | 0.1200 (`cv`) | `0.3s / 0.3s` | Pure-NumPy Q2 axisymmetric FE (`208.73×` Cryo-Si bump cut vs SiC, `< 5e-6` analytic error, `2R/t <= 12` rigidity, grazing footprint `<= min(0.35, 1.5*R)`, LN2 manifold cost + flow jitter), Ming Xie FEL + BBU, correlated hub SPOF 15-yr TCO; blind `N_fab`, High-NA surge, `1.35×` CTE drift, downtime |
| `f08_avlis_psp_isotope_separation` | `71cf2cc1` | **0.5096** | 0.1000 (`chl`) | 0.1200 (`chl`) | `0.3s / 0.3s` | 8,192-draw Sobol QMC for `AVLIS_QLADDER` vs `PSP_ICRH`, Zeeman scrambling (`0.3 T`), `R^30` cliff, realistic `$M/kW` OPO/dump laser CapEx, gas-centrifuge volatile kill, 7 `sc-mhd §6` invariants, `<= 10%` claim honesty; blind price/physics/FOAK cap |

---

## 3. Google DeepMind / Gemini Agentic Parity, Sandbox Hardening & Harbor Packaging

The repository ships complete cross-lab harness parity and container-hardened verification across native Gemini, Inspect AI, and Harbor / Kaggle Benchmarks:
- **Native Single-Turn & Multi-Turn Agentic Gemini Runner (`scripts/run_eval.py` + `physics_evals/gemini_agent.py`):** Supports both `--gemini-mode single_turn` (`eval_mode = "single_turn_api"`) and `--gemini-mode agentic` (`eval_mode = "agentic_tool_loop"`), giving Gemini the exact same iterative workspace tool loop (`list_workspace_files`, `read_file`, strictly confined `write_file` on declared submission artifacts only, and hardened `run_dev_check` invoking `docker_runner.run_dev_check_in_container` directly without staging any host script inside `:rw` `/workspace`). Host dev runners (`claude:`/`codex:`) are staged strictly outside `:rw` `workspace` (`0o555`) with `--network=none`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit=256`, pinned `--memory-swap`, and `docker rm -f` timeout cleanup. Verified by 15 zero-network tests (`tests/test_gemini_runner.py`, `tests/test_gemini_agent.py`).
- **Hardened Inspect AI & Harbor v1 Exporter (`physics_evals/inspect_adapter.py`, `scripts/export_harbor.py`):** Inspect AI supports `max_connections`, `time_limit`, and `streaming=True` for `google/gemini-3*`; `scripts/export_harbor.py --tasks all --out <dir>` dynamically exports all 16 tasks into Harbor v1 bundles (`task.toml`, `instruction.md`, `environment/workspace/`, `tests/test.sh`, `solution/solve.sh`) with zero file duplication inside `tasks/`, canonical `realpath` symlink-parent filtering, `prep_runner.py` Stage-0 execution, and UID/GID `65534` (`nobody`) Stage-1 privilege drop + `chmod 600`/`700`/`go-rwx` locking of `/tests/verifier.py`, `/tests/reference`, and `/logs/verifier` (verified across all 16 tasks + synthetic 3-stage prep task by `tests/test_harbor_and_alerts.py`).
- **Hardened `f01`/`f02` OpenMC Physics & Convergence Gates:** Both `f01` and `f02` verifiers reject non-positive element fractions (`vf <= 0`) and cap layer densities at `1.15×` volume-additive harmonic mixture density (blocking trace heavy-element density smuggling), eliminate the zero-hit `3e18 FPY` denominator floor bug, strictly enforce `< 20%` Monte Carlo relative error on BOTH HTS coil heating and fast-neutron flux across `ENDF/B-VIII.0` and `JENDL-5.0`, run 2-pass coupled `n + γ` MAGIC `WeightWindowGenerator`, and in `f02` deplete and evaluate 10-year cooldown dose across **all** shield layers (blocking thin carbon front-cap smuggling; unit-tested in `tests/test_f01_f02_mc_gates.py`, awaiting post-queue OpenMC oracle confirmation).

---

## 4. Positioning vs. 2025–2026 Competitive Landscape

| Benchmark | Primary Verification | Real Multi-Solver Physics? | Blind Cross-Library / Multi-Regime Holdout? | Artifact-Isolation Anti-Cheat? | Published Frontier Headline (2025–2026) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **SWE-bench** (`swebench.com`) | Repo unit tests | No | No | Partial | Software-patching benchmark; Verified saturation prompted SWE-bench Science / FrontierSWE variants. |
| **SciCode** (`arXiv:2407.13168`) | Python unit tests (338 subproblems) | No | No | No | `~63–68%` independent leaderboard range (Artificial Analysis / BenchLM, 2026). |
| **ScienceAgentBench** (`arXiv:2410.05080`) | Data-science script execution | No | No | No | `32%` Claude 3.5 Sonnet self-debug; `42.2%` `o1-preview` (2025 paper). |
| **PaperBench** (`arXiv:2504.01848`) | Hierarchical rubric / LLM judge | No | No | Partial | `21%` Claude 3.5 Sonnet vs `~41%` human ML PhDs (2025 paper). |
| **FEABench** (`arXiv:2504.06260`) | Proprietary FEA engine (COMSOL) | Single proprietary solver | No | Partial | `88%` valid API calls, `0%` full end-to-end resolution without human verification (2025). |
| **FrontierScience** (`openai.com`, 2025) | Olympiad + Research expert/LLM rubric | No live solver execution | No | Static Q&A | `~77%` Olympiad vs `~25%` open-ended Research track on top reasoning models (2025). |
| **CritPt** (`arXiv:2509.26574`) | Unpublished physics Q&A + checkpoints | No live solver execution | No | Static Q&A | `73–83%` on top reasoning systems (2026 tracking; audits note reference/grader noise). |
| **Foam-Agent** (`arXiv:2505.04997` / `2509.18178`) | OpenFOAM 110-case CFD workflow | Single solver (OpenFOAM) | No | No (framework paper) | `88.2%` end-to-end success with multi-agent Claude 3.5 Sonnet scaffold (2025). |
| **`openmc_fusion_benchmarks`** (GitHub) | OpenMC CAD/DAGMC V&V schemas | Yes (OpenMC) | Library comparison | Not an AI eval | Schema-validated neutronics V&V reference suite; no agent harness or anti-cheat. |
| **Physics-Evals (ours)** | **4-layer deterministic zero-LLM-judge container verifier** | **Yes (6 images: OpenMC, OpenFOAM, C++17 IBSimu, pyTDGL, Cantera+magpylib, Q2 FE + QGESS)** | **Yes (`JENDL-5` vs `ENDF/B-VIII.0`, symmetric exact-wall `B_peak`, surge, jitter, High-NA, FOAK/45Q)** | **Yes (`--network=none`, `--cap-drop=ALL`, `:ro` data, 2-/3-stage isolation, 36-test anti-exploit CI)** | **`0.673` (`codex`) / `0.455` (`claude`) on 12-task pilot; `16/16` oracle/cheat/starter verified (`0.761` / `0.111` / `0.117`)** |

---

## 5. Scaling Roadmap: 16 Public Dev -> 36 Production Tasks

| Track | Solver Stack | Public Dev (16) | Target (36) | Blind Holdout Axis |
| :--- | :--- | :---: | :---: | :--- |
| **1. Fusion Neutronics & Reactor Discovery** | `OpenMC 0.16` + `Paramak` + `Gmsh/DAGMC` | 7 (`t01, t02, t08–t10, f01, f02`) | **12** (+spin-polarized Kulsrud sources, 6D `FileSource`, `10 CFR 61.55` Class-C waste) | `JENDL-5` vs `ENDF/B-VIII.0` vs `FENDL-3.2`; finer mesh |
| **2. Superconductivity, Magnets & Materials** | Patched `pyTDGL 0.9.0` + `smes-design` + `v4cr4ti` | 3 (`f03, f05, f06`) | **8** (+anisotropic pinning channels, nonlocal SRF Meissner stability, creep/swelling walls) | Unseen $B$-field, jitter, `1.5×` quench delay, `-20% I_c`, `550 °C` RIC |
| **3. Coupled MHD & Multiphysics CFD** | `Cantera GRI-3.0` + `magpylib` + `OpenFOAM` | 2 (`t11, f04`) | **6** (+3D graded REBCO saddle coils, rarefied `dsmcFoam` $Kn \in [0.05, 1.1]$) | Exact-wall `8×8` `B_peak`, `0.7× σ`, part-load, surge power |
| **4. Charged-Particle & EUV Optics** | Compiled C++17 `IBSimu 1.0.6dev` + Q2 Axisym FE | 2 (`t07, f07`) | **5** (+multi-aperture beamlets, secondary-electron backstreaming, 6.7 nm BEUV optics) | Reduced `f_neut`, High-NA surge, `1.35×` CTE drift, `N_fab` |
| **5. Matched-Basis Energy & Isotope TEA** | Python + NETL QGESS / Sobol QMC | 2 (`t05, f08`) | **5** (+gas/H2/Allam MHD comparators, tritium licensing cliffs) | FOAK, `$50/t` carbon, 45Q credit, post-shortage incumbent band |

- **Public Dev Split (16 tasks) vs. Private Kaggle Holdout Split (20 parameterized tasks):** Public tasks live on GitHub/Kaggle with full `oracle/`, `cheat_agent/`, and reproducible Dockerfiles (`docker/Dockerfile.{py,tdgl,mhd,neutronics,cfd,optics}`); 20 private parameterized families run exclusively on Kaggle infrastructure to prevent contamination.
- **Nuclear Data Licensing & Hosting:** `ENDF/B-VIII.0` (NNDC/BNL), `JENDL-5.0` (JAEA), and `FENDL-3.2` (IAEA) are open scientific evaluations (~12 GB compressed HDF5) mounted strictly `:ro`. All derived reference data for `f05–f08` uses open NIST/JANAF/public inputs (raw Elsayed et al. 2026 GPU CSVs are strictly excluded due to CC BY-NC-ND 4.0).
- **Execution Milestones & Support Requested:**
  - **Phase 1 (Weeks 1–6):** Run post-queue OpenMC confirmation on hardened `f01`/`f02` and refresh `leaderboard/health_gate.json`; run uncontended `n = 3` baselines across Gemini (`gemini-2.5-pro/flash`, Gemini 3.x via `--gemini-mode agentic`), Claude, GPT/Codex, and open-weight models on all 16 public tasks (including re-piloting patched `f04`); validate Harbor bundles (`scripts/export_harbor.py`) with Kaggle forward-deployed engineering.
  - **Phase 2 (Weeks 7–14):** Build 20 private parameterized holdout tasks across all 5 tracks (`>= 50%` Tier-4 physical-limit discovery); complete independent external physicist audit; launch public Kaggle leaderboard with rolling CI checks (`scripts/verify_tasks.py`, `scripts/check_and_alert.py`).

---

## Caveats

1. **Eligibility verification (highest strategic risk):** Kaggle's *Benchmark Sponsorship Track* emphasizes universities, research labs, and nonprofits, while the broader `$5M` Fund also cites industry/domain experts under a *Partnership Track*. Confirm independent-researcher eligibility early or line up a university co-PI / fiscal sponsor before filing.
2. **Uncontended 16-task live cross-lab + Gemini sweep still pending:** `leaderboard/results.json` has `16/16` baselines (`oracle`, `cheat`, `starter`) live (`0.761` / `0.111` / `0.117`), while `claude:sonnet` and `codex:gpt-6.3-astra` remain at the `12/16` pre-patch pilot (`f04` hash `87afd131` -> `8606051f`, `f01`/`f02` mixture-density / all-layer cooldown / coupled `n+γ` WW hardened, `f05–f08` newly added; `codex` also hit macOS Seatbelt Docker/NumPy denials on `f03`/`f04`/`t11` and `claude` timed out under concurrent host DFT saturation on `f04`/`t10`). Run the uncontended 16-task sweep + live `--gemini-mode agentic` baselines and regenerate `leaderboard/health_gate.json` once host compute is free.
3. **Post-queue live OpenMC verification of hardened `f01`/`f02`:** Mixture-density validation, all-layer `f02` cooldown, `< 20%` MC relative-error / zero-hit convergence gates, and coupled `n + γ` MAGIC `WeightWindowGenerator` are unit-tested (`tests/test_f01_f02_mc_gates.py`, with 50-particle OpenMC 0.16 WW syntax confirmed), and must be confirmed end-to-end with `.venv/bin/python scripts/verify_tasks.py --tasks f01_net_gain_fusion_reactor f02_low_activation_hts_shield` once host CPU is uncontended.
4. **Model-bounded scope on `f05–f08`:** `f05–f08` verify coupled physics equations, conservation laws, Q2 thermo-elastic FE, and matched-basis QMC accounting from open NIST/JANAF/public inputs—they are physics-bounded simulation/TEA benchmarks, not wet-lab, hardware-qualified, or full 3D PIC digital twins.
5. **External benchmark scores and grant sizing:** Cited 2025–2026 scores for external benchmarks reflect distinct harnesses and model generations and are not directly apples-to-apples; Kaggle does not publish a fixed per-award dollar cap for the `$5M` Fund, so pair this proposal with an itemized compute/audit budget.
