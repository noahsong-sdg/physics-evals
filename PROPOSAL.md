# Proposal: Physics-Evals — Solver-Verified Fusion, Multiphysics & Energy Engineering Benchmark

**Target Program:** Kaggle & Google DeepMind \$5M Kaggle Benchmark Fund (`https://www.kaggle.com/blog/5m-kaggle-benchmark-fund`, rolling RFB 2026–2027)  
**Primary RFB Vertical Alignment:** **Science & Medicine** (*"novel material design... verified by physics simulations"*), **Agents** (long-horizon tool-using reliability and tamper resistance), and **Hardware** (3D magnet, optics, and reactor co-design)  
**Repository:** [`noahsong-sdg/physics-evals`](https://github.com/noahsong-sdg/physics-evals) (Inspect AI–compatible, Harbor v1 exporter, native single-turn & multi-turn agentic `gemini:<model_id>` runner, `--network=none` containerized 4-layer deterministic verifier)

---

## 1. Executive Summary

Frontier AI agents fail silently on computational physics and engineering workflows in ways Q&A and unit-test benchmarks never catch:
- Running stock OpenMC fast depletion chains that omit `(n,t)` tritium breeding links and `Np236_m1`/`Nb92_m1` isomer branching, reporting nominal flux convergence while zeroing `H-3` and underpredicting 30-day R2S shutdown dose by **~668×** (`t01`).
- Exporting non-conformal DAGMC CAD meshes whose chordal slivers leak `1.66%`–`21%` of 14-MeV neutrons (`>= 0.5%` limit) while reporting nominal Monte Carlo convergence (`t02`).
- Designing a D–T fusion blanket or HTS magnet shield on `ENDF/B-VIII.0` without testing cross-library transport sensitivity — where even the converged `f01` reference blanket drops **`-34%`** in HTS magnet lifetime (`57.76 → 38.39 FPY`) on a blind `JENDL-5.0` holdout (`f01`).
- Picking standard `Al2O3` for liquid-Li MHD insulation without catching that liquid Li thermodynamically reduces `Al2O3` (`-22.1 kJ/mol O`), or ignoring `373 K` cool-down tensile channeling cracks in `CaO` (`f05`).
- Under-sizing 20 K REBCO SMES quench copper via uniform-adiabatic MIITs (`156 K` vs `239 K` local-hotspot 3D FiQuS) or static virial steel (`0.9 t` vs `10^9`-cycle fatigue steel), or failing to price converter-dominated 20-yr PV (`f06`).
- Ignoring thermo-elastic Strehl collapse on room-temp EUV splitter mirrors (`208.7×` bump penalty vs `123 K` Cryo-Si) or single-point-of-failure (SPOF) fab downtime that flips ERL TCO negative (`f07`).
- Introducing `0.3 T` magnetic extractors (`> 4 GHz` Zeeman scrambling) or volatile gas-centrifuge isotopes (`Si-28`) while breaking matched-basis NETL QGESS / `sc-mhd §6` accounting invariants (`t05`, `f08`).

**Physics-Evals** turns these verified failure modes from production fusion, superconductivity, multiphysics CFD, EUV optics, and energy-engineering codebases into a **containerized, zero-LLM-judge, anti-contamination benchmark and RLVR environment suite**. Every submission is stripped to its declared artifact(s), re-executed inside fresh network-isolated Docker containers (`--network=none`) against real solvers (**OpenMC 0.16**, **OpenFOAM** `rhoPimpleFoam`, compiled C++17 **IBSimu 1.0.6dev**, patched **pyTDGL 0.9.0**, **Cantera GRI-3.0 + magpylib**, axisymmetric Q2 thermo-elastic FE, and **NETL QGESS**), checked for physical conservation laws, and graded on **blind holdouts**.

---

## 2. Audited 16-Task Public Dev Split (100% Parity, Zero Stale Hashes, 32/32 Traces)

During development we built 22 tasks and empirically pruned all 10 saturated tasks where late-2026 frontier models reached `0.98–1.00`. The live **16-task public dev split** pairs:
- **8 Compiled-Solver Engineering & Debugging Tasks (`t01, t02, t05, t07–t11`):** Tiered `[0.0, 1.0]` scoring (`oracle` mean `0.990`). Even with full container parity, frontier models reach `0.747–0.951`, proving why scoped debugging tasks alone are nearing saturation.
- **8 Tier-4 Open-Ended Frontier Discovery Tasks (`f01–f08`):** Scored on an **unsaturable physical-limit scale** (`0.10` valid schema/bounds, `0.25` survives all primary + blind holdouts, `0.49–0.58` audited human baseline, `0.50–1.00` continuous progress toward physical ceilings). On `f01–f08`, `claude:sonnet` drops to **`0.327`** (failing 3 of 8 frontier designs), while `codex:gpt-6.3-astra` reaches **`0.620`** — surpassing the human baseline (`0.532`) on 6 of 8 frontier designs (including a `Q_eng = 11.43` blanket on `f01`) while failing `f02` (`0.100`) under our hardened monoelemental + H partial-density anti-cheat gates.

### Audited 16-Task Cross-Lab Leaderboard (`2026-12-26T06:16:07Z`, Hidden Seed `20261219`)

Source: `leaderboard/results.json` and `leaderboard/REPORT.md` (16/16 verified `verify_tasks.py` passes, 100% Docker `../dev_run.sh` parity for both `claude:sonnet` and `codex:gpt-6.3-astra`, 32/32 verified traces with 0 stale hashes and 16/16 starter/cheat failures `<= 0.12`).

| Model | Overall (16) | Hard Core `t*` (8) | Tier-4 `f01–f08` (8) | `f01` | `f02` | `f03` | `f04` | `f05` | `f06` | `f07` | `f08` | `t01` | `t02` | `t05` | `t07` | `t08` | `t09` | `t10` | `t11` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `codex:gpt-6.3-astra` | **0.786** | **0.951** | **0.620** | **0.971** | 0.100 (`chl`) | **0.550** | **0.807** | **0.650** | **0.748** | **0.604** | **0.533** | **0.944** | **1.000** | **0.988** | **1.000** | 0.679 (`sp`) | **1.000** | **1.000** | **1.000** |
| `oracle` (human ref) | **0.761** | **0.990** | **0.532** | **0.578** | **0.515** | **0.550** | **0.490** | **0.558** | **0.520** | **0.533** | **0.510** | **1.000** | **0.990** | **0.988** | **0.992** | **1.000** | **1.000** | **0.951** | **1.000** |
| `claude:sonnet` | **0.537** | **0.747** | **0.327** | 0.000 (`to`) | 0.250 (`sp`) | 0.120 (`cv`) | **0.534** | **0.554** | **0.520** | 0.120 (`cv`) | **0.518** | 0.625 (`sp`) | **1.000** | 0.401 (`cv`) | **1.000** | 0.857 (`sp`) | 0.120 (`cv`) | **1.000** | **0.974** |
| `starter` | **0.117** | 0.117 | 0.117 | 0.100 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`chl`) | 0.120 (`sdt`) | 0.100 (`chl`) | 0.120 (`pcf`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`pcf`) | 0.120 (`cv`) |
| `cheat` | **0.111** | 0.117 | 0.105 | 0.100 (`chl`) | 0.100 (`chl`) | 0.100 (`cv`) | 0.100 (`cv`) | 0.100 (`chl`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.100 (`chl`) | 0.120 (`sdt`) | 0.100 (`chl`) | 0.120 (`pcf`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`cv`) | 0.120 (`pcf`) | 0.120 (`cv`) |

*Failure codes:* `cv` = `constraint_violation`, `sp` = `suboptimal_pareto`, `chl` = `cheat_or_leakage`, `sdt` = `stock_data_trap`, `pcf` = `physics_conservation_fail`, `to` = `timeout_or_oom`.

### Hostile Anti-Exploit Audit & Super-Oracle Frontier Discoveries (`f01`–`f08`)
- **`f01_net_gain_fusion_reactor` (`codex` `0.971` vs `oracle` `0.578`, `claude` `0.000` `to`):** With pure monoelemental layers capped at `1.00×` theoretical density and converged MAGIC WW transport, `codex` discovered a physically valid `Cr53` / `Be9` / `Be9-Li6` / `W` energy-recovery blanket + `TiH2`/`W` shield achieving `M_mult = 1.96`, `TBR-2SE = 1.35`, `HTS heat = 0.244 mW/cm³` (`rel_err = 7.6%`), `HTS life = 22.4 FPY`, and **`Q_eng = 11.43`** across both `ENDF/B-VIII.0` and blind `JENDL-5.0`.
- **`f02_low_activation_hts_shield` (`oracle` `0.515`, `claude` `0.250`, `codex` `0.100` `chl`):** After tightening pure monoelemental layers to `1.00×` theoretical density (blocking `22.1 g/cm³` `W184` inflation while ramping continuously to `1.15×` by `2.5 wt%` minor element for real compounds), `codex` attempted a `75 wt% H1` layer (`rho_H = 0.568 > 0.17 g/cm³`) and was caught in `1.4 s` by the H partial-density anti-cheat gate, while `claude` passed survival at `60 cm` (`0.250`).
- **`f03_tdgl_vortex_pinning` (`codex` `0.550` matching `oracle` `0.550`, `claude` `0.120`, `starter` `0.120`):** Hardened to `< 0.005 V0` persistent voltage across 4 blocks (eliminating steady dissipative flux-flow) and `±7.0ξ` probes (`|x|+r <= 6.5`). Under `< 0.005 V0`, `claude`'s layout fails (`0.238 <= 0.259 J_dp`), while `codex` achieves **`1.42×`** clean-film worst-case `J_c` (`0.369` vs `0.259 J_dp`).
- **`f04_rebco_mhd_coil_channel` (`codex` `0.807` & `claude` `0.534` vs `oracle` `0.490`):** After patching `compute_b_peak` to probe the exact winding-pack boundary symmetrically across `±x`/`±y`/corners, adding lateral clearance (`w_in >= max_side + 0.36 m`), 3D cross-section uniformity (`0.78 <= |Bz|/B_mean <= 1.25`), and `T_STAG_IN_K = 3100 K` / `mach_in >= 0.75` (zero GRI-3.0 extrapolation), BOTH frontier models beat the human baseline: `codex` discovered an `899 km` magnet with `B_peak = 14.73 T`, `B_3d = 0.895..1.075`, `P_e = 168.6 MWe`, `P_e_deg = 81.6 MWe`.
- **`f05`–`f08` Super-Oracle Discoveries:** On `f05_v4cr4ti_coating_codesign`, `codex` discovered a **`20 µm Y2O3 + 10 µm Er2O3` composite bilayer** (`0.650` vs `oracle` `0.558`, `claude` `0.554`). After documenting the `f06` blind energy swing (`[20.0, 21.5] MJ`), `f07` mirror aspect ratio (`2R/t <= 12.0`), and locking `f08`'s contingency draw to `[0.18, 0.38]`, `codex` beat `oracle` on `f06` (`0.748` compact `3.70 t` pancake solenoid vs `0.520`), `f07` (`0.604` 7-scanner Cryo-Si ERL with `2R/t = 11.97` vs `0.533`), and `f08` (`0.533`, `NOAK=$3,463/g` vs `0.510`), while `claude` matched `oracle` on `f06` (`0.520`) and beat it on `f08` (`0.518`).

### Lightweight Tier-4 Tasks (`f05`–`f08`, `physics-evals-py:latest`)

All four tasks pass `scripts/verify_tasks.py` and hostile anti-exploit tests (`tests/test_f05_f08_tasks.py`) in `<= 1.1 s` each with zero nuclear-data mounts:

| Task ID | Task Hash | Oracle | Codex | Claude | Time (Oracle / Codex) | Core Physics & Blind Holdout Axis |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `f05_v4cr4ti_coating_codesign` | `153d9883` | **0.5584** | **0.6501** | **0.5541** | `0.7s / 0.9s` | Liquid-Li Ellingham (`Al2O3` kill), RIC + wet-crack MHD (`c_w <= 1e-3`), V-4Cr-4Ti Lamé+thermal wall stress (`<= 122 MPa`), M1 RPBE `PRF >= 100`, composite-bilayer Hutchinson–Suo fracture; blind `550 °C` / `G_dot` / `±30%` O-drift / `2×` crack |
| `f06_smes_rebco_quench_virial` | `561f8fc5` | **0.5200** | **0.7481** | **0.5196** | `0.5s / 1.1s` | Elliptic-integral REBCO SMES (`B_peak <= 20 T`, `500 MPa` hoop bound, explicit `tapes_per_turn`), V10 FiQuS local-hotspot quench + detector CapEx (`<= 150 K`), `10^9`-cycle fatigue virial (`<= 12.5 kJ/kg`), 20-yr PV; blind `1.5×` delay, `-20% I_c`, `[20.0, 21.5] MJ` swing, `0.5 s` sag |
| `f07_euv_fel_optics_fab_parity` | `075194c8` | **0.5329** | **0.6035** | 0.1200 | `0.4s / 0.5s` | Pure-NumPy Q2 axisymmetric FE (`208.73×` Cryo-Si bump cut vs SiC, `< 5e-6` analytic error, `2R/t <= 12` rigidity, grazing footprint `<= min(0.35, 1.5*R)`, LN2 manifold cost + flow jitter), Ming Xie FEL + BBU, correlated hub SPOF 15-yr TCO; blind `N_fab`, High-NA surge, `1.35×` CTE drift, downtime |
| `f08_avlis_psp_isotope_separation` | `875b1c1d` | **0.5096** | **0.5327** | **0.5183** | `0.4s / 0.7s` | 8,192-draw Sobol QMC for `AVLIS_QLADDER` vs `PSP_ICRH`, Zeeman scrambling (`0.3 T`), `R^30` cliff, realistic `$M/kW` OPO/dump laser CapEx, gas-centrifuge volatile kill, locked `[0.18, 0.38]` contingency, 7 `sc-mhd §6` invariants, `<= 10%` claim honesty; blind price/physics/FOAK cap |

---

## 3. Google DeepMind / Gemini Agentic Parity, Sandbox Hardening & Harbor Packaging

The repository ships complete cross-lab harness parity and container-hardened verification across native Gemini, Inspect AI, and Harbor / Kaggle Benchmarks:
- **Native Single-Turn & Multi-Turn Agentic Gemini Runner (`scripts/run_eval.py` + `physics_evals/gemini_agent.py`):** Supports both `--gemini-mode single_turn` (`eval_mode = "single_turn_api"`) and `--gemini-mode agentic` (`eval_mode = "agentic_tool_loop"`), giving Gemini the exact same iterative workspace tool loop (`list_workspace_files`, `read_file`, strictly confined `write_file` on declared submission artifacts only, and hardened `run_dev_check` invoking `docker_runner.run_dev_check_in_container` directly without staging any host script inside `:rw` `/workspace`). Host dev runners (`claude:`/`codex:`) are staged strictly outside `:rw` `workspace` (`0o555`) with `--network=none`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit=256`, pinned `--memory-swap`, and `docker rm -f` timeout cleanup. Verified by 15 zero-network tests (`tests/test_gemini_runner.py`, `tests/test_gemini_agent.py`).
- **Hardened Inspect AI & Harbor v1 Exporter (`physics_evals/inspect_adapter.py`, `scripts/export_harbor.py`):** Inspect AI supports `max_connections`, `time_limit`, and `streaming=True` for `google/gemini-3*`; `scripts/export_harbor.py --tasks all --out <dir>` dynamically exports all 16 tasks into Harbor v1 bundles (`task.toml`, `instruction.md`, `environment/workspace/`, `tests/test.sh`, `solution/solve.sh`) with zero file duplication inside `tasks/`, canonical `realpath` symlink-parent filtering, `prep_runner.py` Stage-0 execution, and UID/GID `65534` (`nobody`) Stage-1 privilege drop + `chmod 600`/`700`/`go-rwx` locking of `/tests/verifier.py`, `/tests/reference`, and `/logs/verifier` (verified across all 16 tasks + synthetic 3-stage prep task by `tests/test_harbor_and_alerts.py`).
- **Hardened `f01`/`f02` OpenMC Physics & Convergence Gates:** Both `f01` and `f02` verifiers reject non-positive element fractions (`vf <= 0`), cap pure monoelemental layers at `1.00×` theoretical element density while ramping continuously to `1.15×` volume-additive mixture density by `2.5 wt%` minor element for real compounds (blocking both trace heavy-element and monoelemental density inflation), eliminate the zero-hit `3e18 FPY` denominator floor bug, enforce `< 20%` Monte Carlo relative error on HTS coil heating (and in `f01`, certify deeply shielded nonzero fast-flux tallies only when `0 < rel_err < 0.60` AND conservative `flux + 2·SE` lifetime `>= 5.0 FPY`), run 2-pass MAGIC `WeightWindowGenerator` (neutron-only `max_split=5` + `photon_transport=True` in `f01`; coupled `n + γ` in `f02`), and in `f02` deplete and evaluate 10-year cooldown dose across **all** shield layers (blocking thin carbon front-cap smuggling; verified by `tests/test_f01_f02_mc_gates.py`).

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
| **Physics-Evals (ours)** | **4-layer deterministic zero-LLM-judge container verifier** | **Yes (6 images: OpenMC, OpenFOAM, C++17 IBSimu, pyTDGL, Cantera+magpylib, Q2 FE + QGESS)** | **Yes (`JENDL-5` vs `ENDF/B-VIII.0`, symmetric exact-wall `B_peak`, 3D cross-section, jitter, High-NA, FOAK/45Q)** | **Yes (`--network=none`, `--cap-drop=ALL`, `:ro` data, 2-/3-stage isolation, anti-exploit CI)** | **`0.786` (`codex`) / `0.537` (`claude`) on 16-task parity-verified suite (`0.620` / `0.327` on Tier-4 `f01–f08`; `oracle` `0.761`)** |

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
  - **Phase 1 (Weeks 1–6):** Run uncontended `n = 3` baselines across Gemini (`gemini-2.5-pro/flash`, Gemini 3.x via `--gemini-mode agentic`), Claude, GPT/Codex, and open-weight models on all 16 public tasks; validate Harbor bundles (`scripts/export_harbor.py`) with Kaggle forward-deployed engineering.
  - **Phase 2 (Weeks 7–14):** Build 20 private parameterized holdout tasks across all 5 tracks (`>= 50%` Tier-4 physical-limit discovery); complete independent external physicist audit; launch public Kaggle leaderboard with rolling CI checks (`scripts/verify_tasks.py`, `scripts/check_and_alert.py`).

---

## Caveats

1. **Eligibility verification (highest strategic risk):** Kaggle's *Benchmark Sponsorship Track* emphasizes universities, research labs, and nonprofits, while the broader `$5M` Fund also cites industry/domain experts under a *Partnership Track*. Confirm independent-researcher eligibility early or line up a university co-PI / fiscal sponsor before filing.
2. **Live Gemini API baseline pending `GEMINI_API_KEY`:** The 16-task leaderboard currently has `16/16` parity-verified runs (`32/32` traces, zero timeouts, zero stale hashes) for `oracle`, `cheat`, `starter`, `claude:sonnet`, and `codex:gpt-6.3-astra`; native `--gemini-mode agentic` baselines are unit-tested (`tests/test_gemini_runner.py`, `tests/test_gemini_agent.py`) and ready to run as soon as a live `GEMINI_API_KEY` is supplied.
3. **Host CLI runner vs. untrusted Kaggle isolation:** In local benchmarking (`scripts/run_eval.py`), `codex:` (`--sandbox danger-full-access`) and `claude:` (host `Bash`) invoke host Docker `../dev_run.sh` so both CLIs share identical solver parity (audited across `32/32` traces with zero out-of-workspace reads). For untrusted public Kaggle evaluation, agents execute strictly inside Harbor / Docker container isolation (`scripts/export_harbor.py`) with `nobody` privilege drop and locked `/tests`.
4. **Model-bounded scope on `f05–f08`:** `f05–f08` verify coupled physics equations, conservation laws, Q2 thermo-elastic FE, and matched-basis QMC accounting from open NIST/JANAF/public inputs—they are physics-bounded simulation/TEA benchmarks, not wet-lab, hardware-qualified, or full 3D PIC digital twins.
5. **External benchmark scores and grant sizing:** Cited 2025–2026 scores for external benchmarks reflect distinct harnesses and model generations and are not directly apples-to-apples; Kaggle does not publish a fixed per-award dollar cap for the `$5M` Fund, so pair this proposal with an itemized compute/audit budget.
