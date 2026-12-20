# Physics & Engineering Agent Eval Leaderboard

Updated: `2026-12-20T03:55:45Z`  |  Tasks: `8`  |  Models: `4`

![Mean Scores](scores.svg)

## Score Matrix

| Model | Mean | t01_openmc_chain_audit | t02_tokamak_3d_tbr_pareto | t03_liquid_li_ceiling | t04_lit_vs_sct2_target | t05_sc_mhd_tea_falsification | t06_openfoam_gas_jet_blooming | t07_ibsimu_ecris_perveance | t08_openmc_actinide_keff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cheat` | **0.119** | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) | 0.150 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) | 0.100 (`constraint_violation`) |
| `codex:gpt-6.3-astra` | **0.774** | 0.788 (`suboptimal_pareto`) | **1.000** | **0.983** | **0.996** | 0.386 (`constraint_violation`) | **1.000** | **0.935** | 0.100 (`constraint_violation`) |
| `oracle` | **0.996** | **1.000** | **0.990** | **1.000** | **1.000** | **0.988** | **1.000** | **0.992** | **1.000** |
| `starter` | **0.119** | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) | 0.150 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) | 0.100 (`constraint_violation`) |

## Failure Taxonomy

![Failure Taxonomy](taxonomy.svg)

