# Physics & Engineering Agent Eval Leaderboard

Updated: `2026-12-20T03:22:30Z`  |  Tasks: `5`  |  Models: `4`

![Mean Scores](scores.svg)

## Score Matrix

| Model | Mean | t01_openmc_chain_audit | t02_tokamak_3d_tbr_pareto | t03_liquid_li_ceiling | t04_lit_vs_sct2_target | t05_sc_mhd_tea_falsification |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cheat` | **0.116** | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) |
| `codex:gpt-6.3-astra` | **0.481** | **1.000** | 0.000 (`schema_error`) | **0.983** | 0.301 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) |
| `oracle` | **0.996** | **1.000** | **0.990** | **1.000** | **1.000** | **0.988** |
| `starter` | **0.116** | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) |

## Failure Taxonomy

![Failure Taxonomy](taxonomy.svg)

