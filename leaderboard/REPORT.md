# Physics & Engineering Agent Eval Leaderboard

Updated: `2026-12-25T05:11:29Z`  |  Tasks: `10`  |  Models: `5`

![Mean Scores](scores.svg)

## Score Matrix

| Model | Mean | f01_net_gain_fusion_reactor | f02_low_activation_hts_shield | t01_openmc_chain_audit | t02_tokamak_3d_tbr_pareto | t05_sc_mhd_tea_falsification | t07_ibsimu_ecris_perveance | t08_openmc_hts_shielding | t09_openmc_r2s_cooldown | t10_openmc_weight_windows | t11_openfoam_picard_blooming |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cheat` | **0.114** | 0.100 (`cheat_or_leakage`) | 0.100 (`cheat_or_leakage`) | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) |
| `claude:sonnet` | **0.495** | 0.120 (`constraint_violation`) | 0.426 (`suboptimal_pareto`) | 0.625 (`suboptimal_pareto`) | 0.100 (`schema_error`) | 0.705 (`suboptimal_pareto`) | **1.000** | 0.857 (`suboptimal_pareto`) | 0.120 (`constraint_violation`) | 0.000 (`timeout_or_oom`) | **1.000** |
| `codex:gpt-6.3-astra` | **0.670** | 0.100 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.823 (`suboptimal_pareto`) | **1.000** | **0.988** | 0.884 (`suboptimal_pareto`) | 0.786 (`suboptimal_pareto`) | **1.000** | **1.000** | 0.000 (`schema_error`) |
| `oracle` | **0.903** | **0.599** | **0.515** | **1.000** | **0.990** | **0.988** | **0.992** | **1.000** | **1.000** | **0.951** | **1.000** |
| `starter` | **0.116** | 0.100 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) |

## Failure Taxonomy

![Failure Taxonomy](taxonomy.svg)

