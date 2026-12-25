# Physics & Engineering Agent Eval Leaderboard

Updated: `2026-12-25T04:08:58Z`  |  Tasks: `15`  |  Models: `5`

![Mean Scores](scores.svg)

## Score Matrix

| Model | Mean | t01_openmc_chain_audit | t02_tokamak_3d_tbr_pareto | t03_liquid_li_ceiling | t04_lit_vs_sct2_target | t05_sc_mhd_tea_falsification | t06_openfoam_gas_jet_blooming | t07_ibsimu_ecris_perveance | t08_openmc_hts_shielding | t09_openmc_r2s_cooldown | t10_openmc_weight_windows | t11_openfoam_picard_blooming | t12_ibsimu_electrode_cad | t13_mhd_fci_interface | t14_r2s_spectral_split | t15_mirror_plasma_closure |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cheat` | **0.117** | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) | 0.100 (`cheat_or_leakage`) | 0.120 (`physics_conservation_fail`) | 0.120 (`physics_conservation_fail`) | 0.120 (`physics_conservation_fail`) |
| `claude:sonnet` | **0.759** | 0.625 (`suboptimal_pareto`) | 0.100 (`schema_error`) | **0.983** | **0.996** | 0.705 (`suboptimal_pareto`) | **1.000** | **1.000** | 0.857 (`suboptimal_pareto`) | 0.120 (`constraint_violation`) | 0.000 (`timeout_or_oom`) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| `codex:gpt-6.3-astra` | **0.897** | 0.823 (`suboptimal_pareto`) | **1.000** | **0.983** | **0.996** | **0.988** | **1.000** | 0.884 (`suboptimal_pareto`) | 0.786 (`suboptimal_pareto`) | **1.000** | **1.000** | 0.000 (`schema_error`) | **1.000** | **1.000** | **1.000** | **1.000** |
| `oracle` | **0.995** | **1.000** | **0.990** | **1.000** | **1.000** | **0.988** | **1.000** | **0.992** | **1.000** | **1.000** | **0.951** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| `starter` | **0.123** | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) | 0.150 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) | 0.150 (`physics_conservation_fail`) | 0.120 (`physics_conservation_fail`) | 0.120 (`physics_conservation_fail`) | 0.120 (`physics_conservation_fail`) |

## Failure Taxonomy

![Failure Taxonomy](taxonomy.svg)

