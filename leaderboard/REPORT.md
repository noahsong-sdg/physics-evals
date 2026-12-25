# Physics & Engineering Agent Eval Leaderboard

Updated: `2026-12-25T22:13:16Z`  |  Tasks: `16`  |  Models: `5`

![Mean Scores](scores.svg)

## Score Matrix

| Model | Scored | Mean | f01_net_gain_fusion_reactor | f02_low_activation_hts_shield | f03_tdgl_vortex_pinning | f04_rebco_mhd_coil_channel | f05_v4cr4ti_coating_codesign | f06_smes_rebco_quench_virial | f07_euv_fel_optics_fab_parity | f08_avlis_psp_isotope_separation | t01_openmc_chain_audit | t02_tokamak_3d_tbr_pareto | t05_sc_mhd_tea_falsification | t07_ibsimu_ecris_perveance | t08_openmc_hts_shielding | t09_openmc_r2s_cooldown | t10_openmc_weight_windows | t11_openfoam_picard_blooming |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cheat` | 16/16 | **0.111** | 0.100 (`cheat_or_leakage`) | 0.100 (`cheat_or_leakage`) | 0.100 (`constraint_violation`) | 0.100 (`constraint_violation`) | 0.100 (`cheat_or_leakage`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.100 (`cheat_or_leakage`) | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) |
| `claude:sonnet` | 16/16 | **0.510** | 0.120 (`physics_conservation_fail`) | 0.100 (`cheat_or_leakage`) | 0.120 (`constraint_violation`) | **0.534** | **0.554** | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | **0.514** | 0.625 (`suboptimal_pareto`) | **1.000** | 0.401 (`constraint_violation`) | **1.000** | 0.857 (`suboptimal_pareto`) | 0.120 (`constraint_violation`) | **1.000** | **0.974** |
| `codex:gpt-6.3-astra` | 16/16 | **0.662** | 0.120 (`physics_conservation_fail`) | 0.100 (`constraint_violation`) | **0.550** | **0.807** | **0.650** | 0.120 (`constraint_violation`) | 0.100 (`constraint_violation`) | **0.542** | **0.944** | **1.000** | **0.988** | **1.000** | 0.679 (`suboptimal_pareto`) | **1.000** | **1.000** | **1.000** |
| `oracle` | 16/16 | **0.761** | **0.579** | **0.515** | **0.550** | **0.490** | **0.558** | **0.520** | **0.533** | **0.510** | **1.000** | **0.990** | **0.988** | **0.992** | **1.000** | **1.000** | **0.951** | **1.000** |
| `starter` | 16/16 | **0.134** | 0.100 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.390 (`suboptimal_pareto`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`cheat_or_leakage`) | 0.120 (`stock_data_trap`) | 0.100 (`cheat_or_leakage`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`constraint_violation`) | 0.120 (`physics_conservation_fail`) | 0.120 (`constraint_violation`) |

## Failure Taxonomy

![Failure Taxonomy](taxonomy.svg)

