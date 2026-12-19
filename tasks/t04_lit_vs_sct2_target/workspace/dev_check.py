"""Fast (<3s) local dev check for t04_lit_vs_sct2_target."""

from __future__ import annotations

from target_diagnosis import evaluate_cyclic_ac227, select_feasible_design, solve_transient_composite

SAMPLE_TARGETS = [
    {
        "target_id": "LiT_mech",
        "h_film_m": 6.0e-6, "h_sub_m": 1.5e-3,
        "k_film": 4.2, "rho_film": 820.0, "cp_film": 4200.0,
        "k_sub": 120.0, "rho_sub": 10200.0, "cp_sub": 255.0,
        "h_contact_w_m2k": 25.0e3, "h_cool_w_m2k": 75.0e3, "t_cool_c": 40.0,
        "t_limit_c": 420.0, "sigma_limit_mpa": 1.0e9,
        "e_mod_gpa": 50.0, "nu": 0.25, "alpha_film": 42.0e-6, "alpha_sub": 5.0e-6,
        "creep_relief": 0.05, "yield_n_per_kw": 7.51e11,
        "power_kw": 20.0, "spot_area_m2": 7.068e-4, "dwell_s": 2.9e-4, "orbit_s": 0.01333, "rp_um": 3.10,
    },
    {
        "target_id": "ScT2_pvd",
        "h_film_m": 6.0e-6, "h_sub_m": 1.5e-3,
        "k_film": 15.0, "rho_film": 3400.0, "cp_film": 900.0,
        "k_sub": 385.0, "rho_sub": 8960.0, "cp_sub": 385.0,
        "h_contact_w_m2k": 20.0e6, "h_cool_w_m2k": 75.0e3, "t_cool_c": 40.0,
        "t_limit_c": 450.0, "sigma_limit_mpa": 350.0,
        "e_mod_gpa": 130.0, "nu": 0.28, "alpha_film": 11.4e-6, "alpha_sub": 16.5e-6,
        "creep_relief": 1.0, "yield_n_per_kw": 5.85e11,
        "power_kw": 50.0, "spot_area_m2": 7.068e-4, "dwell_s": 2.9e-4, "orbit_s": 0.01333, "rp_um": 2.65,
    },
]

SAMPLE_COOLANTS = [
    {"coolant_id": "H2O", "rate_n2n_ra225_s": 1.4e10, "rate_ng_ac227_s": 6.8e10, "yield_factor": 1.00},
    {"coolant_id": "NaK_vault_B4C_Cd", "rate_n2n_ra225_s": 1.35e10, "rate_ng_ac227_s": 2.1e9, "yield_factor": 0.96},
]


def main() -> None:
    for t in SAMPLE_TARGETS:
        print(t["target_id"], "->", solve_transient_composite(t))
    for c in SAMPLE_COOLANTS:
        print(c["coolant_id"], "->", evaluate_cyclic_ac227(c))
    print("Selection ->", select_feasible_design(SAMPLE_TARGETS, SAMPLE_COOLANTS, 200.0))


if __name__ == "__main__":
    main()
