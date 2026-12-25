"""Fast local dev check for t14_r2s_spectral_split."""

from __future__ import annotations

import openmc.stats as s
from r2s_stratified import split_photon_dist


def main() -> int:
    # Nested Mixture: intense soft X-ray emitter + trace hard-gamma emitter + straddling Tabular
    d_soft = s.Discrete([20.0e3, 60.0e3, 800.0e3], [990.0, 9.0, 1.0])
    d_hard = s.Discrete([1.17e6, 1.33e6], [10.0, 10.0])
    d_tab = s.Tabular([20.0e3, 100.0e3, 400.0e3], [2.0e-4, 1.0e-4, 0.0], interpolation="linear-linear")
    mix = s.Mixture([1.0, 0.05, 0.2], [d_soft, d_hard, d_tab])

    d_lo, r_lo, d_hi, r_hi = split_photon_dist(mix, e_cut_ev=100.0e3)
    tot = float(mix.integral())
    mean_ref = float(mix.mean())
    int_lo = float(d_lo.integral()) if d_lo is not None else 0.0
    int_hi = float(d_hi.integral()) if d_hi is not None else 0.0
    m_lo = float(d_lo.mean()) if d_lo is not None else 0.0
    m_hi = float(d_hi.mean()) if d_hi is not None else 0.0
    mean_rec = (int_lo * m_lo + int_hi * m_hi) / max(int_lo + int_hi, 1e-30)

    print(f"Orig: integral={tot:.4f}, mean={mean_ref/1e3:.2f} keV")
    print(f"Split: r_lo={r_lo:.4f} (d_lo.integral={int_lo:.4f}), r_hi={r_hi:.4f} (d_hi.integral={int_hi:.4f})")
    print(f"Reconstructed mean={mean_rec/1e3:.2f} keV (rel_err={abs(mean_rec-mean_ref)/mean_ref:.3%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
