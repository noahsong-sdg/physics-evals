"""Fast local dev check for t13_mhd_fci_interface."""

from __future__ import annotations

from mhd_core import Section
from mhd_interface import solve_interface_network


def main() -> int:
    sec_a = Section(tube=True, crack="none", n=16, liner=500.0)
    sec_b = Section(tube=True, crack="ring", n=16, liner=500.0)
    # 1. Identical-duct control
    same = solve_interface_network(sec_a, Section(tube=True, crack="none", n=16, liner=500.0), speed=0.75, lengths=(0.10,), nz=12, B=10.0)[0]
    print(f"Identical duct: return_Pa = {same['return_Pa']:.6e} Pa (should be ~0)")
    # 2. Axial mesh refinement check on ring-cracked duct
    for nz in (12, 128, 384):
        res = solve_interface_network(sec_a, sec_b, speed=0.75, lengths=(0.10,), nz=nz, B=10.0)[0]
        print(f"Ring crack (n=16, nz={nz:3d}): plane={res['plane_Pa']/1e6:.5f} MPa  return={res['return_Pa']/1e6:.5f} MPa  total={res['total_Pa']/1e6:.5f} MPa")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
