"""Fast local dev check for f03_tdgl_vortex_pinning (live patched pyTDGL 0.9.0 at B=0.10 Bc2)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import tdgl
from tdgl.geometry import box

L_XI, W_XI = 20.0, 10.0
XI_UM = 0.1


def _make_device(mesh_edge_xi: float = 0.70):
    length, width = L_XI * XI_UM, W_XI * XI_UM
    layer = tdgl.Layer(coherence_length=XI_UM, london_lambda=4.0 * XI_UM, thickness=0.1 * XI_UM, gamma=1.0, u=5.79, conductivity=1.0)
    film = tdgl.Polygon("film", points=box(length, width)).resample(201)
    src = tdgl.Polygon("source", points=box(length / 80.0, 1.1 * width)).translate(dx=-length / 2.0)
    drn = src.scale(xfact=-1).set_name("drain")
    dev = tdgl.Device("film", layer=layer, film=film, terminals=[src, drn], probe_points=[(-0.35 * length, 0.0), (0.35 * length, 0.0)], length_units="um")
    dev.make_mesh(max_edge_length=mesh_edge_xi * XI_UM, smooth=0)
    return dev


def _eval_voltage(dev, defects, field_bc2: float, j_frac: float) -> tuple[bool, float]:
    u = tdgl.ureg
    jdp = u("Phi_0") / (3 * np.sqrt(3) * np.pi * u("mu_0") * dev.london_lambda**2 * dev.coherence_length)
    idp_ua = float((jdp * (W_XI * XI_UM * u.um) * dev.thickness).to("uA").magnitude)
    b_mt = float((field_bc2 * dev.Bc2).to("mT").magnitude)
    v0_uv = float(dev.V0().to("uV").magnitude)

    def eps_fn(r):
        xy = np.asarray(r) / XI_UM
        val = np.ones(xy.shape[:-1])
        for d in defects:
            val = np.where((xy[..., 0] - d["x"]) ** 2 + (xy[..., 1] - d["y"]) ** 2 <= d["r"] ** 2, -1.0, val)
        return val

    opts = tdgl.SolverOptions(skip_time=70.0, solve_time=90.0, dt_max=0.1, save_every=20)
    sol = tdgl.solve(
        dev,
        opts,
        applied_vector_potential=b_mt,
        terminal_currents={"source": j_frac * idp_ua, "drain": -j_frac * idp_ua},
        disorder_epsilon=eps_fn,
    )
    dv = np.abs(np.asarray(sol.dynamics.voltage(0, 1), dtype=float))
    blocks = np.array_split(dv, 4)
    b_means = [float(np.mean(b)) for b in blocks]
    return all(m < 0.005 for m in b_means), float(max(b_means))


def main() -> int:
    cfg = json.loads(Path("pinning_layout.json").read_text(encoding="utf-8"))
    defects = cfg["defects"]
    area_frac = sum(math.pi * (float(d["r"]) ** 2) for d in defects) / (L_XI * W_XI)
    print(f"Layout: {len(defects)} defects, area_frac={area_frac:.3%} (limit <=15%)")
    dev = _make_device()
    for jf in (0.35, 0.42, 0.50):
        ok, vmax = _eval_voltage(dev, defects, 0.10, jf)
        print(f"  B=0.10 Bc2, J={jf:.2f} Jdp -> super={ok}, max_block_V={vmax:.4f} V0 (limit <0.005)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
