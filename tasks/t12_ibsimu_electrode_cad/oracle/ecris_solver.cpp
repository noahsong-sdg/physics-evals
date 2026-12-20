#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "geometry.hpp"
#include "func_solid.hpp"
#include "epot_bicgstabsolver.hpp"
#include "epot_efield.hpp"
#include "meshscalarfield.hpp"
#include "vectorfield.hpp"
#include "particledatabase.hpp"
#include "trajectorydiagnostics.hpp"
#include "ibsimu.hpp"

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kQe = 1.602176634e-19;
constexpr double kAmu = 1.66053906660e-27;
constexpr double kMdU = 2.014101778;
constexpr double kMdMeV = 1875.61294257;

static bool solid_pe(double x, double y, double z) {
    (void)z;
    if (x > 0.0060) return false;
    if (x < 0.0035) return (y >= 0.0080);
    return (y >= 0.0040 + std::max(0.0, x - 0.0040));
}
static bool solid_puller(double x, double y, double z) {
    (void)z;
    return (x >= 0.0160 && x <= 0.0200 && y >= 0.0065);
}
static bool solid_supp(double x, double y, double z) {
    (void)z;
    return (x >= 0.0260 && x <= 0.0300 && y >= 0.0080);
}
static bool solid_gnd(double x, double y, double z) {
    (void)z;
    return (x >= 0.0360 && x <= 0.0420 && y >= 0.0090);
}

class SolenoidBField : public VectorField {
    double _b0, _lb;
public:
    SolenoidBField(double b0, double lb) : _b0(b0), _lb(lb) {}
    virtual const Vec3D operator()(const Vec3D &x) const override {
        const double z = x[0], r = x[1], u = z / _lb;
        const double bz = _b0 * std::exp(-u * u);
        return Vec3D(bz, (r * z / (_lb * _lb)) * bz, 0.0);
    }
};
} // namespace

int main(int argc, char **argv) {
    if (argc < 4) return 1;
    const double i_ma = std::atof(argv[1]);
    const double f_neut = std::atof(argv[2]);
    const std::string out_json = argv[3];
    const double v_ext = 30000.0;
    const double v_pull = -2000.0;
    const double v_supp = -4000.0;

    ibsimu.set_message_threshold(MSG_VERBOSE, 0);
    ibsimu.set_thread_count(4);

    const double h = 2.5e-4;
    Geometry geom(MODE_CYL, Int3D(261, 97, 1), Vec3D(0.0, 0.0, 0.0), h);
    geom.set_solid(7, new FuncSolid(solid_pe));
    geom.set_solid(8, new FuncSolid(solid_puller));
    geom.set_solid(9, new FuncSolid(solid_supp));
    geom.set_solid(10, new FuncSolid(solid_gnd));

    geom.set_boundary(1, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(2, Bound(BOUND_DIRICHLET, -v_ext));
    geom.set_boundary(3, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(4, Bound(BOUND_NEUMANN, 0.0));
    geom.set_boundary(7, Bound(BOUND_DIRICHLET, 0.0));
    geom.set_boundary(8, Bound(BOUND_DIRICHLET, v_pull - v_ext));
    geom.set_boundary(9, Bound(BOUND_DIRICHLET, v_supp - v_ext));
    geom.set_boundary(10, Bound(BOUND_DIRICHLET, -v_ext));
    geom.build_mesh();

    EpotField epot(geom);
    MeshScalarField scharge(geom), scharge_ave(geom);
    EpotEfield efield(epot);
    field_extrpl_e efldextrpl[6] = {
        FIELD_EXTRAPOLATE, FIELD_EXTRAPOLATE,
        FIELD_SYMMETRIC_POTENTIAL, FIELD_EXTRAPOLATE,
        FIELD_EXTRAPOLATE, FIELD_EXTRAPOLATE
    };
    efield.set_extrapolation(efldextrpl);
    SolenoidBField bfield(0.0875, 0.025);
    EpotBiCGSTABSolver solver(geom);

    const double Up = 5.0, Ep = 5.0, Tp = 0.0, Ti = 2.0, Te = 5.0;
    InitialPlasma initp(AXIS_X, 0.0040);
    solver.set_initial_plasma(Up, &initp);

    const double r_ap = 0.0040, r_emit = 0.0080 - 0.5 * h;
    const double j_emit = (i_ma * 1e-3) / (kPi * r_ap * r_ap);
    const double v_0 = std::sqrt(2.0 * kQe * Ep / (kMdU * kAmu));
    const double rho_bg_an = j_emit / v_0;
    const double s_scale = std::max(0.0, 1.0 - f_neut);

    ParticleDataBaseCyl pdb(geom);
    bool pmirror[6] = {false, false, true, false, false, false};
    pdb.set_mirror(pmirror);

    const uint32_t nx = geom.size(0), ny = geom.size(1);
    std::vector<double> epot_prev(static_cast<size_t>(nx) * ny, 0.0);
    double final_max_dphi = 0.0;

    for (int it = 0; it < 14; ++it) {
        if (it == 1) {
            const double rho_pdb = pdb.get_rhosum();
            solver.set_pexp_plasma(-(rho_pdb > 0.0 ? rho_pdb : rho_bg_an), Te, Up);
        }
        for (uint32_t i = 0; i < nx; ++i)
            for (uint32_t j = 0; j < ny; ++j)
                epot_prev[static_cast<size_t>(i) * ny + j] = epot(i, j);

        solver.solve(epot, scharge_ave);

        double max_dphi = 0.0;
        for (uint32_t i = 0; i < nx; ++i)
            for (uint32_t j = 0; j < ny; ++j)
                max_dphi = std::max(max_dphi, std::abs(epot(i, j) - epot_prev[static_cast<size_t>(i) * ny + j]));
        final_max_dphi = max_dphi;

        efield.recalculate();
        pdb.clear();
        pdb.add_2d_beam_with_energy(4000, j_emit, 1.0, kMdU, Ep, Tp, Ti, 0.0, 0.0, 0.0, r_emit);
        pdb.iterate_trajectories(scharge, efield, bfield);

        if (f_neut > 0.0) {
            for (uint32_t i = 0; i < nx; ++i) {
                if (i * h > 0.0420) {
                    for (uint32_t j = 0; j < ny; ++j) scharge(i, j) *= s_scale;
                }
            }
        }
        if (it == 0) scharge_ave = scharge;
        else {
            for (uint32_t i = 0; i < nx; ++i)
                for (uint32_t j = 0; j < ny; ++j)
                    scharge_ave(i, j) = 0.5 * scharge_ave(i, j) + 0.5 * scharge(i, j);
        }
    }

    TrajectoryDiagnosticData td_ext, td;
    pdb.trajectories_at_plane(td_ext, AXIS_X, 0.0065, std::vector<trajectory_diagnostic_e>{DIAG_CURR});
    double i_ext = 0.0;
    for (size_t k = 0; k < td_ext.traj_size(); ++k) i_ext += td_ext(k, 0);

    pdb.trajectories_at_plane(td, AXIS_X, 0.0600, std::vector<trajectory_diagnostic_e>{DIAG_R, DIAG_RP, DIAG_AP, DIAG_CURR});
    double i_tr = 0.0, r2_sum = 0.0;
    for (size_t k = 0; k < td.traj_size(); ++k) {
        i_tr += td(k, 3);
        r2_sum += td(k, 3) * td(k, 0) * td(k, 0);
    }
    const double trans_frac = (i_ext > 0.0) ? (i_tr / i_ext) : 0.0;
    const double r_rms_mm = (i_tr > 0.0) ? std::sqrt(r2_sum / i_tr) * 1e3 : 99.0;

    double eps_geo = 99.0;
    if (td.traj_size() >= 2 && i_tr > 0.0) {
        EmittanceConv emit(100, 100, td(0).data(), td(1).data(), td(2).data(), td(3).data());
        eps_geo = emit.epsilon();
    }
    const double g_rel = 1.0 + (v_ext * 1e-6) / kMdMeV;
    const double bg = std::sqrt(std::max(0.0, g_rel * g_rel - 1.0));
    const double eps_n_rms = eps_geo * bg * 1e6;
    const double v_gap = std::abs(v_ext - v_pull);

    std::ofstream ofs(out_json);
    ofs << std::fixed << std::setprecision(6)
        << "{\"i_extracted_ma\":" << (i_ext * 1e3)
        << ",\"transmission\":" << trans_frac
        << ",\"r_rms_mm\":" << r_rms_mm
        << ",\"eps_n_rms_pi_mm_mrad\":" << eps_n_rms
        << ",\"rel_dphi\":" << (final_max_dphi / std::max(v_gap, 1.0))
        << "}\n";
    return 0;
}
