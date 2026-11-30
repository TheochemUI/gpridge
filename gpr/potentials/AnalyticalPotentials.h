// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file AnalyticalPotentials.h
 * @brief Analytical test potentials for benchmarking GP-accelerated methods.
 *
 * LJ (Lennard-Jones) and LEPS (collinear A+BC reaction) potentials with
 * exact energy and gradient, ported from ChemGP potentials.rs, and the
 * Muller-Brown surface from rgpot's built-in models. rgpot's Lennard-Jones
 * is shifted at a cutoff and its LEPS presets are fitted to H + H2, H + Cl2
 * and F + H2, so neither is the model here. This header is not installed.
 */

#ifndef GPR_POTENTIALS_ANALYTICALPOTENTIALS_H_
#define GPR_POTENTIALS_ANALYTICALPOTENTIALS_H_

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "rgpot/Models/ModelCapi.h"

namespace gpr {
namespace potentials {

/**
 * @brief Lennard-Jones energy and gradient for N atoms in 3D.
 *
 * @param x Flat coordinate vector [x1,y1,z1,x2,y2,z2,...], size 3*N
 * @param epsilon LJ well depth
 * @param sigma LJ zero-crossing distance
 * @return (energy, gradient) pair
 */
inline std::pair<double, std::vector<double>> lj_energy_gradient(
    const std::vector<double>& x, double epsilon = 1.0, double sigma = 1.0)
{
    int n = static_cast<int>(x.size()) / 3;
    double e = 0.0;
    std::vector<double> g(x.size(), 0.0);

    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double dx = x[3 * j] - x[3 * i];
            double dy = x[3 * j + 1] - x[3 * i + 1];
            double dz = x[3 * j + 2] - x[3 * i + 2];
            double r2 = dx * dx + dy * dy + dz * dz;

            double sr2 = sigma * sigma / r2;
            double sr6 = sr2 * sr2 * sr2;
            double sr12 = sr6 * sr6;

            e += 4.0 * epsilon * (sr12 - sr6);

            double f_over_r2 = (24.0 * epsilon / r2) * (2.0 * sr12 - sr6);

            // Gradient dE/dR (not force): dE/dR_i = -F_i
            for (int d = 0; d < 3; ++d) {
                double rij_d = x[3 * j + d] - x[3 * i + d];
                g[3 * i + d] += f_over_r2 * rij_d;
                g[3 * j + d] -= f_over_r2 * rij_d;
            }
        }
    }

    return {e, g};
}

/**
 * @brief Muller-Brown 2D potential.
 *
 * Three minima and two saddle points on a 2D surface. Classic benchmark
 * for NEB and dimer methods. Evaluated by rgpot's built-in model with the
 * published parameters (K. Muller and L. D. Brown, Theoret. Chim. Acta 53,
 * 75 (1979)).
 *
 * @param xy 2-element vector [x, y]
 * @return (energy, gradient) pair; a failed evaluation is a NaN energy
 */
inline std::pair<double, std::vector<double>> muller_brown_energy_gradient(
    const std::vector<double>& xy)
{
    // One model per thread: the handle carries rgpot's evaluation state.
    struct Model {
        rgpot_builtin_model* handle =
            rgpot_builtin_model_new(RGPOT_BUILTIN_MULLER_BROWN);
        ~Model()
        {
            rgpot_builtin_model_free(handle);
        }
    };
    thread_local Model model;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    double energy = nan;
    double force[2] = {nan, nan};
    if (model.handle == nullptr || xy.size() < 2 ||
        rgpot_builtin_model_calculate(model.handle, 1, xy.data(), &energy,
                                      force) != 0)
        return {nan, {nan, nan}};
    return {energy, {-force[0], -force[1]}};
}

// Known stationary points of Muller-Brown
constexpr double MULLER_BROWN_MINIMA[3][2] = {
    {-0.558224, 1.441726},
    {0.623499, 0.028038},
    {-0.050011, 0.466694},
};

constexpr double MULLER_BROWN_SADDLES[2][2] = {
    {-0.822002, 0.624313},
    {0.212487, 0.292988},
};

/**
 * @brief LEPS (London-Eyring-Polanyi-Sato) potential for collinear A+BC.
 *
 * 2D potential in (r_AB, r_BC) coordinates for the collinear reaction
 * A + BC -> AB + C. Classic benchmark for NEB and dimer methods.
 *
 * @param r 2-element vector [r_AB, r_BC]
 * @return (energy, gradient) pair
 */
inline std::pair<double, std::vector<double>> leps_energy_gradient(
    const std::vector<double>& r)
{
    constexpr double alpha = 1.942, r_e = 0.742;
    constexpr double D_ab = 4.746, D_bc = 4.746, D_ac = 3.445;
    constexpr double S_ab = 0.05, S_bc = 0.30, S_ac = 0.05;

    auto qj = [&](double rr,
                  double d) -> std::tuple<double, double, double, double> {
        double v = alpha * (rr - r_e);
        double ev = std::exp(-v);
        double e2v = std::exp(-2.0 * v);
        double q = 0.5 * d * (1.5 * e2v - ev);
        double dq = 0.5 * d * alpha * (-3.0 * e2v + ev);
        double j = 0.25 * d * (e2v - 6.0 * ev);
        double dj = 0.25 * d * alpha * (-2.0 * e2v + 6.0 * ev);
        return {q, dq, j, dj};
    };

    double r_ab = r[0], r_bc = r[1];
    double r_ac = r_ab + r_bc;

    auto [q_ab, dq_ab, j_ab, dj_ab] = qj(r_ab, D_ab);
    auto [q_bc, dq_bc, j_bc, dj_bc] = qj(r_bc, D_bc);
    auto [q_ac, dq_ac, j_ac, dj_ac] = qj(r_ac, D_ac);

    double op_ab = 1.0 / (1.0 + S_ab);
    double op_bc = 1.0 / (1.0 + S_bc);
    double op_ac = 1.0 / (1.0 + S_ac);

    double qs = q_ab * op_ab + q_bc * op_bc + q_ac * op_ac;

    double j_ab_s = j_ab * op_ab;
    double j_bc_s = j_bc * op_bc;
    double j_ac_s = j_ac * op_ac;

    double js = j_ab_s * j_ab_s + j_bc_s * j_bc_s + j_ac_s * j_ac_s -
                j_ab_s * j_bc_s - j_bc_s * j_ac_s - j_ab_s * j_ac_s;
    double sqrt_j = std::sqrt(std::max(js, 1e-30));

    double e = qs - sqrt_j;

    // Gradients
    double dj_ab_s = dj_ab * op_ab;
    double dj_bc_s = dj_bc * op_bc;
    double dj_ac_s = dj_ac * op_ac;

    double djs_d_ab = dj_ab_s * (2.0 * j_ab_s - j_bc_s - j_ac_s);
    double djs_d_bc = dj_bc_s * (2.0 * j_bc_s - j_ab_s - j_ac_s);
    double djs_d_ac = dj_ac_s * (2.0 * j_ac_s - j_bc_s - j_ab_s);

    double de_d_ab = dq_ab * op_ab - 0.5 / sqrt_j * djs_d_ab;
    double de_d_bc = dq_bc * op_bc - 0.5 / sqrt_j * djs_d_bc;
    double de_d_ac = dq_ac * op_ac - 0.5 / sqrt_j * djs_d_ac;

    // Chain rule: r_AC = r_AB + r_BC
    double g_r_ab = de_d_ab + de_d_ac;
    double g_r_bc = de_d_bc + de_d_ac;

    return {e, {g_r_ab, g_r_bc}};
}

// Known LEPS stationary points
constexpr double LEPS_REACTANT[2] = {0.742, 4.0};
constexpr double LEPS_PRODUCT[2] = {4.0, 0.742};
constexpr double LEPS_SADDLE[2] = {0.929, 0.929};  // approximate

}  // namespace potentials
}  // namespace gpr

#endif  // GPR_POTENTIALS_ANALYTICALPOTENTIALS_H_
