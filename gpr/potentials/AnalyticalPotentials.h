// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file AnalyticalPotentials.h
 * @brief Analytical test potentials for benchmarking GP-accelerated methods.
 *
 * LJ (Lennard-Jones), Muller-Brown (2D), and LEPS (collinear A+BC reaction)
 * potentials with exact energy and gradient. Ported from ChemGP potentials.rs.
 */

#ifndef GPR_POTENTIALS_ANALYTICALPOTENTIALS_H_
#define GPR_POTENTIALS_ANALYTICALPOTENTIALS_H_

#include <cmath>
#include <utility>
#include <vector>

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
inline std::pair<double, std::vector<double>>
lj_energy_gradient(const std::vector<double>& x, double epsilon = 1.0,
                   double sigma = 1.0)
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
 * for NEB and dimer methods.
 *
 * @param xy 2-element vector [x, y]
 * @return (energy, gradient) pair
 */
inline std::pair<double, std::vector<double>>
muller_brown_energy_gradient(const std::vector<double>& xy)
{
    constexpr double A[] = {-200.0, -100.0, -170.0, 15.0};
    constexpr double AA[] = {-1.0, -1.0, -6.5, 0.7};
    constexpr double B[] = {0.0, 0.0, 11.0, 0.6};
    constexpr double CC[] = {-10.0, -10.0, -6.5, 0.7};
    constexpr double X0[] = {1.0, 0.0, -0.5, -1.0};
    constexpr double Y0[] = {0.0, 0.5, 1.5, 1.0};

    double x = xy[0], y = xy[1];
    double e = 0.0, dedx = 0.0, dedy = 0.0;

    for (int k = 0; k < 4; ++k) {
        double dx = x - X0[k];
        double dy = y - Y0[k];
        double exponent = AA[k] * dx * dx + B[k] * dx * dy + CC[k] * dy * dy;
        double term = A[k] * std::exp(exponent);

        e += term;
        dedx += term * (2.0 * AA[k] * dx + B[k] * dy);
        dedy += term * (B[k] * dx + 2.0 * CC[k] * dy);
    }

    return {e, {dedx, dedy}};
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

}  // namespace potentials
}  // namespace gpr

#endif  // GPR_POTENTIALS_ANALYTICALPOTENTIALS_H_
