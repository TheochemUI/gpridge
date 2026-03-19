// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "IDPP.h"

#include <algorithm>
#include <cmath>

namespace gpr {
namespace neb {

Eigen::MatrixXd pairwiseDistances(const Eigen::VectorXd& x, int n_atoms)
{
    Eigen::MatrixXd d(n_atoms, n_atoms);
    d.setZero();
    for (int i = 0; i < n_atoms; ++i) {
        for (int j = i + 1; j < n_atoms; ++j) {
            double dx = x(3 * j) - x(3 * i);
            double dy = x(3 * j + 1) - x(3 * i + 1);
            double dz = x(3 * j + 2) - x(3 * i + 2);
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            d(i, j) = r;
            d(j, i) = r;
        }
    }
    return d;
}

double idppEnergy(const Eigen::VectorXd& x, const Eigen::MatrixXd& d_target,
                  int n_atoms)
{
    double energy = 0.0;
    for (int i = 0; i < n_atoms; ++i) {
        for (int j = i + 1; j < n_atoms; ++j) {
            double dx = x(3 * j) - x(3 * i);
            double dy = x(3 * j + 1) - x(3 * i + 1);
            double dz = x(3 * j + 2) - x(3 * i + 2);
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            r = std::max(r, 1e-4);

            double diff = r - d_target(i, j);
            double weight = 1.0 / (r * r * r * r);
            energy += 0.5 * weight * diff * diff;
        }
    }
    return energy;
}

Eigen::VectorXd idppGradient(const Eigen::VectorXd& x,
                              const Eigen::MatrixXd& d_target, int n_atoms)
{
    Eigen::VectorXd grad = Eigen::VectorXd::Zero(3 * n_atoms);

    for (int i = 0; i < n_atoms; ++i) {
        for (int j = i + 1; j < n_atoms; ++j) {
            double dx = x(3 * j) - x(3 * i);
            double dy = x(3 * j + 1) - x(3 * i + 1);
            double dz = x(3 * j + 2) - x(3 * i + 2);
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            r = std::max(r, 1e-4);

            double diff = r - d_target(i, j);
            double r4 = r * r * r * r;

            // dE/dr = (diff * (1 - 2*diff/r)) / r^4
            double dEdr = diff * (1.0 - 2.0 * diff / r) / r4;

            // Chain rule: dE/dx_i = dE/dr * d(r)/dx_i = dE/dr * (x_i - x_j)/r
            // Gradient (positive): atom i gets +dEdr*(x_i-x_j)/r
            for (int d = 0; d < 3; ++d) {
                double dr_d = x(3 * i + d) - x(3 * j + d);
                double g_contribution = dEdr * dr_d / r;
                grad(3 * i + d) += g_contribution;
                grad(3 * j + d) -= g_contribution;
            }
        }
    }
    return grad;
}

std::vector<Eigen::VectorXd>
idppInterpolation(const Eigen::VectorXd& initial,
                  const Eigen::VectorXd& final_state, int n_images,
                  int n_atoms, int max_iter, double force_tol,
                  double step_size)
{
    // Compute endpoint distance matrices
    Eigen::MatrixXd d_init = pairwiseDistances(initial, n_atoms);
    Eigen::MatrixXd d_final = pairwiseDistances(final_state, n_atoms);

    std::vector<Eigen::VectorXd> images(n_images);

    for (int img = 0; img < n_images; ++img) {
        double t = static_cast<double>(img + 1) / (n_images + 1);
        Eigen::MatrixXd d_target = (1.0 - t) * d_init + t * d_final;

        // Start from linear interpolation
        Eigen::VectorXd x = (1.0 - t) * initial + t * final_state;

        // Steepest descent on IDPP energy
        for (int iter = 0; iter < max_iter; ++iter) {
            Eigen::VectorXd g = idppGradient(x, d_target, n_atoms);
            double g_norm = g.norm();
            if (g_norm < force_tol) break;

            // Clip step
            double step = std::min(step_size, step_size / g_norm);
            x -= step * g;
        }

        images[img] = x;
    }

    return images;
}

std::vector<Eigen::VectorXd>
collectiveIdppInterpolation(const Eigen::VectorXd& initial,
                            const Eigen::VectorXd& final_state, int n_images,
                            int n_atoms, double spring_constant, int max_iter,
                            double force_tol, double step_size)
{
    int d = initial.size();
    Eigen::MatrixXd d_init = pairwiseDistances(initial, n_atoms);
    Eigen::MatrixXd d_final = pairwiseDistances(final_state, n_atoms);

    // Build full path: [initial, img_1, ..., img_n, final]
    std::vector<Eigen::VectorXd> path(n_images + 2);
    path[0] = initial;
    path[n_images + 1] = final_state;

    for (int img = 0; img < n_images; ++img) {
        double t = static_cast<double>(img + 1) / (n_images + 1);
        path[img + 1] = (1.0 - t) * initial + t * final_state;
    }

    // Collective optimization with IDPP + spring forces
    for (int iter = 0; iter < max_iter; ++iter) {
        double max_force = 0.0;

        for (int img = 1; img <= n_images; ++img) {
            double t = static_cast<double>(img) / (n_images + 1);
            Eigen::MatrixXd d_target = (1.0 - t) * d_init + t * d_final;

            // IDPP force (negative gradient)
            Eigen::VectorXd idpp_force = -idppGradient(path[img], d_target, n_atoms);

            // Tangent (simple: next - prev, normalized)
            Eigen::VectorXd tau = path[img + 1] - path[img - 1];
            double tau_norm = tau.norm();
            if (tau_norm > 1e-10) tau /= tau_norm;

            // Perpendicular IDPP force
            double f_dot_tau = idpp_force.dot(tau);
            Eigen::VectorXd f_perp = idpp_force - f_dot_tau * tau;

            // Spring force (parallel)
            double d_next = (path[img + 1] - path[img]).norm();
            double d_prev = (path[img] - path[img - 1]).norm();
            Eigen::VectorXd f_spring = spring_constant * (d_next - d_prev) * tau;

            // Total NEB force
            Eigen::VectorXd f_total = f_perp + f_spring;

            // Steepest descent step
            double f_norm = f_total.norm();
            max_force = std::max(max_force, f_norm);
            double step = std::min(step_size, step_size / (f_norm + 1e-10));
            path[img] += step * f_total;
        }

        if (max_force < force_tol) break;
    }

    // Extract intermediate images
    std::vector<Eigen::VectorXd> result(n_images);
    for (int i = 0; i < n_images; ++i) {
        result[i] = path[i + 1];
    }
    return result;
}

}  // namespace neb
}  // namespace gpr
