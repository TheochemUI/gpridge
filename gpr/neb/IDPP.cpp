// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "IDPP.h"

#include <algorithm>
#include <cmath>
#include <deque>

#include "gpr/optimization/LBFGS.h"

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

namespace {

// Compute the chain NEB-style force vector for the collective IDPP
// relax. Returns a flat vector of length D_img * (N-2) holding
// f_perp_i + f_spring_i for every interior image i in [1..N-2],
// and writes max_force_out with max over images of ||f_i||.
Eigen::VectorXd computeChainIDPPForce(
    const std::vector<Eigen::VectorXd>& path, int n_atoms,
    const Eigen::MatrixXd& d_init, const Eigen::MatrixXd& d_final,
    double spring_constant, double& max_force_out)
{
    const int N = static_cast<int>(path.size());
    const int D = static_cast<int>(path[1].size());
    const int n_int = N - 2;
    Eigen::VectorXd chain_force(n_int * D);
    chain_force.setZero();
    max_force_out = 0.0;
    for (int img = 1; img < N - 1; ++img) {
        const double t = static_cast<double>(img)
                         / static_cast<double>(N - 1);
        Eigen::MatrixXd d_target = (1.0 - t) * d_init + t * d_final;
        Eigen::VectorXd idpp_force =
            -idppGradient(path[img], d_target, n_atoms);

        Eigen::VectorXd tau = path[img + 1] - path[img - 1];
        const double tau_norm = tau.norm();
        if (tau_norm > 1e-10) tau /= tau_norm;

        const double f_dot_tau = idpp_force.dot(tau);
        Eigen::VectorXd f_perp = idpp_force - f_dot_tau * tau;

        const double d_next = (path[img + 1] - path[img]).norm();
        const double d_prev = (path[img] - path[img - 1]).norm();
        Eigen::VectorXd f_spring =
            spring_constant * (d_next - d_prev) * tau;

        Eigen::VectorXd f_total = f_perp + f_spring;
        max_force_out = std::max(max_force_out, f_total.norm());
        chain_force.segment((img - 1) * D, D) = f_total;
    }
    return chain_force;
}

// Run one pass of collective IDPP relaxation on path[1..n-1] using
// the shared L-BFGS kernel (gpr::optim::twoLoopRecursion). The full
// chain of interior images is packed into a single state vector so
// the (s, y) history captures inter-image coupling; matches the
// NEB-band L-BFGS pattern used by GlobalLBFGSOptimizer and eOn's
// nebmmf SIDPP relax (path_initialization.opt_method = LBFGS).
// Returns the max per-image force encountered on the last iteration.
double relaxCollectiveOnce(std::vector<Eigen::VectorXd>& path, int n_atoms,
                           const Eigen::MatrixXd& d_init,
                           const Eigen::MatrixXd& d_final,
                           double spring_constant, int steps, double step_size)
{
    const int N = static_cast<int>(path.size());
    if (N < 3) return 0.0;
    const int D = static_cast<int>(path[1].size());
    const int n_int = N - 2;
    const int chain_dof = n_int * D;
    constexpr int memory = 20;
    constexpr double default_H0 = 0.01;

    std::deque<Eigen::VectorXd> s_hist;
    std::deque<Eigen::VectorXd> y_hist;
    std::deque<double> rho_hist;
    Eigen::VectorXd x_prev(chain_dof);
    Eigen::VectorXd f_prev(chain_dof);
    bool have_prev = false;
    double max_force = 0.0;

    for (int iter = 0; iter < steps; ++iter) {
        const Eigen::VectorXd force =
            computeChainIDPPForce(path, n_atoms, d_init, d_final,
                                  spring_constant, max_force);
        Eigen::VectorXd x(chain_dof);
        for (int img = 1; img < N - 1; ++img) {
            x.segment((img - 1) * D, D) = path[img];
        }

        // L-BFGS history update from the previous iter's (x, f).
        if (have_prev) {
            const Eigen::VectorXd s0 = x - x_prev;
            const Eigen::VectorXd y0 = f_prev - force;  // gradient delta
            const double sy = s0.dot(y0);
            if (std::isfinite(sy) && sy > 1e-30) {
                s_hist.push_back(s0);
                y_hist.push_back(y0);
                rho_hist.push_back(1.0 / sy);
                while (static_cast<int>(s_hist.size()) > memory) {
                    s_hist.pop_front();
                    y_hist.pop_front();
                    rho_hist.pop_front();
                }
            }
        }

        // Barzilai-Borwein scaling for H0 once we have a curvature
        // pair; fall back to default_H0 otherwise.
        double H0 = default_H0;
        if (!y_hist.empty()) {
            const double yy = y_hist.back().dot(y_hist.back());
            const double sy = 1.0 / rho_hist.back();
            if (yy > 1e-30) H0 = sy / yy;
            if (!(H0 > 0.0) || !std::isfinite(H0)) H0 = default_H0;
        }

        const Eigen::VectorXd z = gpr::optim::twoLoopRecursion(
            s_hist, y_hist, rho_hist, force, H0);
        Eigen::VectorXd dx = -z;
        // Per-atom max-move clip matches the SD step_size cap so the
        // L-BFGS step stays inside the trust region the IDPP-surface
        // quadratic model is valid in.
        const double max_atom_move = std::max(
            std::abs(dx.array()).maxCoeff(), 1e-30);
        if (max_atom_move > step_size) {
            dx *= (step_size / max_atom_move);
        }
        for (int img = 1; img < N - 1; ++img) {
            path[img] += dx.segment((img - 1) * D, D);
        }
        x_prev = x;
        f_prev = force;
        have_prev = true;
    }
    return max_force;
}

// Equal-arc-length reparameterization via cumulative-distance lookup
// and linear interpolation. Drop-in replacement for eOn's resamplePath
// (we skip the cubic Hermite refinement; for chemical paths the linear
// segment is already close to arc-length-uniform after the collective
// relax, and the next NEB relaxation will polish it).
std::vector<Eigen::VectorXd> reparamArcLength(
    const std::vector<Eigen::VectorXd>& dense, int target_intermediate)
{
    const int N = static_cast<int>(dense.size());
    if (N < 3 || target_intermediate < 1) return dense;
    std::vector<double> arc(N, 0.0);
    for (int i = 1; i < N; ++i) {
        arc[i] = arc[i - 1] + (dense[i] - dense[i - 1]).norm();
    }
    const double total = arc.back();
    if (!(total > 0.0)) return dense;

    const int new_N = target_intermediate + 2;
    std::vector<Eigen::VectorXd> out(new_N);
    out.front() = dense.front();
    out.back() = dense.back();
    for (int k = 1; k < new_N - 1; ++k) {
        const double s = total * static_cast<double>(k)
                         / static_cast<double>(new_N - 1);
        int seg = 0;
        while (seg < N - 1 && arc[seg + 1] < s) ++seg;
        const double seg_len = arc[seg + 1] - arc[seg];
        const double f = seg_len > 1e-12
                             ? (s - arc[seg]) / seg_len
                             : 0.0;
        out[k] = (1.0 - f) * dense[seg] + f * dense[seg + 1];
    }
    return out;
}

}  // namespace

std::vector<Eigen::VectorXd>
sidppInterpolation(const Eigen::VectorXd& initial,
                   const Eigen::VectorXd& final_state, int n_images,
                   int n_atoms, double spring_constant, double alpha,
                   int relax_steps, int max_iter, double force_tol,
                   double step_size)
{
    const Eigen::MatrixXd d_init = pairwiseDistances(initial, n_atoms);
    const Eigen::MatrixXd d_final = pairwiseDistances(final_state, n_atoms);

    std::vector<Eigen::VectorXd> path;
    path.reserve(n_images + 2);
    path.push_back(initial);
    path.push_back(final_state);

    int nLeft = 0;
    int nRight = 0;
    int nIntermediate = 0;
    bool addToLeft = true;

    while (nIntermediate < n_images) {
        if (addToLeft) {
            // Insert at fraction alpha between left frontier (path[nLeft])
            // and its right neighbour (path[nLeft + 1]).
            const Eigen::VectorXd& A = path[nLeft];
            const Eigen::VectorXd& B = path[nLeft + 1];
            Eigen::VectorXd newImg = (1.0 - alpha) * A + alpha * B;
            path.insert(path.begin() + nLeft + 1, newImg);
            ++nLeft;
        } else {
            const int rightIdx = static_cast<int>(path.size()) - 1 - nRight;
            const Eigen::VectorXd& A = path[rightIdx];
            const Eigen::VectorXd& B = path[rightIdx - 1];
            Eigen::VectorXd newImg = (1.0 - alpha) * A + alpha * B;
            path.insert(path.begin() + rightIdx, newImg);
            ++nRight;
        }
        ++nIntermediate;
        addToLeft = !addToLeft;

        // Relax current path on collective IDPP surface before
        // inserting more images. Endpoint distance matrices are
        // FIXED (d_init / d_final); intermediate target distances
        // are linearly interpolated by current chain index.
        relaxCollectiveOnce(path, n_atoms, d_init, d_final,
                            spring_constant, relax_steps, step_size);
    }

    // Equal-arc-length reparameterization. The alternating growth
    // typically leaves the chain spaced unevenly (frontier images
    // cluster near endpoints); reparameterizing redistributes them.
    if (static_cast<int>(path.size()) - 2 > n_images
        || static_cast<int>(path.size()) - 2 < n_images) {
        path = reparamArcLength(path, n_images);
    } else {
        path = reparamArcLength(path, n_images);
    }

    // Final collective relax.
    relaxCollectiveOnce(path, n_atoms, d_init, d_final, spring_constant,
                        max_iter, step_size);
    (void)force_tol;

    std::vector<Eigen::VectorXd> result(n_images);
    for (int i = 0; i < n_images; ++i) result[i] = path[i + 1];
    return result;
}

}  // namespace neb
}  // namespace gpr
