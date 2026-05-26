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

// eOn-parity max-atom-motion clip: find the largest per-atom 3-vector
// norm across the entire chain step v, then uniformly scale v so the
// worst atom moves exactly max_move. Matches
// eonc::geometry::maxAtomMotionAppliedV in eOn's GeometryAnalysis.cpp.
Eigen::VectorXd applyMaxAtomMotion(const Eigen::VectorXd& v, double max_move)
{
    if (v.size() < 3) {
        const double n = v.norm();
        if (n > max_move) return (max_move / n) * v;
        return v;
    }
    double worst = 0.0;
    for (Eigen::Index i = 0; i + 3 <= v.size(); i += 3) {
        const double a = v.segment<3>(i).norm();
        if (a > worst) worst = a;
    }
    if (worst > max_move) return (max_move / worst) * v;
    return v;
}

// Chain IDPP-NEB force assembly. Fills chain_force in-place (length
// n_int * D), returns max ||f_i|| across interior images.
double computeChainIDPPForce(
    const std::vector<Eigen::VectorXd>& path, int n_atoms,
    const Eigen::MatrixXd& d_init, const Eigen::MatrixXd& d_final,
    double spring_constant, Eigen::VectorXd& chain_force)
{
    const int N = static_cast<int>(path.size());
    const int D = static_cast<int>(path[1].size());
    double max_force = 0.0;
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
        max_force = std::max(max_force, f_total.norm());
        chain_force.segment((img - 1) * D, D) = f_total;
    }
    return max_force;
}

// Collective IDPP relaxation using the shared L-BFGS kernel
// (gpr::optim::twoLoopRecursion) with eOn-exact step clipping
// semantics. eOn's LBFGS::getStep uses maxAtomMotionAppliedV which
// finds the worst per-atom 3-vector norm across the WHOLE state
// vector then uniformly scales -- not per-image, not per-coord.
//
// Why eOn's per-atom clip (not per-image): the IDPP per-pair energy
// E = 0.5 (r - d_t)^2 / r^4 is concave for r in (1.18 d_t, 2.82 d_t)
// (sympy verified). Pairwise distance change is bounded by sum of
// the two atoms' displacements (triangle), so per-atom bound at
// max_move directly bounds pairwise distance change at 2*max_move,
// which is well inside the convex region for typical d_t ~ 1.5 A.
// Per-image L2 clip (v3 attempt) was 1/sqrt(N) tighter and produced
// a chain init the NEB could not fully relax in 100 outer iters on
// 02_hcch (the bad SIDPP didn't blow up, but didn't reach the IDPP
// minimum either).
//
// Auto-scale H0 = (s.y) / (y.y) enabled (matches eOn's
// lbfgs.auto_scale default true). Negative-curvature (s.y <= 0)
// pairs trigger history reset + maxMove*force fallback, matching
// eOn LBFGS.cpp lines 28-34. Step-too-large -> reset + maxMove(H0*f).
// Ascent direction -> reset + maxMove(H0*f). No line search; eOn
// doesn't use one either.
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
    constexpr double inverse_curvature_default = 0.01;
    constexpr double force_tol = 1e-3;

    std::deque<Eigen::VectorXd> s_hist;
    std::deque<Eigen::VectorXd> y_hist;
    std::deque<double> rho_hist;
    Eigen::VectorXd x_prev(chain_dof);
    Eigen::VectorXd f_prev(chain_dof);
    bool have_prev = false;
    Eigen::VectorXd chain_force(chain_dof);
    double max_force = 0.0;

    auto clearHistory = [&]() {
        s_hist.clear();
        y_hist.clear();
        rho_hist.clear();
    };

    for (int iter = 0; iter < steps; ++iter) {
        max_force = computeChainIDPPForce(path, n_atoms, d_init, d_final,
                                          spring_constant, chain_force);
        if (max_force < force_tol) break;

        Eigen::VectorXd x(chain_dof);
        for (int img = 1; img < N - 1; ++img) {
            x.segment((img - 1) * D, D) = path[img];
        }

        // History update from previous (x, f).
        if (have_prev) {
            const Eigen::VectorXd s0 = x - x_prev;
            const Eigen::VectorXd y0 = f_prev - chain_force;
            const double sy = s0.dot(y0);
            if (std::isfinite(sy) && sy > 1e-20) {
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

        // BB scaling for H0 from latest curvature pair; matches eOn
        // LBFGS auto_scale = true path. Negative curvature -> reset +
        // max-move-clipped large-force step.
        double H0 = inverse_curvature_default;
        if (have_prev) {
            const Eigen::VectorXd dr = x - x_prev;
            const Eigen::VectorXd df = f_prev - chain_force;
            const double denom = dr.dot(df);
            const double C =
                (std::abs(denom) < 1e-300) ? -1.0 : df.dot(df) / denom;
            if (!(C > 0.0) || !std::isfinite(C)) {
                clearHistory();
                const Eigen::VectorXd dx =
                    applyMaxAtomMotion(1000.0 * chain_force, step_size);
                for (int img = 1; img < N - 1; ++img) {
                    path[img] += dx.segment((img - 1) * D, D);
                }
                x_prev = x;
                f_prev = chain_force;
                have_prev = true;
                continue;
            }
            H0 = 1.0 / C;
        }

        const Eigen::VectorXd z = gpr::optim::twoLoopRecursion(
            s_hist, y_hist, rho_hist, chain_force, H0);
        Eigen::VectorXd dx = -z;

        // Distance reset: per-atom worst motion > step_size -> wipe
        // history, fall back to max-move-clipped H0 * force. eOn's
        // LBFGS distance_reset path.
        double worst_atom = 0.0;
        for (Eigen::Index i = 0; i + 3 <= dx.size(); i += 3) {
            const double a = dx.segment<3>(i).norm();
            if (a > worst_atom) worst_atom = a;
        }
        if (worst_atom >= step_size) {
            clearHistory();
            dx = applyMaxAtomMotion(H0 * chain_force, step_size);
        } else {
            // Angle reset: ascent direction -> wipe + scalar SD step.
            const double dx_norm = dx.norm();
            const double f_norm = chain_force.norm();
            if (dx_norm > 0.0 && f_norm > 0.0) {
                const double cos_a =
                    dx.dot(chain_force) / (dx_norm * f_norm);
                if (cos_a < 0.0) {  // angle between step and force > 90
                    clearHistory();
                    dx = applyMaxAtomMotion(H0 * chain_force, step_size);
                }
            }
            // Final clamp on the L-BFGS step.
            dx = applyMaxAtomMotion(dx, step_size);
        }

        for (int img = 1; img < N - 1; ++img) {
            path[img] += dx.segment((img - 1) * D, D);
        }
        x_prev = x;
        f_prev = chain_force;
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
