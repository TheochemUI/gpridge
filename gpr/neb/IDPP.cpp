// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "IDPP.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gpr {
namespace neb {

namespace {

void validateMovingAtoms(const int n_atoms,
                         const std::vector<char>& moving_atoms)
{
    if (!moving_atoms.empty() &&
        static_cast<int>(moving_atoms.size()) != n_atoms) {
        throw std::invalid_argument("IDPP moving-atom mask size mismatch");
    }
}

void validateFixedEndpointCoordinates(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    const int n_atoms, const std::vector<char>& moving_atoms)
{
    validateMovingAtoms(n_atoms, moving_atoms);
    if (moving_atoms.empty()) return;
    for (int atom = 0; atom < n_atoms; ++atom) {
        if (moving_atoms[static_cast<std::size_t>(atom)]) continue;
        if ((initial.segment<3>(3 * atom) - final_state.segment<3>(3 * atom))
                .squaredNorm() != 0.0) {
            throw std::invalid_argument(
                "IDPP fixed atom has different endpoint coordinates");
        }
    }
}

void zeroFixedAtomComponents(Eigen::VectorXd& vector, const int n_atoms,
                             const std::vector<char>& moving_atoms)
{
    validateMovingAtoms(n_atoms, moving_atoms);
    if (moving_atoms.empty()) return;
    for (int atom = 0; atom < n_atoms; ++atom) {
        if (!moving_atoms[static_cast<std::size_t>(atom)]) {
            vector.segment<3>(3 * atom).setZero();
        }
    }
}

void restoreFixedAtomCoordinates(Eigen::VectorXd& x,
                                 const Eigen::VectorXd& reference,
                                 const int n_atoms,
                                 const std::vector<char>& moving_atoms)
{
    validateMovingAtoms(n_atoms, moving_atoms);
    if (moving_atoms.empty()) return;
    for (int atom = 0; atom < n_atoms; ++atom) {
        if (!moving_atoms[static_cast<std::size_t>(atom)]) {
            x.segment<3>(3 * atom) = reference.segment<3>(3 * atom);
        }
    }
}

}  // namespace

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
                              const Eigen::MatrixXd& d_target, int n_atoms,
                              bool weighted)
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

            // Smidstrup IDPP: dE/dr = diff*(1 - 2*diff/r)/r^4. The 1/r^4 weight
            // makes close pairs dominate, leaving a LONG forming bond (r ~ 3 A
            // mid-path) at ~1/81 weight -- it never closes, so a concerted
            // rearrangement degenerates into a stepwise break-then-form path
            // that blows the chain apart. The unweighted form (dE/dr = 2*diff)
            // matches every pair equally so the forming bond reaches its
            // inverse-distance target; used by the full-target-match polish.
            double dEdr =
                weighted ? diff * (1.0 - 2.0 * diff / r) / r4 : 2.0 * diff;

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
    return idppInterpolation(initial, final_state, n_images, n_atoms,
                             std::vector<char>{}, max_iter, force_tol,
                             step_size);
}

std::vector<Eigen::VectorXd>
idppInterpolation(const Eigen::VectorXd& initial,
                  const Eigen::VectorXd& final_state, int n_images,
                  int n_atoms, const std::vector<char>& moving_atoms,
                  int max_iter, double force_tol, double step_size)
{
    // Compute endpoint distance matrices
    validateFixedEndpointCoordinates(initial, final_state, n_atoms,
                                     moving_atoms);
    Eigen::MatrixXd d_init = pairwiseDistances(initial, n_atoms);
    Eigen::MatrixXd d_final = pairwiseDistances(final_state, n_atoms);

    std::vector<Eigen::VectorXd> images(n_images);

    for (int img = 0; img < n_images; ++img) {
        double t = static_cast<double>(img + 1) / (n_images + 1);
        Eigen::MatrixXd d_target = (1.0 - t) * d_init + t * d_final;

        // Start from linear interpolation
        Eigen::VectorXd x = (1.0 - t) * initial + t * final_state;
        restoreFixedAtomCoordinates(x, initial, n_atoms, moving_atoms);

        // Steepest descent on IDPP energy
        for (int iter = 0; iter < max_iter; ++iter) {
            Eigen::VectorXd g = idppGradient(x, d_target, n_atoms);
            zeroFixedAtomComponents(g, n_atoms, moving_atoms);
            double g_norm = g.norm();
            if (g_norm < force_tol) break;

            // Clip step
            double step = std::min(step_size, step_size / g_norm);
            x -= step * g;
            restoreFixedAtomCoordinates(x, initial, n_atoms, moving_atoms);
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
    return collectiveIdppInterpolation(
        initial, final_state, n_images, n_atoms, std::vector<char>{},
        spring_constant, max_iter, force_tol, step_size);
}

std::vector<Eigen::VectorXd>
collectiveIdppInterpolation(const Eigen::VectorXd& initial,
                            const Eigen::VectorXd& final_state, int n_images,
                            int n_atoms,
                            const std::vector<char>& moving_atoms,
                            double spring_constant, int max_iter,
                            double force_tol, double step_size)
{
    validateFixedEndpointCoordinates(initial, final_state, n_atoms,
                                     moving_atoms);
    Eigen::MatrixXd d_init = pairwiseDistances(initial, n_atoms);
    Eigen::MatrixXd d_final = pairwiseDistances(final_state, n_atoms);

    // Build full path: [initial, img_1, ..., img_n, final]
    std::vector<Eigen::VectorXd> path(n_images + 2);
    path[0] = initial;
    path[n_images + 1] = final_state;

    for (int img = 0; img < n_images; ++img) {
        double t = static_cast<double>(img + 1) / (n_images + 1);
        path[img + 1] = (1.0 - t) * initial + t * final_state;
        restoreFixedAtomCoordinates(path[img + 1], initial, n_atoms,
                                    moving_atoms);
    }

    // Collective optimization with IDPP + spring forces
    for (int iter = 0; iter < max_iter; ++iter) {
        double max_force = 0.0;

        for (int img = 1; img <= n_images; ++img) {
            double t = static_cast<double>(img) / (n_images + 1);
            Eigen::MatrixXd d_target = (1.0 - t) * d_init + t * d_final;

            // IDPP force (negative gradient)
            Eigen::VectorXd idpp_force =
                -idppGradient(path[img], d_target, n_atoms);
            zeroFixedAtomComponents(idpp_force, n_atoms, moving_atoms);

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
            Eigen::VectorXd f_spring =
                spring_constant * (d_next - d_prev) * tau;
            zeroFixedAtomComponents(f_spring, n_atoms, moving_atoms);

            // Total NEB force
            Eigen::VectorXd f_total = f_perp + f_spring;
            zeroFixedAtomComponents(f_total, n_atoms, moving_atoms);

            // Steepest descent step
            double f_norm = f_total.norm();
            max_force = std::max(max_force, f_norm);
            double step = std::min(step_size, step_size / (f_norm + 1e-10));
            path[img] += step * f_total;
            restoreFixedAtomCoordinates(path[img], initial, n_atoms,
                                        moving_atoms);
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

// Build d_target per image index using either linear distance interp
// (Smidstrup IDPP) or inverse-distance interp (Zhu-Thompson geodesic).
// Inverse-distance interp keeps close pairs close for a larger
// fraction of the chain index, better suited to bond breaking/forming.
Eigen::MatrixXd buildDTargetForFraction(const Eigen::MatrixXd& d_init,
                                        const Eigen::MatrixXd& d_final,
                                        double t, bool inverse_distance)
{
    if (!inverse_distance) {
        return (1.0 - t) * d_init + t * d_final;
    }
    const int n = static_cast<int>(d_init.rows());
    Eigen::MatrixXd d_target(n, n);
    d_target.setZero();
    constexpr double r_floor = 1e-4;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const double d_a = std::max(d_init(i, j), r_floor);
            const double d_b = std::max(d_final(i, j), r_floor);
            const double q = (1.0 - t) / d_a + t / d_b;
            const double d_t = (q > 0.0) ? (1.0 / q) : r_floor;
            d_target(i, j) = d_t;
            d_target(j, i) = d_t;
        }
    }
    return d_target;
}

// Run one pass of collective IDPP relaxation on path[1..n-1]
// against either linearly-interpolated or inverse-distance-interpolated
// target distance matrices. The endpoints are FIXED and supply the
// d_init / d_final distances. Returns the max NEB force encountered.
double relaxCollectiveOnce(std::vector<Eigen::VectorXd>& path, int n_atoms,
                           const Eigen::MatrixXd& d_init,
                           const Eigen::MatrixXd& d_final,
                           double spring_constant, int steps, double step_size,
                           bool inverse_distance,
                           const std::vector<char>& moving_atoms,
                           bool full_target_match = false)
{
    const int N = static_cast<int>(path.size());
    if (N < 3) return 0.0;
    validateMovingAtoms(n_atoms, moving_atoms);
    double max_force = 0.0;
    for (int iter = 0; iter < steps; ++iter) {
        max_force = 0.0;
        for (int img = 1; img < N - 1; ++img) {
            const double t = static_cast<double>(img)
                             / static_cast<double>(N - 1);
            Eigen::MatrixXd d_target = buildDTargetForFraction(
                d_init, d_final, t, inverse_distance);
            Eigen::VectorXd idpp_force = -idppGradient(
                path[img], d_target, n_atoms, /*weighted=*/!full_target_match);
            zeroFixedAtomComponents(idpp_force, n_atoms, moving_atoms);

            Eigen::VectorXd tau = path[img + 1] - path[img - 1];
            const double tau_norm = tau.norm();
            if (tau_norm > 1e-10) tau /= tau_norm;

            const double f_dot_tau = idpp_force.dot(tau);
            Eigen::VectorXd f_perp = idpp_force - f_dot_tau * tau;

            const double d_next = (path[img + 1] - path[img]).norm();
            const double d_prev = (path[img] - path[img - 1]).norm();
            Eigen::VectorXd f_spring =
                spring_constant * (d_next - d_prev) * tau;
            zeroFixedAtomComponents(f_spring, n_atoms, moving_atoms);

            // full_target_match: descend each image to its OWN inverse-distance
            // target with the full IDPP force (no tangent projection, no
            // spring). The perpendicular projection strips the along-tangent
            // component, which for a concerted reaction is exactly the motion
            // that closes the forming bond while the breaking bond opens
            // (Claisen: C0-C4 forms as C2-O5 breaks, O bridging). Projecting it
            // out leaves the forming bond lagging -> the chain blows apart
            // instead of passing through the bridged ring. Per-image targets
            // vary smoothly with fraction, so images stay distributed without
            // the spring.
            Eigen::VectorXd f_total =
                full_target_match ? idpp_force : (f_perp + f_spring);
            zeroFixedAtomComponents(f_total, n_atoms, moving_atoms);
            const double f_norm = f_total.norm();
            max_force = std::max(max_force, f_norm);
            const double step =
                std::min(step_size, step_size / (f_norm + 1e-10));
            path[img] += step * f_total;
            restoreFixedAtomCoordinates(path[img], path.front(), n_atoms,
                                        moving_atoms);
        }
    }
    return max_force;
}

// Equal-arc-length reparameterization via cumulative-distance lookup
// and linear interpolation. Drop-in replacement for eOn's resamplePath
// (we skip the cubic Hermite refinement; for chemical paths the linear
// segment is already close to arc-length-uniform after the collective
// relax, and the next NEB relaxation will polish it).
std::vector<Eigen::VectorXd> reparamArcLength(
    const std::vector<Eigen::VectorXd>& dense, int target_intermediate,
    const std::vector<char>& moving_atoms)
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
        restoreFixedAtomCoordinates(out[k], dense.front(),
                                    static_cast<int>(dense.front().size() / 3),
                                    moving_atoms);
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
    return sidppInterpolation(initial, final_state, n_images, n_atoms,
                              std::vector<char>{}, spring_constant, alpha,
                              relax_steps, max_iter, force_tol, step_size);
}

std::vector<Eigen::VectorXd>
sidppInterpolation(const Eigen::VectorXd& initial,
                   const Eigen::VectorXd& final_state, int n_images,
                   int n_atoms, const std::vector<char>& moving_atoms,
                   double spring_constant, double alpha, int relax_steps,
                   int max_iter, double force_tol, double step_size)
{
    validateFixedEndpointCoordinates(initial, final_state, n_atoms,
                                     moving_atoms);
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
            restoreFixedAtomCoordinates(newImg, initial, n_atoms,
                                        moving_atoms);
            path.insert(path.begin() + nLeft + 1, newImg);
            ++nLeft;
        } else {
            const int rightIdx = static_cast<int>(path.size()) - 1 - nRight;
            const Eigen::VectorXd& A = path[rightIdx];
            const Eigen::VectorXd& B = path[rightIdx - 1];
            Eigen::VectorXd newImg = (1.0 - alpha) * A + alpha * B;
            restoreFixedAtomCoordinates(newImg, initial, n_atoms,
                                        moving_atoms);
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
                            spring_constant, relax_steps, step_size,
                            /*inverse_distance=*/false, moving_atoms);
    }

    // Equal-arc-length reparameterization. The alternating growth
    // typically leaves the chain spaced unevenly (frontier images
    // cluster near endpoints); reparameterizing redistributes them.
    if (static_cast<int>(path.size()) - 2 > n_images
        || static_cast<int>(path.size()) - 2 < n_images) {
        path = reparamArcLength(path, n_images, moving_atoms);
    } else {
        path = reparamArcLength(path, n_images, moving_atoms);
    }

    // Final collective relax.
    relaxCollectiveOnce(path, n_atoms, d_init, d_final, spring_constant,
                        max_iter, step_size, /*inverse_distance=*/false,
                        moving_atoms);
    (void)force_tol;

    std::vector<Eigen::VectorXd> result(n_images);
    for (int i = 0; i < n_images; ++i) result[i] = path[i + 1];
    return result;
}

std::vector<Eigen::VectorXd>
geodesicSidppInterpolation(const Eigen::VectorXd& initial,
                           const Eigen::VectorXd& final_state, int n_images,
                           int n_atoms, double spring_constant, double alpha,
                           int relax_steps, int max_iter, double force_tol,
                           double step_size)
{
    return geodesicSidppInterpolation(
        initial, final_state, n_images, n_atoms, std::vector<char>{},
        spring_constant, alpha, relax_steps, max_iter, force_tol, step_size);
}

std::vector<Eigen::VectorXd>
geodesicSidppInterpolation(const Eigen::VectorXd& initial,
                           const Eigen::VectorXd& final_state, int n_images,
                           int n_atoms, const std::vector<char>& moving_atoms,
                           double spring_constant, double alpha,
                           int relax_steps, int max_iter, double force_tol,
                           double step_size)
{
    validateFixedEndpointCoordinates(initial, final_state, n_atoms,
                                     moving_atoms);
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
            const Eigen::VectorXd& A = path[nLeft];
            const Eigen::VectorXd& B = path[nLeft + 1];
            Eigen::VectorXd newImg = (1.0 - alpha) * A + alpha * B;
            restoreFixedAtomCoordinates(newImg, initial, n_atoms,
                                        moving_atoms);
            path.insert(path.begin() + nLeft + 1, newImg);
            ++nLeft;
        } else {
            const int rightIdx = static_cast<int>(path.size()) - 1 - nRight;
            const Eigen::VectorXd& A = path[rightIdx];
            const Eigen::VectorXd& B = path[rightIdx - 1];
            Eigen::VectorXd newImg = (1.0 - alpha) * A + alpha * B;
            restoreFixedAtomCoordinates(newImg, initial, n_atoms,
                                        moving_atoms);
            path.insert(path.begin() + rightIdx, newImg);
            ++nRight;
        }
        ++nIntermediate;
        addToLeft = !addToLeft;

        relaxCollectiveOnce(path, n_atoms, d_init, d_final, spring_constant,
                            relax_steps, step_size, /*inverse_distance=*/true,
                            moving_atoms);
    }

    path = reparamArcLength(path, n_images, moving_atoms);

    relaxCollectiveOnce(path, n_atoms, d_init, d_final, spring_constant,
                        max_iter, step_size, /*inverse_distance=*/true,
                        moving_atoms);
    // Final pass: pull each image onto its own inverse-distance target with the
    // full force so concerted bond rearrangements (forming bond closes as the
    // breaking bond opens) are realized rather than projected out. This is what
    // keeps the Claisen chain bridged through the oxygen instead of blowing
    // apart into a stepwise break-then-form path.
    relaxCollectiveOnce(path, n_atoms, d_init, d_final, spring_constant,
                        max_iter, step_size, /*inverse_distance=*/true,
                        moving_atoms, /*full_target_match=*/true);
    (void)force_tol;

    std::vector<Eigen::VectorXd> result(n_images);
    for (int i = 0; i < n_images; ++i) result[i] = path[i + 1];
    return result;
}

}  // namespace neb
}  // namespace gpr
