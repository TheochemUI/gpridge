// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// Derivative-aware Vecchia approximation for a gradient-enhanced GP.
// TERA: Scalable Derivative Gaussian Processes via Exact Gradient Reduction,
// DOI 10.48550/arxiv.2606.02909.
//
// The global kernel of a gradient-enhanced GP is n(d+1) square and, on a flat
// spectrum, badly conditioned. Vecchia factors the joint density into ordered
// conditionals and keeps only a few predecessors in each,
//
//     p(y) ~ prod_i p(y_i | y_{N(i)}),   |N(i)| <= m,
//
// so one global solve becomes n local solves of size (|N(i)| + 1)(d + 1).
// Each local block inherits only the conditioning of its own neighbourhood,
// which is what makes the approximation attractive where the global matrix is
// the problem rather than its size.
//
// Every point here carries a value AND its d gradient components, and they are
// kept together: splitting a point's derivative rows across different
// conditioning sets would condition a gradient on its own value through a
// different path than the value takes, which is not a valid factorization of
// the joint density.
//
// Exactness at full conditioning is the property to hold onto: with
// N(i) = {0..i-1} the factorization is the joint density itself, so the
// approximate log-determinant and quadratic form must equal the exact ones.
// That is what the tests pin, and it is what tells an approximation error from
// a bug.

#ifndef GPR_ML_GP_DERIVATIVE_VECCHIA_H_
#define GPR_ML_GP_DERIVATIVE_VECCHIA_H_

#include <Eigen/Core>
#include <cstddef>
#include <vector>

namespace gpr {
namespace vecchia {

/// What the approximation produced, and what it cost.
struct VecchiaResult {
    double log_determinant = 0.0;  ///< sum of local conditional log-dets
    double quadratic_form = 0.0;   ///< y^T K^{-1} y, summed over conditionals
    std::size_t largest_local_solve = 0;  ///< rows in the biggest local system
    std::size_t total_local_rows = 0;     ///< summed local work
    bool valid = false;  ///< false when a local block was not factorizable
};

/// Neighbour sets over POINTS (not rows): entry i lists the predecessors of
/// point i, nearest first, at most `max_neighbours` of them.
[[nodiscard]] std::vector<std::vector<int>> nearestPredecessors(
    const Eigen::MatrixXd& points, int max_neighbours);

/// Evaluate the Vecchia log-likelihood pieces for a gradient-enhanced SE-ARD
/// GP.
///
/// `points` is n x d. `y` is the stacked observation vector of length
/// n(d+1) laid out point-major: for point i, one value followed by its d
/// gradient components. `noise` is added to the diagonal.
///
/// With `max_neighbours` >= n-1 this is exact.
[[nodiscard]] VecchiaResult evaluate(const Eigen::MatrixXd& points,
                                     const Eigen::VectorXd& y,
                                     double lengthscale, double noise,
                                     int max_neighbours);

/// The exact joint quantities, for comparison. Builds the full n(d+1) matrix,
/// so it exists to validate `evaluate`, not to be used beside it.
[[nodiscard]] VecchiaResult evaluateExact(const Eigen::MatrixXd& points,
                                          const Eigen::VectorXd& y,
                                          double lengthscale, double noise);

/// The joint value/gradient kernel block between two points, (1+d) x (1+d).
[[nodiscard]] Eigen::MatrixXd jointBlock(const Eigen::VectorXd& a,
                                         const Eigen::VectorXd& b,
                                         double lengthscale);

}  // namespace vecchia
}  // namespace gpr

#endif  // GPR_ML_GP_DERIVATIVE_VECCHIA_H_
