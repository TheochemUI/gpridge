// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * LBFGS.h
 *
 *  Created on: 31 Mar 2021
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_LBFGS_H
#define GPR_LBFGS_H

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <span>
#include <vector>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"

namespace gpr {
namespace optim {

/// @brief Remove a block's nonpositive secant contribution. Positive curvature
/// is retained, including the reflected unstable direction at an index-one
/// saddle. Invalid blocks and nonfinite curvature leave the pair unchanged
/// for the caller's full-pair validity check.
void excludeNonPositiveCurvatureBlock(Eigen::VectorXd& s, Eigen::VectorXd& y,
                                      Eigen::Index offset, Eigen::Index length);

/**
 * @brief Scalar BB2 inverse-curvature seed for L-BFGS H0.
 *
 * Uses the Barzilai-Borwein two-point spectral scale
 * gamma_k = (s_k^T y_k)/(y_k^T y_k) as the scalar inverse-Hessian seed
 * for the two-loop recursion (doi:10.1093/imanum/8.1.141). Degenerate,
 * non-finite, or non-positive curvature pairs return the caller's fallback.
 */
[[nodiscard]] double barzilaiBorweinInverseScale(const Eigen::VectorXd& s,
                                                 const Eigen::VectorXd& y,
                                                 double fallback);

/**
 * @brief Nocedal two-loop recursion (the LBFGS kernel).
 *
 * Computes z = -H force, with H the inverse-Hessian approximation
 * reconstructed from the curvature pairs and their reciprocal dot
 * products. With force = -grad(f), the descent step is x <- x - z.
 *
 * H0 is the initial-iter inverse-Hessian diagonal scaling. The scalar
 * BB2 seed is gamma = s_{m-1}^T y_{m-1} / y_{m-1}^T y_{m-1}; on empty
 * history (m == 0) the caller supplies the fallback scale.
 *
 * No internal mutation of the history; the caller owns appending,
 * trimming, and resetting. gpr::neb::detail::GlobalLBFGSOptimizer
 * calls into this kernel so the recursion is defined once.
 */
[[nodiscard]] Eigen::VectorXd twoLoopRecursion(
    const std::deque<Eigen::VectorXd>& s_hist,
    const std::deque<Eigen::VectorXd>& y_hist,
    const std::deque<double>& rho_hist, const Eigen::VectorXd& force,
    double H0);

/// @brief Sample a chronological subset, leaving the stream untouched when
/// the full history is requested. An empty selection means all pairs.
[[nodiscard]] std::vector<std::size_t> fillSketchIndices(std::size_t count,
                                                         int keep,
                                                         std::uint64_t seed,
                                                         std::uint64_t& state);

/// @brief Apply a scalar-seeded two-loop to selected pairs in place.
/// Nonempty indices must be strictly increasing and in range.
[[nodiscard]] Eigen::VectorXd twoLoopRecursion(
    const std::deque<Eigen::VectorXd>& s_hist,
    const std::deque<Eigen::VectorXd>& y_hist,
    const std::deque<double>& rho_hist, const Eigen::VectorXd& force, double H0,
    std::span<const std::size_t> indices);

/**
 * @brief Two-loop recursion with a caller-supplied H0 application.
 *
 * Identical to the scalar overload except H0 is consumed via
 * `apply_H0(q) -> H0 q`. Used by callers that supply a Nystrom-sketched
 * (or otherwise structured) initial inverse Hessian: the scalar form
 * is just `apply_H0 = [&](v){ return H0_scalar * v; }`.
 *
 * The kernel does not touch the H0 functor's internals -- it is the
 * caller's responsibility to keep the sketch consistent with the
 * history vectors it pairs with (typically: rebuild the sketch once
 * per outer iter at the same band position the latest (s, y) was
 * collected from).
 */
[[nodiscard]] Eigen::VectorXd twoLoopRecursion(
    const std::deque<Eigen::VectorXd>& s_hist,
    const std::deque<Eigen::VectorXd>& y_hist,
    const std::deque<double>& rho_hist, const Eigen::VectorXd& force,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& apply_H0);

} /* namespace optim */
} /* namespace gpr */

#endif /* GPR_LBFGS_H */
