// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file CanonicalEigen.h
 * @brief Implementation-independent symmetric eigenpairs.
 *
 * OpenBLAS and the reference LAPACK both return a valid eigenbasis, and
 * they do not return the same one. A near-zero eigenvalue changes sign
 * inside the backward error, a clustered pair is ordered by whichever
 * vector the driver emitted first, and an eigenvector's sign is arbitrary.
 * A search that thresholds a curvature at zero, or that steps along the
 * first vector of a tie, then takes a different number of oracle calls.
 *
 * The basis below is fixed from the values alone. Eigenvalues inside the
 * symmetric backward error of zero are zero. Each vector's first
 * largest-magnitude entry is positive. A cluster that the backward error
 * cannot separate is ordered lexicographically on those signed vectors.
 */

#ifndef GPR_LINALG_CANONICAL_EIGEN_H_
#define GPR_LINALG_CANONICAL_EIGEN_H_

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace gpr::linalg {

/// Higham's gamma_n times a scale: the backward error of a symmetric
/// eigensolver on an n-by-n matrix of that scale.
inline double symmetricBackwardError(Eigen::Index n, double scale) noexcept
{
    if (!(scale > 0.0) || !std::isfinite(scale)) scale = 1.0;
    const double neps =
        static_cast<double>(std::max<Eigen::Index>(1, n)) *
        std::numeric_limits<double>::epsilon();
    if (!(neps > 0.0) || !(neps < 1.0)) return 0.0;
    return (neps / (1.0 - neps)) * scale;
}

/// True when `lambda` is negative by more than the backward error of an
/// n-dimensional symmetric solve at `scale`. A value inside that ball is
/// unresolved, not a negative mode.
inline bool curvatureIsNegative(double lambda, double scale,
                                Eigen::Index n) noexcept
{
    return std::isfinite(lambda) &&
           lambda < -symmetricBackwardError(n, scale);
}

inline void canonicalizeEigenvectorSign(Eigen::Ref<Eigen::VectorXd> vector,
                                        double tolerance) noexcept
{
    double max_abs = 0.0;
    for (Eigen::Index i = 0; i < vector.size(); ++i) {
        if (!std::isfinite(vector(i))) return;
        max_abs = std::max(max_abs, std::abs(vector(i)));
    }
    if (!(max_abs > 0.0)) return;
    // The tie is the rounding of this vector. An eigenvalue backward error
    // grows with |lambda| and is not a component tolerance: past the vector
    // scale it marks a smaller leading entry as tied and leaves the true
    // maximum negative.
    const double entry_roundoff =
        16.0 * std::numeric_limits<double>::epsilon() * max_abs;
    const double vector_backward =
        symmetricBackwardError(vector.size(), max_abs);
    const double requested =
        (std::isfinite(tolerance) && tolerance > 0.0) ? tolerance : 0.0;
    const double floor =
        std::max(entry_roundoff, std::min(requested, vector_backward));
    for (Eigen::Index i = 0; i < vector.size(); ++i) {
        if (std::abs(vector(i)) + floor < max_abs) continue;
        if (vector(i) < 0.0) vector *= -1.0;
        return;
    }
}

inline bool signedEigenvectorLess(const Eigen::Ref<const Eigen::VectorXd>& left,
                                  const Eigen::Ref<const Eigen::VectorXd>& right)
{
    const Eigen::Index n = std::min(left.size(), right.size());
    for (Eigen::Index i = 0; i < n; ++i) {
        if (left(i) < right(i)) return true;
        if (left(i) > right(i)) return false;
    }
    return left.size() < right.size();
}

/// `evals` has one entry per leading column of `evecs`. Both are rewritten.
inline void canonicalizeEigenpairs(Eigen::Ref<Eigen::VectorXd> evals,
                                   Eigen::Ref<Eigen::MatrixXd> evecs)
{
    const Eigen::Index n = evals.size();
    if (n == 0 || evecs.cols() < n || evecs.rows() == 0) return;

    double scale = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (!std::isfinite(evals(i))) return;
        scale = std::max(scale, std::abs(evals(i)));
    }
    const double tolerance = symmetricBackwardError(evecs.rows(), scale);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (std::abs(evals(i)) <= tolerance) evals(i) = 0.0;
        canonicalizeEigenvectorSign(evecs.col(i), tolerance);
    }

    std::vector<Eigen::Index> order(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i)
        order[static_cast<std::size_t>(i)] = i;
    std::sort(order.begin(), order.end(),
              [&](Eigen::Index left, Eigen::Index right) {
                  if (evals(left) < evals(right)) return true;
                  if (evals(left) > evals(right)) return false;
                  return signedEigenvectorLess(evecs.col(left),
                                               evecs.col(right));
              });

    const Eigen::VectorXd saved_evals = evals;
    const Eigen::MatrixXd saved_evecs = evecs.leftCols(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::Index source = order[static_cast<std::size_t>(i)];
        evals(i) = saved_evals(source);
        evecs.col(i) = saved_evecs.col(source);
    }
}

/// How many leading descending singular values clear `cutoff`. A value
/// that the backward error cannot separate from the cutoff, or from its
/// neighbour across the cutoff, is not a resolved component: the whole
/// unresolved cluster is dropped, so two solvers that straddle the cutoff
/// by an ulp keep the same rank.
inline Eigen::Index resolvedSingularRank(const Eigen::VectorXd& singular,
                                         double cutoff)
{
    Eigen::Index rank = 0;
    while (rank < singular.size() && singular(rank) > cutoff) ++rank;
    if (rank == 0) return 0;

    const double scale =
        std::max(std::abs(singular(0)), std::abs(cutoff));
    const double tolerance = symmetricBackwardError(singular.size(), scale);
    // The last kept value sits on the cutoff, or the cutoff splits a pair
    // the backward error cannot tell apart.
    const bool on_cutoff =
        std::abs(singular(rank - 1) - cutoff) <= tolerance;
    const bool split =
        rank < singular.size() &&
        std::abs(singular(rank - 1) - singular(rank)) <= tolerance;
    if (!on_cutoff && !split) return rank;

    Eigen::Index begin = rank - 1;
    while (begin > 0 &&
           std::abs(singular(begin - 1) - singular(begin)) <= tolerance)
        --begin;
    return begin;
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_CANONICAL_EIGEN_H_
