// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file TrustRegionSegment.h
 * @brief Exact coverage of a straight step by the union of trust balls.
 *
 * The minimizer trusts the surrogate within `radius` of any training row,
 * measured as the largest displacement of one atom (coordinates are taken in
 * groups of three, a short tail forming the last group). That set is a
 * product of Euclidean balls, so it is convex, and its intersection with the
 * line through a step is one closed interval of the step parameter. The
 * interval comes from one quadratic per atom, so no sampling is involved. A
 * step stays trusted when those intervals, one per training row, cover the
 * whole segment, and the first uncovered parameter is where it leaves the
 * union. Testing only the end point misses a step that crosses the gap
 * between two disjoint balls and lands inside the second.
 */

#ifndef GPRIDGEIZATION_TRUSTREGIONSEGMENT_H_
#define GPRIDGEIZATION_TRUSTREGIONSEGMENT_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "gpr/linalg/SafeMath.h"

namespace gpr {
namespace optim {
namespace detail {

/// Largest displacement of one atom, with a short coordinate tail counted as
/// a final group.
inline double maxAtomDisplacement(const Eigen::VectorXd& delta)
{
    if (!delta.allFinite()) return std::numeric_limits<double>::infinity();
    const Eigen::Index d = delta.size();
    const Eigen::Index n_atoms = d / 3;
    double max_disp = 0.0;
    for (Eigen::Index a = 0; a < n_atoms; ++a) {
        max_disp = std::max(max_disp, delta.segment<3>(3 * a).norm());
    }
    if (3 * n_atoms < d) {
        max_disp = std::max(max_disp, delta.tail(d - 3 * n_atoms).norm());
    }
    return max_disp;
}

/// Parameters s in [0, 1] for which `from + s * step` lies in the closed ball
/// of `radius` around `center`. Returns false when no parameter does.
inline bool segmentBallInterval(const Eigen::VectorXd& from,
                                const Eigen::VectorXd& step,
                                const Eigen::VectorXd& center, double radius,
                                double& lo, double& hi)
{
    // A negative radius is an empty ball. Non-finite radii are not finite
    // trust balls, and a short center must not be indexed off its end.
    if (!(radius >= 0.0) || !std::isfinite(radius) ||
        from.size() != step.size() || from.size() != center.size() ||
        !from.allFinite() || !step.allFinite() || !center.allFinite()) {
        return false;
    }
    const Eigen::Index d = from.size();
    lo = 0.0;
    hi = 1.0;
    for (Eigen::Index begin = 0; begin < d; begin += 3) {
        const Eigen::Index width = std::min<Eigen::Index>(3, d - begin);
        const Eigen::VectorXd u =
            from.segment(begin, width) - center.segment(begin, width);
        const Eigen::VectorXd v = step.segment(begin, width);
        const double a = v.squaredNorm();
        const double b = u.dot(v);
        // ||u||^2 - radius^2 cancels on the sphere and can call an exterior
        // point interior. hypot is overflow-safe for a group of at most 3.
        double unorm = 0.0;
        if (width == 1)
            unorm = std::abs(u(0));
        else if (width == 2)
            unorm = std::hypot(u(0), u(1));
        else
            unorm = std::hypot(u(0), u(1), u(2));
        const double c = (unorm - radius) * (unorm + radius);
        if (a == 0.0) {
            if (c > 0.0) return false;
            continue;
        }
        // Solve a s^2 + 2 b s + c = 0 using Kahan's FMA discriminant and
        // cancellation-free Citardauq roots.
        const auto roots = gpr::safemath::solveQuadraticReal(a, 2.0 * b, c);
        if (!roots.has_value() || !std::isfinite(roots->first) ||
            !std::isfinite(roots->second))
            return false;
        lo = std::max(lo, roots->first);
        hi = std::min(hi, roots->second);
        if (lo > hi) return false;
    }
    return true;
}

/// Largest s in [0, 1] such that every point `from + t * (to - from)` with
/// 0 <= t <= s lies in the union of the closed trust balls of `radius` around
/// the rows of `centers`. It is 1 when the whole segment is covered and 0 when
/// `from` itself is not. Gaps narrower than `join_tolerance` in the step
/// parameter are treated as touching balls.
template <typename Centers>
double trustCoveredFraction(const Centers& centers, const Eigen::VectorXd& from,
                            const Eigen::VectorXd& to, double radius,
                            double join_tolerance = 1.0e-12)
{
    if (from.size() != to.size() || centers.cols() != from.size()) return 0.0;
    if (!(radius >= 0.0) || !std::isfinite(radius)) return 0.0;
    const Eigen::VectorXd step = to - from;
    std::vector<std::pair<double, double>> intervals;
    intervals.reserve(static_cast<std::size_t>(centers.rows()));
    for (Eigen::Index r = 0; r < centers.rows(); ++r) {
        const Eigen::VectorXd center = centers.row(r).transpose();
        double lo = 0.0;
        double hi = 0.0;
        if (segmentBallInterval(from, step, center, radius, lo, hi)) {
            intervals.emplace_back(lo, hi);
        }
    }
    std::sort(intervals.begin(), intervals.end());
    double reach = 0.0;
    for (const auto& [lo, hi]: intervals) {
        if (lo > reach + join_tolerance) break;
        reach = std::max(reach, hi);
        if (reach >= 1.0 - join_tolerance) return 1.0;
    }
    return reach;
}

}  // namespace detail
}  // namespace optim
}  // namespace gpr

#endif  // GPRIDGEIZATION_TRUSTREGIONSEGMENT_H_
