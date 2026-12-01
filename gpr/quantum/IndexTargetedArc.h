// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <limits>

#include "ArcTailAction.h"
#include "GaussianTwistedRestriction.h"

namespace gpr::quantum {
struct IndexTargetedArcKernel {
    std::vector<gaussian::Segment> segments;
    double shift{};
    std::size_t factorizations{};
};

// Adding tau to one left diagonal block per link gives H + tau I on
// the whole band. Its inertia on a fixed phase section is monotone in
// tau. Gaussian block factorizations locate an index-one interval without
// forming the dense band Hessian or changing the physical action.
inline IndexTargetedArcKernel indexOneArcKernel(
    const std::vector<gaussian::Segment>& segments,
    const Eigen::MatrixXd& normal)
{
    using M = Eigen::MatrixXd;
    if (segments.empty())
        throw std::invalid_argument("Nonempty arc search kernel required");
    const auto d = segments.front().A.rows();
    if (d < 1 || normal.rows() != Eigen::Index(segments.size()) * d ||
        normal.cols() < 1 || !normal.allFinite())
        throw std::invalid_argument(
            "Matching finite arc phase normals required");
    IndexTargetedArcKernel result;
    double scale = 1.;
    for (const auto& link: segments)
        scale = std::max(scale, link.A.cwiseAbs().maxCoeff() +
                                    link.rightEndpoint().cwiseAbs().maxCoeff() +
                                    2 * link.L.cwiseAbs().maxCoeff());
    auto assess = [&](double shift) {
        result.segments = segments;
        for (auto& link: result.segments) {
            const M right = link.rightEndpoint();
            link.rightA = right;
            link.A.diagonal().array() += shift;
        }
        ++result.factorizations;
        const auto spectrum = gaussian::restrictedTraceDeterminant(
            result.segments, M::Identity(d, d), normal);
        if (spectrum.inertia.zero || spectrum.unresolvedBorderEigenvalues)
            throw std::runtime_error(
                "Arc shift lies on an unresolved eigenvalue");
        result.shift = shift;
        return spectrum.inertia.negative;
    };
    const auto original = assess(0.);
    if (original == 1) return result;
    double low = 0., high = 0.;
    bool bracketed = false;
    for (unsigned k = 0; k < 48; ++k) {
        const double trial = original > 1 ? scale : -scale;
        const auto negative = assess(trial);
        if (negative == 1) return result;
        if ((original > 1 && negative == 0) ||
            (original == 0 && negative > 1)) {
            low = original > 1 ? 0. : trial;
            high = original > 1 ? trial : 0.;
            bracketed = true;
            break;
        }
        scale *= 2;
    }
    if (!bracketed)
        throw std::runtime_error("Cannot bracket an index-one arc kernel");
    for (unsigned k = 0; k < 80; ++k) {
        const double middle = low + .5 * (high - low);
        if (middle == low || middle == high) break;
        std::size_t negative;
        try {
            negative = assess(middle);
        } catch (const std::runtime_error&) {
            const double offset = 256 * std::numeric_limits<double>::epsilon() *
                                  std::max({1., scale, std::abs(middle)});
            const double adjacent = std::min(high, middle + offset);
            if (adjacent == high) throw;
            negative = assess(adjacent);
        }
        if (negative == 1) return result;
        if (negative > 1)
            low = result.shift;
        else
            high = result.shift;
    }
    throw std::runtime_error("No resolved index-one arc shift interval exists");
}

inline double quadraticArcActionChange(
    const ArcTailEvaluation& state,
    const std::vector<Eigen::VectorXd>& displacement)
{
    if (displacement.size() != state.gradient.size() ||
        displacement.size() != state.fluctuationSegments.size())
        throw std::invalid_argument(
            "Matching arc quadratic displacement required");
    double result = 0;
    for (std::size_t j = 0; j < displacement.size(); ++j) {
        const auto next = (j + 1) % displacement.size();
        const auto& link = state.fluctuationSegments[j];
        result += state.gradient[j].dot(displacement[j]) +
                  .5 * displacement[j].dot(link.A * displacement[j]) +
                  .5 * displacement[next].dot(link.rightEndpoint() *
                                              displacement[next]) -
                  displacement[j].dot(link.L * displacement[next]);
    }
    return result;
}

// Saddle steps can raise or lower the physical action. Agreement of the
// measured change with its local model controls either sign; it does not
// replace the full native gradient requirement at convergence.
inline bool arcActionChangeAgrees(double actual, double predicted, double scale)
{
    return std::isfinite(actual) && std::isfinite(predicted) &&
           std::abs(predicted) > 128 * std::numeric_limits<double>::epsilon() *
                                     std::max(1., std::abs(scale)) &&
           std::abs(actual - predicted) <= .5 * std::abs(predicted);
}
}  // namespace gpr::quantum
