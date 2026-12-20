// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace gpr::optim {

struct RestrictedPartitionedRfoStep {
    bool valid = false;
    /// A radius restriction or a homogeneous hard-case boundary is used.
    bool boundary = false;
    bool hard_case = false;
    /// c = sqrt(alpha); finite-alpha stationarity applies to regular steps.
    double scaling = 1.0;
    Eigen::VectorXd eigen_step;
    Eigen::VectorXd cartesian_step;
};

/// Restricted partitioned RFO on a Hessian spectrum.
/// `rgsaddle_prfo_step` mass-weights a Cartesian Hessian and brackets
/// alpha by doubling and bisection. `rgsaddle_trust_update` is Sella's
/// rho schedule. Neither is this secular problem on a supplied basis
/// whose columns need not be orthonormal, so this walk does not call
/// them and there is no second copy kept for a build without rgsaddle.
/// Mode zero is maximized and its complement, in ascending order, is
/// minimized; mode zero need not be the lowest, so a caller can follow a
/// mode. The full-column-rank map cartesian_modes converts eigenbasis
/// coefficients to Cartesian displacement; its columns need not be
/// orthonormal. Both partitions share
/// alpha = c^2, with c >= 1, and the Cartesian norm supplies the restriction.
///
/// Regular steps satisfy (D - mu I) s = -g and mu = c^2 g.s in each
/// partition. A feasible pure step has c = 1. A binding step retains the
/// feasible side of a continuous secular branch until the c bracket reaches
/// floating-point resolution; no monotonicity of the Cartesian norm is
/// required. An exact homogeneous hard case retains a boundary direction,
/// rather than claiming a finite alpha resolves a vanishing affine coordinate.
/// Scalar secular arithmetic uses the extended exponent range of long double.
/// Targets where long double has only binary64 range can decline extreme
/// inputs.
inline RestrictedPartitionedRfoStep restrictedPartitionedRfoStep(
    const Eigen::VectorXd& curvatures, const Eigen::VectorXd& gradient,
    const Eigen::MatrixXd& cartesian_modes, double radius)
{
    RestrictedPartitionedRfoStep out;
    const Eigen::Index n = curvatures.size();
    if (n < 2 || gradient.size() != n || cartesian_modes.cols() != n ||
        cartesian_modes.rows() == 0 || !curvatures.allFinite() ||
        !gradient.allFinite() || !cartesian_modes.allFinite() ||
        !(radius > 0.0) || !std::isfinite(radius))
        return out;
    for (Eigen::Index k = 2; k < n; ++k)
        if (curvatures(k) < curvatures(k - 1)) return out;

    // Stable and direct Euclidean norms can round to adjacent values at
    // the radius. The feasible bracket must satisfy both evaluations;
    // the stable value also handles overflow in the direct sum of squares.
    const auto cartesian_length = [](const Eigen::VectorXd& step) {
        const double stable = step.stableNorm();
        const double direct = step.norm();
        return std::isfinite(direct) ? std::max(stable, direct) : stable;
    };

    const auto boundary_step = [&](Eigen::VectorXd direction) {
        RestrictedPartitionedRfoStep result;
        Eigen::VectorXd cartesian = cartesian_modes * direction;
        double length = cartesian_length(cartesian);
        if (!(length > 0.0) || !std::isfinite(length) || !cartesian.allFinite())
            return result;
        direction *= radius / length;
        if (!direction.allFinite()) return result;
        cartesian = cartesian_modes * direction;
        length = cartesian_length(cartesian);
        // Reconstruction is checked in the physical metric. A downward
        // rounding of the radial factor keeps a boundary point feasible.
        while (length > radius && std::isfinite(length)) {
            const double factor = std::nextafter(radius / length, 0.0);
            if (!(factor > 0.0 && factor < 1.0)) return result;
            const Eigen::VectorXd smaller = direction * factor;
            if ((smaller.array() == direction.array()).all()) return result;
            direction = smaller;
            cartesian = cartesian_modes * direction;
            length = cartesian_length(cartesian);
        }
        if (!(length > 0.0 && length <= radius) || !direction.allFinite() ||
            !cartesian.allFinite())
            return result;
        result.valid = true;
        result.boundary = true;
        result.hard_case = true;
        result.eigen_step = std::move(direction);
        result.cartesian_step = std::move(cartesian);
        return result;
    };

    // A nonnegative maximized mode with zero gradient has no preferred
    // affine displacement. Its canonical boundary direction also covers
    // a flat selected mode without inventing a nonzero gradient.
    if (gradient(0) == 0.0 && curvatures(0) >= 0.0)
        return boundary_step(Eigen::VectorXd::Unit(n, 0));

    struct Evaluation {
        bool valid = false;
        bool hard_case = false;
        double length = std::numeric_limits<double>::infinity();
        Eigen::VectorXd eigen_step;
        Eigen::VectorXd cartesian_step;
        Eigen::VectorXd hard_direction;
    };

    const auto evaluate = [&](double c) {
        Evaluation value;
        if (!(c >= 1.0) || !std::isfinite(c)) return value;

        // The lowest arrowhead eigenvalue is mu = b_min - delta. Its
        // positive gap solves a strictly increasing secular equation:
        // delta - b_min = sum_i (c*g_i)^2 / (b_i - b_min + delta).
        // Forming the gap directly retains tiny coupled negative modes
        // without subtracting equal eigenvalues or deflating their coupling.
        using Wide = long double;
        const Wide minimum = static_cast<Wide>(curvatures(1));
        std::vector<Wide> gaps(static_cast<std::size_t>(n - 1));
        std::vector<Wide> coupling(static_cast<std::size_t>(n - 1));
        Wide total_norm = 0.0L;
        Wide minimum_norm = 0.0L;
        bool coupled_minimum = false;
        for (Eigen::Index k = 1; k < n; ++k) {
            const auto i = static_cast<std::size_t>(k - 1);
            gaps[i] = static_cast<Wide>(curvatures(k)) - minimum;
            coupling[i] = static_cast<Wide>(c) * static_cast<Wide>(gradient(k));
            if (!std::isfinite(coupling[i])) return value;
            total_norm = std::hypot(total_norm, coupling[i]);
            if (gaps[i] == 0.0L) {
                minimum_norm = std::hypot(minimum_norm, coupling[i]);
                if (gradient(k) != 0.0) coupled_minimum = true;
            }
        }
        Eigen::VectorXd tail_step = Eigen::VectorXd::Zero(n - 1);
        if (!(total_norm == 0.0L && minimum >= 0.0L)) {
            if (!coupled_minimum) {
                Wide at_zero = -minimum;
                for (Eigen::Index k = 1; k < n; ++k) {
                    const auto i = static_cast<std::size_t>(k - 1);
                    if (gaps[i] > 0.0L)
                        at_zero -= coupling[i] * (coupling[i] / gaps[i]);
                }
                if (!std::isfinite(at_zero)) return value;
                if (minimum < 0.0L && at_zero >= 0.0L) {
                    value.valid = true;
                    value.hard_case = true;
                    value.hard_direction = Eigen::VectorXd::Unit(n, 1);
                    return value;
                }
            }
            // Omitting higher eigenspaces gives a lower gap bound; treating
            // every denominator as delta gives an upper bound. The
            // rationalized negative-curvature root avoids cancellation.
            const auto gap_bound = [&](Wide norm) {
                if (norm == 0.0L) return std::max(minimum, 0.0L);
                const Wide root = std::hypot(0.5L * minimum, norm);
                return minimum >= 0.0L
                           ? 0.5L * minimum + root
                           : (norm / (root - 0.5L * minimum)) * norm;
            };
            Wide lower_gap = gap_bound(minimum_norm);
            Wide upper_gap = gap_bound(total_norm);
            if (!(upper_gap >= lower_gap) || !std::isfinite(upper_gap))
                return value;
            if (!(upper_gap > 0.0L)) {
                value.valid = true;
                return value;
            }
            for (;;) {
                Wide middle = lower_gap > 0.0L
                                  ? std::sqrt(lower_gap) * std::sqrt(upper_gap)
                                  : 0.5L * upper_gap;
                if (!(middle > lower_gap && middle < upper_gap))
                    middle = lower_gap + 0.5L * (upper_gap - lower_gap);
                if (!(middle > lower_gap && middle < upper_gap)) break;
                Wide residual = middle - minimum;
                for (Eigen::Index k = 1; k < n; ++k) {
                    const auto i = static_cast<std::size_t>(k - 1);
                    residual -=
                        coupling[i] * (coupling[i] / (gaps[i] + middle));
                }
                if (!std::isfinite(residual)) return value;
                if (residual > 0.0L) {
                    upper_gap = middle;
                } else if (residual < 0.0L) {
                    lower_gap = middle;
                } else {
                    lower_gap = middle;
                    upper_gap = middle;
                    break;
                }
            }
            for (Eigen::Index k = 1; k < n; ++k) {
                const auto i = static_cast<std::size_t>(k - 1);
                const Wide denominator = gaps[i] + upper_gap;
                if (!(denominator > 0.0L)) {
                    if (gradient(k) == 0.0) continue;
                    value.valid = true;
                    return value;
                }
                const Wide coefficient =
                    -static_cast<Wide>(gradient(k)) / denominator;
                if (!std::isfinite(coefficient) ||
                    std::abs(coefficient) >
                        static_cast<Wide>(std::numeric_limits<double>::max())) {
                    value.valid = true;
                    return value;
                }
                tail_step(k - 1) = static_cast<double>(coefficient);
            }
        }

        double up_head = 0.0;
        double up_tail = 1.0;
        if (gradient(0) != 0.0) {
            const double b = curvatures(0) / c;
            const double up_scale =
                std::max(std::abs(b), std::abs(gradient(0)));
            const double half_b = 0.5 * (b / up_scale);
            const double g = gradient(0) / up_scale;
            const double root = std::hypot(half_b, g);
            if (curvatures(0) < 0.0) {
                up_head = g;
                up_tail = -half_b + root;
            } else {
                up_head = half_b + root;
                up_tail = g;
            }
            const double up_norm =
                std::max(std::abs(up_head), std::abs(up_tail));
            up_head /= up_norm;
            up_tail /= up_norm;
            if (up_tail < 0.0) {
                up_head = -up_head;
                up_tail = -up_tail;
            }
        }
        if (up_tail == 0.0) {
            value.valid = true;
            return value;
        }
        value.eigen_step.resize(n);
        value.eigen_step(0) = up_head / (c * up_tail);
        value.eigen_step.tail(n - 1) = tail_step;
        value.valid = true;
        // An unrepresentable affine step cannot supply a finite stored
        // candidate; larger c is still tried.
        if (!value.eigen_step.allFinite()) return value;
        value.cartesian_step = cartesian_modes * value.eigen_step;
        if (!value.cartesian_step.allFinite()) return value;
        value.length = cartesian_length(value.cartesian_step);
        return value;
    };

    Evaluation candidate = evaluate(1.0);
    if (!candidate.valid) return out;
    if (candidate.hard_case) return boundary_step(candidate.hard_direction);
    if (candidate.length <= radius) {
        if (!(candidate.length > 0.0)) return out;
        out.valid = true;
        out.eigen_step = std::move(candidate.eigen_step);
        out.cartesian_step = std::move(candidate.cartesian_step);
        return out;
    }

    double lower = 1.0;
    double upper = 1.0;
    Evaluation feasible;
    for (;;) {
        const double largest = std::numeric_limits<double>::max();
        const double next = upper > largest / 2.0 ? largest : 2.0 * upper;
        if (!(next > upper)) return out;
        upper = next;
        candidate = evaluate(upper);
        if (!candidate.valid) return out;
        if (candidate.hard_case) return boundary_step(candidate.hard_direction);
        if (candidate.length <= radius) {
            feasible = std::move(candidate);
            break;
        }
        lower = upper;
    }
    for (;;) {
        const double middle = lower + 0.5 * (upper - lower);
        if (!(middle > lower && middle < upper)) break;
        candidate = evaluate(middle);
        if (!candidate.valid) return out;
        if (candidate.hard_case) return boundary_step(candidate.hard_direction);
        if (candidate.length <= radius) {
            upper = middle;
            feasible = std::move(candidate);
        } else {
            lower = middle;
        }
    }
    if (!(feasible.length > 0.0 && feasible.length <= radius) ||
        !feasible.eigen_step.allFinite() ||
        !feasible.cartesian_step.allFinite())
        return out;
    out.valid = true;
    out.boundary = true;
    out.scaling = upper;
    out.eigen_step = std::move(feasible.eigen_step);
    out.cartesian_step = std::move(feasible.cartesian_step);
    return out;
}

struct CappedPartitionedRfo {
    RestrictedPartitionedRfoStep proposal;
    /// Radius of the solve that produced the applied step.
    double radius = 0.0;
    /// Length at which this direction's most displaced atom meets the limit.
    double radius_cap = 0.0;
};

static inline double largestAtomicDisplacement(const Eigen::VectorXd& step)
{
    if (step.size() < 3 || step.size() % 3 != 0) return step.stableNorm();
    double largest = 0.0;
    for (Eigen::Index atom = 0; atom < step.size() / 3; ++atom) {
        const double nrm = step.segment(3 * atom, 3).stableNorm();
        if (!std::isfinite(nrm)) return std::numeric_limits<double>::infinity();
        largest = std::max(largest, nrm);
    }
    return largest;
}

/// Partitioned RFO step whose largest atomic displacement is at most
/// `atomic_limit`. The Cartesian trust radius may be longer than that limit.
/// The first re-solve uses the length at which the current direction's most
/// displaced atom meets the limit. That shorter step can concentrate onto
/// fewer atoms, so the same bound is applied again. When a tighter radius
/// does not change the direction, the last feasible direction is scaled so
/// the most displaced atom meets the limit. A step that already meets the
/// limit is returned unchanged, including its boundary flag and the radius
/// the caller passed.
static inline CappedPartitionedRfo capCompleteStencilPartitionedRfo(
    const Eigen::VectorXd& curvatures, const Eigen::VectorXd& gradient,
    const Eigen::MatrixXd& cartesian_modes, double radius, double atomic_limit)
{
    CappedPartitionedRfo out;
    out.radius = radius;
    out.proposal = restrictedPartitionedRfoStep(curvatures, gradient,
                                                cartesian_modes, radius);
    if (!out.proposal.valid || !(atomic_limit > 0.0) ||
        !std::isfinite(atomic_limit)) {
        out.radius_cap = atomic_limit;
        return out;
    }
    const auto atomic_cap_of = [&](const Eigen::VectorXd& step) {
        const double largest = largestAtomicDisplacement(step);
        const double length = step.stableNorm();
        return largest > 0.0 && std::isfinite(largest)
                   ? atomic_limit * length / largest
                   : atomic_limit;
    };
    const auto scale_to_limit = [&](double largest) {
        const double scale = atomic_limit / largest;
        out.proposal.cartesian_step *= scale;
        out.proposal.eigen_step *= scale;
        out.proposal.boundary = false;
        out.radius_cap = std::min(out.radius_cap,
                                  atomic_cap_of(out.proposal.cartesian_step));
    };
    out.radius_cap = atomic_cap_of(out.proposal.cartesian_step);
    if (out.proposal.cartesian_step.stableNorm() > out.radius_cap) {
        out.radius = out.radius_cap;
        out.proposal = restrictedPartitionedRfoStep(
            curvatures, gradient, cartesian_modes, out.radius);
        if (!out.proposal.valid) return out;
        out.radius_cap = std::min(out.radius_cap,
                                  atomic_cap_of(out.proposal.cartesian_step));
    }
    // A step already within a rounding of the limit keeps the radius and
    // the boundary flag of the solve above. Only a clear overshoot is
    // tightened further.
    constexpr double relative = 1.0e-8;
    for (int pass = 0; pass < 8; ++pass) {
        const double largest =
            largestAtomicDisplacement(out.proposal.cartesian_step);
        if (!(largest > atomic_limit * (1.0 + relative)) ||
            !std::isfinite(largest))
            break;
        const double tighter = atomic_cap_of(out.proposal.cartesian_step);
        const bool can_retarget = tighter > 0.0 && std::isfinite(tighter) &&
                                  tighter < out.radius * (1.0 - 1.0e-15);
        if (!can_retarget) {
            scale_to_limit(largest);
            break;
        }
        out.radius = tighter;
        auto next = restrictedPartitionedRfoStep(curvatures, gradient,
                                                 cartesian_modes, out.radius);
        if (!next.valid) {
            scale_to_limit(largest);
            break;
        }
        out.proposal = std::move(next);
        out.radius_cap = std::min(out.radius_cap,
                                  atomic_cap_of(out.proposal.cartesian_step));
    }
    const double largest =
        largestAtomicDisplacement(out.proposal.cartesian_step);
    if (largest > atomic_limit * (1.0 + relative) && std::isfinite(largest))
        scale_to_limit(largest);
    return out;
}

/// @brief Result of Baker mode-following selection for partitioned RFO.
struct FollowedModeSelection {
    Eigen::Index index = 0;
    double overlap = 1.0;
};

/// @brief Select the mode to maximize in Baker mode-following.
///
/// When `followed` is empty or has a mismatched dimension, the lowest mode
/// (index 0) is maximized. Otherwise, the eligible mode with the largest
/// absolute overlap with `followed` is chosen.
///
/// When `curvature(0) < 0`, only modes with `curvature(k) <= 0.5 *
/// curvature(0)` are eligible: following a positive or much softer negative
/// mode while minimizing a strongly negative mode 0 drives partitioned RFO
/// downhill off the transition-state ridge into a basin. When all curvatures
/// are nonnegative, any finite mode is eligible.
inline FollowedModeSelection selectFollowedMode(
    const Eigen::VectorXd& curvature, const Eigen::MatrixXd& spectrum_modes,
    const Eigen::VectorXd& followed)
{
    FollowedModeSelection out;
    const Eigen::Index n = curvature.size();
    if (n <= 0 || spectrum_modes.cols() != n ||
        followed.size() != spectrum_modes.rows())
        return out;
    const double lowest_curvature = curvature(0);
    const bool negative_ridge =
        std::isfinite(lowest_curvature) && lowest_curvature < 0.0;
    const double max_followed_curvature = 0.5 * lowest_curvature;
    double best_overlap = -1.0;
    for (Eigen::Index k = 0; k < n; ++k) {
        if (k > 0) {
            if (!std::isfinite(curvature(k))) continue;
            if (negative_ridge && !(curvature(k) <= max_followed_curvature))
                continue;
        }
        const double overlap = std::abs(followed.dot(spectrum_modes.col(k)));
        if (overlap > best_overlap) {
            best_overlap = overlap;
            out.index = k;
            out.overlap = overlap;
        }
    }
    return out;
}

}  // namespace gpr::optim
