// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ParameterSearch.h
 * @brief Minimize a black-box loss over a parameter box with a scalar GP.
 *
 * Coordinates live in the unit cube. A logarithmic bound is uniform in
 * log(parameter). An integer axis and an axis with a list of allowed
 * values are rounded to their lattice before the loss is called and
 * inside the acquisition, and a lattice point is evaluated once.
 * Expected improvement is the minimizer form. The lower
 * confidence bound is mu - kappa * sigma on the standardized loss.
 * When the initial losses cover more than two and a half decades, a
 * Nelder-Mead simplex polishes the best point: one length scale cannot
 * resolve a thin curved valley in that range.
 *
 * minimize() owns the loop and calls the loss itself. ParameterSearch is
 * the ask-and-tell form for a caller that runs the evaluations: observe()
 * records results and propose() returns the next batch of parameter
 * vectors.
 */

#ifndef GPR_BO_PARAMETER_SEARCH_H_
#define GPR_BO_PARAMETER_SEARCH_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/bo/ExpectedImprovement.h"
#include "gpr/bo/ScalarGaussianProcess.h"
#include "gpr/bo/ScalarHyperparameterFit.h"
#include "gpr/bo/ScalarSurrogate.h"
#include "gpr/bo/StationaryKernel.h"

namespace gpr {
namespace bo {

/**
 * @brief One axis of the search box.
 *
 * The first three members describe a continuous axis. integer restricts
 * it to the whole numbers in [ceil(lower), floor(upper)]. A non-empty
 * allowed_values replaces the interval by exactly those values, such as
 * the divisors of a core count, in the order given; the surrogate then
 * sees the position in the list, so neighbours in the list are similar.
 * categorical marks the allowed values as unordered labels: the default
 * kernel compares them only for equality.
 */
struct ParameterBound {
    double lower = 0.0;
    double upper = 1.0;
    bool logarithmic = false;
    bool integer = false;
    std::vector<double> allowed_values = {};
    bool categorical = false;
};

enum class ParameterAcquisition {
    ExpectedImprovement,
    LowerConfidenceBound,
};

struct ParameterSearchConfig {
    /// Zero selects 4 * dimension, and at least dimension + 1.
    int initial_evaluations = 0;
    int acquisition_evaluations = 20;
    int candidate_count = 256;
    /// Length scale of the default scaled-Euclidean kernel, on every axis.
    /// A kernel passed to minimize keeps its own distance.
    double length_scale = 0.35;
    double noise_variance = 1e-8;
    /// Stop once the best loss is at or below this value. Negative disables.
    double stop_loss = -1.0;
    ParameterAcquisition acquisition =
        ParameterAcquisition::ExpectedImprovement;
    double ucb_kappa = 2.0;
    /// ParameterSearch only: radial shape of its kernel. minimize() uses
    /// the squared exponential or the kernel it is given.
    RadialKind radial = RadialKind::SquaredExponential;
    /// ParameterSearch only: maximize the log marginal likelihood over the
    /// length scales, the signal variance and, without per-row noise, the
    /// noise variance before each proposal, once there are at least
    /// max(2 * dimension + 2, 6) rows. Off: length_scale, a unit signal
    /// variance and noise_variance are used as given.
    bool fit_hyperparameters = false;
    /// Starts of that fit.
    int fit_starts = 4;
    /// ParameterSearch only: noise variance of the feasibility model, in
    /// units of the root mean square of the observed constraint values.
    double constraint_noise_variance = 1e-4;
    /// ParameterSearch only: the loss is a noisy estimate. The incumbent
    /// is then the smallest posterior mean at the evaluated points, not
    /// the smallest observed loss, and an evaluated point may be proposed
    /// again as a replicate.
    bool noisy_objective = false;
};

/// @brief One evaluated parameter vector, as ParameterSearch::observe()
/// takes it.
struct ParameterObservation {
    Eigen::VectorXd parameters;
    double loss = 0.0;
    /// Variance of the noise in loss. Negative: not supplied, and the
    /// shared noise variance of the surrogate applies.
    double noise_variance = -1.0;
    /// Constraint value c(x): the point is feasible when it is at most
    /// zero. NaN: not supplied. A caller that knows only the outcome
    /// passes -1 for a feasible run and +1 for an infeasible one.
    double constraint = std::numeric_limits<double>::quiet_NaN();
};

struct ParameterSearchResult {
    Eigen::VectorXd parameters;
    double loss = std::numeric_limits<double>::infinity();
    int evaluations = 0;
};

/// @brief True for an integer axis or an axis with allowed values.
inline bool isDiscrete(const ParameterBound& bound)
{
    return bound.integer || !bound.allowed_values.empty();
}

/// @brief Throw std::invalid_argument unless the axis is well formed.
inline void validateBound(const ParameterBound& bound)
{
    if (!bound.allowed_values.empty()) {
        for (std::size_t i = 0; i < bound.allowed_values.size(); ++i) {
            if (!std::isfinite(bound.allowed_values[i])) {
                throw std::invalid_argument("allowed value is not finite");
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (bound.allowed_values[i] == bound.allowed_values[j]) {
                    throw std::invalid_argument("allowed value is repeated");
                }
            }
        }
        return;
    }
    if (bound.categorical) {
        throw std::invalid_argument("categorical axis needs allowed values");
    }
    if (!(bound.upper > bound.lower) || !std::isfinite(bound.lower) ||
        !std::isfinite(bound.upper)) {
        throw std::invalid_argument("parameter bound is empty");
    }
    if (bound.logarithmic && !(bound.lower > 0.0)) {
        throw std::invalid_argument("logarithmic bound must be positive");
    }
    if (bound.integer && !(std::floor(bound.upper) >= std::ceil(bound.lower))) {
        throw std::invalid_argument("integer bound holds no whole number");
    }
}

/**
 * @brief Map a unit-cube coordinate to the parameter of its axis.
 *
 * An axis with k allowed values splits [0, 1] into k equal cells. An
 * integer axis maps as the continuous one does and rounds to the nearest
 * whole number in the interval.
 */
inline double unitToParameter(double unit, const ParameterBound& bound)
{
    const double clamped = std::min(1.0, std::max(0.0, unit));
    if (!bound.allowed_values.empty()) {
        const std::size_t count = bound.allowed_values.size();
        const std::size_t index = std::min(
            count - 1, static_cast<std::size_t>(
                           std::floor(clamped * static_cast<double>(count))));
        return bound.allowed_values[index];
    }
    double value = 0.0;
    if (bound.logarithmic) {
        const double plain = std::log(bound.upper) - std::log(bound.lower);
        if (plain > 0.0 && std::isfinite(plain)) {
            value = std::exp(std::log(bound.lower) + clamped * plain);
        } else {
            // The difference of logs cancelled. Rebuild the width with log1p
            // and pin the endpoints, which exp(log(lower) + tiny) misses.
            const double stable =
                std::log1p((bound.upper - bound.lower) / bound.lower);
            if (!(stable > 0.0) || !std::isfinite(stable) || !(clamped > 0.0)) {
                value = bound.lower;
            } else if (!(clamped < 1.0)) {
                value = bound.upper;
            } else {
                value = bound.lower * std::exp(clamped * stable);
                if (!(value > bound.lower)) value = bound.lower;
                if (!(value < bound.upper)) value = bound.upper;
            }
        }
    } else {
        const double width = bound.upper - bound.lower;
        if (std::isfinite(width)) {
            value = bound.lower + clamped * width;
        } else if (!(clamped > 0.0)) {
            // 0 * Inf is NaN when the endpoints are opposite infinities.
            value = bound.lower;
        } else if (!(clamped < 1.0)) {
            value = bound.upper;
        } else {
            value = bound.lower * (1.0 - clamped) + bound.upper * clamped;
        }
    }
    if (bound.integer) {
        value = std::min(std::floor(bound.upper),
                         std::max(std::ceil(bound.lower), std::round(value)));
    }
    return value;
}

/**
 * @brief Unit-cube coordinate of a parameter, the inverse of
 * unitToParameter().
 *
 * Allowed value i of k sits at i / (k - 1), and at 0.5 when k is one. A
 * parameter that is not an allowed value takes the coordinate of the
 * nearest one. Other axes are clamped to [0, 1].
 */
inline double parameterToUnit(double parameter, const ParameterBound& bound)
{
    if (!bound.allowed_values.empty()) {
        const std::size_t count = bound.allowed_values.size();
        std::size_t nearest = 0;
        for (std::size_t i = 1; i < count; ++i) {
            if (std::abs(bound.allowed_values[i] - parameter) <
                std::abs(bound.allowed_values[nearest] - parameter)) {
                nearest = i;
            }
        }
        return count == 1 ? 0.5
                          : static_cast<double>(nearest) /
                                static_cast<double>(count - 1);
    }
    double unit = 0.0;
    if (bound.logarithmic) {
        const double plain = std::log(bound.upper) - std::log(bound.lower);
        if (plain > 0.0 && std::isfinite(plain)) {
            unit = (std::log(parameter) - std::log(bound.lower)) / plain;
        } else if (!(parameter > bound.lower)) {
            unit = 0.0;
        } else if (!(parameter < bound.upper)) {
            // 0 / 0 is NaN when the logs cancel, and the clamp reports 0.
            unit = 1.0;
        } else {
            const double stable =
                std::log1p((bound.upper - bound.lower) / bound.lower);
            const double here =
                std::log1p((parameter - bound.lower) / bound.lower);
            unit = (stable > 0.0 && std::isfinite(stable) && here > 0.0 &&
                    std::isfinite(here))
                       ? here / stable
                       : 0.0;
        }
    } else {
        const double width = bound.upper - bound.lower;
        if (std::isfinite(width)) {
            unit = (parameter - bound.lower) / width;
        } else if (!(parameter > bound.lower)) {
            unit = 0.0;
        } else if (!(parameter < bound.upper)) {
            // Inf / Inf is NaN, and the clamp below would report the lower end.
            unit = 1.0;
        } else {
            const double neg_lower = -bound.lower;
            if (parameter <= 0.0) {
                const double numer = parameter + neg_lower;
                unit = 1.0 / (neg_lower / numer + bound.upper / numer);
            } else {
                const double to_upper = bound.upper - parameter;
                unit =
                    1.0 - 1.0 / (neg_lower / to_upper + bound.upper / to_upper);
            }
        }
    }
    if (!(unit >= 0.0)) return 0.0;
    return std::min(1.0, unit);
}

/// @brief The unit-cube coordinate of the lattice point a coordinate
/// rounds to. A continuous axis returns the clamped coordinate.
inline double snapUnit(double unit, const ParameterBound& bound)
{
    if (!isDiscrete(bound)) return std::min(1.0, std::max(0.0, unit));
    return parameterToUnit(unitToParameter(unit, bound), bound);
}

namespace detail {

inline std::vector<int> firstPrimes(int count)
{
    std::vector<int> primes;
    primes.reserve(static_cast<std::size_t>(count));
    for (int value = 2; static_cast<int>(primes.size()) < count; ++value) {
        bool prime = true;
        for (int known: primes) {
            if (known * known > value) break;
            if (value % known == 0) {
                prime = false;
                break;
            }
        }
        if (prime) primes.push_back(value);
    }
    return primes;
}

inline double radicalInverse(long long index, int base)
{
    double inverse = 1.0 / static_cast<double>(base);
    double digit_scale = inverse;
    double result = 0.0;
    long long rest = index;
    while (rest > 0) {
        result += static_cast<double>(rest % base) * digit_scale;
        rest /= base;
        digit_scale *= inverse;
    }
    return result;
}

inline Eigen::VectorXd haltonPoint(long long index, int dimension,
                                   const std::vector<int>& primes)
{
    Eigen::VectorXd point(dimension);
    for (int dim = 0; dim < dimension; ++dim) {
        point[dim] = radicalInverse(index, primes[dim]);
    }
    return point;
}

inline bool nearObserved(const Eigen::VectorXd& point,
                         const std::vector<Eigen::VectorXd>& observed,
                         double tolerance)
{
    for (const Eigen::VectorXd& row: observed) {
        if ((row - point).norm() <= tolerance) return true;
    }
    return false;
}

inline void appendLocalCandidates(const Eigen::VectorXd& center,
                                  std::vector<Eigen::VectorXd>* candidates)
{
    const double steps[] = {0.01, 0.03, 0.08, 0.15};
    for (Eigen::Index dim = 0; dim < center.size(); ++dim) {
        for (double step: steps) {
            for (double sign: {1.0, -1.0}) {
                Eigen::VectorXd shifted = center;
                shifted[dim] =
                    std::min(1.0, std::max(0.0, center[dim] + sign * step));
                candidates->push_back(std::move(shifted));
            }
        }
    }
}

/// Every coordinate rounded to the lattice of its axis.
inline Eigen::VectorXd snapToLattice(const Eigen::VectorXd& unit,
                                     const std::vector<ParameterBound>& bounds)
{
    Eigen::VectorXd snapped(unit.size());
    for (Eigen::Index dim = 0; dim < unit.size(); ++dim) {
        snapped[dim] =
            snapUnit(unit[dim], bounds[static_cast<std::size_t>(dim)]);
    }
    return snapped;
}

/// Unit coordinates of the lattice values next to the one unit rounds to:
/// the two neighbours of an ordered axis, every other label of a
/// categorical one. Empty for a continuous axis.
inline std::vector<double> latticeNeighbours(double unit,
                                             const ParameterBound& bound)
{
    std::vector<double> neighbours;
    if (!bound.allowed_values.empty()) {
        const std::size_t count = bound.allowed_values.size();
        const double here = snapUnit(unit, bound);
        for (std::size_t i = 0; i < count; ++i) {
            const double there =
                parameterToUnit(bound.allowed_values[i], bound);
            if (there == here) continue;
            const bool adjacent =
                std::abs(there - here) <=
                1.5 / static_cast<double>(std::max<std::size_t>(count - 1, 1));
            if (bound.categorical || adjacent) neighbours.push_back(there);
        }
    } else if (bound.integer) {
        const double value = unitToParameter(unit, bound);
        for (double step: {-1.0, 1.0}) {
            const double moved = value + step;
            if (moved >= std::ceil(bound.lower) &&
                moved <= std::floor(bound.upper)) {
                neighbours.push_back(parameterToUnit(moved, bound));
            }
        }
    }
    return neighbours;
}

/// The continuous steps of appendLocalCandidates plus, on a discrete axis,
/// the lattice neighbours of the center.
inline void appendLocalCandidates(const Eigen::VectorXd& center,
                                  const std::vector<ParameterBound>& bounds,
                                  std::vector<Eigen::VectorXd>* candidates)
{
    appendLocalCandidates(center, candidates);
    for (Eigen::Index dim = 0; dim < center.size(); ++dim) {
        for (double neighbour: latticeNeighbours(
                 center[dim], bounds[static_cast<std::size_t>(dim)])) {
            Eigen::VectorXd shifted = center;
            shifted[dim] = neighbour;
            candidates->push_back(std::move(shifted));
        }
    }
}

inline int bestLossIndex(const std::vector<double>& losses)
{
    int best = 0;
    for (int i = 1; i < static_cast<int>(losses.size()); ++i) {
        if (losses[static_cast<std::size_t>(i)] <
            losses[static_cast<std::size_t>(best)]) {
            best = i;
        }
    }
    return best;
}

inline Eigen::VectorXd clipUnit(Eigen::VectorXd point)
{
    for (Eigen::Index i = 0; i < point.size(); ++i) {
        point[i] = std::min(1.0, std::max(0.0, point[i]));
    }
    return point;
}

/// Nelder-Mead on the unit cube. evaluate appends every new point.
/// start is held by value: the caller's point may live in the vector
/// that evaluate grows, and that storage moves on reallocation.
template <typename Evaluate>
void nelderMead(Evaluate&& evaluate, Eigen::VectorXd start, double start_loss,
                int max_evaluations, double stop_loss)
{
    const int dimension = static_cast<int>(start.size());
    const double step = 0.1;
    std::vector<Eigen::VectorXd> simplex;
    std::vector<double> values;
    simplex.push_back(start);
    values.push_back(start_loss);
    int used = 0;
    for (int dim = 0; dim < dimension; ++dim) {
        Eigen::VectorXd vertex = start;
        const double up = 1.0 - start[dim];
        const double down = start[dim];
        double delta = up >= down ? std::min(step, up) : -std::min(step, down);
        if (!(std::abs(delta) > 1e-8)) {
            delta = start[dim] < 0.5 ? step : -step;
        }
        vertex[dim] = std::min(1.0, std::max(0.0, start[dim] + delta));
        simplex.push_back(vertex);
        values.push_back(evaluate(vertex));
        ++used;
        if (stop_loss >= 0.0 && values.back() <= stop_loss) return;
        if (used >= max_evaluations) return;
    }

    const double alpha = 1.0;
    const double gamma = 2.0;
    const double rho = 0.5;
    const double sigma = 0.5;
    while (used < max_evaluations) {
        std::vector<int> order(simplex.size());
        for (int i = 0; i < static_cast<int>(order.size()); ++i)
            order[i] = i;
        std::sort(order.begin(), order.end(), [&](int left, int right) {
            return values[static_cast<std::size_t>(left)] <
                   values[static_cast<std::size_t>(right)];
        });
        std::vector<Eigen::VectorXd> sorted_points;
        std::vector<double> sorted_values;
        sorted_points.reserve(simplex.size());
        sorted_values.reserve(values.size());
        for (int index: order) {
            sorted_points.push_back(simplex[static_cast<std::size_t>(index)]);
            sorted_values.push_back(values[static_cast<std::size_t>(index)]);
        }
        simplex.swap(sorted_points);
        values.swap(sorted_values);

        double diameter = 0.0;
        for (int i = 1; i <= dimension; ++i) {
            diameter = std::max(
                diameter,
                (simplex[static_cast<std::size_t>(i)] - simplex.front())
                    .norm());
        }
        if (diameter < 1e-4) return;
        if (stop_loss >= 0.0 && values.front() <= stop_loss) return;

        Eigen::VectorXd centroid = Eigen::VectorXd::Zero(dimension);
        for (int i = 0; i < dimension; ++i) {
            centroid += simplex[static_cast<std::size_t>(i)];
        }
        centroid /= static_cast<double>(dimension);
        const Eigen::VectorXd& worst = simplex.back();
        const Eigen::VectorXd reflected =
            clipUnit(centroid + alpha * (centroid - worst));
        const double reflected_value = evaluate(reflected);
        ++used;
        const double best_value = values.front();
        const double second_worst =
            values[static_cast<std::size_t>(dimension - 1)];
        if (best_value <= reflected_value && reflected_value < second_worst) {
            simplex.back() = reflected;
            values.back() = reflected_value;
            continue;
        }
        if (reflected_value < best_value) {
            if (used >= max_evaluations) {
                simplex.back() = reflected;
                values.back() = reflected_value;
                return;
            }
            const Eigen::VectorXd expanded =
                clipUnit(centroid + gamma * (reflected - centroid));
            const double expanded_value = evaluate(expanded);
            ++used;
            if (expanded_value < reflected_value) {
                simplex.back() = expanded;
                values.back() = expanded_value;
            } else {
                simplex.back() = reflected;
                values.back() = reflected_value;
            }
            continue;
        }
        if (used >= max_evaluations) return;
        const Eigen::VectorXd contracted =
            clipUnit(centroid + rho * (worst - centroid));
        const double contracted_value = evaluate(contracted);
        ++used;
        if (contracted_value < values.back()) {
            simplex.back() = contracted;
            values.back() = contracted_value;
            continue;
        }
        for (int i = 1; i <= dimension; ++i) {
            if (used >= max_evaluations) return;
            simplex[static_cast<std::size_t>(i)] =
                clipUnit(simplex.front() +
                         sigma * (simplex[static_cast<std::size_t>(i)] -
                                  simplex.front()));
            values[static_cast<std::size_t>(i)] =
                evaluate(simplex[static_cast<std::size_t>(i)]);
            ++used;
        }
    }
}

struct CenteredSample {
    double mean = 0.0;
    double scale = 0.0;
};

/// Mean and sample standard deviation of read(0) .. read(count - 1).
/// Finite inputs match the direct sum. Overflowing sums are rescaled by
/// the largest magnitude so the second moment is not Inf.
template <typename Read>
CenteredSample centerAndScale(int count, Read read)
{
    CenteredSample sample;
    if (count <= 0) return sample;
    double sum = 0.0;
    for (int i = 0; i < count; ++i)
        sum += read(i);
    const double denom = static_cast<double>(std::max(count - 1, 1));
    bool overflow = !std::isfinite(sum);
    double mean = 0.0;
    if (!overflow) {
        mean = sum / static_cast<double>(count);
        double moment = 0.0;
        for (int i = 0; i < count; ++i) {
            const double delta = read(i) - mean;
            const double square = delta * delta;
            if (!std::isfinite(square)) overflow = true;
            moment += square;
        }
        if (!overflow && std::isfinite(moment)) {
            sample.mean = mean;
            sample.scale = std::sqrt(moment / denom);
            return sample;
        }
    }
    double max_abs = 0.0;
    for (int i = 0; i < count; ++i) {
        max_abs = std::max(max_abs, std::abs(read(i)));
    }
    if (!(max_abs > 0.0) || !std::isfinite(max_abs)) return sample;
    double scaled_sum = 0.0;
    for (int i = 0; i < count; ++i)
        scaled_sum += read(i) / max_abs;
    mean = (scaled_sum / static_cast<double>(count)) * max_abs;
    double dev_max = 0.0;
    for (int i = 0; i < count; ++i) {
        dev_max = std::max(dev_max, std::abs(read(i) - mean));
    }
    if (!(dev_max > 0.0) || !std::isfinite(dev_max)) {
        sample.mean = mean;
        return sample;
    }
    double acc = 0.0;
    for (int i = 0; i < count; ++i) {
        const double z = (read(i) - mean) / dev_max;
        acc += z * z;
    }
    sample.mean = mean;
    const double scale = dev_max * std::sqrt(acc / denom);
    sample.scale = std::isfinite(scale) ? scale : 0.0;
    return sample;
}

}  // namespace detail

template <typename Objective, typename Kernel>
ParameterSearchResult minimize(Objective&& objective,
                               const std::vector<ParameterBound>& bounds,
                               const ParameterSearchConfig& config,
                               const Kernel& kernel)
{
    const int dimension = static_cast<int>(bounds.size());
    if (dimension <= 0) {
        throw std::invalid_argument("parameter search needs a bound");
    }
    if (config.candidate_count <= 0 || config.acquisition_evaluations < 0 ||
        !(config.noise_variance >= 0.0) ||
        !std::isfinite(config.noise_variance)) {
        throw std::invalid_argument("parameter search config is invalid");
    }
    bool discrete = false;
    for (const ParameterBound& bound: bounds) {
        validateBound(bound);
        discrete = discrete || isDiscrete(bound);
    }

    const std::vector<int> primes = detail::firstPrimes(dimension);
    int initial = config.initial_evaluations;
    if (initial <= 0) initial = 4 * dimension;
    if (initial < dimension + 1) initial = dimension + 1;

    std::vector<Eigen::VectorXd> units;
    std::vector<double> losses;
    units.reserve(
        static_cast<std::size_t>(initial + config.acquisition_evaluations));
    losses.reserve(units.capacity());

    // The stored coordinate is the lattice point the loss was called at,
    // so the surrogate and the duplicate test see what was evaluated.
    auto evaluate = [&](const Eigen::VectorXd& requested) {
        const Eigen::VectorXd unit = detail::snapToLattice(requested, bounds);
        Eigen::VectorXd theta(dimension);
        for (int dim = 0; dim < dimension; ++dim) {
            theta[dim] = unitToParameter(unit[dim], bounds[dim]);
        }
        const double loss = objective(theta);
        if (!std::isfinite(loss)) {
            throw std::runtime_error("parameter loss is not finite");
        }
        units.push_back(unit);
        losses.push_back(loss);
        return loss;
    };

    // A discrete box can hold fewer points than the initial design asks
    // for: Halton points that round to a visited lattice point are skipped
    // and the scan gives up after 64 points per requested evaluation.
    long long halton_used = 0;
    const long long halton_limit = 64LL * static_cast<long long>(initial);
    for (long long index = 1; static_cast<long long>(losses.size()) < initial &&
                              index <= halton_limit;
         ++index) {
        halton_used = index;
        const Eigen::VectorXd point = detail::snapToLattice(
            detail::haltonPoint(index, dimension, primes), bounds);
        if (discrete && detail::nearObserved(point, units, 1e-6)) continue;
        evaluate(point);
    }
    int best = detail::bestLossIndex(losses);
    double initial_lo = losses.front();
    double initial_hi = losses.front();
    for (double loss: losses) {
        initial_lo = std::min(initial_lo, loss);
        initial_hi = std::max(initial_hi, loss);
    }
    // 10^2.5 separates an exponential pair residual from a unit-square bowl.
    // The simplex moves by fractions of an axis, which a lattice rounds
    // away, so a box with a discrete axis is not polished.
    const bool polish_valley =
        !discrete && initial_lo >= 0.0 &&
        initial_hi > std::pow(10.0, 2.5) * std::max(initial_lo, 1e-12);

    ScalarGaussianProcess<Kernel> gp(kernel);
    gp.setNoiseVariance(config.noise_variance);

    for (int step = 0; step < config.acquisition_evaluations; ++step) {
        if (config.stop_loss >= 0.0 &&
            losses[static_cast<std::size_t>(best)] <= config.stop_loss) {
            break;
        }
        const int n = static_cast<int>(losses.size());
        Eigen::MatrixXd inputs(n, dimension);
        Eigen::VectorXd outputs(n);
        for (int i = 0; i < n; ++i) {
            inputs.row(i) = units[static_cast<std::size_t>(i)].transpose();
            outputs[i] = losses[static_cast<std::size_t>(i)];
        }
        const detail::CenteredSample centered =
            detail::centerAndScale(n, [&](int i) { return outputs[i]; });
        const double mean = centered.mean;
        const double scale = centered.scale;
        if (!(scale > 1e-14) || !std::isfinite(scale)) break;
        outputs = (outputs.array() - mean) / scale;
        const double best_standardized =
            (losses[static_cast<std::size_t>(best)] - mean) / scale;

        gp.setObservations(inputs, outputs);
        if (!gp.fit()) {
            throw std::runtime_error("scalar GP covariance is not definite");
        }

        std::vector<Eigen::VectorXd> candidates;
        candidates.reserve(static_cast<std::size_t>(config.candidate_count) +
                           16);
        const long long halton_start =
            halton_used + 1LL +
            static_cast<long long>(step) *
                static_cast<long long>(config.candidate_count);
        for (int k = 0; k < config.candidate_count; ++k) {
            candidates.push_back(detail::haltonPoint(
                halton_start + static_cast<long long>(k), dimension, primes));
        }
        detail::appendLocalCandidates(units[static_cast<std::size_t>(best)],
                                      bounds, &candidates);
        // Rounding happens here, inside the acquisition: the surrogate
        // scores the lattice point that would be evaluated, and the
        // observed-point test below drops one that already was.
        for (Eigen::VectorXd& candidate: candidates) {
            candidate = detail::snapToLattice(candidate, bounds);
        }

        double best_score = -std::numeric_limits<double>::infinity();
        int chosen = -1;
        constexpr int batch = 64;
        for (int offset = 0; offset < static_cast<int>(candidates.size());
             offset += batch) {
            const int count =
                std::min(batch, static_cast<int>(candidates.size()) - offset);
            Eigen::MatrixXd queries(count, dimension);
            std::vector<int> kept;
            kept.reserve(static_cast<std::size_t>(count));
            int row = 0;
            for (int local = 0; local < count; ++local) {
                const Eigen::VectorXd& point =
                    candidates[static_cast<std::size_t>(offset + local)];
                if (detail::nearObserved(point, units, 1e-6)) continue;
                queries.row(row) = point.transpose();
                kept.push_back(offset + local);
                ++row;
            }
            if (row == 0) continue;
            Eigen::VectorXd predicted;
            Eigen::VectorXd deviation;
            gp.predict(queries.topRows(row), predicted, deviation);
            for (int local = 0; local < row; ++local) {
                const double mu = predicted[local];
                const double sigma = deviation[local];
                double score = 0.0;
                if (config.acquisition ==
                    ParameterAcquisition::LowerConfidenceBound) {
                    score = -lowerConfidenceBound(mu, sigma, config.ucb_kappa);
                } else {
                    score = expectedImprovementForMinimum(mu, best_standardized,
                                                          sigma);
                }
                if (score > best_score) {
                    best_score = score;
                    chosen = kept[static_cast<std::size_t>(local)];
                }
            }
        }
        const bool improvement =
            config.acquisition == ParameterAcquisition::LowerConfidenceBound ||
            best_score > 0.0;
        if (chosen < 0 || !improvement) break;
        evaluate(candidates[static_cast<std::size_t>(chosen)]);
        best = detail::bestLossIndex(losses);
    }

    if (polish_valley &&
        !(config.stop_loss >= 0.0 &&
          losses[static_cast<std::size_t>(best)] <= config.stop_loss)) {
        detail::nelderMead(evaluate, units[static_cast<std::size_t>(best)],
                           losses[static_cast<std::size_t>(best)],
                           std::max(160, 40 * dimension), config.stop_loss);
        best = detail::bestLossIndex(losses);
    }

    ParameterSearchResult result;
    result.parameters.resize(dimension);
    const Eigen::VectorXd& unit = units[static_cast<std::size_t>(best)];
    for (int dim = 0; dim < dimension; ++dim) {
        result.parameters[dim] = unitToParameter(unit[dim], bounds[dim]);
    }
    result.loss = losses[static_cast<std::size_t>(best)];
    result.evaluations = static_cast<int>(losses.size());
    return result;
}

/// Default kernel: one length scale on every unit-cube axis, squared
/// exponential. A categorical axis is compared for equality.
template <typename Objective>
ParameterSearchResult minimize(Objective&& objective,
                               const std::vector<ParameterBound>& bounds,
                               const ParameterSearchConfig& config)
{
    if (bounds.empty()) {
        throw std::invalid_argument("parameter search needs a bound");
    }
    if (!(config.length_scale > 0.0) || !std::isfinite(config.length_scale)) {
        throw std::invalid_argument("parameter search config is invalid");
    }
    std::vector<bool> categorical;
    for (const ParameterBound& bound: bounds) {
        categorical.push_back(bound.categorical);
    }
    const auto kernel = stationaryKernel(
        ScaledEuclideanDistance(
            Eigen::VectorXd::Constant(static_cast<Eigen::Index>(bounds.size()),
                                      config.length_scale),
            categorical),
        SquaredExponential(1.0));
    return minimize(std::forward<Objective>(objective), bounds, config, kernel);
}

/**
 * @brief Ask-and-tell minimization of a noisy loss over a parameter box.
 *
 * The caller evaluates the loss. observe() records one result, with its
 * noise variance when the caller knows it, and propose() returns the next
 * parameter vectors to run. The surrogate is a ScalarSurrogate on the
 * unit cube, fitted to losses standardized to zero mean and unit variance.
 *
 * propose(q) builds a batch with the constant liar heuristic of
 * Ginsbourger, Le Riche and Carraro (2010): after each pick the surrogate
 * is conditioned on a made-up observation at that point, whose value is
 * the incumbent (the "CL-min" lie), and the acquisition is maximized
 * again. The hyperparameters are not refitted on the lies. The q points
 * can then be evaluated together, for example in one allocation.
 *
 * An observation may carry a constraint value c(x), feasible when
 * c(x) <= 0. A second scalar GP models c, and expected improvement is
 * multiplied by the probability of feasibility P(c(x) <= 0), as in
 * Gardner et al. (2014) and Gelbart, Snoek and Adams (2014). The
 * feasibility model is a GP regression on the constraint value, or on
 * labels -1 (feasible) and +1 (infeasible) when only the outcome is
 * known. It is not a classification likelihood: with labels the
 * probability is a heuristic score and is not calibrated.
 *
 * With ParameterSearchConfig::noisy_objective the incumbent is the
 * smallest posterior mean at the evaluated points instead of the smallest
 * observed loss: the plug-in form of expected improvement for a noisy
 * oracle, reviewed by Picheny, Wagner and Ginsbourger (2013). One lucky
 * noisy run then does not set the bar every later candidate has to beat.
 */
class ParameterSearch {
public:
    explicit ParameterSearch(std::vector<ParameterBound> bounds,
                             ParameterSearchConfig config = {})
        : bounds_(std::move(bounds)), config_(std::move(config))
    {
        if (bounds_.empty()) {
            throw std::invalid_argument("parameter search needs a bound");
        }
        if (config_.candidate_count <= 0 || config_.fit_starts <= 0 ||
            !(config_.length_scale > 0.0) ||
            !std::isfinite(config_.length_scale) ||
            !(config_.noise_variance >= 0.0) ||
            !std::isfinite(config_.noise_variance) ||
            !(config_.constraint_noise_variance >= 0.0) ||
            !std::isfinite(config_.constraint_noise_variance)) {
            throw std::invalid_argument("parameter search config is invalid");
        }
        bool any_categorical = false;
        for (const ParameterBound& bound: bounds_) {
            validateBound(bound);
            categorical_.push_back(bound.categorical);
            any_categorical = any_categorical || bound.categorical;
        }
        if (!any_categorical) categorical_.clear();
        primes_ = detail::firstPrimes(dimension());
    }

    [[nodiscard]] int dimension() const noexcept
    {
        return static_cast<int>(bounds_.size());
    }

    [[nodiscard]] int observationCount() const noexcept
    {
        return static_cast<int>(losses_.size());
    }

    [[nodiscard]] const ParameterSearchConfig& config() const noexcept
    {
        return config_;
    }

    [[nodiscard]] const std::vector<ParameterBound>& bounds() const noexcept
    {
        return bounds_;
    }

    /**
     * @brief Record one evaluated parameter vector.
     *
     * The parameters are moved to the lattice of their axes and clamped
     * to the box. Either every observation carries a noise variance or
     * none does; a mixture throws std::invalid_argument. A run that
     * produced no loss is recorded with a non-finite loss and a positive
     * constraint: it informs the feasibility model only.
     */
    void observe(const ParameterObservation& observation)
    {
        if (observation.parameters.size() != dimension()) {
            throw std::invalid_argument("parameter count differs");
        }
        const bool has_constraint = !std::isnan(observation.constraint);
        if (has_constraint && !std::isfinite(observation.constraint)) {
            throw std::invalid_argument("constraint value is not finite");
        }
        if (has_constraint &&
            config_.acquisition != ParameterAcquisition::ExpectedImprovement) {
            throw std::invalid_argument(
                "a constraint needs the expected improvement acquisition");
        }
        const bool failed_run = has_constraint && observation.constraint > 0.0;
        if (!observation.parameters.allFinite() ||
            (!std::isfinite(observation.loss) && !failed_run)) {
            throw std::invalid_argument("parameter observation is not finite");
        }
        const bool has_noise = observation.noise_variance >= 0.0;
        if (std::isnan(observation.noise_variance) ||
            (has_noise && !std::isfinite(observation.noise_variance))) {
            throw std::invalid_argument(
                "observation noise variance must be non-negative");
        }
        if (!losses_.empty() && has_noise != row_noise_) {
            throw std::invalid_argument(
                "supply a noise variance for every observation or for none");
        }
        row_noise_ = has_noise;
        units_.push_back(toUnit(observation.parameters));
        losses_.push_back(std::isfinite(observation.loss)
                              ? observation.loss
                              : std::numeric_limits<double>::quiet_NaN());
        noises_.push_back(has_noise ? observation.noise_variance : 0.0);
        constraints_.push_back(observation.constraint);
        model_.reset();
    }

    /// @brief Record a loss observed with the shared noise variance.
    void observe(const Eigen::VectorXd& parameters, double loss)
    {
        ParameterObservation observation;
        observation.parameters = parameters;
        observation.loss = loss;
        observe(observation);
    }

    /// @brief Record a loss observed with its own noise variance.
    void observe(const Eigen::VectorXd& parameters, double loss,
                 double noise_variance)
    {
        if (!(noise_variance >= 0.0)) {
            throw std::invalid_argument(
                "observation noise variance must be non-negative");
        }
        ParameterObservation observation;
        observation.parameters = parameters;
        observation.loss = loss;
        observation.noise_variance = noise_variance;
        observe(observation);
    }

    /**
     * @brief Propose up to count parameter vectors to evaluate next.
     *
     * Without observations the points are the next ones of a Halton
     * sequence. Otherwise they maximize the acquisition one after the
     * other under the constant liar. Before any feasible loss is known
     * the acquisition is the probability of feasibility alone. Fewer
     * than count vectors come back when the box holds fewer unevaluated
     * lattice points.
     */
    [[nodiscard]] std::vector<Eigen::VectorXd> propose(int count)
    {
        if (count <= 0) {
            throw std::invalid_argument("proposal count must be positive");
        }
        std::vector<Eigen::VectorXd> chosen;
        if (losses_.empty()) {
            const long long attempt_limit =
                64LL * static_cast<long long>(count);
            for (long long attempt = 0;
                 static_cast<long long>(chosen.size()) < count &&
                 attempt < attempt_limit;
                 ++attempt) {
                const Eigen::VectorXd point = nextHalton();
                if (detail::nearObserved(point, chosen, kDuplicateTolerance)) {
                    continue;
                }
                chosen.push_back(point);
            }
            return toParameters(chosen);
        }
        refresh();
        Model working = *model_;
        const Incumbent incumbent = findIncumbent(*model_);
        const Eigen::VectorXd center =
            incumbent.exists ? incumbent.unit : units_.back();
        for (int slot = 0; slot < count; ++slot) {
            std::vector<Eigen::VectorXd> candidates;
            candidates.reserve(
                static_cast<std::size_t>(config_.candidate_count) + 16);
            for (int k = 0; k < config_.candidate_count; ++k) {
                candidates.push_back(nextHalton());
            }
            detail::appendLocalCandidates(center, bounds_, &candidates);
            const int pick =
                bestCandidate(working, incumbent, chosen, &candidates);
            if (pick < 0) break;
            chosen.push_back(candidates[static_cast<std::size_t>(pick)]);
            if (slot + 1 < count && incumbent.exists) {
                loadObservations(&working, chosen, incumbent.standardized);
                if (!working.surrogate.fit()) break;
            }
        }
        return toParameters(chosen);
    }

    /**
     * @brief The incumbent, its loss and the number of observations.
     *
     * The incumbent is the feasible evaluated parameter vector with the
     * smallest loss.
     * With noisy_objective it is the one with the smallest posterior
     * mean, and loss is that mean.
     * @throws std::logic_error without a feasible observation.
     */
    [[nodiscard]] ParameterSearchResult best()
    {
        refresh();
        const Incumbent incumbent = findIncumbent(*model_);
        if (!incumbent.exists) {
            throw std::logic_error(
                "parameter search has no feasible observation");
        }
        ParameterSearchResult result;
        result.parameters = toParameters({incumbent.unit}).front();
        result.loss = incumbent.loss;
        result.evaluations = observationCount();
        return result;
    }

    /**
     * @brief Surrogate prediction of the latent loss, in the units of the
     * observed losses, at each row of parameters.
     * @throws std::logic_error without an observed loss.
     */
    void predict(const Eigen::MatrixXd& parameters, Eigen::VectorXd& mean,
                 Eigen::VectorXd& standard_deviation)
    {
        const Eigen::MatrixXd queries = toUnitRows(parameters);
        refresh();
        requireObjective();
        model_->surrogate.predict(queries, mean, standard_deviation);
        mean = (mean.array() * model_->scale + model_->mean).matrix();
        standard_deviation *= model_->scale;
    }

    /**
     * @brief Probability of feasibility P(c(x) <= 0) at each row of
     * parameters. One everywhere while no constraint value is observed.
     * @throws std::logic_error without observations.
     */
    void predictFeasibility(const Eigen::MatrixXd& parameters,
                            Eigen::VectorXd& probability)
    {
        const Eigen::MatrixXd queries = toUnitRows(parameters);
        refresh();
        probability = feasibility(*model_, queries);
    }

    /**
     * @brief Hyperparameters of the loss surrogate, on the unit cube and
     * for the standardized loss.
     * @throws std::logic_error without an observed loss.
     */
    [[nodiscard]] const ScalarHyperparameters& hyperparameters()
    {
        refresh();
        requireObjective();
        return model_->surrogate.hyperparameters();
    }

private:
    static constexpr double kDuplicateTolerance = 1e-6;

    struct Model {
        ScalarSurrogate surrogate;
        /// loss = standardized * scale + mean.
        double mean = 0.0;
        double scale = 1.0;
        /// False while no row has a loss.
        bool has_objective = false;
        /// GP on constraint / constraint_scale. Empty without constraint
        /// values.
        std::optional<ScalarSurrogate> feasibility = std::nullopt;
        double constraint_scale = 1.0;
    };

    struct Incumbent {
        bool exists = false;
        Eigen::VectorXd unit;
        /// Value the acquisition improves on, in standardized units.
        double standardized = 0.0;
        /// The same value in the units of the observed losses.
        double loss = 0.0;
    };

    void requireObjective() const
    {
        if (!model_->has_objective) {
            throw std::logic_error("parameter search has no observed loss");
        }
    }

    Eigen::VectorXd toUnit(const Eigen::VectorXd& parameters) const
    {
        Eigen::VectorXd unit(dimension());
        for (int dim = 0; dim < dimension(); ++dim) {
            const ParameterBound& bound =
                bounds_[static_cast<std::size_t>(dim)];
            unit[dim] =
                snapUnit(parameterToUnit(parameters[dim], bound), bound);
        }
        return unit;
    }

    Eigen::MatrixXd toUnitRows(const Eigen::MatrixXd& parameters) const
    {
        if (parameters.cols() != dimension()) {
            throw std::invalid_argument("parameter count differs");
        }
        Eigen::MatrixXd queries(parameters.rows(), dimension());
        for (Eigen::Index row = 0; row < parameters.rows(); ++row) {
            const Eigen::VectorXd point = parameters.row(row).transpose();
            queries.row(row) = toUnit(point).transpose();
        }
        return queries;
    }

    std::vector<Eigen::VectorXd> toParameters(
        const std::vector<Eigen::VectorXd>& units) const
    {
        std::vector<Eigen::VectorXd> parameters;
        parameters.reserve(units.size());
        for (const Eigen::VectorXd& unit: units) {
            Eigen::VectorXd theta(dimension());
            for (int dim = 0; dim < dimension(); ++dim) {
                theta[dim] = unitToParameter(
                    unit[dim], bounds_[static_cast<std::size_t>(dim)]);
            }
            parameters.push_back(std::move(theta));
        }
        return parameters;
    }

    Eigen::VectorXd nextHalton()
    {
        return detail::snapToLattice(
            detail::haltonPoint(halton_index_++, dimension(), primes_),
            bounds_);
    }

    /// True when row i may be the incumbent: it has a loss and no
    /// constraint value above zero.
    bool feasibleRow(std::size_t row) const
    {
        return std::isfinite(losses_[row]) && !(constraints_[row] > 0.0);
    }

    /// Condition the loss surrogate on the rows that have a loss and,
    /// after them, on one lie per pending point.
    void loadObservations(Model* model,
                          const std::vector<Eigen::VectorXd>& pending,
                          double lie) const
    {
        std::vector<std::size_t> rows;
        for (std::size_t row = 0; row < losses_.size(); ++row) {
            if (std::isfinite(losses_[row])) rows.push_back(row);
        }
        const Eigen::Index n = static_cast<Eigen::Index>(rows.size());
        const Eigen::Index m = static_cast<Eigen::Index>(pending.size());
        Eigen::MatrixXd inputs(n + m, dimension());
        Eigen::VectorXd outputs(n + m);
        Eigen::VectorXd noise;
        if (row_noise_) noise.resize(n + m);
        std::vector<double> scaled_noise;
        for (Eigen::Index i = 0; i < n; ++i) {
            const std::size_t row = rows[static_cast<std::size_t>(i)];
            inputs.row(i) = units_[row].transpose();
            outputs[i] = (losses_[row] - model->mean) / model->scale;
            if (row_noise_) {
                const double scale_sq = model->scale * model->scale;
                noise[i] = std::isfinite(scale_sq)
                               ? noises_[row] / scale_sq
                               : (noises_[row] / model->scale) / model->scale;
                scaled_noise.push_back(noise[i]);
            }
        }
        // A lie is as noisy as a typical run: the median row variance.
        double lie_noise = 0.0;
        if (row_noise_ && !scaled_noise.empty()) {
            std::sort(scaled_noise.begin(), scaled_noise.end());
            lie_noise = scaled_noise[scaled_noise.size() / 2];
        }
        for (Eigen::Index j = 0; j < m; ++j) {
            inputs.row(n + j) =
                pending[static_cast<std::size_t>(j)].transpose();
            outputs[n + j] = lie;
            if (row_noise_) noise[n + j] = lie_noise;
        }
        model->surrogate.setObservations(inputs, outputs, noise);
    }

    /// Fit the hyperparameters when configured and there are enough rows,
    /// then condition. The configured hyperparameters stay when no start
    /// of the fit has a finite likelihood.
    void condition(ScalarSurrogate* surrogate,
                   const ScalarHyperparameters& configured) const
    {
        surrogate->setHyperparameters(configured);
        const int rows = static_cast<int>(surrogate->observationCount());
        if (config_.fit_hyperparameters &&
            rows >= std::max(2 * dimension() + 2, 6)) {
            // The box is in unit-cube lengths and standardized variances.
            ScalarFitConfig fit;
            fit.starts = config_.fit_starts;
            fit.bounds.length_scale_lower = Eigen::VectorXd::Constant(1, 0.05);
            fit.bounds.length_scale_upper = Eigen::VectorXd::Constant(1, 5.0);
            fit.bounds.signal_variance_lower = 0.05;
            fit.bounds.signal_variance_upper = 20.0;
            fit.bounds.noise_variance_lower = 1e-8;
            fit.bounds.noise_variance_upper = 1.0;
            try {
                surrogate->optimizeHyperparameters(fit);
                return;
            } catch (const std::runtime_error&) {
                surrogate->setHyperparameters(configured);
            }
        }
        if (!surrogate->fit()) {
            throw std::runtime_error("scalar GP covariance is not definite");
        }
    }

    void refresh()
    {
        if (model_) return;
        if (losses_.empty()) {
            throw std::logic_error("parameter search has no observations");
        }
        Model model{ScalarSurrogate(dimension(), config_.radial)};
        std::vector<double> finite_losses;
        finite_losses.reserve(losses_.size());
        for (double loss: losses_) {
            if (std::isfinite(loss)) finite_losses.push_back(loss);
        }
        const int count = static_cast<int>(finite_losses.size());
        const detail::CenteredSample centered = detail::centerAndScale(
            count,
            [&](int i) { return finite_losses[static_cast<std::size_t>(i)]; });
        ScalarHyperparameters hyper;
        hyper.length_scales =
            Eigen::VectorXd::Constant(dimension(), config_.length_scale);
        hyper.signal_variance = 1.0;
        hyper.noise_variance = config_.noise_variance;
        if (count > 0) {
            model.mean = centered.mean;
            // Equal losses keep the unit scale.
            if (centered.scale > 1e-14) model.scale = centered.scale;
            model.surrogate.setCategorical(categorical_);
            model.surrogate.setHyperparameters(hyper);
            loadObservations(&model, {}, 0.0);
            condition(&model.surrogate, hyper);
            model.has_objective = true;
        }

        std::vector<std::size_t> constrained;
        for (std::size_t row = 0; row < constraints_.size(); ++row) {
            if (!std::isnan(constraints_[row])) constrained.push_back(row);
        }
        if (!constrained.empty()) {
            const Eigen::Index rows =
                static_cast<Eigen::Index>(constrained.size());
            Eigen::MatrixXd inputs(rows, dimension());
            Eigen::VectorXd outputs(rows);
            double square = 0.0;
            double max_abs = 0.0;
            bool square_overflow = false;
            for (Eigen::Index i = 0; i < rows; ++i) {
                const std::size_t row =
                    constrained[static_cast<std::size_t>(i)];
                inputs.row(i) = units_[row].transpose();
                outputs[i] = constraints_[row];
                max_abs = std::max(max_abs, std::abs(outputs[i]));
                const double term = outputs[i] * outputs[i];
                if (!std::isfinite(term)) square_overflow = true;
                square += term;
            }
            // The threshold is zero, so the values are scaled and not
            // shifted. A finite sum of squares keeps the direct root mean
            // square. An overflowing sum is rescaled by the largest magnitude.
            double rms = 0.0;
            if (!square_overflow && std::isfinite(square)) {
                rms = std::sqrt(square / static_cast<double>(rows));
            } else if (max_abs > 0.0 && std::isfinite(max_abs)) {
                double acc = 0.0;
                for (Eigen::Index i = 0; i < rows; ++i) {
                    const double z = outputs[i] / max_abs;
                    acc += z * z;
                }
                const double scaled_rms =
                    max_abs * std::sqrt(acc / static_cast<double>(rows));
                if (std::isfinite(scaled_rms)) rms = scaled_rms;
            }
            if (rms > 1e-14 && std::isfinite(rms)) model.constraint_scale = rms;
            outputs /= model.constraint_scale;
            ScalarSurrogate feasibility_model(dimension(), config_.radial);
            feasibility_model.setCategorical(categorical_);
            feasibility_model.setObservations(inputs, outputs);
            ScalarHyperparameters constraint_hyper = hyper;
            constraint_hyper.noise_variance = config_.constraint_noise_variance;
            condition(&feasibility_model, constraint_hyper);
            model.feasibility.emplace(std::move(feasibility_model));
        }
        model_.emplace(std::move(model));
    }

    /// P(c <= 0) at each unit-cube row; one without a feasibility model.
    Eigen::VectorXd feasibility(const Model& model,
                                const Eigen::MatrixXd& queries) const
    {
        Eigen::VectorXd probability = Eigen::VectorXd::Ones(queries.rows());
        if (!model.feasibility) return probability;
        Eigen::VectorXd mean;
        Eigen::VectorXd deviation;
        model.feasibility->predict(queries, mean, deviation);
        for (Eigen::Index row = 0; row < queries.rows(); ++row) {
            probability[row] =
                probabilityOfFeasibility(mean[row], deviation[row]);
        }
        return probability;
    }

    Incumbent findIncumbent(const Model& model) const
    {
        Incumbent incumbent;
        std::vector<std::size_t> rows;
        for (std::size_t row = 0; row < losses_.size(); ++row) {
            if (feasibleRow(row)) rows.push_back(row);
        }
        if (rows.empty() || !model.has_objective) return incumbent;
        incumbent.exists = true;
        if (config_.noisy_objective) {
            // Plug-in incumbent: the smallest posterior mean of the
            // latent loss at the feasible evaluated points.
            Eigen::MatrixXd queries(static_cast<Eigen::Index>(rows.size()),
                                    dimension());
            for (std::size_t i = 0; i < rows.size(); ++i) {
                queries.row(static_cast<Eigen::Index>(i)) =
                    units_[rows[i]].transpose();
            }
            Eigen::VectorXd mean;
            Eigen::VectorXd deviation;
            model.surrogate.predict(queries, mean, deviation);
            Eigen::Index smallest = 0;
            incumbent.standardized = mean.minCoeff(&smallest);
            incumbent.unit = units_[rows[static_cast<std::size_t>(smallest)]];
            incumbent.loss = incumbent.standardized * model.scale + model.mean;
            return incumbent;
        }
        std::size_t best = rows.front();
        for (std::size_t row: rows) {
            if (losses_[row] < losses_[best]) best = row;
        }
        incumbent.unit = units_[best];
        incumbent.loss = losses_[best];
        incumbent.standardized = (incumbent.loss - model.mean) / model.scale;
        return incumbent;
    }

    /// Round the candidates to the lattice, drop the pending ones and the
    /// evaluated ones, and return the index of the best score, or -1.
    int bestCandidate(const Model& model, const Incumbent& incumbent,
                      const std::vector<Eigen::VectorXd>& pending,
                      std::vector<Eigen::VectorXd>* candidates) const
    {
        std::vector<int> kept;
        std::vector<Eigen::VectorXd> kept_points;
        for (int index = 0; index < static_cast<int>(candidates->size());
             ++index) {
            Eigen::VectorXd& point =
                (*candidates)[static_cast<std::size_t>(index)];
            point = detail::snapToLattice(point, bounds_);
            // A noisy loss can be worth a replicate at an evaluated
            // point, so only pending points are excluded there.
            const bool evaluated =
                !config_.noisy_objective &&
                detail::nearObserved(point, units_, kDuplicateTolerance);
            if (evaluated ||
                detail::nearObserved(point, pending, kDuplicateTolerance) ||
                detail::nearObserved(point, kept_points, kDuplicateTolerance)) {
                continue;
            }
            kept.push_back(index);
            kept_points.push_back(point);
        }
        if (kept.empty()) return -1;
        const Eigen::Index rows = static_cast<Eigen::Index>(kept.size());
        Eigen::MatrixXd queries(rows, dimension());
        for (std::size_t row = 0; row < kept.size(); ++row) {
            queries.row(static_cast<Eigen::Index>(row)) =
                kept_points[row].transpose();
        }
        const Eigen::VectorXd feasible = feasibility(model, queries);
        Eigen::VectorXd predicted = Eigen::VectorXd::Zero(rows);
        Eigen::VectorXd deviation = Eigen::VectorXd::Zero(rows);
        if (model.has_objective) {
            model.surrogate.predict(queries, predicted, deviation);
        }
        double best_score = -std::numeric_limits<double>::infinity();
        Eigen::Index best_row = -1;
        Eigen::Index widest_row = 0;
        for (Eigen::Index row = 0; row < rows; ++row) {
            double score = 0.0;
            if (!incumbent.exists) {
                // No feasible loss yet: look for a feasible point first.
                score = feasible[row];
            } else if (config_.acquisition ==
                       ParameterAcquisition::LowerConfidenceBound) {
                score = -lowerConfidenceBound(predicted[row], deviation[row],
                                              config_.ucb_kappa);
            } else {
                score =
                    feasible[row] *
                    expectedImprovementForMinimum(
                        predicted[row], incumbent.standardized, deviation[row]);
            }
            if (score > best_score) {
                best_score = score;
                best_row = row;
            }
            if (deviation[row] > deviation[widest_row]) widest_row = row;
        }
        // Where no candidate improves on the incumbent the batch is
        // filled with the most uncertain one.
        const bool improvement =
            (incumbent.exists &&
             config_.acquisition ==
                 ParameterAcquisition::LowerConfidenceBound) ||
            best_score > 0.0;
        const Eigen::Index row =
            improvement && best_row >= 0 ? best_row : widest_row;
        return kept[static_cast<std::size_t>(row)];
    }

    std::vector<ParameterBound> bounds_;
    ParameterSearchConfig config_;
    std::vector<bool> categorical_;
    std::vector<int> primes_;
    std::vector<Eigen::VectorXd> units_;
    /// NaN for a run that produced no loss.
    std::vector<double> losses_;
    std::vector<double> noises_;
    /// NaN for a row without a constraint value.
    std::vector<double> constraints_;
    bool row_noise_ = false;
    long long halton_index_ = 1;
    std::optional<Model> model_;
};

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_PARAMETER_SEARCH_H_
