// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "FreeEnergySurrogate.h"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "gpr/bo/SplitMix64.h"
#include "gpr/derivatives/NestedAutoDiff.h"
#include "gpr/derivatives/RadialMeanDerivatives.h"
#include "gpr/linalg/Backend.h"
#ifdef GPR_LINALG_SCALAPACK
#include "gpr/linalg/DistributedState.h"
#endif
#include "gpr/ml/MapObjective.h"
#include "gpr/ml/RgminScg.h"

namespace gpr::bo {
namespace {

using derivatives::lift;
using derivatives::detail::Dual;

/// One derivative direction of the covariance: a coordinate of the left
/// argument x or of the right argument y.
struct Direction {
    bool left;
    int axis;
};

constexpr int kMaxDerivativeOrder = 4;

/// The optimizer settings hold the report level in a std::uint8_t.
constexpr int kMaxReportLevel = std::numeric_limits<std::uint8_t>::max();

template <int Depth>
struct Nested {
    using type = Dual<typename Nested<Depth - 1>::type>;
};
template <>
struct Nested<0> {
    using type = double;
};

/// Coordinate `axis` of one argument, seeded with a unit derivative at every
/// nesting level whose direction is that coordinate.
template <int Depth>
typename Nested<Depth>::type seededCoordinate(double value,
                                              const Direction* directions,
                                              bool left, int axis)
{
    if constexpr (Depth == 0) {
        return value;
    } else {
        using Inner = typename Nested<Depth - 1>::type;
        typename Nested<Depth>::type out(
            seededCoordinate<Depth - 1>(value, directions, left, axis));
        const Direction& direction = directions[Depth - 1];
        const bool seeded = direction.left == left && direction.axis == axis;
        out.derivatives()(0) = lift<Inner>(seeded ? 1.0 : 0.0);
        return out;
    }
}

template <int Depth>
double innermostDerivative(const typename Nested<Depth>::type& value)
{
    if constexpr (Depth == 0) {
        return value;
    } else {
        return innermostDerivative<Depth - 1>(value.derivatives()(0));
    }
}

/// Mixed partial of phi(|(x - y) * scale|^2) along every direction, with
/// phi the squared-exponential radial profile.
template <int Depth>
double unitCovarianceAt(const Direction* directions, const Eigen::VectorXd& x,
                        const Eigen::VectorXd& y, const Eigen::VectorXd& scale)
{
    using Real = typename Nested<Depth>::type;
    Real squared = lift<Real>(0.0);
    for (Eigen::Index axis = 0; axis < x.size(); ++axis) {
        const int index = static_cast<int>(axis);
        const Real offset =
            (seededCoordinate<Depth>(x[axis], directions, true, index) -
             seededCoordinate<Depth>(y[axis], directions, false, index)) *
            lift<Real>(scale[axis]);
        squared += offset * offset;
    }
    return innermostDerivative<Depth>(derivatives::detail::profileValue(
        derivatives::RadialProfile::SquaredExponential, squared));
}

/// Fourth mixed partial from lower orders. Eigen's AutoDiffScalar does not
/// nest four levels (its binary operators zero a derivative vector through
/// Scalar(0)), so the order is reduced with the profile identity
/// d/du_a exp(-|u|^2) = -2 u_a exp(-|u|^2), u = (x - y) * scale, applied to
/// the last direction by the Leibniz rule.
double fourthUnitCovariance(const Direction* directions,
                            const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                            const Eigen::VectorXd& scale)
{
    const auto chain = [&](const Direction& direction) {
        return (direction.left ? 1.0 : -1.0) * scale[direction.axis];
    };
    const Direction& last = directions[3];
    const double u = (x[last.axis] - y[last.axis]) * scale[last.axis];
    double sum = u * unitCovarianceAt<3>(directions, x, y, scale);
    for (int m = 0; m < 3; ++m) {
        if (directions[m].axis != last.axis) continue;
        Direction rest[2];
        for (int i = 0, k = 0; i < 3; ++i) {
            if (i != m) rest[k++] = directions[i];
        }
        sum += chain(directions[m]) * unitCovarianceAt<2>(rest, x, y, scale);
    }
    return -2.0 * chain(last) * sum;
}

double unitCovariance(const std::vector<Direction>& directions,
                      const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                      const Eigen::VectorXd& scale)
{
    switch (directions.size()) {
        case 0:
            return unitCovarianceAt<0>(directions.data(), x, y, scale);
        case 1:
            return unitCovarianceAt<1>(directions.data(), x, y, scale);
        case 2:
            return unitCovarianceAt<2>(directions.data(), x, y, scale);
        case 3:
            return unitCovarianceAt<3>(directions.data(), x, y, scale);
        case 4:
            return fourthUnitCovariance(directions.data(), x, y, scale);
        default:
            break;
    }
    throw std::logic_error("free-energy covariance derivative order exceeds 4");
}

/// phi takes |q - c|^2 with q = x / (sqrt(2) l), so k = s2 exp(-r^2 / 2l^2).
Eigen::VectorXd profileScale(const Eigen::VectorXd& lengthscales)
{
    return (std::sqrt(2.0) * lengthscales).cwiseInverse();
}

std::vector<Direction> directionsOf(const std::vector<int>& left_axes,
                                    const std::vector<int>& right_axes)
{
    std::vector<Direction> directions;
    directions.reserve(left_axes.size() + right_axes.size() + 1);
    for (const int axis: left_axes)
        directions.push_back({true, axis});
    for (const int axis: right_axes)
        directions.push_back({false, axis});
    return directions;
}

/// A training row: the value (axis -1) or one gradient component.
struct Functional {
    int point;
    int axis;
};

std::vector<int> axesOf(const Functional& functional)
{
    return functional.axis < 0 ? std::vector<int>{}
                               : std::vector<int>{functional.axis};
}

Eigen::VectorXd expandLengthscales(const Eigen::VectorXd& parameters,
                                   int dimension)
{
    return parameters.size() == 1
               ? Eigen::VectorXd::Constant(dimension, parameters[0])
               : parameters;
}

/// The training design: functionals, targets and per-row noise.
struct Design {
    Eigen::MatrixXd points;
    std::vector<Functional> rows;
    Eigen::VectorXd targets;
    Eigen::VectorXd noise;
};

Eigen::MatrixXd unitTrainingCovariance(const Design& design,
                                       const Eigen::VectorXd& scale)
{
    const Eigen::Index n = static_cast<Eigen::Index>(design.rows.size());
    Eigen::MatrixXd covariance(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        const Functional& right = design.rows[static_cast<std::size_t>(j)];
        const Eigen::VectorXd y = design.points.row(right.point).transpose();
        for (Eigen::Index i = j; i < n; ++i) {
            const Functional& left = design.rows[static_cast<std::size_t>(i)];
            const Eigen::VectorXd x = design.points.row(left.point).transpose();
            const double value = unitCovariance(
                directionsOf(axesOf(left), axesOf(right)), x, y, scale);
            covariance(i, j) = value;
            covariance(j, i) = value;
        }
    }
    return covariance;
}

/// d/d log l_k of every unit covariance entry. For the squared exponential
/// an entry E of total order gamma_k along k obeys
/// dE/dlog l_k = -gamma_k E - (x_k - y_k) dE/dx_k. A shared length scale
/// sums the coordinates.
std::vector<Eigen::MatrixXd> unitLogLengthDerivatives(
    const Design& design, const Eigen::VectorXd& scale,
    const Eigen::MatrixXd& unit, int parameter_count)
{
    const Eigen::Index n = static_cast<Eigen::Index>(design.rows.size());
    const int dimension = static_cast<int>(design.points.cols());
    std::vector<Eigen::MatrixXd> result(
        static_cast<std::size_t>(parameter_count), Eigen::MatrixXd::Zero(n, n));
    for (Eigen::Index j = 0; j < n; ++j) {
        const Functional& right = design.rows[static_cast<std::size_t>(j)];
        const Eigen::VectorXd y = design.points.row(right.point).transpose();
        for (Eigen::Index i = j; i < n; ++i) {
            const Functional& left = design.rows[static_cast<std::size_t>(i)];
            const Eigen::VectorXd x = design.points.row(left.point).transpose();
            std::vector<Direction> directions =
                directionsOf(axesOf(left), axesOf(right));
            directions.push_back({true, 0});
            for (int axis = 0; axis < dimension; ++axis) {
                directions.back().axis = axis;
                const int order =
                    (left.axis == axis ? 1 : 0) + (right.axis == axis ? 1 : 0);
                const double value =
                    -order * unit(i, j) -
                    (x[axis] - y[axis]) *
                        unitCovariance(directions, x, y, scale);
                const std::size_t parameter =
                    parameter_count == 1 ? 0 : static_cast<std::size_t>(axis);
                result[parameter](i, j) += value;
                if (i != j) result[parameter](j, i) += value;
            }
        }
    }
    return result;
}

/// Negative log marginal likelihood over w = [log s2, log l...] for SCG.
class MarginalLikelihoodObjective {
public:
    MarginalLikelihoodObjective(const Design& design, int dimension)
        : design_(design), dimension_(dimension)
    {
    }

    void evaluate(const Eigen::VectorXd& w, const EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& result)
    {
        result.gradient = Eigen::VectorXd::Zero(w.size());
        result.energy = std::numeric_limits<double>::infinity();
        if (!w.allFinite()) return;
        const double signal = std::exp(w[0]);
        const Eigen::VectorXd lengthscales =
            expandLengthscales(w.tail(w.size() - 1).array().exp(), dimension_);
        if (!(signal > 0.0) || !std::isfinite(signal) ||
            !lengthscales.allFinite() || (lengthscales.array() <= 0.0).any()) {
            return;
        }
        const Eigen::VectorXd scale = profileScale(lengthscales);
        if (!scale.allFinite()) return;
        const Eigen::MatrixXd unit = unitTrainingCovariance(design_, scale);
        EigenMatrix covariance = signal * unit;
        covariance.diagonal() += design_.noise;
        if (!unit.allFinite() || !covariance.allFinite()) return;
        EigenMatrix factor;
        if (!gpr::linalg::cholesky(covariance, factor)) return;
        const Eigen::VectorXd alpha = gpr::linalg::back_solve(
            factor, gpr::linalg::forward_solve(factor, design_.targets));
        const double log_determinant =
            2.0 * gpr::linalg::log_det_cholesky(factor);
        const double count = static_cast<double>(design_.targets.size());
        const double energy =
            0.5 * (design_.targets.dot(alpha) + log_determinant +
                   count * std::log(2.0 * std::acos(-1.0)));
        if (!std::isfinite(energy)) return;
        const Eigen::MatrixXd weight =
            gpr::linalg::cholesky_inverse(factor) - alpha * alpha.transpose();
        result.gradient[0] =
            0.5 * (weight.array() * (signal * unit).array()).sum();
        const std::vector<Eigen::MatrixXd> derivatives =
            unitLogLengthDerivatives(design_, scale, unit,
                                     static_cast<int>(w.size() - 1));
        for (std::size_t k = 0; k < derivatives.size(); ++k) {
            result.gradient[static_cast<Eigen::Index>(k) + 1] =
                0.5 * signal * (weight.array() * derivatives[k].array()).sum();
        }
        if (!result.gradient.allFinite()) {
            result.gradient.setZero();
            return;
        }
        result.energy = energy;
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double&)
    {
        return false;
    }

private:
    const Design& design_;
    int dimension_;
};

double sampleVariance(const Eigen::VectorXd& values)
{
    if (values.size() < 2) return 0.0;
    const double mean = values.mean();
    return (values.array() - mean).square().sum() /
           static_cast<double>(values.size());
}

void requireFinite(const Eigen::MatrixXd& values, const char* what)
{
    if (!values.allFinite()) {
        throw std::invalid_argument(std::string(what) + " must be finite");
    }
}

void requireNoise(const Eigen::MatrixXd& values, const char* what)
{
    requireFinite(values, what);
    if ((values.array() < 0.0).any()) {
        throw std::invalid_argument(std::string(what) +
                                    " must be non-negative");
    }
}

}  // namespace

Eigen::VectorXd freeEnergyNoiseFromWeights(const Eigen::VectorXd& weights,
                                           double reference_variance,
                                           double min_relative_weight)
{
    if (weights.size() == 0) {
        throw std::invalid_argument("weights are empty");
    }
    if (!weights.allFinite() || (weights.array() <= 0.0).any()) {
        throw std::invalid_argument("weights must be positive and finite");
    }
    if (!(reference_variance > 0.0) || !std::isfinite(reference_variance)) {
        throw std::invalid_argument(
            "reference variance must be positive and finite");
    }
    if (!(min_relative_weight > 0.0) || !(min_relative_weight <= 1.0)) {
        throw std::invalid_argument(
            "minimum relative weight must be in (0, 1]");
    }
    const double largest = weights.maxCoeff();
    const double floor = min_relative_weight * largest;
    Eigen::VectorXd noise(weights.size());
    for (Eigen::Index i = 0; i < weights.size(); ++i) {
        // The ratio lies in [1, 1 / min_relative_weight]; reference * largest
        // would overflow for large weights before the division.
        const double ratio = largest / std::max(weights[i], floor);
        noise[i] = reference_variance * ratio;
        if (!std::isfinite(noise[i])) {
            throw std::domain_error(
                "noise variance from weights overflows; lower the reference "
                "variance or raise the minimum relative weight");
        }
    }
    return noise;
}

FreeEnergySurrogate::FreeEnergySurrogate(
    int dimension, const FreeEnergySurrogateConfig& config)
    : dimension_(dimension), config_(config)
{
    if (dimension_ <= 0) {
        throw std::invalid_argument("free-energy dimension must be positive");
    }
    const auto non_negative = [](double value) {
        return value >= 0.0 && std::isfinite(value);
    };
    if (!non_negative(config_.noise_variance) ||
        !non_negative(config_.jitter_variance) ||
        !non_negative(config_.signal_variance)) {
        throw std::invalid_argument(
            "noise, jitter and signal variances must be non-negative");
    }
    if (config_.gradient_noise_variance.size() != 0) {
        if (config_.gradient_noise_variance.size() != dimension_) {
            throw std::invalid_argument(
                "gradient noise variances need one entry per coordinate");
        }
        if (!config_.gradient_noise_variance.allFinite() ||
            (config_.gradient_noise_variance.array() < 0.0).any()) {
            throw std::invalid_argument(
                "gradient noise variances must be non-negative and finite");
        }
    }
    if (config_.max_iter < 0 || !(config_.tol_func > 0.0) ||
        !(config_.tol_sol > 0.0) || !std::isfinite(config_.tol_func) ||
        !std::isfinite(config_.tol_sol) || config_.report_level < 0 ||
        config_.report_level > kMaxReportLevel) {
        throw std::invalid_argument(
            "optimizer iterations, tolerances or report level are invalid");
    }
}

double FreeEnergySurrogate::priorCovariance(const std::vector<int>& left_axes,
                                            const Eigen::VectorXd& x,
                                            const std::vector<int>& right_axes,
                                            const Eigen::VectorXd& y,
                                            const Eigen::VectorXd& lengthscales,
                                            double signal_variance)
{
    if (x.size() == 0 || x.size() != y.size() ||
        lengthscales.size() != x.size()) {
        throw std::invalid_argument("covariance operands differ in dimension");
    }
    if (left_axes.size() > 2 || right_axes.size() > 2) {
        throw std::invalid_argument(
            "a covariance operand has at most two derivative axes");
    }
    for (const auto* axes: {&left_axes, &right_axes}) {
        for (const int axis: *axes) {
            if (axis < 0 || axis >= x.size()) {
                throw std::invalid_argument("derivative axis out of range");
            }
        }
    }
    return signal_variance * unitCovariance(directionsOf(left_axes, right_axes),
                                            x, y, profileScale(lengthscales));
}

namespace {

/// Validated training design; gradient_rows lists the points whose
/// gradients are observed and prior_mean is the mean of the values.
struct TrainingSet {
    Design design;
    std::vector<int> gradient_rows;
    double prior_mean = 0.0;
    /// Added to each gradient component; empty without gradient rows.
    Eigen::VectorXd gradient_added;
};

/// The configured gradient noise, or the value noise and jitter divided by
/// the squared spread of the points along each coordinate.
Eigen::VectorXd addedGradientNoise(const Eigen::MatrixXd& points,
                                   const FreeEnergySurrogateConfig& config)
{
    if (config.gradient_noise_variance.size() != 0) {
        return config.gradient_noise_variance;
    }
    const Eigen::RowVectorXd centre = points.colwise().mean();
    const Eigen::VectorXd spread_squared =
        (points.rowwise() - centre).array().square().colwise().mean();
    if (!spread_squared.allFinite() || (spread_squared.array() <= 0.0).any()) {
        throw std::invalid_argument(
            "free-energy points have no spread along a coordinate with "
            "observed gradients; set the gradient noise variances "
            "explicitly");
    }
    const double added = config.noise_variance + config.jitter_variance;
    const Eigen::VectorXd gradient_noise =
        spread_squared.cwiseInverse() * added;
    if (!gradient_noise.allFinite()) {
        throw std::invalid_argument(
            "free-energy points have no spread along a coordinate with "
            "observed gradients; set the gradient noise variances "
            "explicitly");
    }
    return gradient_noise;
}

TrainingSet buildTrainingSet(const FreeEnergyObservations& observations,
                             const FreeEnergySurrogateConfig& config,
                             int dimension)
{
    const Eigen::Index n = observations.points.rows();
    if (n == 0 || observations.points.cols() != dimension) {
        throw std::invalid_argument(
            "free-energy points must be non-empty with one column per "
            "dimension");
    }
    if (observations.values.size() != n ||
        observations.value_noise.size() != n) {
        throw std::invalid_argument(
            "free-energy values and noise need one entry per point");
    }
    requireFinite(observations.points, "free-energy points");
    requireFinite(observations.values, "free energies");
    requireNoise(observations.value_noise, "free-energy noise variances");
    const bool any_gradients = !observations.gradient_present.empty();
    if (any_gradients) {
        if (static_cast<Eigen::Index>(observations.gradient_present.size()) !=
                n ||
            observations.gradients.rows() != n ||
            observations.gradients.cols() != dimension ||
            observations.gradient_noise.rows() != n ||
            observations.gradient_noise.cols() != dimension) {
            throw std::invalid_argument(
                "gradients, their noise and the presence mask need one row "
                "per point");
        }
    } else if (observations.gradients.size() != 0 ||
               observations.gradient_noise.size() != 0) {
        throw std::invalid_argument(
            "gradients need a presence mask with one entry per point");
    }

    Design design;
    design.points = observations.points;
    std::vector<int> gradient_rows;
    for (Eigen::Index i = 0; i < n; ++i) {
        design.rows.push_back({static_cast<int>(i), -1});
    }
    for (Eigen::Index i = 0; i < n; ++i) {
        if (!any_gradients ||
            !observations.gradient_present[static_cast<std::size_t>(i)]) {
            continue;
        }
        requireFinite(observations.gradients.row(i), "free-energy gradients");
        requireNoise(observations.gradient_noise.row(i),
                     "free-energy gradient noise variances");
        gradient_rows.push_back(static_cast<int>(i));
        for (int axis = 0; axis < dimension; ++axis) {
            design.rows.push_back({static_cast<int>(i), axis});
        }
    }
    const Eigen::Index rows = static_cast<Eigen::Index>(design.rows.size());
    const double prior_mean = observations.values.mean();
    const double value_added = config.noise_variance + config.jitter_variance;
    Eigen::VectorXd gradient_added;
    if (!gradient_rows.empty()) {
        gradient_added = addedGradientNoise(design.points, config);
    }
    design.targets.resize(rows);
    design.noise.resize(rows);
    for (Eigen::Index r = 0; r < rows; ++r) {
        const Functional& row = design.rows[static_cast<std::size_t>(r)];
        if (row.axis < 0) {
            design.targets[r] = observations.values[row.point] - prior_mean;
            design.noise[r] = observations.value_noise[row.point] + value_added;
        } else {
            design.targets[r] = observations.gradients(row.point, row.axis);
            design.noise[r] = observations.gradient_noise(row.point, row.axis) +
                              gradient_added[row.axis];
        }
    }

    return {std::move(design), std::move(gradient_rows), prior_mean,
            std::move(gradient_added)};
}

/// Starting point and MAP configuration of the hyperparameter fit, shared by
/// train() and mapObjective().
struct FitStart {
    Eigen::VectorXd log_hyperparameters;
    Eigen::VectorXd initial_lengthscales;
    funcmin::MapObjectiveConfig map;
};

FitStart fitStart(const FreeEnergyObservations& observations,
                  const TrainingSet& set,
                  const FreeEnergySurrogateConfig& config, int dimension)
{
    const Design& design = set.design;
    const Eigen::Index n = design.points.rows();
    const Eigen::RowVectorXd centre = design.points.colwise().mean();
    const Eigen::VectorXd spread =
        (design.points.rowwise() - centre).array().square().colwise().mean();
    FitStart start;
    if (config.ard) {
        start.initial_lengthscales = spread.cwiseSqrt();
    } else {
        start.initial_lengthscales =
            Eigen::VectorXd::Constant(1, std::sqrt(spread.mean()));
    }
    if (!start.initial_lengthscales.allFinite() ||
        (start.initial_lengthscales.array() <= 0.0).any()) {
        throw std::invalid_argument(
            "free-energy points have no spread along a fitted length scale");
    }
    const Eigen::VectorXd expanded =
        expandLengthscales(start.initial_lengthscales, dimension);

    const bool fit_signal = config.signal_variance == 0.0;
    double signal = config.signal_variance;
    double anchor = sampleVariance(observations.values);
    if (!set.gradient_rows.empty()) {
        double gradient_scale = 0.0;
        for (const int i: set.gradient_rows) {
            for (int axis = 0; axis < dimension; ++axis) {
                const double g = observations.gradients(i, axis);
                gradient_scale += g * g * expanded[axis] * expanded[axis];
            }
        }
        gradient_scale /=
            static_cast<double>(set.gradient_rows.size()) * dimension;
        anchor = std::max(anchor, gradient_scale);
    }
    if (fit_signal) {
        if (!(anchor > 0.0) || !std::isfinite(anchor)) {
            throw std::invalid_argument(
                "constant observations do not determine a signal variance; "
                "set it explicitly");
        }
        signal = anchor;
    }

    const int parameter_count =
        static_cast<int>(start.initial_lengthscales.size()) + 1;
    start.log_hyperparameters.resize(parameter_count);
    start.log_hyperparameters[0] = std::log(signal);
    start.log_hyperparameters.tail(parameter_count - 1) =
        start.initial_lengthscales.array().log();

    funcmin::MapObjectiveConfig& map = start.map;
    map.signal_variance = signal;
    map.use_magn_ceiling = fit_signal;
    map.max_log_magnSigma2 = funcmin::mapMaxLogMagnSigma2(signal);
    map.barrier_strength = std::min(1e-4 + 1e-3 * static_cast<double>(n), 0.5);
    map.lengthscale_rho0 = start.initial_lengthscales;
    map.active_parameters.assign(static_cast<std::size_t>(parameter_count),
                                 true);
    map.active_parameters[0] = fit_signal;
    return start;
}

}  // namespace

double FreeEnergySurrogate::marginalObjective(
    const FreeEnergyObservations& observations,
    const Eigen::VectorXd& log_hyperparameters, Eigen::VectorXd* gradient) const
{
    const Eigen::Index expected = config_.ard ? dimension_ + 1 : 2;
    if (log_hyperparameters.size() != expected) {
        throw std::invalid_argument(
            "log hyperparameters hold the signal variance and each length "
            "scale");
    }
    const TrainingSet set = buildTrainingSet(observations, config_, dimension_);
    MarginalLikelihoodObjective objective(set.design, dimension_);
    double energy = 0.0;
    Eigen::VectorXd objective_gradient;
    gpr::EnergyAndGradient result(energy, objective_gradient);
    objective.evaluate(log_hyperparameters, EigenMatrix{}, Eigen::VectorXd{},
                       Eigen::VectorXd{}, result);
    if (gradient != nullptr) *gradient = objective_gradient;
    return energy;
}

double FreeEnergySurrogate::mapObjective(
    const FreeEnergyObservations& observations,
    const Eigen::VectorXd& log_hyperparameters, Eigen::VectorXd* gradient) const
{
    const Eigen::Index expected = config_.ard ? dimension_ + 1 : 2;
    if (log_hyperparameters.size() != expected) {
        throw std::invalid_argument(
            "log hyperparameters hold the signal variance and each length "
            "scale");
    }
    const TrainingSet set = buildTrainingSet(observations, config_, dimension_);
    const FitStart start = fitStart(observations, set, config_, dimension_);
    double energy = std::numeric_limits<double>::infinity();
    Eigen::VectorXd objective_gradient =
        Eigen::VectorXd::Zero(log_hyperparameters.size());
    if (funcmin::mapParametersInDomain(log_hyperparameters, start.map)) {
        MarginalLikelihoodObjective objective(set.design, dimension_);
        gpr::EnergyAndGradient result(energy, objective_gradient);
        objective.evaluate(log_hyperparameters, EigenMatrix{},
                           Eigen::VectorXd{}, Eigen::VectorXd{}, result);
        funcmin::applyMapPenalty(log_hyperparameters, start.map, energy,
                                 &objective_gradient);
        funcmin::projectMapGradient(start.map, objective_gradient);
    }
    if (gradient != nullptr) *gradient = objective_gradient;
    return energy;
}

void FreeEnergySurrogate::train(const FreeEnergyObservations& observations)
{
    TrainingSet set = buildTrainingSet(observations, config_, dimension_);
    Design& design = set.design;
    std::vector<int>& gradient_rows = set.gradient_rows;
    const double prior_mean = set.prior_mean;
    FitStart start = fitStart(observations, set, config_, dimension_);
    Eigen::VectorXd& w = start.log_hyperparameters;
    const Eigen::VectorXd& initial_lengthscales = start.initial_lengthscales;
    const funcmin::MapObjectiveConfig& map = start.map;
    const int parameter_count = static_cast<int>(w.size());

    FreeEnergyFitReport report;
    MarginalLikelihoodObjective objective(design, dimension_);
    if (config_.max_iter > 0) {
        gpr::ScgOptimizationSettings settings;
        settings.common.max_iter = static_cast<gpr::Index_t>(config_.max_iter);
        settings.common.tolerance_func = config_.tol_func;
        settings.common.tolerance_sol = config_.tol_sol;
        settings.common.report_level =
            static_cast<std::uint8_t>(config_.report_level);
        settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;
        funcmin::RgminScg optimizer;
        optimizer.setAlgorithmSettings(settings);
        const EigenMatrix unused_inputs = design.points;
        optimizer.optimize(unused_inputs, Eigen::VectorXd{}, design.targets, w,
                           &MarginalLikelihoodObjective::evaluate, objective,
                           map.barrier_strength, initial_lengthscales, &map);
        if (!w.allFinite()) {
            throw FreeEnergyInferenceError(
                "free-energy hyperparameter optimization diverged");
        }
        report.iterations = optimizer.completedIterations;
        report.stop_reason = optimizer.exhaustedIterationBudget ? "budget"
                             : optimizer.failedOptim            ? "numerical"
                                                                : "library";
    } else {
        report.stop_reason = "fixed";
    }

    double fitted_energy = 0.0;
    {
        Eigen::VectorXd unused_gradient;
        gpr::EnergyAndGradient result(fitted_energy, unused_gradient);
        objective.evaluate(w, EigenMatrix{}, Eigen::VectorXd{},
                           Eigen::VectorXd{}, result);
    }
    const double fitted_signal = std::exp(w[0]);
    double fitted_objective = fitted_energy;
    if (config_.max_iter > 0) {
        funcmin::applyMapPenalty(w, map, fitted_objective, nullptr);
    }
    const Eigen::VectorXd fitted_lengthscales = expandLengthscales(
        w.tail(parameter_count - 1).array().exp(), dimension_);
    EigenMatrix covariance =
        fitted_signal *
        unitTrainingCovariance(design, profileScale(fitted_lengthscales));
    covariance.diagonal() += design.noise;
    EigenMatrix factor;
    if (!std::isfinite(fitted_energy) ||
        !gpr::linalg::cholesky(covariance, factor)) {
        throw FreeEnergyCholeskyError(
            "free-energy training covariance does not factor at the fitted "
            "hyperparameters");
    }
#ifdef GPR_LINALG_SCALAPACK
    if (factor.size() == 0) {
        auto& st = gpr::linalg::DistributedState::instance();
        const int n_mat = static_cast<int>(covariance.rows());
        factor = st.gather(st.cached_L(), st.cached_L_desc(), n_mat, n_mat);
        factor.triangularView<Eigen::StrictlyUpper>().setZero();
    }
#endif
    if (!std::isfinite(fitted_objective)) {
        throw FreeEnergyInferenceError(
            "free-energy hyperparameters ended outside the prior barrier");
    }
    report.objective = fitted_objective;
    report.negative_log_marginal_likelihood = fitted_energy;
    Eigen::VectorXd alpha = gpr::linalg::back_solve(
        factor, gpr::linalg::forward_solve(factor, design.targets));
    Eigen::VectorXd lengthscales = fitted_lengthscales;

    // Every step that can throw is above; the moves below do not, so a
    // failed train leaves the previous posterior untouched.
    points_ = std::move(design.points);
    gradient_rows_ = std::move(gradient_rows);
    lengthscales_ = std::move(lengthscales);
    signal_variance_ = fitted_signal;
    prior_mean_ = prior_mean;
    gradient_noise_variance_ = std::move(set.gradient_added);
    alpha_ = std::move(alpha);
    factor_ = std::move(factor);
    fit_report_ = std::move(report);
    trained_ = true;
}

namespace {

/// Training functionals in the order of alpha: every value, then the
/// gradient components of each observed-gradient row.
std::vector<Functional> trainingFunctionals(Eigen::Index points,
                                            const std::vector<int>& gradients,
                                            int dimension)
{
    std::vector<Functional> rows;
    for (Eigen::Index i = 0; i < points; ++i) {
        rows.push_back({static_cast<int>(i), -1});
    }
    for (const int i: gradients) {
        for (int axis = 0; axis < dimension; ++axis)
            rows.push_back({i, axis});
    }
    return rows;
}

/// The posterior mean minus the prior mean as a radial expansion over the
/// scaled training points, so its derivatives come from the radial-mean
/// machinery.
derivatives::RadialMeanExpansion meanExpansion(
    const Eigen::MatrixXd& points, const std::vector<int>& gradient_rows,
    const Eigen::VectorXd& alpha, const Eigen::VectorXd& scale,
    double signal_variance)
{
    derivatives::RadialMeanExpansion expansion;
    expansion.profile = derivatives::RadialProfile::SquaredExponential;
    expansion.magnitude = signal_variance;
    expansion.centers = points * scale.asDiagonal();
    expansion.energy_weights = alpha.head(points.rows());
    expansion.gradient_weights =
        Eigen::MatrixXd::Zero(points.rows(), points.cols());
    Eigen::Index offset = points.rows();
    for (const int i: gradient_rows) {
        expansion.gradient_weights.row(i) = alpha.segment(offset, points.cols())
                                                .cwiseProduct(scale)
                                                .transpose();
        offset += points.cols();
    }
    return expansion;
}

}  // namespace

void FreeEnergySurrogate::predict(const Eigen::MatrixXd& queries,
                                  Eigen::VectorXd& value,
                                  Eigen::MatrixXd* gradient,
                                  Eigen::VectorXd* variance) const
{
    if (!trained_)
        throw std::logic_error("free-energy surrogate is not trained");
    if (queries.cols() != dimension_ || queries.rows() == 0) {
        throw std::invalid_argument("query dimension differs");
    }
    requireFinite(queries, "free-energy queries");
    const std::vector<Functional> rows =
        trainingFunctionals(points_.rows(), gradient_rows_, dimension_);
    const Eigen::Index m = queries.rows();
    const Eigen::Index n = static_cast<Eigen::Index>(rows.size());
    Eigen::MatrixXd cross(n, m);
    for (Eigen::Index q = 0; q < m; ++q) {
        const Eigen::VectorXd query = queries.row(q).transpose();
        for (Eigen::Index r = 0; r < n; ++r) {
            const Functional& row = rows[static_cast<std::size_t>(r)];
            cross(r, q) =
                priorCovariance(axesOf(row), points_.row(row.point).transpose(),
                                {}, query, lengthscales_, signal_variance_);
        }
    }
    Eigen::VectorXd means =
        Eigen::VectorXd::Constant(m, prior_mean_) + cross.transpose() * alpha_;
    Eigen::MatrixXd gradients;
    if (gradient != nullptr) {
        const Eigen::VectorXd scale = profileScale(lengthscales_);
        const derivatives::RadialMeanExpansion expansion = meanExpansion(
            points_, gradient_rows_, alpha_, scale, signal_variance_);
        gradients.resize(m, dimension_);
        for (Eigen::Index q = 0; q < m; ++q) {
            Eigen::VectorXd descriptor_gradient;
            const Eigen::VectorXd descriptor =
                queries.row(q).transpose().cwiseProduct(scale);
            if (!derivatives::radialMeanGradient<double>(
                    expansion, derivatives::MeanDerivativeMethod::Analytic,
                    descriptor, descriptor_gradient)) {
                throw std::runtime_error(
                    "free-energy mean gradient is not finite");
            }
            gradients.row(q) =
                descriptor_gradient.cwiseProduct(scale).transpose();
        }
    }
    Eigen::VectorXd variances;
    if (variance != nullptr) {
        const Eigen::VectorXd explained =
            gpr::linalg::forward_solve_mat_colwise_squared_norm(factor_, cross);
        variances = (Eigen::VectorXd::Constant(m, signal_variance_) - explained)
                        .cwiseMax(0.0);
    }
    value = std::move(means);
    if (gradient != nullptr) *gradient = std::move(gradients);
    if (variance != nullptr) *variance = std::move(variances);
}

Eigen::MatrixXd FreeEnergySurrogate::meanHessian(
    const Eigen::VectorXd& point) const
{
    if (!trained_)
        throw std::logic_error("free-energy surrogate is not trained");
    if (point.size() != dimension_ || !point.allFinite()) {
        throw std::invalid_argument(
            "Hessian point must be finite and match "
            "the dimension");
    }
    const Eigen::VectorXd scale = profileScale(lengthscales_);
    const derivatives::RadialMeanExpansion expansion =
        meanExpansion(points_, gradient_rows_, alpha_, scale, signal_variance_);
    Eigen::MatrixXd descriptor_hessian;
    if (!derivatives::radialMeanHessian<double>(
            expansion, derivatives::MeanDerivativeMethod::Analytic,
            Eigen::VectorXd(point.cwiseProduct(scale)), descriptor_hessian)) {
        throw std::runtime_error("free-energy mean Hessian is not finite");
    }
    return scale.asDiagonal() * descriptor_hessian * scale.asDiagonal();
}

FreeEnergyPathPosterior FreeEnergySurrogate::pathPosterior(
    const Eigen::MatrixXd& path) const
{
    if (!trained_)
        throw std::logic_error("free-energy surrogate is not trained");
    if (path.rows() == 0 || path.cols() != dimension_) {
        throw std::invalid_argument("path dimension differs");
    }
    requireFinite(path, "free-energy path");
    std::vector<std::pair<int, std::vector<int>>> targets;
    for (Eigen::Index p = 0; p < path.rows(); ++p) {
        targets.push_back({static_cast<int>(p), {}});
        for (int i = 0; i < dimension_; ++i) {
            for (int j = i; j < dimension_; ++j) {
                targets.push_back({static_cast<int>(p), {i, j}});
            }
        }
    }
    const std::vector<Functional> rows =
        trainingFunctionals(points_.rows(), gradient_rows_, dimension_);
    const Eigen::Index q = static_cast<Eigen::Index>(targets.size());
    const Eigen::Index n = static_cast<Eigen::Index>(rows.size());
    EigenMatrix cross(n, q);
    Eigen::MatrixXd prior(q, q);
    for (Eigen::Index b = 0; b < q; ++b) {
        const auto& [point_b, axes_b] = targets[static_cast<std::size_t>(b)];
        const Eigen::VectorXd y = path.row(point_b).transpose();
        for (Eigen::Index r = 0; r < n; ++r) {
            const Functional& row = rows[static_cast<std::size_t>(r)];
            cross(r, b) =
                priorCovariance(axesOf(row), points_.row(row.point).transpose(),
                                axes_b, y, lengthscales_, signal_variance_);
        }
        for (Eigen::Index a = b; a < q; ++a) {
            const auto& [point_a, axes_a] =
                targets[static_cast<std::size_t>(a)];
            const double value =
                priorCovariance(axes_a, path.row(point_a).transpose(), axes_b,
                                y, lengthscales_, signal_variance_);
            prior(a, b) = value;
            prior(b, a) = value;
        }
    }
    const EigenMatrix explained =
        gpr::linalg::forward_solve_mat(factor_, cross);
    Eigen::MatrixXd covariance = prior - explained.transpose() * explained;
    covariance = 0.5 * (covariance + covariance.transpose()).eval();

    const Eigen::Index stride = 1 + dimension_ * (dimension_ + 1) / 2;
    FreeEnergyPathPosterior posterior;
    posterior.dimension = dimension_;
    posterior.mean.resize(q);
    Eigen::VectorXd values;
    predict(path, values, nullptr, nullptr);
    for (Eigen::Index p = 0; p < path.rows(); ++p) {
        const Eigen::MatrixXd hessian = meanHessian(path.row(p).transpose());
        Eigen::Index index = p * stride;
        posterior.mean[index++] = values[p];
        for (int i = 0; i < dimension_; ++i) {
            for (int j = i; j < dimension_; ++j) {
                posterior.mean[index++] = hessian(i, j);
            }
        }
    }
    posterior.covariance = std::move(covariance);
    return posterior;
}

namespace {

double quantile(std::vector<double> values, double probability)
{
    std::sort(values.begin(), values.end());
    const double position =
        probability * static_cast<double>(values.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(std::floor(position));
    const std::size_t upper = std::min(lower + 1, values.size() - 1);
    const double fraction = position - static_cast<double>(lower);
    return values[lower] + fraction * (values[upper] - values[lower]);
}

void meanAndStd(const std::vector<double>& values, double& mean,
                double& deviation)
{
    const double count = static_cast<double>(values.size());
    double max_abs = 0.0;
    for (const double value: values)
        max_abs = std::max(max_abs, std::abs(value));
    if (!(max_abs > 0.0)) {
        mean = 0.0;
        deviation = 0.0;
        return;
    }
    double scaled_sum = 0.0;
    for (const double value: values)
        scaled_sum += value / max_abs;
    const double scaled_mean = scaled_sum / count;
    mean = scaled_mean * max_abs;
    double scaled_squares = 0.0;
    for (const double value: values) {
        const double centered = value / max_abs - scaled_mean;
        scaled_squares += centered * centered;
    }
    deviation = max_abs * std::sqrt(scaled_squares / (count - 1.0));
}

Eigen::MatrixXd unpackHessian(const Eigen::VectorXd& sample, Eigen::Index start,
                              int dimension)
{
    Eigen::MatrixXd hessian(dimension, dimension);
    Eigen::Index index = start;
    for (int i = 0; i < dimension; ++i) {
        for (int j = i; j < dimension; ++j) {
            hessian(i, j) = sample[index];
            hessian(j, i) = sample[index];
            ++index;
        }
    }
    return hessian;
}

/// Logarithm of |det| and the sign of the determinant. The product of the
/// pivots overflows for Hessians whose determinant ratio is still finite.
struct SignedLogDet {
    double log_abs = 0.0;
    int sign = 0;
};

SignedLogDet choleskyLogDet(const Eigen::MatrixXd& matrix)
{
    const Eigen::LLT<Eigen::MatrixXd> llt(matrix);
    if (llt.info() != Eigen::Success) return {};
    double sum = 0.0;
    for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
        const double pivot = llt.matrixL().coeff(i, i);
        if (!(pivot > 0.0) || !std::isfinite(pivot)) return {};
        sum += std::log(pivot);
    }
    if (!std::isfinite(sum)) return {};
    return {2.0 * sum, 1};
}

SignedLogDet luLogDet(const Eigen::MatrixXd& matrix)
{
    const Eigen::PartialPivLU<Eigen::MatrixXd> lu(matrix);
    const Eigen::MatrixXd& factor = lu.matrixLU();
    const double permutation = lu.permutationP().determinant();
    if (!std::isfinite(permutation) || std::abs(permutation) != 1.0) return {};
    int sign = permutation < 0.0 ? -1 : 1;
    double sum = 0.0;
    for (Eigen::Index i = 0; i < factor.rows(); ++i) {
        const double pivot = factor(i, i);
        if (pivot == 0.0 || !std::isfinite(pivot)) return {};
        sum += std::log(std::abs(pivot));
        if (pivot < 0.0) sign = -sign;
    }
    if (!std::isfinite(sum)) return {};
    return {sum, sign};
}

constexpr int kMaxSaddleSteps = 100;
/// Largest saddle-search step, in length scales.
constexpr double kSaddleTrustRadius = 0.5;

/// Distance from u to the polyline through the rows of points, and the
/// position of its nearest point as segment index plus fraction.
std::pair<double, double> nearestOnPolyline(const Eigen::MatrixXd& points,
                                            const Eigen::VectorXd& u)
{
    double best_distance = std::numeric_limits<double>::infinity();
    double best_position = 0.0;
    for (Eigen::Index j = 0; j + 1 < points.rows(); ++j) {
        const Eigen::VectorXd a = points.row(j).transpose();
        const Eigen::VectorXd segment = points.row(j + 1).transpose() - a;
        const double length = segment.squaredNorm();
        const double t =
            length > 0.0 ? std::clamp((u - a).dot(segment) / length, 0.0, 1.0)
                         : 0.0;
        const double distance = (a + t * segment - u).norm();
        if (distance < best_distance) {
            best_distance = distance;
            best_position = static_cast<double>(j) + t;
        }
    }
    return {best_distance, best_position};
}

}  // namespace

Eigen::VectorXd FreeEnergySurrogate::locateSaddle(const Eigen::MatrixXd& path,
                                                  int reactant, int product,
                                                  double tolerance,
                                                  double& gradient_norm) const
{
    const int first = std::min(reactant, product);
    const int last = std::max(reactant, product);
    Eigen::VectorXd interior_values;
    predict(path.middleRows(first + 1, last - first - 1), interior_values,
            nullptr, nullptr);
    Eigen::Index highest = 0;
    interior_values.maxCoeff(&highest);
    Eigen::VectorXd point = path.row(first + 1 + highest).transpose();

    const Eigen::VectorXd& scale = lengthscales_;
    const double prior_sd = std::sqrt(signal_variance_);
    // Scaled Hessian eigenvalues have the unit of energy, the same unit as
    // the prior standard deviation. The signal variance is that unit squared.
    const double curvature_floor = 1e-12 * prior_sd;
    bool converged = false;
    Eigen::VectorXd modes;
    for (int step = 0; step <= kMaxSaddleSteps; ++step) {
        Eigen::VectorXd value;
        Eigen::MatrixXd gradient;
        predict(point.transpose(), value, &gradient, nullptr);
        const Eigen::VectorXd scaled_gradient =
            gradient.row(0).transpose().cwiseProduct(scale);
        gradient_norm = scaled_gradient.norm() / prior_sd;
        const Eigen::MatrixXd scaled_hessian =
            scale.asDiagonal() * meanHessian(point) * scale.asDiagonal();
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
            scaled_hessian);
        if (eigen.info() != Eigen::Success) break;
        if (gradient_norm <= tolerance) {
            converged = true;
            modes = eigen.eigenvalues();
            break;
        }
        if (step == kMaxSaddleSteps) break;
        // Uphill along the lowest mode, downhill along the rest, each by
        // the Newton step on |curvature|.
        const Eigen::VectorXd projected =
            eigen.eigenvectors().transpose() * scaled_gradient;
        Eigen::VectorXd move(projected.size());
        for (Eigen::Index i = 0; i < projected.size(); ++i) {
            const double curvature =
                std::max(std::abs(eigen.eigenvalues()[i]), curvature_floor);
            move[i] = (i == 0 ? projected[i] : -projected[i]) / curvature;
        }
        Eigen::VectorXd scaled_step = eigen.eigenvectors() * move;
        const double length = scaled_step.norm();
        if (length > kSaddleTrustRadius) {
            scaled_step *= kSaddleTrustRadius / length;
        }
        point += scaled_step.cwiseProduct(scale);
        if (!point.allFinite()) break;
    }
    if (!converged) {
        throw FreeEnergySaddleNotFoundError(
            "the saddle search on the posterior mean did not reach the "
            "gradient tolerance within " +
            std::to_string(kMaxSaddleSteps) + " steps");
    }
    if (!(modes[0] < 0.0) || (dimension_ > 1 && !(modes[1] > 0.0))) {
        throw FreeEnergySaddleNotFoundError(
            "the stationary point of the posterior mean reached from the "
            "path is not an index-one saddle");
    }
    const Eigen::MatrixXd stretch = path.middleRows(first, last - first + 1) *
                                    scale.cwiseInverse().asDiagonal();
    const auto [distance, position] =
        nearestOnPolyline(stretch, point.cwiseQuotient(scale));
    if (!(distance <= 1.0) || !(position > 0.0) ||
        !(position < static_cast<double>(last - first))) {
        throw FreeEnergySaddleNotFoundError(
            "the index-one saddle of the posterior mean does not lie on the "
            "path between reactant and product");
    }
    return point;
}

KramersRateSummary FreeEnergySurrogate::pathRate(
    const Eigen::MatrixXd& path, int reactant, int product,
    const KramersRateConfig& config) const
{
    if (!trained_)
        throw std::logic_error("free-energy surrogate is not trained");
    const int count = static_cast<int>(path.rows());
    if (count < 3) {
        throw std::invalid_argument("a rate path needs at least three points");
    }
    if (reactant < 0 || reactant >= count || product < 0 || product >= count ||
        std::abs(reactant - product) < 2) {
        throw std::invalid_argument(
            "reactant and product must be path indices with an interior "
            "point between them");
    }
    if (path.cols() != dimension_) {
        throw std::invalid_argument("path dimension differs");
    }
    requireFinite(path, "free-energy path");
    if (config.posterior_samples < 2) {
        throw std::invalid_argument(
            "a rate needs at least two posterior samples");
    }
    if (!(config.beta > 0.0) || !std::isfinite(config.beta)) {
        throw std::invalid_argument("beta must be positive and finite");
    }
    if (config.diffusion.size() != dimension_ ||
        !(config.diffusion.array() > 0.0).all() ||
        !config.diffusion.allFinite()) {
        throw std::invalid_argument(
            "the diffusion diagonal needs one positive finite entry per "
            "coordinate");
    }
    if (!(config.credible_mass > 0.0) || !(config.credible_mass < 1.0)) {
        throw std::invalid_argument("credible mass must lie in (0, 1)");
    }
    if (!(config.saddle_tolerance > 0.0) ||
        !std::isfinite(config.saddle_tolerance)) {
        throw std::invalid_argument(
            "the saddle tolerance must be positive and finite");
    }
    double gradient_norm = 0.0;
    const Eigen::VectorXd saddle = locateSaddle(
        path, reactant, product, config.saddle_tolerance, gradient_norm);
    Eigen::MatrixXd points(2, dimension_);
    points.row(0) = path.row(reactant);
    points.row(1) = saddle.transpose();
    const FreeEnergyPathPosterior posterior = pathPosterior(points);
    const Eigen::Index stride = 1 + dimension_ * (dimension_ + 1) / 2;
    if (!(posterior.mean[stride] - posterior.mean[0] > 0.0)) {
        throw FreeEnergyRateUnsupportedError(
            "the saddle of the posterior mean is not above the reactant: "
            "the barrier is not positive");
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
        posterior.covariance);
    if (eigen.info() != Eigen::Success) {
        throw std::runtime_error(
            "free-energy path covariance has no eigendecomposition");
    }
    Eigen::MatrixXd vectors = eigen.eigenvectors();
    for (Eigen::Index col = 0; col < vectors.cols(); ++col) {
        Eigen::Index pivot = 0;
        vectors.col(col).cwiseAbs().maxCoeff(&pivot);
        if (vectors(pivot, col) < 0.0) vectors.col(col) = -vectors.col(col);
    }
    const Eigen::MatrixXd root =
        vectors * eigen.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal();
    const double two_pi = 2.0 * std::acos(-1.0);
    const Eigen::VectorXd diffusion_root = config.diffusion.cwiseSqrt();

    SplitMix64 generator(config.seed);
    Eigen::VectorXd normal(posterior.mean.size());
    std::vector<double> barriers, prefactors, rates;
    for (int draw = 0; draw < config.posterior_samples; ++draw) {
        fillStandardNormal(generator, normal);
        const Eigen::VectorXd sample = posterior.mean + root * normal;
        const double barrier = sample[stride] - sample[0];
        if (!(barrier > 0.0)) continue;
        const Eigen::MatrixXd reactant_hessian =
            unpackHessian(sample, 1, dimension_);
        const Eigen::VectorXd reactant_modes =
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(
                reactant_hessian, Eigen::EigenvaluesOnly)
                .eigenvalues();
        const Eigen::MatrixXd saddle_hessian =
            unpackHessian(sample, stride + 1, dimension_);
        const Eigen::VectorXd saddle_modes =
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(
                saddle_hessian, Eigen::EigenvaluesOnly)
                .eigenvalues();
        if (!(reactant_modes.minCoeff() > 0.0)) continue;
        if (!(saddle_modes[0] < 0.0) ||
            (dimension_ > 1 && !(saddle_modes[1] > 0.0))) {
            continue;
        }
        // The unstable rate is the negative eigenvalue of beta D H, which
        // shares its spectrum with beta D^1/2 H D^1/2. A non-positive
        // computed eigenvalue is roundoff, not an escape rate.
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> rate_eigen(
            diffusion_root.asDiagonal() * saddle_hessian *
                diffusion_root.asDiagonal(),
            Eigen::EigenvaluesOnly);
        if (rate_eigen.info() != Eigen::Success) continue;
        const double unstable = -rate_eigen.eigenvalues()[0];
        if (!(unstable > 0.0) || !std::isfinite(unstable)) continue;
        const SignedLogDet reactant_det = choleskyLogDet(reactant_hessian);
        const SignedLogDet saddle_det = luLogDet(saddle_hessian);
        if (reactant_det.sign != 1 || saddle_det.sign != -1) continue;
        // log(prefactor) and log(rate). sqrt(exp(dlog)) and
        // prefactor * exp(-beta * barrier) overflow or flush to zero
        // while both results are still finite.
        const double log_prefactor =
            std::log(config.beta) + std::log(unstable) - std::log(two_pi) +
            0.5 * (reactant_det.log_abs - saddle_det.log_abs);
        const double log_rate = log_prefactor - config.beta * barrier;
        if (!std::isfinite(log_prefactor) || !std::isfinite(log_rate)) continue;
        const double prefactor = std::exp(log_prefactor);
        const double rate = std::exp(log_rate);
        if (!std::isfinite(prefactor) || !std::isfinite(rate)) continue;
        barriers.push_back(barrier);
        prefactors.push_back(prefactor);
        rates.push_back(rate);
    }
    const int accepted = static_cast<int>(rates.size());
    if (accepted < 2 || 10LL * accepted < 9LL * static_cast<long long>(
                                                    config.posterior_samples)) {
        throw FreeEnergyRateUnsupportedError(
            "fewer than 90% of posterior draws have a minimum at the reactant, "
            "an index-one saddle and a positive barrier");
    }
    const double tail = 0.5 * (1.0 - config.credible_mass);
    KramersRateSummary summary;
    summary.saddle = saddle;
    summary.saddle_gradient_norm = gradient_norm;
    meanAndStd(barriers, summary.barrier_mean, summary.barrier_std);
    summary.barrier_lower = quantile(barriers, tail);
    summary.barrier_upper = quantile(barriers, 1.0 - tail);
    meanAndStd(prefactors, summary.prefactor_mean, summary.prefactor_std);
    meanAndStd(rates, summary.rate_mean, summary.rate_std);
    summary.rate_lower = quantile(rates, tail);
    summary.rate_upper = quantile(rates, 1.0 - tail);
    summary.samples_requested = config.posterior_samples;
    summary.samples_accepted = accepted;
    return summary;
}

}  // namespace gpr::bo
