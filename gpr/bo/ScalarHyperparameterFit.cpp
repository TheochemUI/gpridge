// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ScalarHyperparameterFit.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "gpr/bo/SplitMix64.h"
#include "gpr/ml/RgminOpt.h"

namespace gpr::bo {
namespace {

ScalarHyperparameters fromLogParameters(const ScalarLikelihoodData& data,
                                        const Eigen::VectorXd& parameters)
{
    const Eigen::Index dimension = data.x.cols();
    ScalarHyperparameters hyper;
    hyper.length_scales = parameters.head(dimension).array().exp();
    hyper.signal_variance = std::exp(parameters[dimension]);
    hyper.noise_variance = data.noise_variances.size() == 0
                               ? std::exp(parameters[dimension + 1])
                               : 0.0;
    return hyper;
}

// Negative log marginal likelihood in the logarithms of the
// hyperparameters, with the member functions funcmin::RgminOpt calls.
class NegativeLogLikelihood {
public:
    explicit NegativeLogLikelihood(const ScalarLikelihoodData& data)
        : data_(data)
    {
    }

    double evaluateEnergy(const Eigen::VectorXd& parameters, const EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        return value(parameters, nullptr);
    }

    void evaluate(const Eigen::VectorXd& parameters, const EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& result)
    {
        result.energy = value(parameters, &result.gradient);
    }

    /// A parameter vector outside the representable range, or one whose
    /// covariance does not factor, scores plus infinity.
    double value(const Eigen::VectorXd& parameters, Eigen::VectorXd* gradient)
    {
        ++evaluations;
        const double failed = std::numeric_limits<double>::infinity();
        if (gradient != nullptr) gradient->setZero(parameters.size());
        if (!parameters.allFinite()) return failed;
        const ScalarHyperparameters hyper =
            fromLogParameters(data_, parameters);
        if (!hyper.length_scales.allFinite() ||
            !(hyper.length_scales.minCoeff() > 0.0) ||
            !std::isfinite(hyper.signal_variance) ||
            !(hyper.signal_variance > 0.0) ||
            !std::isfinite(hyper.noise_variance)) {
            return failed;
        }
        Eigen::VectorXd ascent;
        const double likelihood = scalarLogMarginalLikelihood(
            data_, hyper, gradient != nullptr ? &ascent : nullptr);
        if (!std::isfinite(likelihood)) return failed;
        if (gradient != nullptr) {
            if (ascent.size() != parameters.size() || !ascent.allFinite()) {
                return failed;
            }
            *gradient = -ascent;
        }
        return -likelihood;
    }

    int evaluations = 0;

private:
    const ScalarLikelihoodData& data_;
};

double sampleVariance(const Eigen::VectorXd& values)
{
    if (values.size() < 2) return 1.0;
    const double variance = (values.array() - values.mean()).square().sum() /
                            static_cast<double>(values.size() - 1);
    if (!std::isfinite(variance)) {
        throw std::invalid_argument(
            "observation sample variance is not finite");
    }
    return variance > 0.0 ? variance : 1.0;
}

void requirePositiveInterval(double lower, double upper, const char* what)
{
    if (!(lower > 0.0) || !(upper >= lower) || !std::isfinite(upper)) {
        throw std::invalid_argument(what);
    }
}

}  // namespace

ScalarFitBounds defaultScalarFitBounds(const ScalarLikelihoodData& data)
{
    const Eigen::Index dimension = data.x.cols();
    if (data.x.rows() == 0 || dimension == 0 ||
        data.y.size() != data.x.rows()) {
        throw std::invalid_argument("likelihood observations are invalid");
    }
    if (!data.x.allFinite() || !data.y.allFinite()) {
        throw std::invalid_argument("likelihood observations are invalid");
    }
    if (!data.categorical.empty() &&
        static_cast<Eigen::Index>(data.categorical.size()) != dimension) {
        throw std::invalid_argument(
            "categorical flags do not match the length scales");
    }
    ScalarFitBounds bounds;
    bounds.length_scale_lower.resize(dimension);
    bounds.length_scale_upper.resize(dimension);
    for (Eigen::Index dim = 0; dim < dimension; ++dim) {
        const bool categorical =
            !data.categorical.empty() &&
            data.categorical[static_cast<std::size_t>(dim)];
        double range = 1.0;
        if (!categorical) {
            range = data.x.col(dim).maxCoeff() - data.x.col(dim).minCoeff();
            if (!std::isfinite(range)) {
                throw std::invalid_argument(
                    "observation coordinate range is not finite");
            }
            if (!(range > 0.0)) range = 1.0;
        }
        bounds.length_scale_lower[dim] = 0.02 * range;
        bounds.length_scale_upper[dim] = 20.0 * range;
    }
    const double variance = sampleVariance(data.y);
    bounds.signal_variance_lower = 1e-4 * variance;
    bounds.signal_variance_upper = 1e3 * variance;
    bounds.noise_variance_lower = 1e-8 * variance;
    bounds.noise_variance_upper = 10.0 * variance;
    return bounds;
}

ScalarFitResult fitScalarHyperparameters(const ScalarLikelihoodData& data,
                                         const ScalarHyperparameters& initial,
                                         const ScalarFitConfig& config)
{
    const Eigen::Index dimension = data.x.cols();
    const bool shared_noise = data.noise_variances.size() == 0;
    if (config.starts <= 0 || config.max_iterations <= 0 ||
        !(config.tolerance > 0.0) || !std::isfinite(config.tolerance)) {
        throw std::invalid_argument("hyperparameter fit config is invalid");
    }
    ScalarHyperparameters first = initial;
    if (first.length_scales.size() == 1 && dimension > 1) {
        first.length_scales =
            Eigen::VectorXd::Constant(dimension, initial.length_scales[0]);
    }
    if (!shared_noise) first.noise_variance = 0.0;
    detail::requireLikelihoodInputs(data, first);

    const ScalarFitBounds defaults = defaultScalarFitBounds(data);
    ScalarFitBounds box = config.bounds;
    if (box.length_scale_lower.size() == 0) {
        box.length_scale_lower = defaults.length_scale_lower;
    }
    if (box.length_scale_upper.size() == 0) {
        box.length_scale_upper = defaults.length_scale_upper;
    }
    if (box.length_scale_lower.size() == 1 && dimension > 1) {
        box.length_scale_lower = Eigen::VectorXd::Constant(
            dimension, config.bounds.length_scale_lower[0]);
    }
    if (box.length_scale_upper.size() == 1 && dimension > 1) {
        box.length_scale_upper = Eigen::VectorXd::Constant(
            dimension, config.bounds.length_scale_upper[0]);
    }
    if (box.length_scale_lower.size() != dimension ||
        box.length_scale_upper.size() != dimension) {
        throw std::invalid_argument("length scale bounds do not match");
    }
    if (!(box.signal_variance_lower > 0.0)) {
        box.signal_variance_lower = defaults.signal_variance_lower;
    }
    if (!(box.signal_variance_upper > 0.0)) {
        box.signal_variance_upper = defaults.signal_variance_upper;
    }
    if (!(box.noise_variance_lower > 0.0)) {
        box.noise_variance_lower = defaults.noise_variance_lower;
    }
    if (!(box.noise_variance_upper > 0.0)) {
        box.noise_variance_upper = defaults.noise_variance_upper;
    }

    const Eigen::Index count = scalarParameterCount(data);
    Eigen::VectorXd lower(count);
    Eigen::VectorXd upper(count);
    for (Eigen::Index dim = 0; dim < dimension; ++dim) {
        requirePositiveInterval(box.length_scale_lower[dim],
                                box.length_scale_upper[dim],
                                "length scale bounds are invalid");
        lower[dim] = std::log(box.length_scale_lower[dim]);
        upper[dim] = std::log(box.length_scale_upper[dim]);
    }
    requirePositiveInterval(box.signal_variance_lower,
                            box.signal_variance_upper,
                            "signal variance bounds are invalid");
    lower[dimension] = std::log(box.signal_variance_lower);
    upper[dimension] = std::log(box.signal_variance_upper);
    if (shared_noise) {
        requirePositiveInterval(box.noise_variance_lower,
                                box.noise_variance_upper,
                                "noise variance bounds are invalid");
        lower[dimension + 1] = std::log(box.noise_variance_lower);
        upper[dimension + 1] = std::log(box.noise_variance_upper);
    }

    Eigen::VectorXd start(count);
    start.head(dimension) = first.length_scales.array().log();
    start[dimension] = std::log(first.signal_variance);
    if (shared_noise) {
        start[dimension + 1] = first.noise_variance > 0.0
                                   ? std::log(first.noise_variance)
                                   : -std::numeric_limits<double>::infinity();
    }
    start = start.cwiseMax(lower).cwiseMin(upper);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = static_cast<Index_t>(config.max_iterations);
    settings.common.tolerance_func = config.tolerance;
    settings.common.tolerance_sol = config.tolerance;
    settings.common.report_level = 0;
    funcmin::MapObjectiveConfig objective_config;
    objective_config.prior_weight = Eigen::VectorXd::Zero(count);
    objective_config.parameter_lower = lower;
    objective_config.parameter_upper = upper;

    NegativeLogLikelihood objective(data);
    SplitMix64 generator(config.seed);
    ScalarFitResult result;
    Eigen::VectorXd best;
    double best_value = std::numeric_limits<double>::infinity();
    for (int index = 0; index < config.starts; ++index) {
        Eigen::VectorXd parameters = start;
        if (index > 0) {
            for (Eigen::Index k = 0; k < count; ++k) {
                parameters[k] =
                    lower[k] + generator.uniformOpen() * (upper[k] - lower[k]);
            }
        }
        ++result.starts;
        if (!std::isfinite(objective.value(parameters, nullptr))) continue;
        funcmin::RgminOpt optimizer;
        optimizer.setMethod(RGMIN_LBFGS);
        // One unit is a factor e in a length scale or a variance.
        optimizer.setInitialLogMove(1.0);
        optimizer.setAlgorithmSettings(settings);
        Eigen::VectorXd trial = parameters;
        optimizer.optimize(data.x, Eigen::VectorXd{}, data.y, trial,
                           &NegativeLogLikelihood::evaluate, objective, 0.0,
                           Eigen::VectorXd{}, &objective_config);
        if (!optimizer.failedOptim) ++result.converged_starts;
        if (trial.allFinite()) {
            trial = trial.cwiseMax(lower).cwiseMin(upper);
        } else {
            trial = parameters;
        }
        // A run that stops early still leaves its last accepted point; it
        // counts when it improves on the start.
        for (const Eigen::VectorXd& candidate: {parameters, trial}) {
            const double value = objective.value(candidate, nullptr);
            if (value < best_value) {
                best_value = value;
                best = candidate;
            }
        }
    }
    result.evaluations = objective.evaluations;
    if (!std::isfinite(best_value)) {
        throw std::runtime_error(
            "no start of the hyperparameter fit has a finite likelihood");
    }
    result.hyperparameters = fromLogParameters(data, best);
    result.log_marginal_likelihood = -best_value;
    return result;
}

}  // namespace gpr::bo
