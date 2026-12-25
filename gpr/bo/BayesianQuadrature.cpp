// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "BayesianQuadrature.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "gpr/bo/BayesianQuadratureMoments.h"
#include "gpr/bo/SplitMix64.h"
#include "gpr/bo/StationaryKernel.h"
#include "gpr/linalg/Backend.h"
#ifdef GPR_LINALG_SCALAPACK
#include "gpr/linalg/DistributedState.h"
#endif
#include "gpr/linalg/SafeMath.h"
#include "gpr/ml/LaplaceINLA.h"
#include "gpr/ml/RgminOpt.h"
#include "gpr/ml/laplace/PsisLaplace.h"

namespace gpr::bo {
namespace {

using Kernel = BayesianQuadratureKernel;
using HyperMode = BayesianQuadratureHyperMode;

constexpr int kDefaultQuadratureNodes = 15;
constexpr double kFillAnchor = 1.25;
constexpr double kMinimumLengthFraction = 1e-3;
constexpr double kMinimumSeparationFraction = 0.35;
constexpr double kMaximumLengthFraction = 2.0;
constexpr double kDefaultTpScaleFraction = 0.05;
constexpr double kVarianceRoundoffFactor = 128.0;

struct Factorization {
    EigenMatrix factor;
    double condition_number = 0.0;
    double nugget = 0.0;
};

struct Posterior {
    Eigen::VectorXd lengthscales;
    double signal_variance = 1.0;
    double extra_noise_variance = 0.0;
    double noise_scale = 1.0;
    EigenMatrix factor;
    Eigen::VectorXd alpha;
    Eigen::VectorXd inverse_diagonal;
    int basis_count = 0;
    Eigen::MatrixXd basis_design;
    Eigen::MatrixXd basis_solved;
    // Factor of an empty matrix without a basis. A default constructed one has
    // no status, and a copy of the posterior would read it.
    Eigen::LDLT<Eigen::MatrixXd> basis_gram{Eigen::MatrixXd(0, 0)};
    Eigen::VectorXd basis_coefficients;
    Eigen::VectorXd loo_precision;
    double condition_number = 0.0;
    double nugget = 0.0;
    bool loo_defined = true;
    double loo_scale = 1.0;
    double loo_rms = 1.0;
    double tp_scale = 1.0;
    double tp_degrees = 0.0;
    double tp_scale_numerator = 0.0;
    bool student_t = false;
    double log_weight = 0.0;
    double weight = 1.0;
    double evidence_offset = 0.0;
    Eigen::MatrixXd locations;
    Eigen::VectorXd targets;
    Eigen::VectorXd noises;
    std::vector<Eigen::Index> original_to_merged;
    double log_determinant = 0.0;
    double quadratic = 0.0;
};

struct NodeIntegral {
    Eigen::VectorXd kernel_mean;
    Eigen::VectorXd precision_kernel_mean;
    Eigen::VectorXd weights;
    double prior_variance = 0.0;
    double explained_variance = 0.0;
    double mean_shift_variance = 0.0;
    double raw_variance = 0.0;
    double aleatoric_variance = 0.0;
    double epistemic_variance = 0.0;
    double mean = 0.0;
    double variance = 0.0;
    Eigen::VectorXd moment_residual;
};

void requireFinite(const Eigen::Ref<const Eigen::VectorXd>& values,
                   const char* name)
{
    if (!values.allFinite()) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

void requireBox(const Eigen::Ref<const Eigen::VectorXd>& lower,
                const Eigen::Ref<const Eigen::VectorXd>& upper, int dimension)
{
    if (lower.size() != dimension || upper.size() != dimension) {
        throw std::invalid_argument("integration bounds have wrong dimension");
    }
    requireFinite(lower, "lower bounds");
    requireFinite(upper, "upper bounds");
    if ((lower.array() > upper.array()).any()) {
        throw std::invalid_argument("lower bound exceeds upper bound");
    }
}

double product(const Eigen::Ref<const Eigen::VectorXd>& values)
{
    long double result = 1.0L;
    bool overflow = false;
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        const double value = values[i];
        if (!std::isfinite(value)) {
            throw BayesianQuadratureNumericalError(
                "product inputs must be finite");
        }
        if (overflow) {
            continue;
        }
        result *= static_cast<long double>(value);
        if (!std::isfinite(result)) {
            overflow = true;
        }
    }
    if (!overflow) {
        return static_cast<double>(result);
    }
    bool saw_zero = false;
    double significand = 1.0;
    double exponent = 0.0;
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        const double value = values[i];
        if (value == 0.0) {
            saw_zero = true;
            continue;
        }
        int local_exponent = 0;
        significand *= std::frexp(value, &local_exponent);
        exponent += local_exponent;
        significand = std::frexp(significand, &local_exponent);
        exponent += local_exponent;
    }
    if (saw_zero) {
        return 0.0;
    }
    if (exponent > std::numeric_limits<int>::max()) {
        return std::copysign(std::numeric_limits<double>::infinity(),
                             significand);
    }
    if (exponent < std::numeric_limits<int>::min()) {
        return std::copysign(0.0, significand);
    }
    return std::ldexp(significand, static_cast<int>(exponent));
}

double normalCdf(double value)
{
    return 0.5 * gpr::safemath::erfcCertified(-value / std::sqrt(2.0));
}

double centralNormalQuantile(double probability)
{
    double lower = 0.0;
    double upper = 10.0;
    const double target = 0.5 * (1.0 + probability);
    const double tolerance = std::numeric_limits<double>::epsilon();
    constexpr int maximum_bisections = 128;
    for (int iteration = 0; iteration < maximum_bisections; ++iteration) {
        const double midpoint = 0.5 * (lower + upper);
        if (normalCdf(midpoint) < target) {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
        if (upper - lower <= tolerance * std::max(1.0, std::abs(midpoint))) {
            break;
        }
    }
    return 0.5 * (lower + upper);
}

Factorization factorCovariance(EigenMatrix covariance, double kappa_max)
{
    const Eigen::Index order = covariance.rows();
    if (order <= 0 || covariance.cols() != order) {
        throw BayesianQuadratureNumericalError("covariance eigensolver failed");
    }
    Eigen::SelfAdjointEigenSolver<EigenMatrix> eigensolver(
        covariance, Eigen::EigenvaluesOnly);
    if (eigensolver.info() != Eigen::Success ||
        eigensolver.eigenvalues().size() != order) {
        throw BayesianQuadratureNumericalError("covariance eigensolver failed");
    }
    const double smallest = eigensolver.eigenvalues()[0];
    const double largest = eigensolver.eigenvalues()[order - 1];
    if (!std::isfinite(smallest) || !std::isfinite(largest)) {
        throw BayesianQuadratureNumericalError(
            "covariance eigenvalues are not finite");
    }
    const double epsilon = std::numeric_limits<double>::epsilon();
    const double limit =
        kappa_max > 0.0
            ? kappa_max
            : std::pow(static_cast<double>(order) * epsilon, -2.0 / 3.0);
    if (!(limit > 1.0) || !std::isfinite(limit)) {
        throw BayesianQuadratureNumericalError(
            "covariance condition limit is invalid");
    }
    const double nugget =
        std::max(0.0, (largest - limit * smallest) / (limit - 1.0));
    if (!std::isfinite(nugget)) {
        throw BayesianQuadratureNumericalError(
            "covariance nugget is not finite");
    }
    covariance.diagonal().array() += nugget;
    EigenMatrix factor;
    if (!gpr::linalg::cholesky(covariance, factor) ||
        (factor.size() != 0 && !factor.allFinite())) {
        throw BayesianQuadratureCholeskyError(
            "covariance Cholesky factorization failed");
    }
#ifdef GPR_LINALG_SCALAPACK
    if (factor.size() == 0) {
        auto& st = gpr::linalg::DistributedState::instance();
        const int n_mat = static_cast<int>(covariance.rows());
        factor = st.gather(st.cached_L(), st.cached_L_desc(), n_mat, n_mat);
        factor.triangularView<Eigen::StrictlyUpper>().setZero();
        if (!factor.allFinite()) {
            throw BayesianQuadratureCholeskyError(
                "covariance Cholesky factorization failed");
        }
    }
#endif
    const double shifted_max = largest + nugget;
    const double shifted_min =
        std::max(smallest + nugget, std::numeric_limits<double>::min());
    if (!std::isfinite(shifted_max) || !(shifted_min > 0.0)) {
        throw BayesianQuadratureNumericalError(
            "covariance condition number is not finite");
    }
    return {std::move(factor), shifted_max / shifted_min, nugget};
}

std::pair<Eigen::VectorXd, Eigen::VectorXd> gaussLegendre(int count)
{
    if (count <= 0) {
        throw std::invalid_argument("quadrature node count must be positive");
    }
    EigenMatrix jacobi = EigenMatrix::Zero(count, count);
    for (int row = 1; row < count; ++row) {
        const double row_f = static_cast<double>(row);
        const double value = row_f / std::sqrt(4.0 * row_f * row_f - 1.0);
        jacobi(row - 1, row) = value;
        jacobi(row, row - 1) = value;
    }
    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(jacobi);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Gauss-Legendre node construction failed");
    }
    Eigen::VectorXd weights =
        2.0 * solver.eigenvectors().row(0).array().square().transpose();
    if (solver.eigenvalues().size() != count || weights.size() != count ||
        !solver.eigenvalues().allFinite() || !weights.allFinite() ||
        (weights.array() <= 0.0).any()) {
        throw std::runtime_error("Gauss-Legendre node construction failed");
    }
    return {solver.eigenvalues(), weights};
}

double unitMatern32(double squared_distance)
{
    return Matern32()(squared_distance);
}

double unitMatern52(double squared_distance)
{
    return Matern52()(squared_distance);
}

double unitCovariance(Kernel kernel, const Eigen::VectorXd& lengthscales,
                      const Eigen::Ref<const Eigen::VectorXd>& left,
                      const Eigen::Ref<const Eigen::VectorXd>& right)
{
    const auto scaled_offset = [](double left_value, double right_value,
                                  double lengthscale) {
        if (!std::isfinite(left_value) || !std::isfinite(right_value)) {
            throw std::invalid_argument(
                "covariance coordinates must be finite");
        }
        if (!std::isfinite(lengthscale) || !(lengthscale > 0.0)) {
            throw BayesianQuadratureNumericalError(
                "lengthscale must be positive");
        }
        const double delta = (left_value - right_value) / lengthscale;
        if (!std::isfinite(delta)) {
            return std::numeric_limits<double>::infinity();
        }
        return delta;
    };
    if (left.size() != right.size() || left.size() != lengthscales.size()) {
        throw std::invalid_argument(
            "covariance operands have inconsistent sizes");
    }
    if (kernel == Kernel::Matern32Product ||
        kernel == Kernel::Matern52Product) {
        long double value = 1.0L;
        for (Eigen::Index dim = 0; dim < left.size(); ++dim) {
            const double delta =
                scaled_offset(left[dim], right[dim], lengthscales[dim]);
            if (!std::isfinite(delta)) {
                return 0.0;
            }
            const double squared = delta * delta;
            const double factor = kernel == Kernel::Matern32Product
                                      ? unitMatern32(squared)
                                      : unitMatern52(squared);
            if (!std::isfinite(factor)) {
                if (!(squared > 0.0)) {
                    throw BayesianQuadratureNumericalError(
                        "kernel value is not finite");
                }
                return 0.0;
            }
            value *= static_cast<long double>(factor);
        }
        const double narrowed = static_cast<double>(value);
        if (!std::isfinite(narrowed)) {
            throw BayesianQuadratureNumericalError(
                "kernel value is not finite");
        }
        return narrowed;
    }
    double squared_distance = 0.0;
    for (Eigen::Index dim = 0; dim < left.size(); ++dim) {
        const double delta =
            scaled_offset(left[dim], right[dim], lengthscales[dim]);
        if (!std::isfinite(delta)) {
            return 0.0;
        }
        squared_distance += delta * delta;
    }
    if (!std::isfinite(squared_distance)) {
        return 0.0;
    }
    if (kernel == Kernel::SquaredExponential) {
        return std::exp(-0.5 * squared_distance);
    }
    const double matern = kernel == Kernel::Matern32Isotropic
                              ? unitMatern32(squared_distance)
                              : unitMatern52(squared_distance);
    if (!std::isfinite(matern)) {
        if (!(squared_distance > 0.0)) {
            throw BayesianQuadratureNumericalError(
                "kernel value is not finite");
        }
        return 0.0;
    }
    return matern;
}

double oneDimensionalMean(Kernel kernel, double signal, double point,
                          double lower, double upper, double lengthscale)
{
    if (!std::isfinite(point)) {
        throw std::invalid_argument("kernel moment arguments are invalid");
    }
    if (!std::isfinite(signal) || !std::isfinite(lengthscale) ||
        !(lengthscale > 0.0) || !std::isfinite(lower) ||
        !std::isfinite(upper)) {
        throw std::invalid_argument("kernel moment arguments are invalid");
    }
    switch (kernel) {
        case Kernel::SquaredExponential:
            return kernelMean1D(SquaredExponential(signal), point, lower, upper,
                                lengthscale);
        case Kernel::Matern32Product:
        case Kernel::Matern32Isotropic:
            return kernelMean1D(Matern32(signal), point, lower, upper,
                                lengthscale);
        case Kernel::Matern52Product:
        case Kernel::Matern52Isotropic:
            return kernelMean1D(Matern52(signal), point, lower, upper,
                                lengthscale);
    }
    throw std::invalid_argument("unknown Bayesian quadrature kernel");
}

double oneDimensionalDouble(Kernel kernel, double signal, double lower,
                            double upper, double lengthscale)
{
    if (!std::isfinite(signal) || !std::isfinite(lengthscale) ||
        !(lengthscale > 0.0) || !std::isfinite(lower) ||
        !std::isfinite(upper)) {
        throw std::invalid_argument("kernel moment arguments are invalid");
    }
    switch (kernel) {
        case Kernel::SquaredExponential:
            return kernelDoubleIntegral1D(SquaredExponential(signal), lower,
                                          upper, lengthscale);
        case Kernel::Matern32Product:
        case Kernel::Matern32Isotropic:
            return kernelDoubleIntegral1D(Matern32(signal), lower, upper,
                                          lengthscale);
        case Kernel::Matern52Product:
        case Kernel::Matern52Isotropic:
            return kernelDoubleIntegral1D(Matern52(signal), lower, upper,
                                          lengthscale);
    }
    throw std::invalid_argument("unknown Bayesian quadrature kernel");
}

double oneDimensionalCrossDouble(Kernel kernel, double signal, double a,
                                 double b, double c, double d,
                                 double lengthscale)
{
    if (!std::isfinite(signal) || !std::isfinite(lengthscale) ||
        !(lengthscale > 0.0) || !std::isfinite(a) || !std::isfinite(b) ||
        !std::isfinite(c) || !std::isfinite(d)) {
        throw std::invalid_argument("kernel moment arguments are invalid");
    }
    const auto primitive = [&](double distance) {
        return 0.5 * oneDimensionalDouble(kernel, signal, 0.0,
                                          std::abs(distance), lengthscale);
    };
    const double value = primitive(d - a) - primitive(c - a) -
                         primitive(d - b) + primitive(c - b);
    if (!std::isfinite(value)) {
        throw BayesianQuadratureNumericalError("cross moment is not finite");
    }
    return value;
}

testing::HyperparameterTrialFault& trial_fault_hook()
{
    thread_local testing::HyperparameterTrialFault hook;
    return hook;
}

class NumericalFuncminObjective {
public:
    explicit NumericalFuncminObjective(
        std::function<double(const Eigen::VectorXd&)> function)
        : function_(std::move(function))
    {
    }

    double evaluateEnergy(const Eigen::VectorXd& parameters, const EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        return value(parameters);
    }

    void evaluate(const Eigen::VectorXd& parameters, const EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& result)
    {
        result.energy = value(parameters);
        result.gradient.resize(parameters.size());
        // A fourth-order centered difference permits a wider stencil and
        // reduces amplification of covariance-factorization roundoff.
        const double relative_step =
            std::pow(std::numeric_limits<double>::epsilon(), 0.2);
        Eigen::VectorXd sample = parameters;
        for (Eigen::Index index = 0; index < parameters.size(); ++index) {
            const double center = parameters[index];
            const double step = relative_step * std::max(1.0, std::abs(center));
            sample[index] = center - step;
            const double minus = value(sample);
            sample[index] = center + step;
            const double plus = value(sample);
            sample[index] = center - 2.0 * step;
            const double minus_two = value(sample);
            sample[index] = center + 2.0 * step;
            const double plus_two = value(sample);
            sample[index] = center;
            result.gradient[index] =
                (8.0 * (plus - minus) - (plus_two - minus_two)) / (12.0 * step);
        }
    }

    int evaluations = 0;

private:
    double value(const Eigen::VectorXd& parameters)
    {
        ++evaluations;
        return function_(parameters);
    }

    std::function<double(const Eigen::VectorXd&)> function_;
};

}  // namespace

class BayesianQuadratureModel::Impl {
public:
    explicit Impl(const BayesianQuadratureConfig& config)
    {
        configure(config);
    }

    void configure(const BayesianQuadratureConfig& config)
    {
        validateConfig(config);
        config_ = config;
        points_.resize(0, config.dimension);
        values_.resize(0);
        noise_.resize(0);
        has_bounds_ = false;
        bound_lower_.resize(0);
        bound_upper_.resize(0);
        posteriors_.clear();
        fixed_lengthscales_.resize(0);
        current_lengthscales_ = Eigen::VectorXd::Constant(
            config.ard ? config.dimension : 1, config.lengthscale);
        signal_variance_ = config.magn_sigma2;
        configured_extra_sigma2_ = config.extra_sigma2;
        fixed_posterior_override_ = false;
        last_optimizer_evaluations_ = 0;
    }

    static void validateConfig(const BayesianQuadratureConfig& config)
    {
        if (config.dimension <= 0) {
            throw std::invalid_argument("BQ dimension must be positive");
        }
        const auto nonnegative = [](double value) {
            return value >= 0.0 && std::isfinite(value);
        };
        if (!nonnegative(config.magn_sigma2) ||
            !nonnegative(config.lengthscale) ||
            !nonnegative(config.extra_sigma2) ||
            !nonnegative(config.jitter_sigma2)) {
            throw std::invalid_argument("BQ variances and scales are invalid");
        }
        if (!(config.ls_prior_s2 > 0.0) || !(config.tp_hyperprior_a > 0.0) ||
            !std::isfinite(config.ls_prior_mu) ||
            !std::isfinite(config.ls_prior_s2) ||
            !(config.ls_prior_nu >= 0.0) ||
            !std::isfinite(config.ls_prior_nu) ||
            !std::isfinite(config.tp_hyperprior_a) ||
            !(config.tp_hyperprior_b >= 0.0) ||
            !std::isfinite(config.tp_hyperprior_b)) {
            throw std::invalid_argument("BQ prior parameters are invalid");
        }
        if (config.kappa_max != 0.0 &&
            (!(config.kappa_max > 1.0) || !std::isfinite(config.kappa_max))) {
            throw std::invalid_argument("BQ kappa_max must exceed one");
        }
        if (config.quad_nodes < 0 || config.gl_max_panels < 0 ||
            config.max_iter <= 0 || !(config.tol_func > 0.0) ||
            !std::isfinite(config.tol_func) || !(config.tol_sol > 0.0) ||
            !std::isfinite(config.tol_sol) || config.report_level < 0 ||
            config.report_level > 2) {
            throw std::invalid_argument("BQ numerical controls are invalid");
        }
    }

    [[nodiscard]] Eigen::VectorXd expandedLengthscales(
        const Eigen::VectorXd& stored) const
    {
        if (stored.size() == config_.dimension) return stored;
        if (stored.size() != 1) {
            throw std::invalid_argument("lengthscale count is invalid");
        }
        return Eigen::VectorXd::Constant(config_.dimension, stored[0]);
    }

    [[nodiscard]] double covariance(
        const Posterior& posterior,
        const Eigen::Ref<const Eigen::VectorXd>& left,
        const Eigen::Ref<const Eigen::VectorXd>& right) const
    {
        return posterior.signal_variance *
               unitCovariance(config_.kernel, posterior.lengthscales, left,
                              right);
    }

    struct BoundState {
        bool set = false;
        Eigen::VectorXd lower;
        Eigen::VectorXd upper;
    };

    [[nodiscard]] BoundState captureBounds() const
    {
        return {has_bounds_, bound_lower_, bound_upper_};
    }

    void restoreBounds(const BoundState& state)
    {
        has_bounds_ = state.set;
        bound_lower_ = state.lower;
        bound_upper_ = state.upper;
    }

    void train(const Eigen::Ref<const Eigen::MatrixXd>& points,
               const Eigen::Ref<const Eigen::VectorXd>& values,
               const Eigen::Ref<const Eigen::VectorXd>& noise)
    {
        validateTraining(points, values, noise);
        const BoundState saved = captureBounds();
        has_bounds_ = false;
        try {
            Eigen::MatrixXd new_points = points;
            Eigen::VectorXd new_values = values;
            Eigen::VectorXd new_noise = noise;
            const auto new_posteriors = buildPosteriors(
                new_points, new_values, new_noise, config_.hyper_mode);
            points_ = std::move(new_points);
            values_ = std::move(new_values);
            noise_ = std::move(new_noise);
            posteriors_ = new_posteriors;
            fixed_posterior_override_ = false;
            updateCurrentParameters();
        } catch (...) {
            restoreBounds(saved);
            throw;
        }
    }

    void trainBounded(const Eigen::Ref<const Eigen::MatrixXd>& points,
                      const Eigen::Ref<const Eigen::VectorXd>& values,
                      const Eigen::Ref<const Eigen::VectorXd>& noise,
                      const Eigen::Ref<const Eigen::VectorXd>& lower,
                      const Eigen::Ref<const Eigen::VectorXd>& upper)
    {
        validateTraining(points, values, noise);
        validateBounds(lower, upper, points);
        const BoundState saved = captureBounds();
        has_bounds_ = true;
        bound_lower_ = lower;
        bound_upper_ = upper;
        try {
            Eigen::MatrixXd new_points = points;
            Eigen::VectorXd new_values = values;
            Eigen::VectorXd new_noise = noise;
            const auto new_posteriors = buildPosteriors(
                new_points, new_values, new_noise, config_.hyper_mode);
            points_ = std::move(new_points);
            values_ = std::move(new_values);
            noise_ = std::move(new_noise);
            posteriors_ = new_posteriors;
            fixed_posterior_override_ = false;
            updateCurrentParameters();
        } catch (...) {
            restoreBounds(saved);
            throw;
        }
    }

    void validateBounds(const Eigen::Ref<const Eigen::VectorXd>& lower,
                        const Eigen::Ref<const Eigen::VectorXd>& upper,
                        const Eigen::Ref<const Eigen::MatrixXd>& points) const
    {
        if (lower.size() != config_.dimension ||
            upper.size() != config_.dimension) {
            throw std::invalid_argument(
                "BQ integration bounds have the wrong dimension");
        }
        if (!lower.allFinite() || !upper.allFinite()) {
            throw std::invalid_argument("BQ integration bounds must be finite");
        }
        if ((lower.array() >= upper.array()).any()) {
            throw std::invalid_argument(
                "BQ integration bounds require lower < upper");
        }
        for (int dim = 0; dim < config_.dimension; ++dim) {
            if (points.col(dim).minCoeff() < lower[dim] ||
                points.col(dim).maxCoeff() > upper[dim]) {
                throw std::invalid_argument(
                    "BQ training points must lie inside the integration "
                    "bounds");
            }
        }
    }

    struct DomainGeometry {
        Eigen::VectorXd spans;
        Eigen::VectorXd minimum_separations;
        Eigen::VectorXd fill_distances;
    };

    [[nodiscard]] DomainGeometry explicitDomain(
        const Eigen::MatrixXd& points) const
    {
        DomainGeometry domain;
        domain.spans.resize(config_.dimension);
        domain.minimum_separations.resize(config_.dimension);
        domain.fill_distances.resize(config_.dimension);
        for (int dim = 0; dim < config_.dimension; ++dim) {
            std::vector<double> sorted;
            sorted.reserve(static_cast<std::size_t>(points.rows()) + 2);
            for (Eigen::Index row = 0; row < points.rows(); ++row) {
                sorted.push_back(points(row, dim));
            }
            sorted.push_back(bound_lower_[dim]);
            sorted.push_back(bound_upper_[dim]);
            std::sort(sorted.begin(), sorted.end());
            domain.spans[dim] = bound_upper_[dim] - bound_lower_[dim];
            double minimum = domain.spans[dim];
            double maximum = 0.0;
            for (std::size_t index = 1; index < sorted.size(); ++index) {
                const double separation = sorted[index] - sorted[index - 1];
                if (separation > 0.0) {
                    minimum = std::min(minimum, separation);
                    maximum = std::max(maximum, separation);
                }
            }
            domain.minimum_separations[dim] = minimum;
            domain.fill_distances[dim] = std::max(maximum, minimum);
        }
        return domain;
    }

    void useExplicitDomain(const Eigen::MatrixXd& points,
                           Eigen::VectorXd& spans,
                           Eigen::VectorXd& minimum_separations,
                           Eigen::VectorXd& fill_distances) const
    {
        if (!has_bounds_) return;
        const DomainGeometry domain = explicitDomain(points);
        spans = domain.spans;
        minimum_separations = domain.minimum_separations;
        fill_distances = domain.fill_distances;
    }

    void validateTraining(const Eigen::Ref<const Eigen::MatrixXd>& points,
                          const Eigen::Ref<const Eigen::VectorXd>& values,
                          const Eigen::Ref<const Eigen::VectorXd>& noise) const
    {
        if (points.rows() <= 0 || points.cols() != config_.dimension ||
            values.size() != points.rows() || noise.size() != points.rows()) {
            throw std::invalid_argument("BQ training extents are invalid");
        }
        if (!points.allFinite() || !values.allFinite() || !noise.allFinite() ||
            (noise.array() < 0.0).any()) {
            throw std::invalid_argument("BQ training data are invalid");
        }
    }

    [[nodiscard]] std::vector<Eigen::VectorXd> lengthscaleNodes(
        const Eigen::MatrixXd& points, HyperMode mode,
        Eigen::VectorXd& quadrature_weights) const
    {
        Eigen::VectorXd spans(config_.dimension);
        Eigen::VectorXd minimum_separations(config_.dimension);
        Eigen::VectorXd fill_distances(config_.dimension);
        for (int dim = 0; dim < config_.dimension; ++dim) {
            std::vector<double> sorted(points.col(dim).data(),
                                       points.col(dim).data() + points.rows());
            std::sort(sorted.begin(), sorted.end());
            spans[dim] =
                std::max(sorted.back() - sorted.front(),
                         std::sqrt(std::numeric_limits<double>::epsilon()));
            double minimum = spans[dim];
            double maximum = 0.0;
            for (std::size_t i = 1; i < sorted.size(); ++i) {
                const double separation = sorted[i] - sorted[i - 1];
                if (separation > 0.0) {
                    minimum = std::min(minimum, separation);
                    maximum = std::max(maximum, separation);
                }
            }
            minimum_separations[dim] = minimum;
            fill_distances[dim] = std::max(maximum, minimum);
        }
        useExplicitDomain(points, spans, minimum_separations, fill_distances);
        Eigen::VectorXd anchor(config_.dimension);
        if (config_.dimension == 1) {
            anchor[0] = kFillAnchor * fill_distances[0];
        } else {
            anchor =
                spans * std::pow(static_cast<double>(points.rows()),
                                 -1.0 / static_cast<double>(config_.dimension));
        }
        if (config_.lengthscale > 0.0 || mode == HyperMode::Fixed) {
            if (fixed_lengthscales_.size() == config_.dimension) {
                quadrature_weights = Eigen::VectorXd::Ones(1);
                return {fixed_lengthscales_};
            }
            const double fallback = anchor.maxCoeff();
            const double lengthscale =
                config_.lengthscale > 0.0 ? config_.lengthscale : fallback;
            quadrature_weights = Eigen::VectorXd::Ones(1);
            return {Eigen::VectorXd::Constant(config_.dimension, lengthscale)};
        }

        const int count =
            mode == HyperMode::Marginalized
                ? (config_.quad_nodes > 0 ? config_.quad_nodes
                                          : kDefaultQuadratureNodes)
                : kDefaultQuadratureNodes;
        const auto [nodes, weights] = gaussLegendre(count);
        if (nodes.size() != count || weights.size() != count ||
            !nodes.allFinite() || !weights.allFinite() ||
            (weights.array() <= 0.0).any()) {
            throw std::runtime_error("Gauss-Legendre node construction failed");
        }
        Eigen::VectorXd minimums(config_.dimension);
        Eigen::VectorXd maximums(config_.dimension);
        for (int dim = 0; dim < config_.dimension; ++dim) {
            minimums[dim] =
                std::max(kMinimumSeparationFraction * minimum_separations[dim],
                         kMinimumLengthFraction * spans[dim]);
            maximums[dim] = kMaximumLengthFraction * spans[dim];
        }
        if (!config_.ard) {
            anchor.setConstant(anchor.maxCoeff());
            minimums.setConstant(std::max(
                kMinimumSeparationFraction * minimum_separations.minCoeff(),
                kMinimumLengthFraction * spans.maxCoeff()));
            maximums.setConstant(kMaximumLengthFraction * spans.maxCoeff());
        }
        const double minimum = (minimums.array() / anchor.array()).maxCoeff();
        const double maximum = (maximums.array() / anchor.array()).minCoeff();
        if (!(minimum > 0.0) || !(maximum >= minimum) ||
            !std::isfinite(minimum) || !std::isfinite(maximum)) {
            throw BayesianQuadratureNumericalError(
                "lengthscale quadrature bracket is degenerate");
        }
        const double log_minimum = std::log(minimum);
        const double log_maximum = std::log(maximum);
        std::vector<Eigen::VectorXd> result;
        result.reserve(static_cast<std::size_t>(count));
        quadrature_weights.resize(count);
        for (int node = 0; node < count; ++node) {
            if (node >= nodes.size() || node >= weights.size()) {
                throw std::runtime_error(
                    "Gauss-Legendre node construction failed");
            }
            const double log_length =
                0.5 * ((log_maximum - log_minimum) * nodes[node] + log_maximum +
                       log_minimum);
            const Eigen::VectorXd lengthscale = anchor * std::exp(log_length);
            const double weight =
                mode == HyperMode::Marginalized
                    ? 0.5 * (log_maximum - log_minimum) * weights[node]
                    : 1.0;
            if (!lengthscale.allFinite() ||
                (lengthscale.array() <= 0.0).any() || !std::isfinite(weight) ||
                !(weight > 0.0)) {
                throw BayesianQuadratureNumericalError(
                    "lengthscale quadrature node is not positive");
            }
            quadrature_weights[node] = weight;
            result.push_back(lengthscale);
        }
        return result;
    }

    struct MergedObservations {
        bool merged = false;
        Eigen::MatrixXd points;
        Eigen::VectorXd values;
        Eigen::VectorXd noise;
        std::vector<Eigen::Index> original_to_merged;
        double evidence = 0.0;
    };

    [[nodiscard]] MergedObservations mergeCoincident(
        const Eigen::MatrixXd& points, const Eigen::VectorXd& values,
        const Eigen::VectorXd& noise, const Eigen::VectorXd& lengthscales) const
    {
        const Eigen::Index count = points.rows();
        if (points.cols() != config_.dimension ||
            lengthscales.size() != config_.dimension ||
            values.size() != count || noise.size() != count) {
            throw std::invalid_argument(
                "coincident observation extents are invalid");
        }
        const double threshold = 2.0 * std::numeric_limits<double>::epsilon();
        std::vector<Eigen::Index> parent(static_cast<std::size_t>(count));
        std::iota(parent.begin(), parent.end(), Eigen::Index{0});
        const auto find = [&](auto&& self, Eigen::Index index) -> Eigen::Index {
            Eigen::Index& slot = parent[static_cast<std::size_t>(index)];
            if (slot != index) slot = self(self, slot);
            return slot;
        };
        bool linked = false;
        for (Eigen::Index left = 0; left < count; ++left) {
            if (!(noise[left] > 0.0)) continue;
            for (Eigen::Index right = left + 1; right < count; ++right) {
                if (!(noise[right] > 0.0)) continue;
                double squared = 0.0;
                for (int dim = 0; dim < config_.dimension; ++dim) {
                    if (!(lengthscales[dim] > 0.0) ||
                        !std::isfinite(lengthscales[dim])) {
                        throw BayesianQuadratureNumericalError(
                            "lengthscale must be positive");
                    }
                    const double delta =
                        (points(left, dim) - points(right, dim)) /
                        lengthscales[dim];
                    if (!std::isfinite(delta) || !std::isfinite(squared)) {
                        squared = std::numeric_limits<double>::infinity();
                        continue;
                    }
                    squared += delta * delta;
                    if (!std::isfinite(squared)) {
                        squared = std::numeric_limits<double>::infinity();
                    }
                }
                if (squared <= threshold) {
                    const Eigen::Index left_root = find(find, left);
                    const Eigen::Index right_root = find(find, right);
                    if (left_root != right_root) {
                        parent[static_cast<std::size_t>(right_root)] =
                            left_root;
                        linked = true;
                    }
                }
            }
        }
        MergedObservations result;
        if (!linked) return result;
        std::vector<std::vector<Eigen::Index>> clusters(
            static_cast<std::size_t>(count));
        for (Eigen::Index index = 0; index < count; ++index) {
            clusters[static_cast<std::size_t>(find(find, index))].push_back(
                index);
        }
        std::vector<Eigen::Index> roots;
        for (Eigen::Index index = 0; index < count; ++index) {
            if (!clusters[static_cast<std::size_t>(index)].empty()) {
                roots.push_back(index);
            }
        }
        result.merged = true;
        result.points.resize(static_cast<Eigen::Index>(roots.size()),
                             config_.dimension);
        result.values.resize(static_cast<Eigen::Index>(roots.size()));
        result.noise.resize(static_cast<Eigen::Index>(roots.size()));
        result.original_to_merged.resize(static_cast<std::size_t>(count));
        const double two_pi = 2.0 * std::acos(-1.0);
        for (std::size_t cluster_index = 0; cluster_index < roots.size();
             ++cluster_index) {
            const std::vector<Eigen::Index>& cluster =
                clusters[static_cast<std::size_t>(roots[cluster_index])];
            for (const Eigen::Index index: cluster) {
                result.original_to_merged[static_cast<std::size_t>(index)] =
                    static_cast<Eigen::Index>(cluster_index);
            }
            result.points.row(static_cast<Eigen::Index>(cluster_index)) =
                points.row(cluster.front());
            if (cluster.size() == 1) {
                result.values[static_cast<Eigen::Index>(cluster_index)] =
                    values[cluster.front()];
                result.noise[static_cast<Eigen::Index>(cluster_index)] =
                    noise[cluster.front()];
                continue;
            }
            long double precision = 0.0L;
            long double weighted_value = 0.0L;
            long double log_normalizers = 0.0L;
            for (const Eigen::Index index: cluster) {
                const double noise_i = noise[index];
                const double value_i = values[index];
                if (!(noise_i > 0.0) || !std::isfinite(noise_i) ||
                    !std::isfinite(value_i)) {
                    throw std::invalid_argument(
                        "coincident observations must be finite");
                }
                const long double prec =
                    1.0L / static_cast<long double>(noise_i);
                if (!std::isfinite(prec)) {
                    throw BayesianQuadratureNumericalError(
                        "coincident observation precision overflowed");
                }
                precision += prec;
                weighted_value += prec * static_cast<long double>(value_i);
                const double log_two_pi_noise = two_pi * noise_i;
                log_normalizers += std::isfinite(log_two_pi_noise)
                                       ? std::log(log_two_pi_noise)
                                       : std::log(two_pi) + std::log(noise_i);
            }
            if (!(precision > 0.0L) || !std::isfinite(precision) ||
                !std::isfinite(weighted_value)) {
                throw BayesianQuadratureNumericalError(
                    "coincident observation precision overflowed");
            }
            const long double merged_value_l = weighted_value / precision;
            long double rss = 0.0L;
            for (const Eigen::Index index: cluster) {
                const long double delta =
                    static_cast<long double>(values[index]) - merged_value_l;
                const long double prec =
                    1.0L / static_cast<long double>(noise[index]);
                rss += prec * delta * delta;
            }
            const long double merged_noise_l = 1.0L / precision;
            const double merged_noise = static_cast<double>(merged_noise_l);
            const double merged_value = static_cast<double>(merged_value_l);
            if (!(merged_noise > 0.0) || !std::isfinite(merged_noise) ||
                !std::isfinite(merged_value)) {
                throw BayesianQuadratureNumericalError(
                    "merged observation is not finite");
            }
            result.noise[static_cast<Eigen::Index>(cluster_index)] =
                merged_noise;
            result.values[static_cast<Eigen::Index>(cluster_index)] =
                merged_value;
            const double merged_log_noise = two_pi * merged_noise;
            const long double log_merged =
                std::isfinite(merged_log_noise)
                    ? static_cast<long double>(std::log(merged_log_noise))
                    : static_cast<long double>(std::log(two_pi)) +
                          std::log(merged_noise_l);
            // A coincident pair of enormous observations has a log evidence
            // outside binary64. The merged value and noise stay finite, and
            // a fixed posterior does not use this offset as a weight.
            const long double evidence_l =
                -0.5L * log_normalizers + 0.5L * log_merged - 0.5L * rss;
            if (std::isfinite(evidence_l)) {
                result.evidence += static_cast<double>(evidence_l);
            }
        }
        return result;
    }

    [[nodiscard]] BayesianQuadratureBasis effectiveBasis() const
    {
        if (config_.basis != BayesianQuadratureBasis::FollowConfig) {
            return config_.basis;
        }
        return config_.use_prior_mean ? BayesianQuadratureBasis::Constant
                                      : BayesianQuadratureBasis::None;
    }

    [[nodiscard]] int basisCount() const
    {
        switch (effectiveBasis()) {
            case BayesianQuadratureBasis::None:
                return 0;
            case BayesianQuadratureBasis::Constant:
                return 1;
            case BayesianQuadratureBasis::Affine:
                return 1 + config_.dimension;
            case BayesianQuadratureBasis::FollowConfig:
                break;
        }
        throw std::invalid_argument("BQ basis is not recognised");
    }

    [[nodiscard]] Eigen::VectorXd basisValues(
        const Eigen::Ref<const Eigen::VectorXd>& point) const
    {
        Eigen::VectorXd values(basisCount());
        if (values.size() > 0) values[0] = 1.0;
        if (values.size() > 1) values.tail(config_.dimension) = point;
        return values;
    }

    [[nodiscard]] Eigen::MatrixXd basisDesign(
        const Eigen::Ref<const Eigen::MatrixXd>& points) const
    {
        Eigen::MatrixXd design(points.rows(), basisCount());
        if (design.cols() > 0) design.col(0).setOnes();
        if (design.cols() > 1) design.rightCols(config_.dimension) = points;
        return design;
    }

    // Integral of each basis function against a measure of the given mass
    // and centre of mass.
    [[nodiscard]] Eigen::VectorXd basisMoment(
        double mass, const Eigen::Ref<const Eigen::VectorXd>& centre) const
    {
        Eigen::VectorXd moment(basisCount());
        if (moment.size() > 0) moment[0] = mass;
        if (moment.size() > 1) moment.tail(config_.dimension) = mass * centre;
        return moment;
    }

    [[nodiscard]] static Eigen::MatrixXd solveColumns(
        const EigenMatrix& factor, const Eigen::MatrixXd& rhs)
    {
        Eigen::MatrixXd solved(rhs.rows(), rhs.cols());
        for (Eigen::Index column = 0; column < rhs.cols(); ++column) {
            solved.col(column) = gpr::linalg::back_solve(
                factor, gpr::linalg::forward_solve(factor, rhs.col(column)));
        }
        return solved;
    }

    [[nodiscard]] static Eigen::LDLT<Eigen::MatrixXd> factorGram(
        const Eigen::MatrixXd& gram)
    {
        Eigen::LDLT<Eigen::MatrixXd> factor(gram);
        const double max_d =
            factor.vectorD().size() > 0 ? factor.vectorD().maxCoeff() : 0.0;
        const double min_pivot = 1.0e-12 * std::abs(max_d);
        if (factor.info() != Eigen::Success || !factor.isPositive() ||
            !std::isfinite(max_d) || !(max_d > 0.0) ||
            (factor.vectorD().array() <= min_pivot).any()) {
            throw std::invalid_argument(
                "Bayes-Sard basis is rank deficient for these observations");
        }
        return factor;
    }

    // Residual of the basis functions at a point after conditioning on the
    // observations, given the kernel row of that point.
    [[nodiscard]] static Eigen::VectorXd basisResidual(
        const Posterior& posterior, const Eigen::VectorXd& phi,
        const Eigen::VectorXd& cross)
    {
        if (posterior.basis_count == 0) return phi;
        return phi - posterior.basis_solved.transpose() * cross;
    }

    [[nodiscard]] static double basisCorrection(const Posterior& posterior,
                                                const Eigen::VectorXd& left,
                                                const Eigen::VectorXd& right)
    {
        if (posterior.basis_count == 0) return 0.0;
        return left.dot(posterior.basis_gram.solve(right));
    }

    [[nodiscard]] Posterior buildPosterior(const Eigen::MatrixXd& points,
                                           const Eigen::VectorXd& values,
                                           const Eigen::VectorXd& noise,
                                           const Eigen::VectorXd& lengthscales,
                                           double quadrature_weight,
                                           HyperMode mode, double extra_noise,
                                           double signal_override = 0.0) const
    {
        if (!(quadrature_weight > 0.0) || !std::isfinite(quadrature_weight)) {
            throw BayesianQuadratureNumericalError(
                "quadrature weight must be positive");
        }
        const MergedObservations merged =
            mergeCoincident(points, values, noise, lengthscales);
        const Eigen::MatrixXd& train_points =
            merged.merged ? merged.points : points;
        const Eigen::VectorXd& train_values =
            merged.merged ? merged.values : values;
        const Eigen::VectorXd& train_noise =
            merged.merged ? merged.noise : noise;
        const Eigen::Index count = train_points.rows();
        const double average = train_values.mean();
        const double centered_sum =
            (train_values.array() - average).square().sum();
        const double sample_variance =
            std::max(centered_sum / std::max<Eigen::Index>(1, count - 1),
                     std::numeric_limits<double>::epsilon());
        EigenMatrix correlation(count, count);
        for (Eigen::Index column = 0; column < count; ++column) {
            for (Eigen::Index row = column; row < count; ++row) {
                const double value = unitCovariance(
                    config_.kernel, lengthscales, train_points.row(row),
                    train_points.row(column));
                correlation(row, column) = value;
                correlation(column, row) = value;
            }
        }

        const bool marginalize_amplitude =
            mode == HyperMode::TpMarginal || mode == HyperMode::Marginalized;
        double signal = signal_override > 0.0
                            ? signal_override
                            : (config_.magn_sigma2 > 0.0 ? config_.magn_sigma2
                                                         : sample_variance);
        const int basis_count = basisCount();
        if (basis_count > 0 && count < basis_count) {
            throw std::invalid_argument(
                "Bayes-Sard basis is rank deficient for these observations");
        }
        const Eigen::MatrixXd design = basisDesign(train_points);
        const double effective_count =
            static_cast<double>(std::max<Eigen::Index>(1, count - basis_count));
        double evidence_log_determinant = 0.0;
        double evidence_basis_log_determinant = 0.0;
        double evidence_quadratic = 0.0;
        double profiled_nugget = 0.0;
        if (marginalize_amplitude) {
            EigenMatrix unit_covariance = correlation;
            unit_covariance.diagonal().array() +=
                (train_noise.array() + extra_noise) / sample_variance +
                config_.jitter_sigma2;
            const Factorization unit_factorization =
                factorCovariance(std::move(unit_covariance), config_.kappa_max);
            Eigen::VectorXd unit_residual = train_values;
            if (basis_count > 0) {
                const Eigen::MatrixXd unit_solved =
                    solveColumns(unit_factorization.factor, design);
                const Eigen::LDLT<Eigen::MatrixXd> unit_gram =
                    factorGram(design.transpose() * unit_solved);
                const Eigen::VectorXd unit_coefficients =
                    unit_gram.solve(unit_solved.transpose() * train_values);
                unit_residual = train_values - design * unit_coefficients;
                evidence_basis_log_determinant =
                    unit_gram.vectorD().array().log().sum();
            }
            const Eigen::VectorXd unit_alpha = gpr::linalg::back_solve(
                unit_factorization.factor,
                gpr::linalg::forward_solve(unit_factorization.factor,
                                           unit_residual));
            evidence_quadratic = unit_residual.dot(unit_alpha);
            evidence_log_determinant =
                2.0 * gpr::linalg::log_det_cholesky(unit_factorization.factor);
            const double scale =
                config_.tp_hyperprior_b > 0.0
                    ? config_.tp_hyperprior_b
                    : kDefaultTpScaleFraction * sample_variance;
            signal = (2.0 * scale + evidence_quadratic) /
                     (2.0 * config_.tp_hyperprior_a + effective_count);
            profiled_nugget = signal * unit_factorization.nugget;
        }

        EigenMatrix covariance_matrix = signal * correlation;
        const double noise_scale =
            marginalize_amplitude ? signal / sample_variance : 1.0;
        covariance_matrix.diagonal().array() +=
            noise_scale * (train_noise.array() + extra_noise) +
            signal * config_.jitter_sigma2 + profiled_nugget;
        const Factorization factorization =
            factorCovariance(std::move(covariance_matrix), config_.kappa_max);
        Posterior posterior;
        posterior.lengthscales = lengthscales;
        posterior.signal_variance = signal;
        posterior.extra_noise_variance = extra_noise;
        posterior.noise_scale = noise_scale;
        posterior.student_t = marginalize_amplitude;
        posterior.factor = factorization.factor;
        posterior.condition_number = factorization.condition_number;
        posterior.nugget = profiled_nugget + factorization.nugget;
        posterior.basis_count = basis_count;
        Eigen::VectorXd residual = train_values;
        if (basis_count > 0) {
            posterior.basis_design = design;
            posterior.basis_solved = solveColumns(posterior.factor, design);
            posterior.basis_gram =
                factorGram(design.transpose() * posterior.basis_solved);
            posterior.basis_coefficients = posterior.basis_gram.solve(
                posterior.basis_solved.transpose() * train_values);
            residual = train_values - design * posterior.basis_coefficients;
        }
        posterior.alpha = gpr::linalg::back_solve(
            posterior.factor,
            gpr::linalg::forward_solve(posterior.factor, residual));
        posterior.quadratic = residual.dot(posterior.alpha);
        posterior.log_determinant =
            2.0 * gpr::linalg::log_det_cholesky(posterior.factor);
        const EigenMatrix inverse =
            gpr::linalg::cholesky_inverse(posterior.factor);
        posterior.inverse_diagonal = inverse.diagonal();
        posterior.loo_precision = posterior.inverse_diagonal;
        if (basis_count > 0) {
            const Eigen::MatrixXd whitened_basis =
                posterior.basis_gram.solve(posterior.basis_solved.transpose());
            for (Eigen::Index i = 0; i < count; ++i) {
                posterior.loo_precision[i] -=
                    posterior.basis_solved.row(i).dot(whitened_basis.col(i));
            }
        }
        const double degrees = 2.0 * config_.tp_hyperprior_a + effective_count;
        posterior.tp_degrees = degrees;
        posterior.tp_scale_numerator = signal * degrees;
        if (marginalize_amplitude) {
            if (!(degrees > 2.0) || !std::isfinite(degrees) ||
                !std::isfinite(signal) || !(signal > 0.0) ||
                !std::isfinite(posterior.tp_scale_numerator)) {
                throw BayesianQuadratureNumericalError(
                    "Student-t degrees of freedom do not yield a finite "
                    "variance");
            }
            posterior.tp_scale = degrees / (degrees - 2.0);
        } else {
            posterior.tp_scale = 1.0;
        }
        long double standardized = 0.0L;
        posterior.loo_defined = count > basis_count &&
                                (!marginalize_amplitude || degrees - 1.0 > 2.0);
        for (Eigen::Index i = 0; posterior.loo_defined && i < count; ++i) {
            const double precision = posterior.loo_precision[i];
            if (!(precision > 0.0) || !std::isfinite(precision)) {
                throw BayesianQuadratureNumericalError(
                    "leave-one-out precision is not positive");
            }
            double variance = 1.0 / precision;
            if (marginalize_amplitude) {
                const double unit_precision = signal * precision;
                const double unit_alpha = signal * posterior.alpha[i];
                const double loo_degrees = degrees - 1.0;
                const double loo_numerator =
                    posterior.tp_scale_numerator -
                    unit_alpha * unit_alpha / unit_precision;
                bool finite_double = false;
                if (std::isfinite(unit_precision) && unit_precision > 0.0 &&
                    std::isfinite(unit_alpha) && std::isfinite(loo_numerator) &&
                    loo_numerator > 0.0 && loo_degrees > 2.0) {
                    variance =
                        loo_numerator / ((loo_degrees - 2.0) * unit_precision);
                    finite_double = variance > 0.0 && std::isfinite(variance);
                }
                if (!finite_double) {
                    const long double unit_precision_l =
                        static_cast<long double>(signal) *
                        static_cast<long double>(precision);
                    const long double unit_alpha_l =
                        static_cast<long double>(signal) *
                        static_cast<long double>(posterior.alpha[i]);
                    const long double loo_numerator_l =
                        static_cast<long double>(posterior.tp_scale_numerator) -
                        unit_alpha_l * unit_alpha_l / unit_precision_l;
                    if (!(unit_precision_l > 0.0L) ||
                        !std::isfinite(unit_precision_l) ||
                        !std::isfinite(loo_numerator_l) ||
                        !(loo_numerator_l > 0.0L) || !(loo_degrees > 2.0)) {
                        throw BayesianQuadratureNumericalError(
                            "leave-one-out scale is not positive");
                    }
                    const long double variance_l =
                        loo_numerator_l /
                        ((static_cast<long double>(loo_degrees) - 2.0L) *
                         unit_precision_l);
                    if (!(variance_l > 0.0L) ||
                        variance_l > static_cast<long double>(
                                         std::numeric_limits<double>::max())) {
                        throw BayesianQuadratureNumericalError(
                            "leave-one-out variance is not positive");
                    }
                    variance = static_cast<double>(variance_l);
                }
            }
            if (!(variance > 0.0) || !std::isfinite(variance)) {
                throw BayesianQuadratureNumericalError(
                    "leave-one-out variance is not positive");
            }
            const double loo_residual = posterior.alpha[i] / precision;
            const long double term = static_cast<long double>(loo_residual) *
                                     loo_residual / variance;
            if (!std::isfinite(term)) {
                throw BayesianQuadratureNumericalError(
                    "leave-one-out moment is not finite");
            }
            standardized += term;
        }
        if (posterior.loo_defined &&
            !std::isfinite(static_cast<double>(standardized))) {
            throw BayesianQuadratureNumericalError(
                "leave-one-out moment is not finite");
        }
        const double mean_square =
            posterior.loo_defined
                ? static_cast<double>(standardized /
                                      static_cast<long double>(count))
                : 1.0;
        if (!std::isfinite(mean_square)) {
            throw BayesianQuadratureNumericalError(
                "leave-one-out moment is not finite");
        }
        posterior.loo_rms = std::sqrt(std::max(0.0, mean_square));
        posterior.loo_scale = std::sqrt(std::max(1.0, mean_square));
        double prior = 0.0;
        if (mode != HyperMode::MarginalLikelihood) {
            Eigen::VectorXd spans = train_points.colwise().maxCoeff() -
                                    train_points.colwise().minCoeff();
            Eigen::VectorXd fill_distances(config_.dimension);
            for (int dim = 0; dim < config_.dimension; ++dim) {
                std::vector<double> sorted(
                    train_points.col(dim).data(),
                    train_points.col(dim).data() + train_points.rows());
                std::sort(sorted.begin(), sorted.end());
                double maximum = 0.0;
                for (std::size_t index = 1; index < sorted.size(); ++index) {
                    maximum =
                        std::max(maximum, sorted[index] - sorted[index - 1]);
                }
                fill_distances[dim] =
                    maximum > 0.0
                        ? maximum
                        : std::sqrt(std::numeric_limits<double>::epsilon());
            }
            if (has_bounds_) {
                Eigen::VectorXd unused_separations(config_.dimension);
                useExplicitDomain(train_points, spans, unused_separations,
                                  fill_distances);
            }
            const int prior_count = config_.ard ? config_.dimension : 1;
            for (int index = 0; index < prior_count; ++index) {
                const int dim = config_.ard ? index : 0;
                const double span = config_.ard ? spans[dim] : spans.maxCoeff();
                const double anchor =
                    config_.dimension == 1
                        ? kFillAnchor * fill_distances[0]
                        : std::max(span,
                                   std::numeric_limits<double>::epsilon()) *
                              std::pow(static_cast<double>(count),
                                       -1.0 / static_cast<double>(
                                                  config_.dimension));
                double contribution = 0.0;
                if (!(anchor > 0.0) || !std::isfinite(anchor) ||
                    !(lengthscales[dim] > 0.0) ||
                    !std::isfinite(lengthscales[dim])) {
                    contribution = -std::numeric_limits<double>::infinity();
                } else {
                    const double log_ratio =
                        std::log(lengthscales[dim] / anchor);
                    const double centered = log_ratio - config_.ls_prior_mu;
                    if (config_.ls_prior_nu > 0.0) {
                        const double denom =
                            config_.ls_prior_nu * config_.ls_prior_s2;
                        const double quad = centered * centered;
                        if (std::isfinite(denom) && denom > 0.0) {
                            if (!std::isfinite(quad)) {
                                contribution =
                                    -std::numeric_limits<double>::infinity();
                            } else {
                                contribution = -0.5 *
                                               (config_.ls_prior_nu + 1.0) *
                                               std::log1p(quad / denom);
                            }
                        } else {
                            const long double denom_l =
                                static_cast<long double>(config_.ls_prior_nu) *
                                static_cast<long double>(config_.ls_prior_s2);
                            if (!(denom_l > 0.0L) || !std::isfinite(denom_l)) {
                                throw BayesianQuadratureNumericalError(
                                    "lengthscale prior scale is degenerate");
                            }
                            const long double argument =
                                (static_cast<long double>(centered) *
                                 static_cast<long double>(centered)) /
                                denom_l;
                            if (!std::isfinite(argument)) {
                                contribution =
                                    -std::numeric_limits<double>::infinity();
                            } else {
                                contribution =
                                    -0.5 * (config_.ls_prior_nu + 1.0) *
                                    std::log1p(static_cast<double>(argument));
                            }
                        }
                    } else {
                        if (!(config_.ls_prior_s2 > 0.0) ||
                            !std::isfinite(config_.ls_prior_s2)) {
                            throw BayesianQuadratureNumericalError(
                                "lengthscale prior scale is degenerate");
                        }
                        const double quad = centered * centered;
                        if (!std::isfinite(quad)) {
                            contribution =
                                -std::numeric_limits<double>::infinity();
                        } else {
                            contribution = -0.5 * quad / config_.ls_prior_s2;
                        }
                    }
                }
                if (std::isnan(contribution)) {
                    throw BayesianQuadratureNumericalError(
                        "lengthscale prior is not finite");
                }
                prior += contribution;
            }
        }
        if (marginalize_amplitude) {
            const double scale =
                config_.tp_hyperprior_b > 0.0
                    ? config_.tp_hyperprior_b
                    : kDefaultTpScaleFraction * sample_variance;
            posterior.log_weight =
                -0.5 * evidence_log_determinant -
                0.5 * evidence_basis_log_determinant -
                (config_.tp_hyperprior_a + 0.5 * effective_count) *
                    std::log(2.0 * scale + evidence_quadratic) +
                prior + std::log(quadrature_weight);
        } else {
            posterior.log_weight =
                -0.5 * (posterior.log_determinant + posterior.quadratic) +
                prior + std::log(quadrature_weight);
        }
        if (merged.merged) {
            posterior.locations = train_points;
            posterior.targets = train_values;
            posterior.noises = train_noise;
            posterior.original_to_merged = merged.original_to_merged;
            posterior.evidence_offset = merged.evidence;
            posterior.log_weight += merged.evidence;
        }
        return posterior;
    }

    struct OptimizedHyperparameters {
        Eigen::VectorXd lengthscales;
        double signal_variance = 0.0;
        double extra_noise = 0.0;
        int evaluations = 0;
    };

    [[nodiscard]] OptimizedHyperparameters optimizeHyperparameters(
        const Eigen::MatrixXd& points, const Eigen::VectorXd& values,
        const Eigen::VectorXd& noise, HyperMode mode)
    {
        const int lengthscale_count = config_.ard ? config_.dimension : 1;
        Eigen::VectorXd spans(config_.dimension);
        Eigen::VectorXd minimum_separations(config_.dimension);
        Eigen::VectorXd fill_distances(config_.dimension);
        for (int dim = 0; dim < config_.dimension; ++dim) {
            std::vector<double> sorted(points.col(dim).data(),
                                       points.col(dim).data() + points.rows());
            std::sort(sorted.begin(), sorted.end());
            spans[dim] =
                std::max(sorted.back() - sorted.front(),
                         std::sqrt(std::numeric_limits<double>::epsilon()));
            double minimum = spans[dim];
            double maximum = 0.0;
            for (std::size_t index = 1; index < sorted.size(); ++index) {
                const double separation = sorted[index] - sorted[index - 1];
                if (separation > 0.0) {
                    minimum = std::min(minimum, separation);
                    maximum = std::max(maximum, separation);
                }
            }
            minimum_separations[dim] = minimum;
            fill_distances[dim] = std::max(maximum, minimum);
        }
        useExplicitDomain(points, spans, minimum_separations, fill_distances);

        Eigen::VectorXd lower(lengthscale_count);
        Eigen::VectorXd upper(lengthscale_count);
        Eigen::VectorXd initial(lengthscale_count);
        for (int index = 0; index < lengthscale_count; ++index) {
            const int dim = config_.ard ? index : -1;
            const double span = dim >= 0 ? spans[dim] : spans.maxCoeff();
            const double separation = dim >= 0 ? minimum_separations[dim]
                                               : minimum_separations.minCoeff();
            lower[index] = std::max(kMinimumSeparationFraction * separation,
                                    kMinimumLengthFraction * span);
            upper[index] = kMaximumLengthFraction * span;
            initial[index] =
                config_.dimension == 1
                    ? kFillAnchor * fill_distances[0]
                    : span * std::pow(
                                 static_cast<double>(points.rows()),
                                 -1.0 / static_cast<double>(config_.dimension));
        }
        if (fixed_lengthscales_.size() == config_.dimension) {
            initial = config_.ard ? fixed_lengthscales_
                                  : Eigen::VectorXd::Constant(
                                        1, fixed_lengthscales_.mean());
        } else if (config_.lengthscale > 0.0) {
            initial.setConstant(config_.lengthscale);
        }
        initial = initial.cwiseMax(lower).cwiseMin(upper);

        const bool fit_extra =
            config_.optimize_extra_sigma2 &&
            (mode == HyperMode::MarginalLikelihood || mode == HyperMode::Map);
        const bool fit_signal =
            config_.magn_sigma2 <= 0.0 &&
            (mode == HyperMode::MarginalLikelihood || mode == HyperMode::Map);
        const int signal_index = lengthscale_count;
        const int extra_index = lengthscale_count + (fit_signal ? 1 : 0);
        const int parameter_count =
            lengthscale_count + (fit_signal ? 1 : 0) + (fit_extra ? 1 : 0);
        Eigen::VectorXd parameters(parameter_count);
        Eigen::VectorXd parameter_lower(parameter_count);
        Eigen::VectorXd parameter_upper(parameter_count);
        parameters.head(lengthscale_count) = initial.array().log();
        parameter_lower.head(lengthscale_count) = lower.array().log();
        parameter_upper.head(lengthscale_count) = upper.array().log();

        const double average = values.mean();
        const double sample_variance =
            std::max((values.array() - average).square().sum() /
                         std::max<Eigen::Index>(1, values.size() - 1),
                     std::numeric_limits<double>::epsilon());
        const double epsilon = std::numeric_limits<double>::epsilon();
        const double minimum_variance = epsilon * sample_variance;
        const double maximum_variance = sample_variance / std::sqrt(epsilon);
        if (fit_signal) {
            parameters[signal_index] = std::log(sample_variance);
            parameter_lower[signal_index] = std::log(minimum_variance);
            parameter_upper[signal_index] = std::log(maximum_variance);
        }
        if (fit_extra) {
            const double start = std::max(config_.extra_sigma2,
                                          std::sqrt(epsilon) * sample_variance);
            parameters[extra_index] = std::log(
                std::min(maximum_variance, std::max(minimum_variance, start)));
            parameter_lower[extra_index] = std::log(minimum_variance);
            parameter_upper[extra_index] = std::log(maximum_variance);
        }

        int trial_count = 0;
        int failed_trials = 0;
        std::string first_failure;
        std::exception_ptr escaped_trial;
        NumericalFuncminObjective objective([&](const Eigen::VectorXd& trial) {
            const int trial_index = trial_count++;
            try {
                if (trial_fault_hook() && trial_fault_hook()(trial_index)) {
                    throw BayesianQuadratureNumericalError(
                        "injected hyperparameter trial failure");
                }
                Eigen::VectorXd lengthscales(config_.dimension);
                if (config_.ard) {
                    lengthscales = trial.head(lengthscale_count).array().exp();
                } else {
                    lengthscales.setConstant(std::exp(trial[0]));
                }
                const double signal = fit_signal ? std::exp(trial[signal_index])
                                                 : config_.magn_sigma2;
                const double extra = fit_extra ? std::exp(trial[extra_index])
                                               : config_.extra_sigma2;
                return -buildPosterior(points, values, noise, lengthscales, 1.0,
                                       mode, extra, signal)
                            .log_weight;
            } catch (const BayesianQuadratureNumericalError& error) {
                if (failed_trials++ == 0) {
                    first_failure = error.what();
                }
                return std::numeric_limits<double>::infinity();
            } catch (...) {
                // rgmin records a callback exception as a failed fit. The
                // caller still needs the original exception: bad_alloc,
                // length_error and runtime_error keep their C status.
                escaped_trial = std::current_exception();
                throw;
            }
        });
        gpr::ScgOptimizationSettings settings;
        settings.common.max_iter = config_.max_iter;
        settings.common.tolerance_func = config_.tol_func;
        settings.common.tolerance_sol = config_.tol_sol;
        settings.common.report_level =
            static_cast<std::uint8_t>(config_.report_level);
        funcmin::MapObjectiveConfig objective_config;
        objective_config.prior_weight = Eigen::VectorXd::Zero(parameter_count);
        objective_config.parameter_lower = parameter_lower;
        objective_config.parameter_upper = parameter_upper;
        funcmin::RgminOpt optimizer;
        optimizer.setMethod(RGMIN_LBFGS);
        // Zero leaves the first step to the solver. The previous
        // in-tree L-BFGS had no opening-step cap.
        optimizer.setInitialLogMove(0.0);
        optimizer.setAlgorithmSettings(settings);
        optimizer.optimize(points, Eigen::VectorXd{}, values, parameters,
                           &NumericalFuncminObjective::evaluate, objective, 0.0,
                           Eigen::VectorXd{}, &objective_config);
        if (escaped_trial) std::rethrow_exception(escaped_trial);
        last_failed_trials_ = failed_trials;
        if (trial_count > 0 && failed_trials == trial_count) {
            throw BayesianQuadratureInferenceError(
                "every hyperparameter trial point failed (" + first_failure +
                ")");
        }
        if (optimizer.failedOptim || !parameters.allFinite()) {
            throw BayesianQuadratureInferenceError(
                "Bayesian quadrature hyperparameter optimization failed");
        }

        OptimizedHyperparameters result;
        result.lengthscales.resize(config_.dimension);
        if (config_.ard) {
            result.lengthscales =
                parameters.head(lengthscale_count).array().exp();
        } else {
            result.lengthscales.setConstant(std::exp(parameters[0]));
        }
        result.signal_variance = fit_signal ? std::exp(parameters[signal_index])
                                            : config_.magn_sigma2;
        result.extra_noise = fit_extra ? std::exp(parameters[extra_index])
                                       : config_.extra_sigma2;
        result.evaluations = objective.evaluations;
        return result;
    }

    [[nodiscard]] std::vector<Posterior> lengthscaleCentralComposite(
        const Eigen::MatrixXd& points, const Eigen::VectorXd& values,
        const Eigen::VectorXd& noise)
    {
        const OptimizedHyperparameters map = optimizeHyperparameters(
            points, values, noise, HyperMode::Marginalized);
        last_optimizer_evaluations_ = map.evaluations;
        const int parameter_count = config_.dimension;
        const Eigen::VectorXd theta = map.lengthscales.array().log();
        const auto objective = [&](const Eigen::VectorXd& theta_value) {
            const Eigen::VectorXd lengthscales = theta_value.array().exp();
            if (!lengthscales.allFinite() ||
                (lengthscales.array() <= 0.0).any()) {
                return std::numeric_limits<double>::infinity();
            }
            return -buildPosterior(points, values, noise, lengthscales, 1.0,
                                   HyperMode::Marginalized,
                                   config_.extra_sigma2)
                        .log_weight;
        };
        const double map_objective = objective(theta);
        if (!std::isfinite(map_objective)) {
            throw std::runtime_error("lengthscale mode has no finite density");
        }
        const double difference_step =
            std::sqrt(std::numeric_limits<double>::epsilon());
        Eigen::MatrixXd hessian(parameter_count, parameter_count);
        for (int row = 0; row < parameter_count; ++row) {
            const double row_step =
                difference_step * std::max(1.0, std::abs(theta[row]));
            Eigen::VectorXd forward = theta;
            Eigen::VectorXd backward = theta;
            forward[row] += row_step;
            backward[row] -= row_step;
            const double forward_value = objective(forward);
            const double backward_value = objective(backward);
            if (!std::isfinite(forward_value) ||
                !std::isfinite(backward_value)) {
                throw std::runtime_error("lengthscale curvature is not finite");
            }
            hessian(row, row) =
                (forward_value - 2.0 * map_objective + backward_value) /
                (row_step * row_step);
            for (int column = row + 1; column < parameter_count; ++column) {
                const double column_step =
                    difference_step * std::max(1.0, std::abs(theta[column]));
                Eigen::VectorXd plus_plus = theta;
                Eigen::VectorXd plus_minus = theta;
                Eigen::VectorXd minus_plus = theta;
                Eigen::VectorXd minus_minus = theta;
                plus_plus[row] += row_step;
                plus_plus[column] += column_step;
                plus_minus[row] += row_step;
                plus_minus[column] -= column_step;
                minus_plus[row] -= row_step;
                minus_plus[column] += column_step;
                minus_minus[row] -= row_step;
                minus_minus[column] -= column_step;
                const double mixed =
                    objective(plus_plus) - objective(plus_minus) -
                    objective(minus_plus) + objective(minus_minus);
                if (!std::isfinite(mixed)) {
                    throw std::runtime_error(
                        "lengthscale curvature is not finite");
                }
                hessian(row, column) = mixed / (4.0 * row_step * column_step);
                hessian(column, row) = hessian(row, column);
            }
        }
        gpr::LaplaceINLA approximation;
        approximation.setTheta0(theta);
        approximation.setHessian(hessian);
        approximation.buildGrid(-1.0, false);
        const std::vector<Eigen::VectorXd>& grid = approximation.gridPoints();
        const Eigen::VectorXd& grid_weights = approximation.gridWeights();
        if (grid.empty() ||
            grid_weights.size() != static_cast<Eigen::Index>(grid.size())) {
            throw std::runtime_error("central composite grid is empty");
        }
        const Eigen::MatrixXd precision = approximation.precisionMatrix();
        std::vector<Posterior> candidates;
        candidates.reserve(grid.size());
        std::vector<double> log_weights;
        log_weights.reserve(grid.size());
        for (std::size_t index = 0; index < grid.size(); ++index) {
            const Eigen::VectorXd lengthscales = grid[index].array().exp();
            if (!lengthscales.allFinite() ||
                (lengthscales.array() <= 0.0).any() ||
                !(grid_weights[static_cast<Eigen::Index>(index)] > 0.0)) {
                continue;
            }
            Posterior posterior =
                buildPosterior(points, values, noise, lengthscales, 1.0,
                               HyperMode::Marginalized, config_.extra_sigma2);
            const Eigen::VectorXd delta = grid[index] - theta;
            const double quadratic = 0.5 * delta.dot(precision * delta);
            posterior.log_weight =
                std::log(grid_weights[static_cast<Eigen::Index>(index)]) +
                (posterior.log_weight + map_objective) + quadratic;
            log_weights.push_back(posterior.log_weight);
            candidates.push_back(std::move(posterior));
        }
        if (candidates.empty()) {
            throw std::runtime_error("central composite grid has no density");
        }
        const std::vector<double> weights =
            gpr::laplace::selfNormalisedWeights(log_weights);
        std::vector<double> descending = weights;
        std::sort(descending.begin(), descending.end(), std::greater<double>());
        const int sample_count = static_cast<int>(descending.size());
        const int tail_count =
            std::min(sample_count - 1, std::max(sample_count / 5, 8));
        if (sample_count < 2 || tail_count < 1) {
            return candidates;
        }
        const double pareto_shape =
            gpr::laplace::estimateParetoKHat(descending, tail_count);
        const double pareto_limit =
            gpr::laplace::PsisLaplaceOptions{}.k_hat_threshold;
        if (!std::isfinite(pareto_shape)) {
            return candidates;
        }
        if (pareto_shape > pareto_limit) {
            const Eigen::MatrixXd& scale = approximation.lScale();
            if (scale.cols() <= 0 || scale.rows() != parameter_count ||
                !scale.allFinite()) {
                throw std::runtime_error(
                    "lengthscale scale matrix is degenerate");
            }
            int axis = 0;
            double largest = -1.0;
            for (int column = 0; column < scale.cols(); ++column) {
                const double norm = scale.col(column).norm();
                if (norm > largest) {
                    largest = norm;
                    axis = column;
                }
            }
            if (axis < 0 || axis >= scale.cols()) {
                throw std::runtime_error(
                    "lengthscale scale matrix is degenerate");
            }
            const Eigen::VectorXd direction = scale.col(axis);
            const double radius =
                std::sqrt(static_cast<double>(parameter_count) + 2.0);
            const auto [line_nodes, line_weights] =
                gaussLegendre(kDefaultQuadratureNodes);
            if (line_nodes.size() != line_weights.size() ||
                line_nodes.size() <= 0 || !line_nodes.allFinite() ||
                !line_weights.allFinite() ||
                (line_weights.array() <= 0.0).any()) {
                throw std::runtime_error(
                    "Gauss-Legendre node construction failed");
            }
            std::vector<Posterior> line;
            for (Eigen::Index node = 0; node < line_nodes.size(); ++node) {
                const Eigen::VectorXd line_theta =
                    theta + (radius * line_nodes[node]) * direction;
                const Eigen::VectorXd lengthscales = line_theta.array().exp();
                if (!lengthscales.allFinite() ||
                    (lengthscales.array() <= 0.0).any()) {
                    continue;
                }
                Posterior posterior = buildPosterior(
                    points, values, noise, lengthscales, 1.0,
                    HyperMode::Marginalized, config_.extra_sigma2);
                const double line_weight = line_weights[node];
                if (!(line_weight > 0.0) || !std::isfinite(line_weight)) {
                    throw BayesianQuadratureNumericalError(
                        "lengthscale line weight is not positive");
                }
                posterior.log_weight += std::log(line_weight);
                line.push_back(std::move(posterior));
            }
            if (line.empty()) {
                throw std::runtime_error("lengthscale line has no density");
            }
            return line;
        }
        return candidates;
    }

    [[nodiscard]] std::vector<Posterior> buildPosteriors(
        const Eigen::MatrixXd& points, const Eigen::VectorXd& values,
        const Eigen::VectorXd& noise, HyperMode mode)
    {
        last_failed_trials_ = 0;
        if (mode != HyperMode::Marginalized && mode != HyperMode::Fixed) {
            const OptimizedHyperparameters optimized =
                optimizeHyperparameters(points, values, noise, mode);
            Posterior posterior = buildPosterior(
                points, values, noise, optimized.lengthscales, 1.0, mode,
                optimized.extra_noise, optimized.signal_variance);
            posterior.weight = 1.0;
            config_.extra_sigma2 = optimized.extra_noise;
            last_optimizer_evaluations_ = optimized.evaluations;
            return {std::move(posterior)};
        }
        if (mode == HyperMode::Marginalized && config_.ard &&
            config_.dimension > 1) {
            std::vector<Posterior> composite;
            try {
                composite = lengthscaleCentralComposite(points, values, noise);
            } catch (const BayesianQuadratureInferenceError&) {
                throw;
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception& error) {
                throw BayesianQuadratureInferenceError(
                    std::string("ARD length-scale marginalization failed: ") +
                    error.what());
            }
            std::vector<double> log_weights;
            log_weights.reserve(composite.size());
            for (const Posterior& posterior: composite) {
                log_weights.push_back(posterior.log_weight);
            }
            std::vector<double> weights(composite.size(), 0.0);
            if (!gpr::safemath::softmaxWeights(
                    log_weights.data(), log_weights.size(), weights.data())) {
                throw BayesianQuadratureInferenceError(
                    "hyperparameter posterior has no finite weight");
            }
            for (std::size_t i = 0; i < composite.size(); ++i) {
                composite[i].weight = weights[i];
            }
            return composite;
        }
        Eigen::VectorXd quadrature_weights;
        const auto nodes = lengthscaleNodes(points, mode, quadrature_weights);
        if (quadrature_weights.size() !=
            static_cast<Eigen::Index>(nodes.size())) {
            throw std::runtime_error("Gauss-Legendre node construction failed");
        }
        std::vector<Posterior> candidates;
        candidates.reserve(nodes.size());
        for (std::size_t index = 0; index < nodes.size(); ++index) {
            const Eigen::Index weight_index = static_cast<Eigen::Index>(index);
            if (weight_index < 0 || weight_index >= quadrature_weights.size()) {
                throw std::runtime_error(
                    "Gauss-Legendre node construction failed");
            }
            const double weight = quadrature_weights[weight_index];
            if (!(weight > 0.0) || !std::isfinite(weight)) {
                throw BayesianQuadratureNumericalError(
                    "lengthscale quadrature weight is not positive");
            }
            candidates.push_back(buildPosterior(points, values, noise,
                                                nodes[index], weight, mode,
                                                config_.extra_sigma2));
        }
        last_optimizer_evaluations_ = 0;
        if (candidates.size() == 1) {
            candidates.front().weight = 1.0;
            return candidates;
        }
        std::vector<double> log_weights;
        log_weights.reserve(candidates.size());
        for (const Posterior& posterior: candidates) {
            log_weights.push_back(posterior.log_weight);
        }
        std::vector<double> weights(candidates.size(), 0.0);
        if (!gpr::safemath::softmaxWeights(
                log_weights.data(), log_weights.size(), weights.data())) {
            throw BayesianQuadratureInferenceError(
                "hyperparameter posterior has no finite weight");
        }
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            candidates[i].weight = weights[i];
        }
        return candidates;
    }

    void updateCurrentParameters()
    {
        current_lengthscales_ =
            Eigen::VectorXd::Zero(config_.ard ? config_.dimension : 1);
        signal_variance_ = 0.0;
        for (const Posterior& posterior: posteriors_) {
            if (config_.ard) {
                current_lengthscales_ +=
                    posterior.weight * posterior.lengthscales;
            } else {
                current_lengthscales_[0] +=
                    posterior.weight * posterior.lengthscales[0];
            }
            signal_variance_ += posterior.weight * posterior.signal_variance;
        }
    }

    [[nodiscard]] const Eigen::MatrixXd& posteriorLocations(
        const Posterior& posterior) const
    {
        return posterior.locations.rows() > 0 ? posterior.locations : points_;
    }

    [[nodiscard]] const Eigen::VectorXd& posteriorTargets(
        const Posterior& posterior) const
    {
        return posterior.targets.size() > 0 ? posterior.targets : values_;
    }

    [[nodiscard]] const Eigen::VectorXd& posteriorNoises(
        const Posterior& posterior) const
    {
        return posterior.noises.size() > 0 ? posterior.noises : noise_;
    }

    [[nodiscard]] Eigen::VectorXd nodeKernelMean(
        const Posterior& posterior, const Eigen::VectorXd& lower,
        const Eigen::VectorXd& upper, const Eigen::MatrixXd& points) const
    {
        Eigen::VectorXd result(points.rows());
        if (posterior.lengthscales.size() < config_.dimension) {
            throw std::logic_error(
                "BQ kernel hyperparameters are not initialized");
        }
        if (points.cols() < config_.dimension) {
            throw std::invalid_argument("kernel mean points are invalid");
        }
        if (posterior.lengthscales.size() != config_.dimension ||
            lower.size() != config_.dimension ||
            upper.size() != config_.dimension ||
            points.cols() != config_.dimension) {
            throw std::invalid_argument(
                "kernel mean operands have inconsistent sizes");
        }
        if (!lower.allFinite() || !upper.allFinite() ||
            (lower.array() > upper.array()).any()) {
            throw std::invalid_argument("kernel mean bounds are invalid");
        }
        for (int dim = 0; dim < config_.dimension; ++dim) {
            if (!(posterior.lengthscales[dim] > 0.0) ||
                !std::isfinite(posterior.lengthscales[dim])) {
                throw BayesianQuadratureNumericalError(
                    "lengthscale must be positive");
            }
        }
        const bool separable = config_.kernel == Kernel::SquaredExponential ||
                               config_.kernel == Kernel::Matern32Product ||
                               config_.kernel == Kernel::Matern52Product ||
                               config_.dimension == 1;
        if (separable) {
            for (Eigen::Index row = 0; row < points.rows(); ++row) {
                const double signal = posterior.signal_variance;
                if (!std::isfinite(signal)) {
                    throw BayesianQuadratureNumericalError(
                        "kernel mean signal is not finite");
                }
                long double value = signal;
                bool saw_zero = signal == 0.0;
                bool overflowed = false;
                for (int dim = 0; dim < config_.dimension; ++dim) {
                    const double mean = oneDimensionalMean(
                        config_.kernel, 1.0, points(row, dim), lower[dim],
                        upper[dim], posterior.lengthscales[dim]);
                    if (!std::isfinite(mean)) {
                        throw BayesianQuadratureNumericalError(
                            "kernel mean factor is not finite");
                    }
                    if (mean == 0.0) {
                        saw_zero = true;
                        continue;
                    }
                    if (saw_zero || overflowed) {
                        continue;
                    }
                    value *= static_cast<long double>(mean);
                    if (!std::isfinite(value)) {
                        overflowed = true;
                    }
                }
                if (saw_zero) {
                    result[row] = 0.0;
                    continue;
                }
                if (!overflowed) {
                    const double narrowed = static_cast<double>(value);
                    if (!std::isfinite(narrowed)) {
                        throw BayesianQuadratureNumericalError(
                            "kernel mean product overflowed");
                    }
                    result[row] = narrowed;
                    continue;
                }
                int sign = signal < 0.0 ? -1 : 1;
                long double log_magnitude =
                    std::log(std::abs(static_cast<long double>(signal)));
                for (int dim = 0; dim < config_.dimension; ++dim) {
                    const double mean = oneDimensionalMean(
                        config_.kernel, 1.0, points(row, dim), lower[dim],
                        upper[dim], posterior.lengthscales[dim]);
                    if (!std::isfinite(mean)) {
                        throw BayesianQuadratureNumericalError(
                            "kernel mean factor is not finite");
                    }
                    if (mean == 0.0) {
                        saw_zero = true;
                        break;
                    }
                    if (mean < 0.0) {
                        sign = -sign;
                    }
                    log_magnitude +=
                        std::log(std::abs(static_cast<long double>(mean)));
                }
                if (saw_zero) {
                    result[row] = 0.0;
                    continue;
                }
                const long double magnitude = std::exp(log_magnitude);
                if (!(magnitude > 0.0L) ||
                    magnitude > static_cast<long double>(
                                    std::numeric_limits<double>::max())) {
                    throw BayesianQuadratureNumericalError(
                        "kernel mean product overflowed");
                }
                result[row] =
                    static_cast<double>(sign) * static_cast<double>(magnitude);
            }
            return result;
        }
        const MaternMixture& rule = config_.kernel == Kernel::Matern32Isotropic
                                        ? matern32Mixture()
                                        : matern52Mixture();
        for (Eigen::Index row = 0; row < points.rows(); ++row) {
            result[row] = posterior.signal_variance *
                          maternMixtureBoxMean(rule, points.row(row), lower,
                                               upper, posterior.lengthscales);
        }
        return result;
    }

    [[nodiscard]] double nodeDoubleIntegral(const Posterior& posterior,
                                            const Eigen::VectorXd& lower,
                                            const Eigen::VectorXd& upper) const
    {
        if (posterior.lengthscales.size() < config_.dimension) {
            throw std::logic_error(
                "BQ kernel hyperparameters are not initialized");
        }
        const bool separable = config_.kernel == Kernel::SquaredExponential ||
                               config_.kernel == Kernel::Matern32Product ||
                               config_.kernel == Kernel::Matern52Product ||
                               config_.dimension == 1;
        if (separable) {
            long double value = posterior.signal_variance;
            for (int dim = 0; dim < config_.dimension; ++dim) {
                value *= oneDimensionalDouble(config_.kernel, 1.0, lower[dim],
                                              upper[dim],
                                              posterior.lengthscales[dim]);
            }
            return static_cast<double>(value);
        }
        const MaternMixture& rule = config_.kernel == Kernel::Matern32Isotropic
                                        ? matern32Mixture()
                                        : matern52Mixture();
        return posterior.signal_variance *
               maternMixtureBoxDouble(rule, lower, upper,
                                      posterior.lengthscales);
    }

    [[nodiscard]] double nodeCrossDouble(
        const Posterior& posterior, const Eigen::VectorXd& lower,
        const Eigen::VectorXd& first_upper,
        const Eigen::VectorXd& second_upper) const
    {
        if (posterior.lengthscales.size() < config_.dimension) {
            throw std::logic_error(
                "BQ kernel hyperparameters are not initialized");
        }
        if (lower.size() < config_.dimension ||
            first_upper.size() < config_.dimension ||
            second_upper.size() < config_.dimension) {
            throw std::invalid_argument(
                "cumulative integration extents are invalid");
        }
        if (config_.dimension == 1 ||
            config_.kernel == Kernel::SquaredExponential ||
            config_.kernel == Kernel::Matern32Product ||
            config_.kernel == Kernel::Matern52Product) {
            long double value = posterior.signal_variance;
            for (int dim = 0; dim < config_.dimension; ++dim) {
                value *= oneDimensionalCrossDouble(
                    config_.kernel, 1.0, lower[dim], first_upper[dim],
                    lower[dim], second_upper[dim], posterior.lengthscales[dim]);
            }
            return static_cast<double>(value);
        }
        const MaternMixture& rule = config_.kernel == Kernel::Matern32Isotropic
                                        ? matern32Mixture()
                                        : matern52Mixture();
        return posterior.signal_variance *
               maternMixtureBoxCross(rule, lower, first_upper, second_upper,
                                     posterior.lengthscales);
    }

    // Fills every field of a node that follows from the kernel mean, the
    // prior variance and the basis moments of the measure.
    void completeNode(const Posterior& posterior,
                      const Eigen::VectorXd& basis_moment,
                      NodeIntegral& node) const
    {
        const Eigen::VectorXd& targets = posteriorTargets(posterior);
        const Eigen::VectorXd& noises = posteriorNoises(posterior);
        const Eigen::VectorXd whitened_kernel_mean =
            gpr::linalg::forward_solve(posterior.factor, node.kernel_mean);
        node.precision_kernel_mean =
            gpr::linalg::back_solve(posterior.factor, whitened_kernel_mean);
        long double explained_variance = 0.0L;
        for (const double value: whitened_kernel_mean) {
            explained_variance += static_cast<long double>(value) *
                                  static_cast<long double>(value);
        }
        node.explained_variance = static_cast<double>(explained_variance);
        node.weights = node.precision_kernel_mean;
        node.mean_shift_variance = 0.0;
        node.moment_residual = Eigen::VectorXd();
        if (posterior.basis_count > 0) {
            node.moment_residual =
                basis_moment -
                posterior.basis_solved.transpose() * node.kernel_mean;
            const Eigen::VectorXd coefficient =
                posterior.basis_gram.solve(node.moment_residual);
            if (coefficient.size() != node.moment_residual.size() ||
                !coefficient.allFinite()) {
                throw std::runtime_error(
                    "posterior integral variance is materially negative");
            }
            node.weights += posterior.basis_solved * coefficient;
            node.mean_shift_variance = node.moment_residual.dot(coefficient);
        }
        if (targets.size() != node.weights.size() ||
            noises.size() != node.weights.size()) {
            throw std::logic_error(
                "BQ posterior weights do not match observations");
        }
        long double integral_mean = 0.0L;
        for (Eigen::Index index = 0; index < node.weights.size(); ++index) {
            integral_mean += static_cast<long double>(node.weights[index]) *
                             static_cast<long double>(targets[index]);
        }
        node.mean = static_cast<double>(integral_mean);
        if (!std::isfinite(node.mean)) {
            throw std::runtime_error("posterior integral mean is not finite");
        }
        const double roundoff =
            kVarianceRoundoffFactor * std::numeric_limits<double>::epsilon() *
            (std::abs(node.prior_variance) + std::abs(node.explained_variance) +
             std::abs(node.mean_shift_variance));
        // A negative basis shift is only roundoff. Letting it cancel
        // prior - explained produces a small non-negative variance.
        if (!std::isfinite(node.mean_shift_variance) ||
            !(node.mean_shift_variance >= -roundoff)) {
            throw std::runtime_error(
                "posterior integral variance is materially negative");
        }
        if (node.mean_shift_variance < 0.0) {
            node.mean_shift_variance = 0.0;
        }
        node.raw_variance = node.prior_variance - node.explained_variance +
                            node.mean_shift_variance;
        // NaN compares false against the old `< -roundoff` test, and
        // std::max(0, NaN) is 0, which reports a false certain integral.
        if (!std::isfinite(node.raw_variance) ||
            !(node.raw_variance >= -roundoff)) {
            throw std::runtime_error(
                "posterior integral variance is materially negative");
        }
        node.raw_variance = std::max(0.0, node.raw_variance);
        node.aleatoric_variance =
            (node.weights.array().square() * posterior.noise_scale *
             (noises.array() + posterior.extra_noise_variance))
                .sum();
        if (!std::isfinite(node.aleatoric_variance) ||
            node.aleatoric_variance < 0.0) {
            throw std::runtime_error(
                "posterior integral variance is materially negative");
        }
        const double posterior_variance_scale =
            posterior.student_t ? posterior.tp_scale
                                : posterior.loo_scale * posterior.loo_scale;
        if (!(posterior_variance_scale >= 0.0) ||
            !std::isfinite(posterior_variance_scale)) {
            throw std::runtime_error(
                "posterior integral variance is materially negative");
        }
        node.variance = posterior_variance_scale * node.raw_variance;
        if (!std::isfinite(node.variance)) {
            throw std::runtime_error(
                "posterior integral variance is materially negative");
        }
        node.aleatoric_variance =
            std::min(node.aleatoric_variance, node.variance);
        node.epistemic_variance = node.variance - node.aleatoric_variance;
        if (!std::isfinite(node.epistemic_variance) ||
            node.epistemic_variance < 0.0) {
            throw std::runtime_error(
                "posterior integral variance is materially negative");
        }
    }

    [[nodiscard]] NodeIntegral nodeIntegral(const Posterior& posterior,
                                            const Eigen::VectorXd& lower,
                                            const Eigen::VectorXd& upper) const
    {
        NodeIntegral result;
        const Eigen::MatrixXd& design = posteriorLocations(posterior);
        result.kernel_mean = nodeKernelMean(posterior, lower, upper, design);
        result.prior_variance = nodeDoubleIntegral(posterior, lower, upper);
        const double volume = product(upper - lower);
        completeNode(posterior, basisMoment(volume, 0.5 * (lower + upper)),
                     result);
        return result;
    }

    [[nodiscard]] BayesianQuadratureIntegralReport integrateReport(
        const Eigen::VectorXd& lower, const Eigen::VectorXd& upper) const
    {
        requireTrained();
        requireBox(lower, upper, config_.dimension);
        std::vector<NodeIntegral> nodes;
        nodes.reserve(posteriors_.size());
        BayesianQuadratureIntegralReport report;
        report.loo_predictive_scale = 0.0;
        for (const Posterior& posterior: posteriors_) {
            nodes.push_back(nodeIntegral(posterior, lower, upper));
            const NodeIntegral& node = nodes.back();
            report.mean += posterior.weight * node.mean;
            report.prior_integral_variance +=
                posterior.weight * node.prior_variance;
            report.explained_variance +=
                posterior.weight * node.explained_variance;
            report.mean_shift_variance +=
                posterior.weight * node.mean_shift_variance;
            report.aleatoric_variance +=
                posterior.weight * node.aleatoric_variance;
            report.gp_variance += posterior.weight * node.epistemic_variance;
            report.epistemic_variance +=
                posterior.weight * node.epistemic_variance;
            report.loo_calibration_scale +=
                posterior.weight * (posterior.loo_scale - 1.0);
            report.loo_predictive_scale += posterior.weight * posterior.loo_rms;
            const double roundoff =
                kVarianceRoundoffFactor *
                std::numeric_limits<double>::epsilon() *
                (node.prior_variance + node.explained_variance +
                 std::abs(node.mean_shift_variance));
            report.numerical_abs_tolerance =
                std::max(report.numerical_abs_tolerance, roundoff);
            report.tp_variance_scale +=
                posterior.weight * (posterior.tp_scale - 1.0);
            report.condition_number +=
                posterior.weight * posterior.condition_number;
            report.effective_nugget += posterior.weight * posterior.nugget;
        }
        for (std::size_t index = 0; index < nodes.size(); ++index) {
            const double delta = nodes[index].mean - report.mean;
            report.hyperparameter_variance +=
                posteriors_[index].weight * delta * delta;
        }
        report.variance = report.aleatoric_variance +
                          report.epistemic_variance +
                          report.hyperparameter_variance;
        report.observation_noise_variance = report.aleatoric_variance;
        report.variance_model = report.observation_noise_variance +
                                report.gp_variance +
                                report.hyperparameter_variance;
        report.measure_mass = product(upper - lower);
        report.quadrature_models = static_cast<int>(posteriors_.size());
        if ((config_.kernel == Kernel::Matern32Isotropic ||
             config_.kernel == Kernel::Matern52Isotropic) &&
            config_.dimension > 1) {
            const MaternMixture& rule =
                config_.kernel == Kernel::Matern32Isotropic ? matern32Mixture()
                                                            : matern52Mixture();
            const double moment_bound =
                rule.kernel_abs_error * report.measure_mass *
                report.measure_mass * std::max(1.0, signal_variance_);
            report.numerical_abs_tolerance =
                std::max(report.numerical_abs_tolerance, moment_bound);
        }
        if (!std::isfinite(report.variance) ||
            !(report.variance >= -report.numerical_abs_tolerance)) {
            throw std::runtime_error(
                "posterior integral variance is materially negative");
        }
        report.std_dev = std::sqrt(std::max(0.0, report.variance));
        return report;
    }

    [[nodiscard]] BayesianQuadratureIntegralReport integrateReport(
        const BayesianQuadratureMeasure& measure) const
    {
        if (measure.kind == BayesianQuadratureMeasureKind::LebesgueBox) {
            return integrateReport(measure.lower, measure.upper);
        }
        if (measure.kind == BayesianQuadratureMeasureKind::UniformBox) {
            BayesianQuadratureIntegralReport report =
                integrateReport(measure.lower, measure.upper);
            const double volume = report.measure_mass;
            if (!(volume > 0.0) || !std::isfinite(volume)) {
                throw std::invalid_argument("uniform box has no volume");
            }
            const double scale = 1.0 / volume;
            const double variance_scale = scale * scale;
            report.mean *= scale;
            report.variance *= variance_scale;
            report.prior_integral_variance *= variance_scale;
            report.explained_variance *= variance_scale;
            report.mean_shift_variance *= variance_scale;
            report.aleatoric_variance *= variance_scale;
            report.epistemic_variance *= variance_scale;
            report.hyperparameter_variance *= variance_scale;
            report.gp_variance *= variance_scale;
            report.observation_noise_variance *= variance_scale;
            report.numerical_abs_tolerance *= variance_scale;
            report.variance_model *= variance_scale;
            if (!std::isfinite(report.variance) ||
                !(report.variance >= -report.numerical_abs_tolerance)) {
                throw std::runtime_error(
                    "posterior integral variance is materially negative");
            }
            report.std_dev = std::sqrt(std::max(0.0, report.variance));
            report.measure_mass = 1.0;
            return report;
        }
        requireTrained();
        if (measure.mean.size() != config_.dimension ||
            measure.covariance.rows() != config_.dimension ||
            measure.covariance.cols() != config_.dimension ||
            !measure.mean.allFinite() || !measure.covariance.allFinite()) {
            throw std::invalid_argument("Gaussian measure is invalid");
        }
        requireSymmetricCovariance(measure.covariance);
        Eigen::LLT<Eigen::MatrixXd> covariance_factor(measure.covariance);
        if (covariance_factor.info() != Eigen::Success) {
            throw std::invalid_argument(
                "Gaussian measure covariance is not SPD");
        }
        const bool diagonal = covarianceIsDiagonal(measure.covariance);
        const bool product = config_.kernel == Kernel::Matern32Product ||
                             config_.kernel == Kernel::Matern52Product;
        const bool matern32 = config_.kernel == Kernel::Matern32Isotropic ||
                              config_.kernel == Kernel::Matern32Product;
        const bool matern = matern32 ||
                            config_.kernel == Kernel::Matern52Isotropic ||
                            config_.kernel == Kernel::Matern52Product;
        const MaternMixture* rule =
            !matern ? nullptr
                    : (matern32 ? &matern32Mixture() : &matern52Mixture());
        std::vector<NodeIntegral> nodes;
        nodes.reserve(posteriors_.size());
        BayesianQuadratureIntegralReport report;
        report.loo_predictive_scale = 0.0;
        report.measure_mass = 1.0;
        for (const Posterior& posterior: posteriors_) {
            const Eigen::MatrixXd& design = posteriorLocations(posterior);
            NodeIntegral node;
            node.kernel_mean.resize(design.rows());
            if (diagonal && (!matern || product)) {
                long double prior = posterior.signal_variance;
                for (int dim = 0; dim < config_.dimension; ++dim) {
                    const double variance = measure.covariance(dim, dim);
                    if (rule == nullptr) {
                        prior *= squaredExponentialGaussianDouble1D(
                            variance, posterior.lengthscales[dim]);
                    } else {
                        long double axis = 0.0L;
                        for (Eigen::Index sample = 0;
                             sample < rule->nodes.size(); ++sample) {
                            if (rule->weights[sample] == 0.0) continue;
                            axis += rule->weights[sample] *
                                    squaredExponentialGaussianDouble1D(
                                        variance,
                                        posterior.lengthscales[dim] *
                                            mixtureScale(rule->nodes[sample],
                                                         rule->nu));
                        }
                        prior *= static_cast<double>(axis);
                    }
                }
                node.prior_variance = static_cast<double>(prior);
                for (Eigen::Index row = 0; row < design.rows(); ++row) {
                    long double value = posterior.signal_variance;
                    for (int dim = 0; dim < config_.dimension; ++dim) {
                        const double variance = measure.covariance(dim, dim);
                        if (rule == nullptr) {
                            value *= squaredExponentialGaussian1D(
                                design(row, dim), measure.mean[dim], variance,
                                posterior.lengthscales[dim]);
                        } else {
                            long double axis = 0.0L;
                            for (Eigen::Index sample = 0;
                                 sample < rule->nodes.size(); ++sample) {
                                if (rule->weights[sample] == 0.0) continue;
                                axis +=
                                    rule->weights[sample] *
                                    squaredExponentialGaussian1D(
                                        design(row, dim), measure.mean[dim],
                                        variance,
                                        posterior.lengthscales[dim] *
                                            mixtureScale(rule->nodes[sample],
                                                         rule->nu));
                            }
                            value *= static_cast<double>(axis);
                        }
                    }
                    node.kernel_mean[row] = static_cast<double>(value);
                }
            } else if (product) {
                node.prior_variance =
                    posterior.signal_variance *
                    maternProductGaussianDouble(*rule, measure.covariance,
                                                posterior.lengthscales);
                node.kernel_mean =
                    posterior.signal_variance *
                    maternProductGaussianMeans(*rule, design, measure.mean,
                                               measure.covariance,
                                               posterior.lengthscales);
            } else if (rule == nullptr) {
                node.prior_variance =
                    posterior.signal_variance *
                    squaredExponentialGaussianDouble(measure.covariance,
                                                     posterior.lengthscales);
                for (Eigen::Index row = 0; row < design.rows(); ++row) {
                    node.kernel_mean[row] =
                        posterior.signal_variance *
                        squaredExponentialGaussianMean(
                            design.row(row), measure.mean, measure.covariance,
                            posterior.lengthscales);
                }
            } else {
                long double prior = 0.0L;
                for (Eigen::Index sample = 0; sample < rule->nodes.size();
                     ++sample) {
                    if (rule->weights[sample] == 0.0) continue;
                    const Eigen::VectorXd scaled =
                        posterior.lengthscales *
                        mixtureScale(rule->nodes[sample], rule->nu);
                    prior += rule->weights[sample] *
                             squaredExponentialGaussianDouble(
                                 measure.covariance, scaled);
                }
                node.prior_variance =
                    posterior.signal_variance * static_cast<double>(prior);
                for (Eigen::Index row = 0; row < design.rows(); ++row) {
                    long double value = 0.0L;
                    for (Eigen::Index sample = 0; sample < rule->nodes.size();
                         ++sample) {
                        if (rule->weights[sample] == 0.0) continue;
                        const Eigen::VectorXd scaled =
                            posterior.lengthscales *
                            mixtureScale(rule->nodes[sample], rule->nu);
                        value += rule->weights[sample] *
                                 squaredExponentialGaussianMean(
                                     design.row(row), measure.mean,
                                     measure.covariance, scaled);
                    }
                    node.kernel_mean[row] =
                        posterior.signal_variance * static_cast<double>(value);
                }
            }
            completeNode(posterior, basisMoment(1.0, measure.mean), node);
            nodes.push_back(node);
            report.mean += posterior.weight * node.mean;
            report.prior_integral_variance +=
                posterior.weight * node.prior_variance;
            report.explained_variance +=
                posterior.weight * node.explained_variance;
            report.mean_shift_variance +=
                posterior.weight * node.mean_shift_variance;
            report.aleatoric_variance +=
                posterior.weight * node.aleatoric_variance;
            report.gp_variance += posterior.weight * node.epistemic_variance;
            report.epistemic_variance +=
                posterior.weight * node.epistemic_variance;
            report.loo_calibration_scale +=
                posterior.weight * (posterior.loo_scale - 1.0);
            report.loo_predictive_scale += posterior.weight * posterior.loo_rms;
            const double roundoff =
                kVarianceRoundoffFactor *
                std::numeric_limits<double>::epsilon() *
                (node.prior_variance + node.explained_variance +
                 std::abs(node.mean_shift_variance));
            report.numerical_abs_tolerance =
                std::max(report.numerical_abs_tolerance, roundoff);
            report.tp_variance_scale +=
                posterior.weight * (posterior.tp_scale - 1.0);
            report.condition_number +=
                posterior.weight * posterior.condition_number;
            report.effective_nugget += posterior.weight * posterior.nugget;
        }
        for (std::size_t index = 0; index < nodes.size(); ++index) {
            const double delta = nodes[index].mean - report.mean;
            report.hyperparameter_variance +=
                posteriors_[index].weight * delta * delta;
        }
        report.variance = report.aleatoric_variance +
                          report.epistemic_variance +
                          report.hyperparameter_variance;
        report.observation_noise_variance = report.aleatoric_variance;
        report.variance_model = report.observation_noise_variance +
                                report.gp_variance +
                                report.hyperparameter_variance;
        report.quadrature_models = static_cast<int>(posteriors_.size());
        if (rule != nullptr) {
            const double axes =
                product ? static_cast<double>(config_.dimension) : 1.0;
            const double moment_bound =
                axes * rule->kernel_abs_error * report.measure_mass *
                report.measure_mass * std::max(1.0, signal_variance_);
            report.numerical_abs_tolerance =
                std::max(report.numerical_abs_tolerance, moment_bound);
        }
        if (!std::isfinite(report.variance) ||
            !(report.variance >= -report.numerical_abs_tolerance)) {
            throw std::runtime_error(
                "posterior integral variance is materially negative");
        }
        report.std_dev = std::sqrt(std::max(0.0, report.variance));
        return report;
    }

    [[nodiscard]] BayesianQuadratureCumulative integrateCumulative(
        const Eigen::VectorXd& lower, const Eigen::MatrixXd& uppers) const
    {
        requireTrained();
        if (lower.size() != config_.dimension || !lower.allFinite() ||
            uppers.cols() != config_.dimension || uppers.rows() <= 0 ||
            !uppers.allFinite()) {
            throw std::invalid_argument(
                "cumulative integration extents are invalid");
        }
        for (Eigen::Index row = 0; row < uppers.rows(); ++row) {
            requireBox(lower, Eigen::VectorXd(uppers.row(row)),
                       config_.dimension);
        }
        BayesianQuadratureCumulative result;
        result.mean = Eigen::VectorXd::Zero(uppers.rows());
        result.covariance = Eigen::MatrixXd::Zero(uppers.rows(), uppers.rows());
        std::vector<Eigen::VectorXd> node_means;
        node_means.reserve(posteriors_.size());
        for (const Posterior& posterior: posteriors_) {
            std::vector<NodeIntegral> integrals;
            integrals.reserve(static_cast<std::size_t>(uppers.rows()));
            Eigen::VectorXd means(uppers.rows());
            for (Eigen::Index row = 0; row < uppers.rows(); ++row) {
                integrals.push_back(nodeIntegral(
                    posterior, lower, Eigen::VectorXd(uppers.row(row))));
                means[row] = integrals.back().mean;
            }
            result.mean += posterior.weight * means;
            Eigen::MatrixXd covariance(uppers.rows(), uppers.rows());
            for (Eigen::Index column = 0; column < uppers.rows(); ++column) {
                for (Eigen::Index row = column; row < uppers.rows(); ++row) {
                    const double prior = nodeCrossDouble(
                        posterior, lower, Eigen::VectorXd(uppers.row(row)),
                        Eigen::VectorXd(uppers.row(column)));
                    double value =
                        prior - integrals[row].kernel_mean.dot(
                                    integrals[column].precision_kernel_mean);
                    value += basisCorrection(posterior,
                                             integrals[row].moment_residual,
                                             integrals[column].moment_residual);
                    const double calibration =
                        posterior.student_t
                            ? posterior.tp_scale
                            : posterior.loo_scale * posterior.loo_scale;
                    value *= calibration;
                    covariance(row, column) = value;
                    covariance(column, row) = covariance(row, column);
                }
            }
            for (Eigen::Index row = 0; row < uppers.rows(); ++row) {
                covariance(row, row) = integrals[row].variance;
            }
            result.covariance += posterior.weight * covariance;
            node_means.push_back(std::move(means));
        }
        for (std::size_t node = 0; node < posteriors_.size(); ++node) {
            const Eigen::VectorXd delta = node_means[node] - result.mean;
            result.covariance.noalias() +=
                posteriors_[node].weight * (delta * delta.transpose());
        }
        result.covariance =
            0.5 * (result.covariance + result.covariance.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(
            result.covariance);
        if (eigensolver.info() != Eigen::Success) {
            throw std::runtime_error(
                "cumulative covariance eigensolver failed");
        }
        const double minimum = eigensolver.eigenvalues().minCoeff();
        const double scale =
            std::max(1.0, result.covariance.diagonal().maxCoeff());
        const double tolerance = kVarianceRoundoffFactor *
                                 std::numeric_limits<double>::epsilon() * scale;
        if (!eigensolver.eigenvalues().allFinite() || !std::isfinite(minimum) ||
            !(minimum >= -tolerance)) {
            throw std::runtime_error(
                "posterior integral variance is materially negative");
        } else if (minimum < 0.0) {
            result.covariance.diagonal().array() += -minimum;
        }
        return result;
    }

    [[nodiscard]] Eigen::MatrixXd sampleCumulative(
        const Eigen::VectorXd& lower, const Eigen::MatrixXd& uppers, int draws,
        std::uint64_t seed) const
    {
        if (draws <= 0) {
            throw std::invalid_argument("sample draw count must be positive");
        }
        const BayesianQuadratureCumulative cumulative =
            integrateCumulative(lower, uppers);
        if (cumulative.covariance.cwiseAbs().maxCoeff() == 0.0) {
            return cumulative.mean.transpose().replicate(draws, 1);
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(
            cumulative.covariance);
        if (eigensolver.info() != Eigen::Success) {
            throw std::runtime_error(
                "cumulative covariance eigensolver failed while sampling");
        }
        const Eigen::VectorXd eigenvalues =
            eigensolver.eigenvalues().cwiseMax(0.0).cwiseSqrt();
        const Eigen::MatrixXd factor =
            eigensolver.eigenvectors() * eigenvalues.asDiagonal();
        SplitMix64 generator(seed);
        Eigen::MatrixXd samples(draws, uppers.rows());
        Eigen::VectorXd normal(uppers.rows());
        for (int draw = 0; draw < draws; ++draw) {
            fillStandardNormal(generator, normal);
            samples.row(draw) = (cumulative.mean + factor * normal).transpose();
        }
        return samples;
    }

    [[nodiscard]] Eigen::VectorXd interpolatedNoise(
        const Eigen::MatrixXd& candidates) const
    {
        Eigen::VectorXd result = Eigen::VectorXd::Zero(candidates.rows());
        std::vector<Eigen::Index> positive;
        for (Eigen::Index i = 0; i < noise_.size(); ++i) {
            if (noise_[i] > 0.0) positive.push_back(i);
        }
        if (positive.empty()) return result;
        if (config_.dimension == 1) {
            std::stable_sort(positive.begin(), positive.end(),
                             [&](Eigen::Index left, Eigen::Index right) {
                                 return points_(left, 0) < points_(right, 0);
                             });
            for (Eigen::Index candidate = 0; candidate < candidates.rows();
                 ++candidate) {
                Eigen::Index left = positive.front();
                Eigen::Index right = positive.back();
                for (const Eigen::Index index: positive) {
                    if (points_(index, 0) <= candidates(candidate, 0)) {
                        left = index;
                    }
                    if (points_(index, 0) >= candidates(candidate, 0)) {
                        right = index;
                        break;
                    }
                }
                if (left == right) {
                    result[candidate] = noise_[left];
                } else {
                    const double fraction =
                        (candidates(candidate, 0) - points_(left, 0)) /
                        (points_(right, 0) - points_(left, 0));
                    result[candidate] =
                        std::exp((1.0 - fraction) * std::log(noise_[left]) +
                                 fraction * std::log(noise_[right]));
                }
            }
            return result;
        }
        for (Eigen::Index candidate = 0; candidate < candidates.rows();
             ++candidate) {
            long double weighted_log = 0.0L;
            long double total = 0.0L;
            for (const Eigen::Index index: positive) {
                const double squared =
                    (candidates.row(candidate) - points_.row(index))
                        .squaredNorm();
                if (squared == 0.0) {
                    weighted_log = std::log(noise_[index]);
                    total = 1.0L;
                    break;
                }
                const double weight = 1.0 / squared;
                weighted_log += weight * std::log(noise_[index]);
                total += weight;
            }
            result[candidate] =
                std::exp(static_cast<double>(weighted_log / total));
        }
        return result;
    }

    [[nodiscard]] Eigen::VectorXd candidateVarianceReduction(
        const Eigen::VectorXd& lower, const Eigen::VectorXd& upper,
        const Eigen::MatrixXd& candidates,
        const Eigen::VectorXd* candidate_noise) const
    {
        requireTrained();
        requireBox(lower, upper, config_.dimension);
        if (candidates.rows() <= 0 || candidates.cols() != config_.dimension ||
            !candidates.allFinite()) {
            throw std::invalid_argument("candidate points are invalid");
        }
        Eigen::VectorXd noise =
            candidate_noise != nullptr
                ? *candidate_noise
                : (config_.interpolate_candidate_noise
                       ? interpolatedNoise(candidates)
                       : Eigen::VectorXd::Zero(candidates.rows()));
        if (noise.size() != candidates.rows() || !noise.allFinite() ||
            (noise.array() < 0.0).any()) {
            throw std::invalid_argument("candidate noise is invalid");
        }
        Eigen::VectorXd reductions = Eigen::VectorXd::Zero(candidates.rows());
        for (const Posterior& posterior: posteriors_) {
            const Eigen::MatrixXd& design = posteriorLocations(posterior);
            const NodeIntegral integral = nodeIntegral(posterior, lower, upper);
            for (Eigen::Index candidate = 0; candidate < candidates.rows();
                 ++candidate) {
                Eigen::VectorXd cross(design.rows());
                for (Eigen::Index row = 0; row < design.rows(); ++row) {
                    cross[row] = covariance(posterior, design.row(row),
                                            candidates.row(candidate));
                }
                const Eigen::VectorXd precision_cross = gpr::linalg::back_solve(
                    posterior.factor,
                    gpr::linalg::forward_solve(posterior.factor, cross));
                const Eigen::MatrixXd point = candidates.row(candidate);
                const double candidate_mean =
                    nodeKernelMean(posterior, lower, upper, point)[0];
                const double calibration =
                    posterior.student_t
                        ? posterior.tp_scale
                        : posterior.loo_scale * posterior.loo_scale;
                if (!(calibration >= 0.0) || !std::isfinite(calibration)) {
                    throw std::runtime_error(
                        "posterior integral variance is materially negative");
                }
                double covariance_integral =
                    candidate_mean - integral.kernel_mean.dot(precision_cross);
                double predictive =
                    posterior.signal_variance - cross.dot(precision_cross);
                const Eigen::VectorXd candidate_residual = basisResidual(
                    posterior, basisValues(candidates.row(candidate)), cross);
                covariance_integral += basisCorrection(
                    posterior, integral.moment_residual, candidate_residual);
                predictive += basisCorrection(posterior, candidate_residual,
                                              candidate_residual);
                const double observation_noise =
                    posterior.noise_scale *
                        (noise[candidate] + posterior.extra_noise_variance) +
                    posterior.signal_variance * config_.jitter_sigma2;
                if (!std::isfinite(covariance_integral) ||
                    !std::isfinite(predictive) ||
                    !std::isfinite(observation_noise)) {
                    throw std::runtime_error(
                        "posterior integral variance is materially negative");
                }
                covariance_integral *= calibration;
                predictive = calibration * predictive + observation_noise;
                const double threshold =
                    kVarianceRoundoffFactor *
                    std::numeric_limits<double>::epsilon() *
                    posterior.signal_variance;
                if (predictive > threshold && std::isfinite(predictive)) {
                    const double gain =
                        covariance_integral * covariance_integral / predictive;
                    if (!std::isfinite(gain)) {
                        throw std::runtime_error(
                            "posterior integral variance is materially "
                            "negative");
                    }
                    reductions[candidate] +=
                        posterior.weight *
                        std::min(integral.variance, std::max(0.0, gain));
                }
            }
        }
        if (!reductions.allFinite()) {
            throw std::runtime_error(
                "posterior integral variance is materially negative");
        }
        return reductions.cwiseMax(0.0);
    }

    [[nodiscard]] BayesianQuadratureSelection selectBatchCandidates(
        const Eigen::VectorXd& lower, const Eigen::VectorXd& upper,
        const Eigen::MatrixXd& candidates,
        const Eigen::VectorXd* candidate_noise, int batch_size) const
    {
        requireTrained();
        requireBox(lower, upper, config_.dimension);
        if (candidates.rows() <= 0 || candidates.cols() != config_.dimension ||
            !candidates.allFinite() || batch_size <= 0 ||
            batch_size > candidates.rows()) {
            throw std::invalid_argument("BQ batch candidates are invalid");
        }
        Eigen::VectorXd noise =
            candidate_noise != nullptr
                ? *candidate_noise
                : (config_.interpolate_candidate_noise
                       ? interpolatedNoise(candidates)
                       : Eigen::VectorXd::Zero(candidates.rows()));
        if (noise.size() != candidates.rows() || !noise.allFinite() ||
            (noise.array() < 0.0).any()) {
            throw std::invalid_argument("candidate noise is invalid");
        }

        struct ConditionalNode {
            Eigen::MatrixXd covariance;
            Eigen::VectorXd integral_covariance;
            double integral_variance = 0.0;
        };
        std::vector<ConditionalNode> nodes;
        nodes.reserve(posteriors_.size());
        for (const Posterior& posterior: posteriors_) {
            const Eigen::MatrixXd& design = posteriorLocations(posterior);
            const NodeIntegral integral = nodeIntegral(posterior, lower, upper);
            const int candidate_count = static_cast<int>(candidates.rows());
            Eigen::MatrixXd training_cross(design.rows(), candidate_count);
            for (Eigen::Index row = 0; row < design.rows(); ++row) {
                for (int candidate = 0; candidate < candidate_count;
                     ++candidate) {
                    training_cross(row, candidate) = covariance(
                        posterior, design.row(row), candidates.row(candidate));
                }
            }
            Eigen::MatrixXd precision_cross(training_cross.rows(),
                                            training_cross.cols());
            for (int candidate = 0; candidate < candidate_count; ++candidate) {
                precision_cross.col(candidate) = gpr::linalg::back_solve(
                    posterior.factor,
                    gpr::linalg::forward_solve(posterior.factor,
                                               training_cross.col(candidate)));
            }
            ConditionalNode node;
            node.covariance.resize(candidate_count, candidate_count);
            std::vector<Eigen::VectorXd> candidate_residuals;
            candidate_residuals.reserve(
                static_cast<std::size_t>(candidate_count));
            for (int candidate = 0; candidate < candidate_count; ++candidate) {
                candidate_residuals.push_back(basisResidual(
                    posterior, basisValues(candidates.row(candidate)),
                    training_cross.col(candidate)));
            }
            const double calibration =
                posterior.student_t ? posterior.tp_scale
                                    : posterior.loo_scale * posterior.loo_scale;
            if (!(calibration >= 0.0) || !std::isfinite(calibration)) {
                throw std::runtime_error(
                    "posterior integral variance is materially negative");
            }
            for (int left = 0; left < candidate_count; ++left) {
                for (int right = 0; right <= left; ++right) {
                    double value = covariance(posterior, candidates.row(left),
                                              candidates.row(right)) -
                                   training_cross.col(left).dot(
                                       precision_cross.col(right));
                    value += basisCorrection(
                        posterior,
                        candidate_residuals[static_cast<std::size_t>(left)],
                        candidate_residuals[static_cast<std::size_t>(right)]);
                    value *= calibration;
                    node.covariance(left, right) = value;
                    node.covariance(right, left) = value;
                }
                node.covariance(left, left) +=
                    posterior.noise_scale *
                        (noise[left] + posterior.extra_noise_variance) +
                    posterior.signal_variance * config_.jitter_sigma2;
            }
            const Eigen::VectorXd candidate_mean =
                nodeKernelMean(posterior, lower, upper, candidates);
            node.integral_covariance =
                calibration *
                (candidate_mean -
                 training_cross.transpose() * integral.precision_kernel_mean);
            for (int candidate = 0; candidate < candidate_count; ++candidate) {
                node.integral_covariance[candidate] +=
                    calibration *
                    basisCorrection(
                        posterior, integral.moment_residual,
                        candidate_residuals[static_cast<std::size_t>(
                            candidate)]);
            }
            node.integral_variance = integral.variance;
            if (!node.covariance.allFinite() ||
                !node.integral_covariance.allFinite() ||
                !std::isfinite(node.integral_variance)) {
                throw std::runtime_error("BQ batch selection failed");
            }
            nodes.push_back(std::move(node));
        }

        BayesianQuadratureSelection selection;
        selection.reductions.resize(batch_size);
        std::vector<bool> selected(static_cast<std::size_t>(candidates.rows()),
                                   false);
        for (int step = 0; step < batch_size; ++step) {
            int best = -1;
            double best_reduction = -1.0;
            for (int candidate = 0; candidate < candidates.rows();
                 ++candidate) {
                if (selected[static_cast<std::size_t>(candidate)]) continue;
                double reduction = 0.0;
                for (std::size_t node_index = 0; node_index < nodes.size();
                     ++node_index) {
                    const ConditionalNode& node = nodes[node_index];
                    const double variance =
                        node.covariance(candidate, candidate);
                    if (!std::isfinite(variance) ||
                        !std::isfinite(node.integral_covariance[candidate])) {
                        throw std::runtime_error("BQ batch selection failed");
                    }
                    if (variance > 0.0) {
                        const double cross =
                            node.integral_covariance[candidate];
                        const double gain = cross * cross / variance;
                        if (!std::isfinite(gain)) {
                            throw std::runtime_error(
                                "BQ batch selection failed");
                        }
                        reduction += posteriors_[node_index].weight *
                                     std::min(node.integral_variance,
                                              std::max(0.0, gain));
                    }
                }
                if (!std::isfinite(reduction)) {
                    throw std::runtime_error("BQ batch selection failed");
                }
                if (reduction > best_reduction) {
                    best_reduction = reduction;
                    best = candidate;
                }
            }
            if (best < 0 || !std::isfinite(best_reduction)) {
                throw std::runtime_error("BQ batch selection failed");
            }
            selected[static_cast<std::size_t>(best)] = true;
            selection.indices.push_back(best);
            selection.reductions[step] = std::max(0.0, best_reduction);
            for (ConditionalNode& node: nodes) {
                const double pivot = node.covariance(best, best);
                if (!std::isfinite(pivot) ||
                    !std::isfinite(node.integral_covariance[best])) {
                    throw std::runtime_error("BQ batch selection failed");
                }
                if (!(pivot > 0.0)) continue;
                const Eigen::VectorXd column = node.covariance.col(best);
                const double integral_pivot =
                    node.integral_covariance[best] / pivot;
                node.integral_variance = std::max(
                    0.0, node.integral_variance -
                             node.integral_covariance[best] * integral_pivot);
                node.integral_covariance -= column * integral_pivot;
                node.covariance.noalias() -=
                    column * column.transpose() / pivot;
                node.covariance =
                    0.5 * (node.covariance + node.covariance.transpose());
            }
        }
        return selection;
    }

    [[nodiscard]] BayesianQuadratureCalibration calibrateLoo(
        double nominal_probability) const
    {
        requireTrained();
        if (!(nominal_probability > 0.0 && nominal_probability < 1.0) ||
            !std::isfinite(nominal_probability)) {
            throw std::invalid_argument(
                "nominal probability must lie between zero and one");
        }
        for (const Posterior& posterior: posteriors_) {
            if (!posterior.loo_defined) {
                throw std::invalid_argument(
                    "leave-one-out calibration needs more observations than "
                    "basis functions");
            }
        }
        BayesianQuadratureCalibration report;
        report.nominal_probability = nominal_probability;
        report.z_scores.resize(static_cast<std::size_t>(points_.rows()));
        const double quantile = centralNormalQuantile(nominal_probability);
        long double sum = 0.0L;
        long double sum_squared = 0.0L;
        long double log_density = 0.0L;
        int covered = 0;
        for (Eigen::Index observation = 0; observation < points_.rows();
             ++observation) {
            bool merged_cluster = false;
            for (const Posterior& posterior: posteriors_) {
                if (posterior.original_to_merged.empty()) continue;
                if (static_cast<std::size_t>(observation) >=
                    posterior.original_to_merged.size()) {
                    throw std::runtime_error(
                        "leave-one-out precision is not positive");
                }
                const Eigen::Index slot =
                    posterior.original_to_merged[static_cast<std::size_t>(
                        observation)];
                int slot_count = 0;
                for (const Eigen::Index index: posterior.original_to_merged) {
                    if (index == slot && ++slot_count > 1) {
                        merged_cluster = true;
                        break;
                    }
                }
                if (merged_cluster) break;
            }
            long double mean = 0.0L;
            double variance = std::numeric_limits<double>::min();
            long double predictive_density = 0.0L;
            // The stored row is every reading at this site. A refit drops
            // one reading, merges what remains, and keeps extra noise and
            // jitter on that covariance. Student-t modes redo the conjugate
            // scale on the reduced sample.
            if (merged_cluster) {
                const Eigen::Index count = points_.rows();
                Eigen::MatrixXd rest_points(count - 1, points_.cols());
                Eigen::VectorXd rest_values(count - 1);
                Eigen::VectorXd rest_noise(count - 1);
                Eigen::Index target = 0;
                for (Eigen::Index row = 0; row < count; ++row) {
                    if (row == observation) continue;
                    rest_points.row(target) = points_.row(row);
                    rest_values[target] = values_[row];
                    rest_noise[target] = noise_[row];
                    ++target;
                }
                Impl reduced_impl(config_);
                reduced_impl.has_bounds_ = has_bounds_;
                reduced_impl.bound_lower_ = bound_lower_;
                reduced_impl.bound_upper_ = bound_upper_;
                reduced_impl.fixed_lengthscales_ = fixed_lengthscales_;
                HyperMode refit_mode = config_.hyper_mode;
                if (fixed_posterior_override_) {
                    refit_mode = HyperMode::Fixed;
                    reduced_impl.config_.lengthscale = current_lengthscales_[0];
                    reduced_impl.config_.magn_sigma2 = signal_variance_;
                    reduced_impl.fixed_lengthscales_ =
                        expandedLengthscales(current_lengthscales_);
                } else if (config_.optimize_extra_sigma2) {
                    reduced_impl.config_.extra_sigma2 =
                        configured_extra_sigma2_;
                }
                const std::vector<Posterior> reduced =
                    reduced_impl.buildPosteriors(rest_points, rest_values,
                                                 rest_noise, refit_mode);
                std::vector<double> reduced_means;
                std::vector<double> reduced_variances;
                std::vector<double> reduced_weights;
                reduced_means.reserve(reduced.size());
                reduced_variances.reserve(reduced.size());
                reduced_weights.reserve(reduced.size());
                const Eigen::VectorXd phi =
                    basisValues(points_.row(observation).transpose());
                for (const Posterior& node: reduced) {
                    if (!(node.weight > 0.0)) continue;
                    const Eigen::MatrixXd& design = node.locations.rows() > 0
                                                        ? node.locations
                                                        : rest_points;
                    Eigen::VectorXd cross(design.rows());
                    for (Eigen::Index row = 0; row < design.rows(); ++row) {
                        cross[row] =
                            node.signal_variance *
                            unitCovariance(config_.kernel, node.lengthscales,
                                           design.row(row),
                                           points_.row(observation));
                    }
                    const Eigen::VectorXd precision_cross =
                        gpr::linalg::back_solve(
                            node.factor,
                            gpr::linalg::forward_solve(node.factor, cross));
                    double node_mean = cross.dot(node.alpha);
                    double node_latent =
                        node.signal_variance - cross.dot(precision_cross);
                    if (node.basis_count > 0) {
                        node_mean += phi.dot(node.basis_coefficients);
                        const Eigen::VectorXd left =
                            basisResidual(node, phi, cross);
                        node_latent += basisCorrection(node, left, left);
                    }
                    if (!std::isfinite(node_latent) ||
                        !std::isfinite(node_mean) || !(node.tp_scale >= 0.0) ||
                        !std::isfinite(node.tp_scale)) {
                        throw std::runtime_error(
                            "leave-one-out precision is not positive");
                    }
                    node_latent = node.tp_scale * std::max(0.0, node_latent);
                    const double node_variance = node_latent +
                                                 noise_[observation] +
                                                 node.extra_noise_variance;
                    if (!(node_variance > 0.0) ||
                        !std::isfinite(node_variance)) {
                        throw std::runtime_error(
                            "leave-one-out precision is not positive");
                    }
                    const double residual = values_[observation] - node_mean;
                    double node_log_density = 0.0;
                    if (node.student_t && node.tp_degrees > 2.0) {
                        const double degrees = node.tp_degrees;
                        const double scale_squared =
                            node_variance * (degrees - 2.0) / degrees;
                        const double scaled_residual =
                            residual / std::sqrt(degrees * scale_squared);
                        node_log_density =
                            std::lgamma(0.5 * (degrees + 1.0)) -
                            std::lgamma(0.5 * degrees) -
                            0.5 * std::log(degrees * std::acos(-1.0) *
                                           scale_squared) -
                            0.5 * (degrees + 1.0) *
                                std::log1p(scaled_residual * scaled_residual);
                    } else {
                        const double standardized =
                            residual / std::sqrt(node_variance);
                        node_log_density =
                            -0.5 *
                            (std::log(2.0 * std::acos(-1.0) * node_variance) +
                             standardized * standardized);
                    }
                    mean += static_cast<long double>(node.weight) * node_mean;
                    predictive_density +=
                        static_cast<long double>(node.weight) *
                        std::exp(node_log_density);
                    reduced_means.push_back(node_mean);
                    reduced_variances.push_back(node_variance);
                    reduced_weights.push_back(node.weight);
                }
                long double total_variance = 0.0L;
                for (std::size_t node = 0; node < reduced_means.size();
                     ++node) {
                    const long double delta = reduced_means[node] - mean;
                    total_variance +=
                        static_cast<long double>(reduced_weights[node]) *
                        (static_cast<long double>(reduced_variances[node]) +
                         delta * delta);
                }
                variance = std::max(std::numeric_limits<double>::min(),
                                    static_cast<double>(total_variance));
            } else {
                std::vector<double> node_means;
                std::vector<double> node_variances;
                std::vector<double> log_predictive_densities;
                std::vector<double> log_leave_one_out_weights;
                node_means.reserve(posteriors_.size());
                node_variances.reserve(posteriors_.size());
                log_predictive_densities.reserve(posteriors_.size());
                log_leave_one_out_weights.reserve(posteriors_.size());
                for (const Posterior& posterior: posteriors_) {
                    if (!posterior.original_to_merged.empty() &&
                        static_cast<std::size_t>(observation) >=
                            posterior.original_to_merged.size()) {
                        throw std::runtime_error(
                            "leave-one-out precision is not positive");
                    }
                    const Eigen::Index posterior_observation =
                        posterior.original_to_merged.empty()
                            ? observation
                            : posterior
                                  .original_to_merged[static_cast<std::size_t>(
                                      observation)];
                    const Eigen::VectorXd& targets =
                        posteriorTargets(posterior);
                    if (posterior_observation < 0 ||
                        posterior_observation >= targets.size() ||
                        posterior_observation >=
                            posterior.loo_precision.size() ||
                        posterior_observation >= posterior.alpha.size()) {
                        throw std::runtime_error(
                            "leave-one-out precision is not positive");
                    }
                    const double precision =
                        posterior.loo_precision[posterior_observation];
                    if (!(precision > 0.0) || !std::isfinite(precision)) {
                        throw std::runtime_error(
                            "leave-one-out precision is not positive");
                    }
                    const double node_mean =
                        targets[posterior_observation] -
                        posterior.alpha[posterior_observation] / precision;
                    const double residual = values_[observation] - node_mean;
                    double node_variance = 1.0 / precision;
                    double node_log_density = 0.0;
                    if (posterior.student_t) {
                        const double unit_precision =
                            posterior.signal_variance * precision;
                        const double unit_alpha =
                            posterior.signal_variance *
                            posterior.alpha[posterior_observation];
                        const double numerator =
                            posterior.tp_scale_numerator -
                            unit_alpha * unit_alpha / unit_precision;
                        const double degrees = posterior.tp_degrees - 1.0;
                        if (!(numerator > 0.0) || !(degrees > 2.0)) {
                            throw std::runtime_error(
                                "Student-t leave-one-out variance is "
                                "undefined");
                        }
                        const double scale_squared =
                            numerator / (degrees * unit_precision);
                        node_variance =
                            scale_squared * degrees / (degrees - 2.0);
                        if (!(node_variance > 0.0) ||
                            !std::isfinite(node_variance) ||
                            !std::isfinite(scale_squared)) {
                            throw std::runtime_error(
                                "Student-t leave-one-out variance is "
                                "undefined");
                        }
                        node_log_density =
                            std::lgamma(0.5 * (degrees + 1.0)) -
                            std::lgamma(0.5 * degrees) -
                            0.5 * std::log(degrees * std::acos(-1.0) *
                                           scale_squared) -
                            0.5 * (degrees + 1.0) *
                                std::log1p(residual * residual /
                                           (degrees * scale_squared));
                    } else {
                        if (!(node_variance > 0.0) ||
                            !std::isfinite(node_variance)) {
                            throw std::runtime_error(
                                "leave-one-out precision is not positive");
                        }
                        node_log_density =
                            -0.5 *
                            (std::log(2.0 * std::acos(-1.0) * node_variance) +
                             residual * residual / node_variance);
                    }
                    const double node_log_weight =
                        std::log(posterior.weight) - node_log_density;
                    node_means.push_back(node_mean);
                    node_variances.push_back(node_variance);
                    log_predictive_densities.push_back(node_log_density);
                    log_leave_one_out_weights.push_back(node_log_weight);
                }
                std::vector<double> leave_one_out_weights(
                    log_leave_one_out_weights.size(), 0.0);
                (void)gpr::safemath::softmaxWeights(
                    log_leave_one_out_weights.data(),
                    log_leave_one_out_weights.size(),
                    leave_one_out_weights.data());
                for (std::size_t node = 0; node < node_means.size(); ++node) {
                    const double weight = leave_one_out_weights[node];
                    mean += weight * node_means[node];
                    predictive_density +=
                        weight * std::exp(log_predictive_densities[node]);
                }
                long double centered = 0.0L;
                for (std::size_t node = 0; node < node_means.size(); ++node) {
                    const double weight = leave_one_out_weights[node];
                    const long double delta =
                        static_cast<long double>(node_means[node]) - mean;
                    centered +=
                        static_cast<long double>(weight) *
                        (static_cast<long double>(node_variances[node]) +
                         delta * delta);
                }
                variance = std::max(std::numeric_limits<double>::min(),
                                    static_cast<double>(centered));
            }
            const double score =
                (values_[observation] - static_cast<double>(mean)) /
                std::sqrt(variance);
            if (!std::isfinite(score)) {
                throw std::runtime_error(
                    "leave-one-out precision is not positive");
            }
            report.z_scores[static_cast<std::size_t>(observation)] = score;
            sum += score;
            sum_squared += score * score;
            log_density += std::log(std::max(
                predictive_density,
                static_cast<long double>(std::numeric_limits<double>::min())));
            if (std::abs(score) <= quantile) ++covered;
        }
        const double count = static_cast<double>(points_.rows());
        report.mean_standardized_residual = static_cast<double>(sum / count);
        report.rms_standardized_residual =
            std::sqrt(static_cast<double>(sum_squared / count));
        report.calibration_scale = report.rms_standardized_residual;
        report.empirical_coverage = covered / count;
        int calibrated = 0;
        const double scale = std::max(report.calibration_scale,
                                      std::numeric_limits<double>::min());
        for (const double score: report.z_scores) {
            if (std::abs(score) <= quantile * scale) ++calibrated;
        }
        report.calibrated_coverage = calibrated / count;
        report.mean_log_predictive_density =
            static_cast<double>(log_density / count);
        return report;
    }

    void requireTrained() const
    {
        if (posteriors_.empty()) {
            throw std::logic_error("BQ model is not trained");
        }
    }

    BayesianQuadratureConfig config_;
    Eigen::MatrixXd points_;
    Eigen::VectorXd values_;
    Eigen::VectorXd noise_;
    bool has_bounds_ = false;
    Eigen::VectorXd bound_lower_;
    Eigen::VectorXd bound_upper_;
    std::vector<Posterior> posteriors_;
    Eigen::VectorXd current_lengthscales_;
    Eigen::VectorXd fixed_lengthscales_;
    double signal_variance_ = 0.0;
    double configured_extra_sigma2_ = 0.0;
    bool fixed_posterior_override_ = false;
    int last_optimizer_evaluations_ = 0;
    int last_failed_trials_ = 0;
};

BayesianQuadratureModel::BayesianQuadratureModel(
    const BayesianQuadratureConfig& config)
    : impl_(std::make_unique<Impl>(config))
{
}

BayesianQuadratureModel::~BayesianQuadratureModel() = default;
BayesianQuadratureModel::BayesianQuadratureModel(
    BayesianQuadratureModel&&) noexcept = default;
BayesianQuadratureModel& BayesianQuadratureModel::operator=(
    BayesianQuadratureModel&&) noexcept = default;

void BayesianQuadratureModel::reset(const BayesianQuadratureConfig& config)
{
    impl_->configure(config);
}

int BayesianQuadratureModel::dimension() const noexcept
{
    return impl_->config_.dimension;
}

int BayesianQuadratureModel::observationCount() const noexcept
{
    return static_cast<int>(impl_->points_.rows());
}

int BayesianQuadratureModel::lengthscaleCount() const noexcept
{
    return impl_->config_.ard ? impl_->config_.dimension : 1;
}

bool BayesianQuadratureModel::trained() const noexcept
{
    return !impl_->posteriors_.empty();
}

void BayesianQuadratureModel::train(
    const Eigen::Ref<const Eigen::MatrixXd>& points,
    const Eigen::Ref<const Eigen::VectorXd>& values,
    const Eigen::Ref<const Eigen::VectorXd>& noise_variances)
{
    impl_->train(points, values, noise_variances);
}

void BayesianQuadratureModel::train(
    const Eigen::Ref<const Eigen::MatrixXd>& points,
    const Eigen::Ref<const Eigen::VectorXd>& values,
    const Eigen::Ref<const Eigen::VectorXd>& noise_variances,
    const Eigen::Ref<const Eigen::VectorXd>& lower,
    const Eigen::Ref<const Eigen::VectorXd>& upper)
{
    impl_->trainBounded(points, values, noise_variances, lower, upper);
}

void BayesianQuadratureModel::append(
    const Eigen::Ref<const Eigen::MatrixXd>& points,
    const Eigen::Ref<const Eigen::VectorXd>& values,
    const Eigen::Ref<const Eigen::VectorXd>& noise_variances, bool refit)
{
    impl_->requireTrained();
    impl_->validateTraining(points, values, noise_variances);
    if (impl_->has_bounds_) {
        impl_->validateBounds(impl_->bound_lower_, impl_->bound_upper_, points);
    }
    Eigen::MatrixXd combined_points(impl_->points_.rows() + points.rows(),
                                    impl_->config_.dimension);
    combined_points << impl_->points_, points;
    Eigen::VectorXd combined_values(impl_->values_.size() + values.size());
    combined_values << impl_->values_, values;
    Eigen::VectorXd combined_noise(impl_->noise_.size() +
                                   noise_variances.size());
    combined_noise << impl_->noise_, noise_variances;
    const HyperMode mode = refit ? impl_->config_.hyper_mode : HyperMode::Fixed;
    const double saved_lengthscale = impl_->config_.lengthscale;
    const double saved_signal = impl_->config_.magn_sigma2;
    const Eigen::VectorXd saved_fixed_lengthscales = impl_->fixed_lengthscales_;
    if (!refit && impl_->current_lengthscales_.size() < 1) {
        throw std::logic_error("BQ kernel hyperparameters are not initialized");
    }
    const double fixed_lengthscale =
        !refit ? impl_->current_lengthscales_[0] : saved_lengthscale;
    const double fixed_signal = !refit ? impl_->signal_variance_ : saved_signal;
    const Eigen::VectorXd fixed_lengthscales =
        !refit ? impl_->expandedLengthscales(impl_->current_lengthscales_)
               : saved_fixed_lengthscales;
    const Eigen::MatrixXd saved_points = impl_->points_;
    const Eigen::VectorXd saved_values = impl_->values_;
    const Eigen::VectorXd saved_noise = impl_->noise_;
    const std::vector<Posterior> saved_posteriors = impl_->posteriors_;
    const bool saved_override = impl_->fixed_posterior_override_;
    const Eigen::VectorXd saved_current = impl_->current_lengthscales_;
    const double saved_signal_variance = impl_->signal_variance_;
    try {
        if (!refit) {
            impl_->config_.lengthscale = fixed_lengthscale;
            impl_->config_.magn_sigma2 = fixed_signal;
            impl_->fixed_lengthscales_ = fixed_lengthscales;
        }
        const auto posteriors = impl_->buildPosteriors(
            combined_points, combined_values, combined_noise, mode);
        impl_->points_ = std::move(combined_points);
        impl_->values_ = std::move(combined_values);
        impl_->noise_ = std::move(combined_noise);
        impl_->posteriors_ = posteriors;
        impl_->fixed_posterior_override_ = !refit;
        impl_->updateCurrentParameters();
    } catch (...) {
        impl_->config_.lengthscale = saved_lengthscale;
        impl_->config_.magn_sigma2 = saved_signal;
        impl_->fixed_lengthscales_ = saved_fixed_lengthscales;
        impl_->points_ = saved_points;
        impl_->values_ = saved_values;
        impl_->noise_ = saved_noise;
        impl_->posteriors_ = saved_posteriors;
        impl_->fixed_posterior_override_ = saved_override;
        impl_->current_lengthscales_ = saved_current;
        impl_->signal_variance_ = saved_signal_variance;
        throw;
    }
    impl_->config_.lengthscale = saved_lengthscale;
    impl_->config_.magn_sigma2 = saved_signal;
    impl_->fixed_lengthscales_ = saved_fixed_lengthscales;
}

BayesianQuadratureFitReport BayesianQuadratureModel::fitHyperparameters(
    BayesianQuadratureHyperMode mode)
{
    impl_->requireTrained();
    const double saved_lengthscale = impl_->config_.lengthscale;
    const double saved_magn = impl_->config_.magn_sigma2;
    const double saved_extra = impl_->config_.extra_sigma2;
    const double saved_configured_extra = impl_->configured_extra_sigma2_;
    const Eigen::VectorXd saved_fixed = impl_->fixed_lengthscales_;
    const std::vector<Posterior> saved_posteriors = impl_->posteriors_;
    const auto saved_mode = impl_->config_.hyper_mode;
    const bool saved_override = impl_->fixed_posterior_override_;
    const Eigen::VectorXd saved_current = impl_->current_lengthscales_;
    const double saved_signal_variance = impl_->signal_variance_;
    try {
        const auto posteriors = impl_->buildPosteriors(
            impl_->points_, impl_->values_, impl_->noise_, mode);
        impl_->posteriors_ = posteriors;
        impl_->config_.hyper_mode = mode;
        impl_->fixed_posterior_override_ = false;
        impl_->updateCurrentParameters();
    } catch (...) {
        impl_->config_.lengthscale = saved_lengthscale;
        impl_->config_.magn_sigma2 = saved_magn;
        impl_->config_.extra_sigma2 = saved_extra;
        impl_->configured_extra_sigma2_ = saved_configured_extra;
        impl_->fixed_lengthscales_ = saved_fixed;
        impl_->posteriors_ = saved_posteriors;
        impl_->config_.hyper_mode = saved_mode;
        impl_->fixed_posterior_override_ = saved_override;
        impl_->current_lengthscales_ = saved_current;
        impl_->signal_variance_ = saved_signal_variance;
        throw;
    }
    BayesianQuadratureFitReport report;
    for (const Posterior& posterior: impl_->posteriors_) {
        report.log_determinant += posterior.weight * posterior.log_determinant;
        report.quadratic += posterior.weight * posterior.quadratic;
        report.signal_variance += posterior.weight * posterior.signal_variance;
    }
    const double rows = static_cast<double>(impl_->points_.rows());
    report.objective = 0.5 * (rows * std::log(2.0 * std::acos(-1.0)) +
                              report.log_determinant + report.quadratic);
    report.noise_variance = impl_->config_.extra_sigma2;
    report.optimizer_iterations = impl_->last_optimizer_evaluations_;
    report.failed_trials = impl_->last_failed_trials_;
    return report;
}

Eigen::VectorXd BayesianQuadratureModel::lengthscales() const
{
    return impl_->current_lengthscales_;
}

void BayesianQuadratureModel::setLengthscales(
    const Eigen::Ref<const Eigen::VectorXd>& values)
{
    const int required = lengthscaleCount();
    if (values.size() != required || values.size() < 1 || !values.allFinite() ||
        (values.array() <= 0.0).any()) {
        throw std::invalid_argument("BQ lengthscales are invalid");
    }
    const Eigen::VectorXd saved_current = impl_->current_lengthscales_;
    const Eigen::VectorXd saved_fixed = impl_->fixed_lengthscales_;
    const double saved_lengthscale = impl_->config_.lengthscale;
    const double saved_signal = impl_->config_.magn_sigma2;
    const std::vector<Posterior> saved_posteriors = impl_->posteriors_;
    const bool saved_override = impl_->fixed_posterior_override_;
    const double saved_signal_variance = impl_->signal_variance_;
    const Eigen::VectorXd expanded = impl_->expandedLengthscales(values);
    if (!trained()) {
        impl_->current_lengthscales_ = values;
        impl_->fixed_lengthscales_ = expanded;
        impl_->config_.lengthscale = values[0];
        return;
    }
    try {
        impl_->current_lengthscales_ = values;
        impl_->fixed_lengthscales_ = expanded;
        impl_->config_.lengthscale = values[0];
        impl_->config_.magn_sigma2 = impl_->signal_variance_;
        const auto posteriors = impl_->buildPosteriors(
            impl_->points_, impl_->values_, impl_->noise_, HyperMode::Fixed);
        impl_->posteriors_ = posteriors;
        impl_->fixed_posterior_override_ = true;
        impl_->updateCurrentParameters();
    } catch (...) {
        impl_->current_lengthscales_ = saved_current;
        impl_->fixed_lengthscales_ = saved_fixed;
        impl_->config_.lengthscale = saved_lengthscale;
        impl_->config_.magn_sigma2 = saved_signal;
        impl_->posteriors_ = saved_posteriors;
        impl_->fixed_posterior_override_ = saved_override;
        impl_->signal_variance_ = saved_signal_variance;
        throw;
    }
    impl_->config_.magn_sigma2 = saved_signal;
    if (impl_->config_.hyper_mode != HyperMode::Fixed) {
        impl_->fixed_lengthscales_ = saved_fixed;
        impl_->config_.lengthscale = saved_lengthscale;
    }
}

double BayesianQuadratureModel::signalVariance() const
{
    return impl_->signal_variance_;
}

BayesianQuadratureBasis BayesianQuadratureModel::basis() const
{
    return impl_->config_.basis;
}

void BayesianQuadratureModel::setBasis(BayesianQuadratureBasis basis)
{
    if (basis != BayesianQuadratureBasis::FollowConfig &&
        basis != BayesianQuadratureBasis::None &&
        basis != BayesianQuadratureBasis::Constant &&
        basis != BayesianQuadratureBasis::Affine) {
        throw std::invalid_argument("BQ basis is not recognised");
    }
    const BayesianQuadratureBasis previous = impl_->config_.basis;
    const std::vector<Posterior> saved_posteriors = impl_->posteriors_;
    const bool saved_override = impl_->fixed_posterior_override_;
    const Eigen::VectorXd saved_current = impl_->current_lengthscales_;
    const double saved_signal_variance = impl_->signal_variance_;
    const Eigen::VectorXd saved_fixed = impl_->fixed_lengthscales_;
    const double saved_lengthscale = impl_->config_.lengthscale;
    const double saved_magn = impl_->config_.magn_sigma2;
    impl_->config_.basis = basis;
    if (!trained()) return;
    try {
        const auto posteriors =
            impl_->buildPosteriors(impl_->points_, impl_->values_,
                                   impl_->noise_, impl_->config_.hyper_mode);
        impl_->posteriors_ = posteriors;
        impl_->fixed_posterior_override_ = false;
        impl_->updateCurrentParameters();
    } catch (...) {
        impl_->config_.basis = previous;
        impl_->posteriors_ = saved_posteriors;
        impl_->fixed_posterior_override_ = saved_override;
        impl_->current_lengthscales_ = saved_current;
        impl_->signal_variance_ = saved_signal_variance;
        impl_->fixed_lengthscales_ = saved_fixed;
        impl_->config_.lengthscale = saved_lengthscale;
        impl_->config_.magn_sigma2 = saved_magn;
        throw;
    }
}

void BayesianQuadratureModel::setSignalVariance(double value)
{
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument("BQ signal variance must be positive");
    }
    const double saved_variance = impl_->signal_variance_;
    const double saved_config = impl_->config_.magn_sigma2;
    const Eigen::VectorXd saved_fixed = impl_->fixed_lengthscales_;
    const double saved_lengthscale = impl_->config_.lengthscale;
    const std::vector<Posterior> saved_posteriors = impl_->posteriors_;
    const bool saved_override = impl_->fixed_posterior_override_;
    const Eigen::VectorXd saved_current = impl_->current_lengthscales_;
    if (!trained()) {
        impl_->signal_variance_ = value;
        impl_->config_.magn_sigma2 = value;
        return;
    }
    if (impl_->current_lengthscales_.size() < 1) {
        throw std::logic_error("BQ kernel hyperparameters are not initialized");
    }
    const Eigen::VectorXd expanded =
        impl_->expandedLengthscales(impl_->current_lengthscales_);
    const double active_lengthscale = impl_->current_lengthscales_[0];
    try {
        impl_->signal_variance_ = value;
        impl_->config_.magn_sigma2 = value;
        impl_->fixed_lengthscales_ = expanded;
        impl_->config_.lengthscale = active_lengthscale;
        const auto posteriors = impl_->buildPosteriors(
            impl_->points_, impl_->values_, impl_->noise_, HyperMode::Fixed);
        impl_->posteriors_ = posteriors;
        impl_->fixed_posterior_override_ = true;
        impl_->updateCurrentParameters();
    } catch (...) {
        impl_->signal_variance_ = saved_variance;
        impl_->config_.magn_sigma2 = saved_config;
        impl_->fixed_lengthscales_ = saved_fixed;
        impl_->config_.lengthscale = saved_lengthscale;
        impl_->posteriors_ = saved_posteriors;
        impl_->fixed_posterior_override_ = saved_override;
        impl_->current_lengthscales_ = saved_current;
        throw;
    }
    impl_->fixed_lengthscales_ = saved_fixed;
    impl_->config_.lengthscale = saved_lengthscale;
    if (impl_->config_.hyper_mode != HyperMode::Fixed) {
        impl_->config_.magn_sigma2 = saved_config;
    }
}

double BayesianQuadratureModel::extraNoiseVariance() const
{
    return impl_->config_.extra_sigma2;
}

void BayesianQuadratureModel::setExtraNoiseVariance(double value)
{
    if (!(value >= 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(
            "BQ extra noise variance must be non-negative");
    }
    const double saved_extra = impl_->config_.extra_sigma2;
    const double saved_configured_extra = impl_->configured_extra_sigma2_;
    impl_->config_.extra_sigma2 = value;
    impl_->configured_extra_sigma2_ = value;
    if (!trained()) return;
    try {
        fitHyperparameters(impl_->config_.hyper_mode);
    } catch (...) {
        impl_->config_.extra_sigma2 = saved_extra;
        impl_->configured_extra_sigma2_ = saved_configured_extra;
        throw;
    }
}

void BayesianQuadratureModel::predict(
    const Eigen::Ref<const Eigen::MatrixXd>& queries, Eigen::VectorXd& mean,
    Eigen::VectorXd* variance) const
{
    impl_->requireTrained();
    if (queries.cols() != dimension() || queries.rows() <= 0 ||
        !queries.allFinite()) {
        throw std::invalid_argument("BQ query points are invalid");
    }
    mean = Eigen::VectorXd::Zero(queries.rows());
    if (variance != nullptr) {
        *variance = Eigen::VectorXd::Zero(queries.rows());
    }
    std::vector<Eigen::VectorXd> node_means;
    node_means.reserve(impl_->posteriors_.size());
    for (const Posterior& posterior: impl_->posteriors_) {
        const Eigen::MatrixXd& design = impl_->posteriorLocations(posterior);
        Eigen::VectorXd means(queries.rows());
        Eigen::VectorXd variances(queries.rows());
        if (!(posterior.tp_scale >= 0.0) ||
            !std::isfinite(posterior.tp_scale)) {
            throw std::runtime_error(
                "posterior predictive variance is not finite");
        }
        for (Eigen::Index query = 0; query < queries.rows(); ++query) {
            Eigen::VectorXd cross(design.rows());
            for (Eigen::Index row = 0; row < design.rows(); ++row) {
                cross[row] = impl_->covariance(posterior, design.row(row),
                                               queries.row(query));
            }
            const Eigen::VectorXd precision_cross = gpr::linalg::back_solve(
                posterior.factor,
                gpr::linalg::forward_solve(posterior.factor, cross));
            const Eigen::VectorXd basis_residual = Impl::basisResidual(
                posterior, impl_->basisValues(queries.row(query)), cross);
            means[query] = cross.dot(posterior.alpha);
            if (posterior.basis_count > 0) {
                means[query] += impl_->basisValues(queries.row(query))
                                    .dot(posterior.basis_coefficients);
            }
            variances[query] = posterior.signal_variance -
                               cross.dot(precision_cross) +
                               Impl::basisCorrection(posterior, basis_residual,
                                                     basis_residual);
            if (!std::isfinite(means[query]) ||
                !std::isfinite(variances[query])) {
                throw std::runtime_error(
                    "posterior predictive variance is not finite");
            }
            variances[query] =
                posterior.tp_scale * std::max(0.0, variances[query]);
        }
        mean += posterior.weight * means;
        if (variance != nullptr) {
            *variance += posterior.weight * variances;
        }
        node_means.push_back(std::move(means));
    }
    if (variance != nullptr) {
        for (std::size_t node = 0; node < impl_->posteriors_.size(); ++node) {
            variance->array() += impl_->posteriors_[node].weight *
                                 (node_means[node] - mean).array().square();
        }
    }
}

Eigen::VectorXd BayesianQuadratureModel::kernelMean(
    const Eigen::Ref<const Eigen::VectorXd>& lower,
    const Eigen::Ref<const Eigen::VectorXd>& upper,
    const Eigen::MatrixXd* points) const
{
    requireBox(lower, upper, dimension());
    if (!trained() && points == nullptr) {
        throw std::logic_error(
            "untrained BQ kernel mean requires explicit points");
    }
    const Eigen::MatrixXd& locations =
        points != nullptr ? *points : impl_->points_;
    if (locations.cols() != dimension() || !locations.allFinite()) {
        throw std::invalid_argument("kernel mean points are invalid");
    }
    Eigen::VectorXd result = Eigen::VectorXd::Zero(locations.rows());
    if (!trained()) {
        if (!(impl_->signal_variance_ > 0.0) ||
            !std::isfinite(impl_->signal_variance_) ||
            impl_->current_lengthscales_.size() != lengthscaleCount() ||
            !impl_->current_lengthscales_.allFinite() ||
            (impl_->current_lengthscales_.array() <= 0.0).any()) {
            throw std::logic_error(
                "BQ kernel hyperparameters are not initialized");
        }
        Posterior posterior;
        posterior.signal_variance = impl_->signal_variance_;
        posterior.lengthscales =
            impl_->expandedLengthscales(impl_->current_lengthscales_);
        return impl_->nodeKernelMean(posterior, lower, upper, locations);
    }
    for (const Posterior& posterior: impl_->posteriors_) {
        result += posterior.weight *
                  impl_->nodeKernelMean(posterior, lower, upper, locations);
    }
    return result;
}

double BayesianQuadratureModel::kernelDoubleIntegral(
    const Eigen::Ref<const Eigen::VectorXd>& lower,
    const Eigen::Ref<const Eigen::VectorXd>& upper) const
{
    requireBox(lower, upper, dimension());
    if (!trained()) {
        if (!(impl_->signal_variance_ > 0.0) ||
            !std::isfinite(impl_->signal_variance_) ||
            impl_->current_lengthscales_.size() != lengthscaleCount() ||
            !impl_->current_lengthscales_.allFinite() ||
            (impl_->current_lengthscales_.array() <= 0.0).any()) {
            throw std::logic_error(
                "BQ kernel hyperparameters are not initialized");
        }
        Posterior posterior;
        posterior.signal_variance = impl_->signal_variance_;
        posterior.lengthscales =
            impl_->expandedLengthscales(impl_->current_lengthscales_);
        return impl_->nodeDoubleIntegral(posterior, lower, upper);
    }
    double result = 0.0;
    for (const Posterior& posterior: impl_->posteriors_) {
        result += posterior.weight *
                  impl_->nodeDoubleIntegral(posterior, lower, upper);
    }
    return result;
}

BayesianQuadratureIntegral BayesianQuadratureModel::integrate(
    const Eigen::Ref<const Eigen::VectorXd>& lower,
    const Eigen::Ref<const Eigen::VectorXd>& upper) const
{
    const BayesianQuadratureIntegralReport report =
        impl_->integrateReport(lower, upper);
    return {report.mean, report.variance};
}

BayesianQuadratureIntegralReport BayesianQuadratureModel::integrateReport(
    const Eigen::Ref<const Eigen::VectorXd>& lower,
    const Eigen::Ref<const Eigen::VectorXd>& upper) const
{
    return impl_->integrateReport(lower, upper);
}

BayesianQuadratureIntegralReport BayesianQuadratureModel::integrateReport(
    const BayesianQuadratureMeasure& measure) const
{
    return impl_->integrateReport(measure);
}

BayesianQuadratureCumulative BayesianQuadratureModel::integrateCumulative(
    const Eigen::Ref<const Eigen::VectorXd>& lower,
    const Eigen::Ref<const Eigen::MatrixXd>& uppers) const
{
    return impl_->integrateCumulative(lower, uppers);
}

Eigen::MatrixXd BayesianQuadratureModel::sampleCumulative(
    const Eigen::Ref<const Eigen::VectorXd>& lower,
    const Eigen::Ref<const Eigen::MatrixXd>& uppers, int draws,
    std::uint64_t seed) const
{
    return impl_->sampleCumulative(lower, uppers, draws, seed);
}

Eigen::VectorXd BayesianQuadratureModel::candidateVarianceReduction(
    const Eigen::Ref<const Eigen::VectorXd>& lower,
    const Eigen::Ref<const Eigen::VectorXd>& upper,
    const Eigen::Ref<const Eigen::MatrixXd>& candidates,
    const Eigen::VectorXd* candidate_noise) const
{
    return impl_->candidateVarianceReduction(lower, upper, candidates,
                                             candidate_noise);
}

BayesianQuadratureSelection BayesianQuadratureModel::selectBatchCandidates(
    const Eigen::Ref<const Eigen::VectorXd>& lower,
    const Eigen::Ref<const Eigen::VectorXd>& upper,
    const Eigen::Ref<const Eigen::MatrixXd>& candidates,
    const Eigen::VectorXd* candidate_noise, int batch_size) const
{
    return impl_->selectBatchCandidates(lower, upper, candidates,
                                        candidate_noise, batch_size);
}

BayesianQuadratureCalibration BayesianQuadratureModel::calibrateLoo(
    double nominal_probability) const
{
    return impl_->calibrateLoo(nominal_probability);
}

namespace testing {
void setHyperparameterTrialFault(HyperparameterTrialFault fault)
{
    trial_fault_hook() = std::move(fault);
}
}  // namespace testing

}  // namespace gpr::bo
