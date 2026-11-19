// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "gpr/bo/BayesianQuadrature.h"
#include "gpr/bo/DerivativeGP.h"
#include "gpr/bo/DerivativeQuadrature.h"
#include "gpr/bo/KernelEmbedding.h"

namespace {

using gpr::bo::DerivativeBasis;
using gpr::bo::DerivativeGP;
using gpr::bo::DerivativeObservation;
using gpr::bo::DerivativeQuadrature;
using gpr::bo::EmbeddingKernel;
using gpr::bo::EmbeddingMeasure;
using gpr::bo::FunctionalTerm;
using gpr::bo::KernelEmbedding;
using gpr::bo::KernelEmbeddingSpec;
using gpr::bo::LinearFunctional;

constexpr double kEps = std::numeric_limits<double>::epsilon();

KernelEmbeddingSpec spec(EmbeddingKernel kernel, double variance,
                         std::vector<double> lengthscales)
{
    KernelEmbeddingSpec result;
    result.kernel = kernel;
    result.variance = variance;
    result.lengthscales = Eigen::Map<Eigen::VectorXd>(
        lengthscales.data(), static_cast<Eigen::Index>(lengthscales.size()));
    return result;
}

double radicalInverse(int index, int base)
{
    double result = 0.0;
    double fraction = 1.0 / base;
    while (index > 0) {
        result += fraction * (index % base);
        index /= base;
        fraction /= base;
    }
    return result;
}

Eigen::MatrixXd halton(int count, int dimension)
{
    static const int primes[] = {2, 3, 5, 7, 11};
    Eigen::MatrixXd points(count, dimension);
    for (int i = 0; i < count; ++i) {
        for (int d = 0; d < dimension; ++d) {
            points(i, d) = radicalInverse(i + 1, primes[d]);
        }
    }
    return points;
}

double testFunction(const Eigen::VectorXd& x)
{
    return std::exp(-x[0]) * std::cos(x[1]) + x[0] * x[1];
}

Eigen::VectorXd testGradient(const Eigen::VectorXd& x)
{
    Eigen::VectorXd g(2);
    g[0] = -std::exp(-x[0]) * std::cos(x[1]) + x[1];
    g[1] = -std::exp(-x[0]) * std::sin(x[1]) + x[0];
    return g;
}

double testIntegral()
{
    return (1.0 - std::exp(-1.0)) * std::sin(1.0) + 0.25;
}

DerivativeObservation value(const Eigen::VectorXd& x, double y,
                            double noise = 0.0)
{
    DerivativeObservation datum;
    datum.point = x;
    datum.value = y;
    datum.noise_variance = noise;
    return datum;
}

DerivativeObservation slope(const Eigen::VectorXd& x,
                            const Eigen::VectorXd& direction, double y,
                            double noise = 0.0)
{
    DerivativeObservation datum;
    datum.point = x;
    datum.direction = direction;
    datum.value = y;
    datum.noise_variance = noise;
    return datum;
}

}  // namespace

TEST(DerivativeQuadrature, ValueOnlyMatchesTheValueModel)
{
    const Eigen::MatrixXd points = halton(7, 2);
    Eigen::VectorXd values(points.rows());
    std::vector<DerivativeObservation> data;
    for (Eigen::Index i = 0; i < points.rows(); ++i) {
        const Eigen::VectorXd x = points.row(i).transpose();
        values[i] = testFunction(x);
        data.push_back(value(x, values[i]));
    }
    const Eigen::VectorXd lower = Eigen::VectorXd::Zero(2);
    const Eigen::VectorXd upper = Eigen::VectorXd::Ones(2);

    for (const bool constant_basis: {false, true}) {
        gpr::bo::BayesianQuadratureConfig config;
        config.dimension = 2;
        config.kernel = gpr::bo::BayesianQuadratureKernel::SquaredExponential;
        config.ard = true;
        config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
        config.magn_sigma2 = 1.7;
        config.lengthscale = 0.6;
        config.jitter_sigma2 = 0.0;
        config.use_prior_mean = constant_basis;
        gpr::bo::BayesianQuadratureModel model(config);
        model.train(points, values, Eigen::VectorXd::Zero(points.rows()));
        Eigen::VectorXd lengthscales(2);
        lengthscales << 0.6, 0.8;
        model.setLengthscales(lengthscales);
        model.setSignalVariance(1.7);
        const auto reference = model.integrateReport(lower, upper);

        DerivativeQuadrature quadrature(
            KernelEmbedding(
                spec(EmbeddingKernel::SquaredExponential, 1.7, {0.6, 0.8})),
            EmbeddingMeasure::lebesgueBox(lower, upper),
            constant_basis ? DerivativeBasis::Constant : DerivativeBasis::None);
        quadrature.setObservations(data);
        const auto result = quadrature.integral();

        // Both solve the same linear system; they differ by rounding that the
        // condition number of the Gram matrix amplifies.
        const double kappa = std::max(quadrature.process().conditionNumber(),
                                      reference.condition_number);
        const double scale =
            std::abs(reference.mean) + std::sqrt(reference.variance);
        EXPECT_NEAR(result.mean, reference.mean, 64.0 * kappa * kEps * scale)
            << "constant_basis=" << constant_basis;
        EXPECT_NEAR(
            result.variance, reference.variance,
            64.0 * kappa * kEps * (reference.prior_integral_variance + 1.0))
            << "constant_basis=" << constant_basis;
    }
}

TEST(DerivativeQuadrature, DerivativeDataImproveTheIntegral)
{
    const Eigen::MatrixXd points = halton(10, 2);
    std::vector<DerivativeObservation> values_only;
    std::vector<DerivativeObservation> with_gradients;
    for (Eigen::Index i = 0; i < points.rows(); ++i) {
        const Eigen::VectorXd x = points.row(i).transpose();
        const Eigen::VectorXd g = testGradient(x);
        values_only.push_back(value(x, testFunction(x)));
        with_gradients.push_back(value(x, testFunction(x)));
        with_gradients.push_back(slope(x, Eigen::VectorXd::Unit(2, 0), g[0]));
        with_gradients.push_back(slope(x, Eigen::VectorXd::Unit(2, 1), g[1]));
    }
    const auto measure = EmbeddingMeasure::lebesgueBox(
        Eigen::VectorXd::Zero(2), Eigen::VectorXd::Ones(2));
    const KernelEmbedding embedding(
        spec(EmbeddingKernel::SquaredExponential, 2.0, {0.9, 0.9}));
    DerivativeQuadrature plain(embedding, measure, DerivativeBasis::Constant);
    plain.setObservations(values_only);
    DerivativeQuadrature enhanced(embedding, measure,
                                  DerivativeBasis::Constant);
    enhanced.setObservations(with_gradients);

    const auto a = plain.integral();
    const auto b = enhanced.integral();
    const double exact = testIntegral();
    EXPECT_LT(b.variance, a.variance);
    EXPECT_LT(std::abs(b.mean - exact), std::abs(a.mean - exact));
    EXPECT_LT(std::abs(b.mean - exact), 4.0 * std::sqrt(b.variance) + 1e-12);
}

TEST(DerivativeQuadrature, DirectionalCovariancesAreLinearInTheDirection)
{
    for (const EmbeddingKernel kernel:
         {EmbeddingKernel::SquaredExponential, EmbeddingKernel::Matern32Product,
          EmbeddingKernel::Matern52Product}) {
        const DerivativeGP gp(KernelEmbedding(spec(kernel, 1.3, {0.7, 1.1})),
                              DerivativeBasis::None);
        Eigen::VectorXd x(2);
        x << 0.21, 0.37;
        Eigen::VectorXd y(2);
        y << 0.6, 0.12;
        Eigen::VectorXd d(2);
        d << 0.8, -0.35;
        Eigen::VectorXd w(2);
        w << -0.2, 0.9;

        FunctionalTerm value_y;
        value_y.point = y;
        FunctionalTerm slope_x;
        slope_x.point = x;
        slope_x.direction = d;
        FunctionalTerm slope_y;
        slope_y.point = y;
        slope_y.direction = w;
        FunctionalTerm value_x;
        value_x.point = x;

        // Central differences of the value covariance.
        const double h = 1e-5;
        auto value_cov = [&](const Eigen::VectorXd& a,
                             const Eigen::VectorXd& b) {
            FunctionalTerm ta;
            ta.point = a;
            FunctionalTerm tb;
            tb.point = b;
            return gp.termCovariance(ta, tb);
        };
        const double fd_vs =
            (value_cov(x + h * d, y) - value_cov(x - h * d, y)) / (2.0 * h);
        EXPECT_NEAR(gp.termCovariance(slope_x, value_y), fd_vs, 1e-8);
        const double fd_sv =
            (value_cov(x, y + h * w) - value_cov(x, y - h * w)) / (2.0 * h);
        EXPECT_NEAR(gp.termCovariance(value_x, slope_y), fd_sv, 1e-8);
        const double fd_ss =
            (value_cov(x + h * d, y + h * w) - value_cov(x + h * d, y - h * w) -
             value_cov(x - h * d, y + h * w) +
             value_cov(x - h * d, y - h * w)) /
            (4.0 * h * h);
        // The Matern 3/2 kernel has no second derivative at coincident
        // coordinates only; these points differ in every coordinate.
        EXPECT_NEAR(gp.termCovariance(slope_x, slope_y), fd_ss, 2e-6);
        // Linearity in both directions.
        auto axis_term = [](const Eigen::VectorXd& point, int axis) {
            FunctionalTerm term;
            term.point = point;
            term.direction = Eigen::VectorXd::Unit(2, axis);
            return term;
        };
        double combined = 0.0;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                combined += d[i] * w[j] *
                            gp.termCovariance(axis_term(x, i), axis_term(y, j));
            }
        }
        EXPECT_NEAR(gp.termCovariance(slope_x, slope_y), combined, 1e-13);
    }
}

TEST(DerivativeQuadrature, IntegralCovarianceWithASlopeIsTheKernelMeanGradient)
{
    for (const EmbeddingKernel kernel:
         {EmbeddingKernel::SquaredExponential, EmbeddingKernel::Matern32Product,
          EmbeddingKernel::Matern52Product}) {
        for (const bool gaussian: {false, true}) {
            const KernelEmbedding embedding(spec(kernel, 0.9, {0.5, 0.8}));
            EmbeddingMeasure measure =
                gaussian
                    ? EmbeddingMeasure::gaussian(
                          Eigen::Vector2d(0.2, -0.1),
                          Eigen::Vector2d(0.3 * 0.3, 0.4 * 0.4).asDiagonal())
                    : EmbeddingMeasure::lebesgueBox(Eigen::Vector2d(-0.3, 0.1),
                                                    Eigen::Vector2d(0.8, 0.9));
            DerivativeQuadrature quadrature(embedding, measure);
            Eigen::VectorXd x(2);
            x << 0.31, 0.44;
            Eigen::VectorXd d(2);
            d << 0.6, -0.8;
            quadrature.setObservations({slope(x, d, 1.0), value(x, 0.5)});
            const auto vectors = quadrature.integralVectors();
            const double h = 1e-5;
            const double plus =
                embedding.kernelMean(measure, x + h * d, false).value;
            const double minus =
                embedding.kernelMean(measure, x - h * d, false).value;
            EXPECT_NEAR(vectors.covariance[0], (plus - minus) / (2.0 * h), 2e-8)
                << "gaussian=" << gaussian;
            EXPECT_NEAR(vectors.covariance[1],
                        embedding.kernelMean(measure, x, false).value, 0.0);
        }
    }
}

TEST(DerivativeQuadrature, AffineBasisIsExactForAffineIntegrands)
{
    // f = 3 + 2 x - y has one value and two slopes: the flat prior on the
    // basis coefficients then fixes the integral exactly.
    const auto measure = EmbeddingMeasure::lebesgueBox(
        Eigen::Vector2d(-0.5, 0.2), Eigen::Vector2d(1.0, 1.3));
    const KernelEmbedding embedding(
        spec(EmbeddingKernel::Matern52Product, 1.0, {0.8, 0.8}));
    DerivativeQuadrature quadrature(embedding, measure,
                                    DerivativeBasis::Affine);
    const Eigen::Vector2d p(0.3, 0.4);
    const Eigen::Vector2d q(-0.2, 0.9);
    quadrature.setObservations({value(p, 3.0 + 2.0 * p[0] - p[1]),
                                slope(q, Eigen::VectorXd::Unit(2, 0), 2.0),
                                slope(p, Eigen::VectorXd::Unit(2, 1), -1.0)});
    const auto result = quadrature.integral();
    const double volume = 1.5 * 1.1;
    const double exact = 3.0 * volume + 2.0 * 1.1 * 0.5 * (1.0 - 0.25) -
                         1.5 * 0.5 * (1.69 - 0.04);
    const double kappa = quadrature.process().conditionNumber();
    EXPECT_NEAR(result.mean, exact, 64.0 * kappa * kEps * std::abs(exact));
    // The mean is exact for integrands in the basis; the variance is that of
    // the remaining Gaussian-process part and stays positive.
    EXPECT_GT(result.variance, 0.0);
    EXPECT_LT(result.variance, result.prior_variance);
}

TEST(DerivativeQuadrature, UnidentifiedBasisIsRejected)
{
    const auto measure = EmbeddingMeasure::lebesgueBox(
        Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.0, 1.0));
    DerivativeQuadrature quadrature(
        KernelEmbedding(
            spec(EmbeddingKernel::SquaredExponential, 1.0, {1.0, 1.0})),
        measure, DerivativeBasis::Constant);
    // Slopes alone cannot identify the integral of a function up to a
    // constant.
    quadrature.setObservations(
        {slope(Eigen::Vector2d(0.2, 0.3), Eigen::VectorXd::Unit(2, 0), 1.0)});
    EXPECT_THROW(
        {
            const auto r = quadrature.integral();
            (void)r;
        },
        std::runtime_error);
}

TEST(DerivativeQuadrature, AcquisitionIsTheVarianceReductionOfTheDatum)
{
    const Eigen::MatrixXd points = halton(6, 2);
    std::vector<DerivativeObservation> data;
    for (Eigen::Index i = 0; i < points.rows(); ++i) {
        const Eigen::VectorXd x = points.row(i).transpose();
        data.push_back(value(x, testFunction(x), 1e-6));
        if (i % 2 == 0) {
            data.push_back(slope(x, Eigen::VectorXd::Unit(2, 1),
                                 testGradient(x)[1], 1e-6));
        }
    }
    const auto measure = EmbeddingMeasure::lebesgueBox(
        Eigen::VectorXd::Zero(2), Eigen::VectorXd::Ones(2));
    const KernelEmbedding embedding(
        spec(EmbeddingKernel::SquaredExponential, 2.0, {0.7, 0.7}));
    DerivativeQuadrature before(embedding, measure, DerivativeBasis::Constant);
    before.setObservations(data);
    const auto base = before.integral();

    Eigen::VectorXd candidate(2);
    candidate << 0.55, 0.15;
    for (const bool derivative: {false, true}) {
        const Eigen::VectorXd direction =
            derivative ? Eigen::VectorXd(Eigen::Vector2d(0.6, 0.8))
                       : Eigen::VectorXd(0);
        const double noise = 1e-4;
        const auto acquisition =
            before.acquisition(candidate, direction, noise);
        auto extended = data;
        extended.push_back(derivative ? slope(candidate, direction, 0.3, noise)
                                      : value(candidate, 0.3, noise));
        DerivativeQuadrature after(embedding, measure,
                                   DerivativeBasis::Constant);
        after.setObservations(extended);
        const double reduction = base.variance - after.integral().variance;
        const double kappa = std::max(before.process().conditionNumber(),
                                      after.process().conditionNumber());
        EXPECT_NEAR(acquisition.variance_reduction, reduction,
                    256.0 * kappa * kEps * base.prior_variance)
            << "derivative=" << derivative;
        EXPECT_GT(acquisition.variance_reduction, 0.0);
    }
}

TEST(DerivativeQuadrature, LeaveOneOutMatchesRefitting)
{
    const Eigen::MatrixXd points = halton(7, 2);
    std::vector<DerivativeObservation> data;
    for (Eigen::Index i = 0; i < points.rows(); ++i) {
        const Eigen::VectorXd x = points.row(i).transpose();
        data.push_back(value(x, testFunction(x), 1e-5));
        if (i % 3 == 0) {
            data.push_back(slope(x, Eigen::Vector2d(0.6, 0.8),
                                 testGradient(x).dot(Eigen::Vector2d(0.6, 0.8)),
                                 1e-5));
        }
    }
    for (const DerivativeBasis basis:
         {DerivativeBasis::None, DerivativeBasis::Constant}) {
        const KernelEmbedding embedding(
            spec(EmbeddingKernel::Matern52Product, 1.5, {0.9, 0.9}));
        DerivativeGP full(embedding, basis);
        full.setObservations(data);
        const auto loo = full.leaveOneOut();
        for (std::size_t held = 0; held < data.size(); ++held) {
            auto rest = data;
            rest.erase(rest.begin() + static_cast<long>(held));
            DerivativeGP reduced(embedding, basis);
            reduced.setObservations(rest);
            FunctionalTerm term;
            term.point = data[held].point;
            term.direction = data[held].direction;
            const auto posterior = reduced.infer(LinearFunctional{term});
            const double residual = data[held].value - posterior.mean;
            const double variance =
                posterior.variance + data[held].noise_variance;
            const double kappa =
                std::max(full.conditionNumber(), reduced.conditionNumber());
            const double scale = std::abs(data[held].value) + 1.0;
            EXPECT_NEAR(loo.residual[static_cast<Eigen::Index>(held)], residual,
                        256.0 * kappa * kEps * scale)
                << "held " << held;
            EXPECT_NEAR(loo.variance[static_cast<Eigen::Index>(held)], variance,
                        256.0 * kappa * kEps * 1.5)
                << "held " << held;
        }
    }
}

TEST(DerivativeQuadrature, GaussianMeasureWithMaternAndSlopes)
{
    // int sin(x + 0.3) N(x; 0.2, 0.5^2) dx = exp(-0.125) sin(0.5).
    const double exact = std::exp(-0.125) * std::sin(0.5);
    const auto measure =
        EmbeddingMeasure::gaussian(Eigen::VectorXd::Constant(1, 0.2),
                                   Eigen::MatrixXd::Constant(1, 1, 0.25));
    const KernelEmbedding embedding(
        spec(EmbeddingKernel::Matern52Product, 1.0, {1.2}));
    std::vector<DerivativeObservation> values_only;
    std::vector<DerivativeObservation> with_slopes;
    for (const double x: {-0.7, 0.0, 0.5, 1.1}) {
        const auto point = Eigen::VectorXd::Constant(1, x);
        values_only.push_back(value(point, std::sin(x + 0.3)));
        with_slopes.push_back(value(point, std::sin(x + 0.3)));
        with_slopes.push_back(
            slope(point, Eigen::VectorXd::Ones(1), std::cos(x + 0.3)));
    }
    DerivativeQuadrature plain(embedding, measure, DerivativeBasis::Constant);
    plain.setObservations(values_only);
    DerivativeQuadrature enhanced(embedding, measure,
                                  DerivativeBasis::Constant);
    enhanced.setObservations(with_slopes);
    const auto a = plain.integral();
    const auto b = enhanced.integral();
    EXPECT_LT(b.variance, a.variance);
    EXPECT_NEAR(a.mean, exact, 4.0 * std::sqrt(a.variance));
    EXPECT_NEAR(b.mean, exact, 4.0 * std::sqrt(b.variance));
}

TEST(DerivativeQuadrature, PriorDrawCoverageWithMixedData)
{
    // Draw (data, integral) jointly from the prior and check the nominal
    // 95% interval. Replicates are independent, so the empirical coverage is
    // binomial with 500 trials; the acceptance band is three standard errors.
    const auto measure = EmbeddingMeasure::lebesgueBox(
        Eigen::VectorXd::Zero(2), Eigen::VectorXd::Ones(2));
    const KernelEmbedding embedding(
        spec(EmbeddingKernel::SquaredExponential, 1.4, {0.45, 0.6}));
    const Eigen::MatrixXd points = halton(6, 2);
    std::vector<DerivativeObservation> layout;
    for (Eigen::Index i = 0; i < points.rows(); ++i) {
        const Eigen::VectorXd x = points.row(i).transpose();
        layout.push_back(value(x, 0.0, 1e-4));
        if (i < 3) {
            layout.push_back(slope(x, Eigen::Vector2d(0.8, 0.6), 0.0, 1e-4));
        }
    }
    DerivativeQuadrature template_model(embedding, measure);
    template_model.setObservations(layout);
    const auto vectors = template_model.integralVectors();
    const Eigen::Index n = static_cast<Eigen::Index>(layout.size());
    Eigen::MatrixXd joint(n + 1, n + 1);
    joint.topLeftCorner(n, n) = template_model.process().gram();
    joint.topRightCorner(n, 1) = vectors.covariance;
    joint.bottomLeftCorner(1, n) = vectors.covariance.transpose();
    joint(n, n) = template_model.priorVariance();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(joint);
    Eigen::VectorXd root = eigen.eigenvalues().cwiseMax(0.0).cwiseSqrt();

    std::mt19937_64 generator(20261119);
    std::normal_distribution<double> normal;
    const int replicates = 500;
    int covered = 0;
    double sum_z = 0.0;
    double sum_z2 = 0.0;
    for (int r = 0; r < replicates; ++r) {
        Eigen::VectorXd draw(n + 1);
        for (Eigen::Index i = 0; i <= n; ++i) {
            draw[i] = root[i] * normal(generator);
        }
        const Eigen::VectorXd sample = eigen.eigenvectors() * draw;
        auto data = layout;
        for (Eigen::Index i = 0; i < n; ++i) {
            data[static_cast<std::size_t>(i)].value = sample[i];
        }
        DerivativeQuadrature model(embedding, measure);
        model.setObservations(data);
        const auto result = model.integral();
        const double z = (sample[n] - result.mean) / std::sqrt(result.variance);
        covered += std::abs(z) <= 1.959963984540054 ? 1 : 0;
        sum_z += z;
        sum_z2 += z * z;
    }
    const double p = 0.95;
    const double band = 3.0 * std::sqrt(p * (1.0 - p) / replicates);
    EXPECT_NEAR(static_cast<double>(covered) / replicates, p, band);
    EXPECT_NEAR(sum_z / replicates, 0.0, 3.0 / std::sqrt(replicates));
    EXPECT_NEAR(sum_z2 / replicates, 1.0, 3.0 * std::sqrt(2.0 / replicates));
}

TEST(DerivativeGP, FitMaximisesTheMarginalLikelihood)
{
    const Eigen::MatrixXd points = halton(14, 1);
    std::vector<DerivativeObservation> data;
    for (Eigen::Index i = 0; i < points.rows(); ++i) {
        const double x = points(i, 0);
        data.push_back(value(Eigen::VectorXd::Constant(1, x),
                             std::sin(6.0 * x) + 0.3 * x, 1e-8));
        data.push_back(slope(Eigen::VectorXd::Constant(1, x),
                             Eigen::VectorXd::Ones(1),
                             6.0 * std::cos(6.0 * x) + 0.3, 1e-8));
    }
    const auto initial = spec(EmbeddingKernel::SquaredExponential, 1.0, {0.1});
    const auto fitted =
        gpr::bo::fitDerivativeGP(initial, DerivativeBasis::Constant, data);
    auto objective = [&](const KernelEmbeddingSpec& s) {
        DerivativeGP gp(KernelEmbedding(s), DerivativeBasis::Constant);
        gp.setObservations(data);
        return gp.logMarginalLikelihood();
    };
    const double best = objective(fitted);
    EXPECT_GE(best, objective(initial));
    // The golden-section optimum is a local maximum along each coordinate.
    for (const double factor: {0.9, 1.1}) {
        auto probe = fitted;
        probe.lengthscales[0] *= factor;
        EXPECT_GE(best, objective(probe) - 1e-6);
        probe = fitted;
        probe.variance *= factor;
        EXPECT_GE(best, objective(probe) - 1e-6);
    }
    EXPECT_GT(fitted.lengthscales[0], 0.1);
}
