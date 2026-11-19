// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "gpr/bo/LatticeBayesianCubature.h"

namespace {

using gpr::bo::LatticeBayesianCubature;
using gpr::bo::LatticeKernelSpec;
using Complex = std::complex<double>;

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kPi = 3.14159265358979323846;

LatticeKernelSpec makeSpec(int order, std::vector<double> shape, double scale,
                           double noise)
{
    LatticeKernelSpec spec;
    spec.order = order;
    spec.shape = Eigen::Map<Eigen::VectorXd>(
        shape.data(), static_cast<Eigen::Index>(shape.size()));
    spec.scale = scale;
    spec.noise_variance = noise;
    return spec;
}

Eigen::MatrixXd denseGram(const LatticeBayesianCubature& lattice)
{
    const Eigen::MatrixXd points = lattice.points();
    const auto& spec = lattice.spec();
    const Eigen::Index n = points.rows();
    Eigen::MatrixXd gram(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            gram(i, j) = spec.scale * LatticeBayesianCubature::kernel(
                                          spec.order, spec.shape,
                                          points.row(i).transpose() -
                                              points.row(j).transpose());
        }
    }
    gram.diagonal().array() += spec.noise_variance;
    return gram;
}

}  // namespace

TEST(LatticeBayesianCubature, TransformMatchesTheDefinition)
{
    std::mt19937_64 generator(7);
    std::normal_distribution<double> normal;
    for (const std::size_t n: {1u, 2u, 3u, 5u, 8u, 12u, 17u, 64u, 100u, 127u}) {
        std::vector<Complex> x(n);
        double norm = 0.0;
        for (Complex& v: x) {
            v = {normal(generator), normal(generator)};
            norm += std::norm(v);
        }
        norm = std::sqrt(norm);
        const auto fast = gpr::bo::discreteFourierTransform(x, false);
        // Reference in long double with exactly reduced phases.
        double worst = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            std::complex<long double> sum = 0.0L;
            for (std::size_t j = 0; j < n; ++j) {
                const long double angle =
                    -2.0L * 3.141592653589793238462643383279502884L *
                    static_cast<long double>((j * k) % n) /
                    static_cast<long double>(n);
                sum +=
                    std::complex<long double>(x[j].real(), x[j].imag()) *
                    std::complex<long double>(std::cos(angle), std::sin(angle));
            }
            worst = std::max(
                worst,
                std::abs(fast[k] - Complex(static_cast<double>(sum.real()),
                                           static_cast<double>(sum.imag()))));
        }
        // Rounding of an FFT grows like eps log2(n) times the norm.
        const double bound =
            64.0 * kEps * std::log2(static_cast<double>(n) + 2.0) * norm;
        EXPECT_LE(worst, bound) << "n=" << n;
        const auto back = gpr::bo::discreteFourierTransform(fast, true);
        double round_trip = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            round_trip = std::max(round_trip, std::abs(back[j] - x[j]));
        }
        EXPECT_LE(round_trip, bound / std::sqrt(static_cast<double>(n)) +
                                  64.0 * kEps * norm)
            << "n=" << n;
    }
}

TEST(LatticeBayesianCubature, BernoulliFactorIsTheFourierSeries)
{
    for (const int order: {1, 2, 3}) {
        const int terms = 400;
        const double tail =
            2.0 / ((2.0 * order - 1.0) * std::pow(terms, 2.0 * order - 1.0));
        for (const double t: {0.0, 0.13, 0.5, 0.77, 0.999}) {
            double series = 0.0;
            for (int h = 1; h <= terms; ++h) {
                series += 2.0 * std::cos(2.0 * kPi * h * t) /
                          std::pow(h, 2.0 * order);
            }
            EXPECT_NEAR(LatticeBayesianCubature::omega(order, t), series,
                        tail + 64.0 * kEps * terms)
                << "order " << order << " t " << t;
        }
        // Zero mean: omega_r is a polynomial of degree 2r <= 6 on [0, 1), so
        // four-point Gauss-Legendre quadrature (exact to degree seven)
        // integrates it to rounding.
        const double nodes[2] = {0.3399810435848563, 0.8611363115940526};
        const double weights[2] = {0.6521451548625461, 0.3478548451374538};
        double mean = 0.0;
        for (int i = 0; i < 2; ++i) {
            for (const double sign: {-1.0, 1.0}) {
                mean += 0.5 * weights[i] *
                        LatticeBayesianCubature::omega(
                            order, 0.5 * (1.0 + sign * nodes[i]));
            }
        }
        EXPECT_NEAR(
            mean, 0.0,
            256.0 * kEps * std::abs(LatticeBayesianCubature::omega(order, 0.0)))
            << "order " << order;
    }
}

TEST(LatticeBayesianCubature, CirculantSolveAndEigenvaluesAreExact)
{
    for (const long long n: {16LL, 13LL, 15LL}) {
        const std::vector<long long> z = {1, n == 15 ? 4 : 5};
        const auto spec = makeSpec(2, {0.7, 0.4}, 1.3, 1e-3);
        const LatticeBayesianCubature lattice(n, z, Eigen::Vector2d(0.21, 0.64),
                                              spec);
        const Eigen::MatrixXd gram = denseGram(lattice);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(gram);
        std::vector<double> circulant(lattice.eigenvalues().data(),
                                      lattice.eigenvalues().data() + n);
        std::sort(circulant.begin(), circulant.end());
        const double kappa =
            eigen.eigenvalues()[n - 1] / eigen.eigenvalues()[0];
        for (long long k = 0; k < n; ++k) {
            EXPECT_NEAR(circulant[static_cast<std::size_t>(k)],
                        eigen.eigenvalues()[k],
                        64.0 * kEps * eigen.eigenvalues()[n - 1])
                << "n=" << n << " k=" << k;
        }
        std::mt19937_64 generator(3);
        std::normal_distribution<double> normal;
        Eigen::VectorXd b(n);
        for (long long i = 0; i < n; ++i) {
            b[i] = normal(generator);
        }
        const Eigen::VectorXd fast = lattice.solve(b);
        const Eigen::VectorXd dense = gram.ldlt().solve(b);
        EXPECT_LT((fast - dense).norm(),
                  64.0 * kappa * kEps * dense.norm() + 64.0 * kEps)
            << "n=" << n;
        EXPECT_LT((gram * fast - b).norm(), 64.0 * kEps * kappa * b.norm());
    }
}

TEST(LatticeBayesianCubature, PosteriorMatchesTheDenseBayesSardFormulas)
{
    const long long n = 16;
    for (const double noise: {0.0, 2e-3}) {
        const auto spec = makeSpec(2, {0.6, 0.9}, 1.7, noise);
        const LatticeBayesianCubature lattice(n, {1, 7},
                                              Eigen::Vector2d(0.1, 0.3), spec);
        const Eigen::MatrixXd gram = denseGram(lattice);
        const Eigen::MatrixXd points = lattice.points();
        Eigen::VectorXd y(n);
        for (long long i = 0; i < n; ++i) {
            y[i] = std::exp(std::sin(2.0 * kPi * points(i, 0))) +
                   0.5 * std::cos(2.0 * kPi * points(i, 1));
        }
        const Eigen::LDLT<Eigen::MatrixXd> solver(gram);
        const Eigen::VectorXd z = Eigen::VectorXd::Constant(n, spec.scale);
        const Eigen::VectorXd ones = Eigen::VectorXd::Ones(n);
        const double kappa =
            lattice.eigenvalues().maxCoeff() / lattice.eigenvalues().minCoeff();
        const double tol = 64.0 * kappa * kEps;
        {
            const auto result = lattice.integrate(y, false);
            const double mean = z.dot(solver.solve(y));
            const double variance = spec.scale - z.dot(solver.solve(z));
            EXPECT_NEAR(result.mean, mean, tol * (std::abs(mean) + 1.0));
            EXPECT_NEAR(result.variance, variance, tol * spec.scale);
        }
        {
            const auto result = lattice.integrate(y, true);
            const double precision = ones.dot(solver.solve(ones));
            const double residual = 1.0 - ones.dot(solver.solve(z));
            const double mean =
                z.dot(solver.solve(y)) +
                residual * ones.dot(solver.solve(y)) / precision;
            const double variance = spec.scale - z.dot(solver.solve(z)) +
                                    residual * residual / precision;
            EXPECT_NEAR(result.mean, mean, tol * (std::abs(mean) + 1.0));
            EXPECT_NEAR(result.variance, variance, tol * spec.scale);
            // With a flat prior on the mean the estimator is the sample mean.
            EXPECT_NEAR(result.mean, y.mean(), tol * (std::abs(mean) + 1.0));
            EXPECT_NEAR(result.variance,
                        lattice.eigenvalues()[0] / n - spec.scale, 1e-13);
        }
        {
            // Restricted log marginal likelihood against the dense formula.
            const double precision = ones.dot(solver.solve(ones));
            const double beta = ones.dot(solver.solve(y)) / precision;
            const Eigen::VectorXd r = y - beta * ones;
            const double quadratic = r.dot(solver.solve(r));
            double log_det = 0.0;
            for (long long k = 0; k < n; ++k) {
                log_det += std::log(lattice.eigenvalues()[k]);
            }
            const double reference =
                -0.5 * (quadratic + log_det + std::log(precision) +
                        (n - 1.0) * std::log(2.0 * kPi));
            EXPECT_NEAR(lattice.logMarginalLikelihood(y, true), reference,
                        tol * (std::abs(reference) + 1.0));
            const double plain = -0.5 * (y.dot(solver.solve(y)) + log_det +
                                         n * std::log(2.0 * kPi));
            EXPECT_NEAR(lattice.logMarginalLikelihood(y, false), plain,
                        tol * (std::abs(plain) + 1.0));
        }
        {
            Eigen::VectorXd x(2);
            x << 0.37, 0.58;
            const auto prediction = lattice.predict(x, y, true);
            Eigen::VectorXd k(n);
            for (long long i = 0; i < n; ++i) {
                k[i] = spec.scale *
                       LatticeBayesianCubature::kernel(
                           spec.order, spec.shape,
                           x - Eigen::VectorXd(points.row(i).transpose()));
            }
            const double precision = ones.dot(solver.solve(ones));
            const double residual = 1.0 - ones.dot(solver.solve(k));
            const double beta = ones.dot(solver.solve(y)) / precision;
            const double mean = k.dot(solver.solve(y)) + residual * beta;
            const double variance =
                spec.scale *
                    LatticeBayesianCubature::kernel(spec.order, spec.shape,
                                                    Eigen::VectorXd::Zero(2)) -
                k.dot(solver.solve(k)) + residual * residual / precision;
            EXPECT_NEAR(prediction.mean, mean, tol * (std::abs(mean) + 1.0));
            EXPECT_NEAR(prediction.variance, variance,
                        tol * spec.scale + 1e-12);
        }
    }
}

TEST(LatticeBayesianCubature, WorstCaseErrorIsTheDualLatticeSum)
{
    // lambda_0 / n - 1 = sum over h != 0 in the dual lattice of
    // prod_d eta_d / |h_d|^(2r) (a coordinate with h_d = 0 contributes one).
    const long long n = 13;
    const std::vector<long long> z = {1, 5};
    const std::vector<double> shape = {0.8, 0.5};
    const int order = 3;
    const auto spec = makeSpec(order, shape, 1.0, 0.0);
    const LatticeBayesianCubature lattice(n, z, Eigen::Vector2d(0.0, 0.0),
                                          spec);
    double dual = 0.0;
    const int range = 300;
    for (int h1 = -range; h1 <= range; ++h1) {
        for (int h2 = -range; h2 <= range; ++h2) {
            if ((h1 == 0 && h2 == 0) || ((h1 * z[0] + h2 * z[1]) % n) != 0) {
                continue;
            }
            const double a =
                h1 == 0 ? 1.0 : shape[0] / std::pow(std::abs(h1), 2.0 * order);
            const double b =
                h2 == 0 ? 1.0 : shape[1] / std::pow(std::abs(h2), 2.0 * order);
            dual += a * b;
        }
    }
    // Truncation: frequencies beyond 300 in either coordinate contribute at
    // most the h-tail of the one-dimensional series times the other factor.
    const double one_dimensional_tail =
        2.0 * std::max(shape[0], shape[1]) / (5.0 * std::pow(range, 5.0));
    const double other =
        (1.0 + 2.0 * shape[0] * 1.0172) * (1.0 + 2.0 * shape[1] * 1.0172);
    EXPECT_NEAR(lattice.eigenvalues()[0] / n - 1.0, dual,
                4.0 * one_dimensional_tail * other + 64.0 * kEps);
}

TEST(LatticeBayesianCubature, ComponentByComponentBeatsArbitraryVectors)
{
    const long long n = 127;
    const Eigen::VectorXd shape = Eigen::VectorXd::Constant(3, 0.6);
    const auto z =
        LatticeBayesianCubature::constructGeneratingVector(n, 2, shape);
    ASSERT_EQ(z.size(), 3u);
    EXPECT_EQ(z[0], 1);
    auto squaredError = [&](const std::vector<long long>& vector) {
        const LatticeBayesianCubature lattice(
            n, vector, Eigen::VectorXd::Zero(3),
            makeSpec(2, {0.6, 0.6, 0.6}, 1.0, 0.0));
        return lattice.eigenvalues()[0] / n - 1.0;
    };
    const double chosen = squaredError(z);
    // Every generating vector (1, a, b) is no better than the CBC choice
    // in its own last coordinate, and the CBC value beats the average.
    double sum = 0.0;
    int count = 0;
    for (long long a = 1; a < n; a += 7) {
        for (long long b = 1; b < n; b += 11) {
            sum += squaredError({1, a, b});
            ++count;
        }
    }
    EXPECT_LT(chosen, sum / count);
    // Coordinate-wise minimality: replacing the last coordinate cannot help.
    for (long long b = 1; b < n; ++b) {
        EXPECT_LE(chosen, squaredError({z[0], z[1], b}) + 64.0 * kEps);
    }
}

TEST(LatticeBayesianCubature, PriorDrawCoverage)
{
    // Draw f = xi_0 + g at the nodes, where xi_0 ~ N(0, s^2) is the zero
    // mode (the integral) and g has the nonzero modes. Without a basis the
    // posterior is the exact conditional, so intervals are calibrated; the
    // flat-prior variant is more conservative.
    const long long n = 32;
    const auto spec = makeSpec(1, {0.5, 0.8}, 1.4, 1e-4);
    const LatticeBayesianCubature lattice(n, {1, 11}, Eigen::Vector2d(0.2, 0.7),
                                          spec);
    Eigen::MatrixXd covariance = denseGram(lattice);
    Eigen::MatrixXd zero_mode = Eigen::MatrixXd::Constant(n, n, spec.scale);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(covariance -
                                                         zero_mode);
    const Eigen::VectorXd root = eigen.eigenvalues().cwiseMax(0.0).cwiseSqrt();

    std::mt19937_64 generator(2026);
    std::normal_distribution<double> normal;
    const int replicates = 1000;
    int covered_exact = 0;
    int covered_flat = 0;
    double sum_z2 = 0.0;
    for (int r = 0; r < replicates; ++r) {
        const double xi0 = std::sqrt(spec.scale) * normal(generator);
        Eigen::VectorXd draw(n);
        for (long long i = 0; i < n; ++i) {
            draw[i] = root[i] * normal(generator);
        }
        Eigen::VectorXd y = eigen.eigenvectors() * draw;
        y.array() += xi0;
        // Observation noise.
        for (long long i = 0; i < n; ++i) {
            y[i] += std::sqrt(spec.noise_variance) * normal(generator);
        }
        const auto exact = lattice.integrate(y, false);
        const auto flat = lattice.integrate(y, true);
        const double z = (xi0 - exact.mean) / std::sqrt(exact.variance);
        covered_exact += std::abs(z) <= 1.959963984540054 ? 1 : 0;
        covered_flat += std::abs(xi0 - flat.mean) <=
                                1.959963984540054 * std::sqrt(flat.variance)
                            ? 1
                            : 0;
        sum_z2 += z * z;
        EXPECT_GE(flat.variance, exact.variance);
    }
    const double p = 0.95;
    const double band = 3.0 * std::sqrt(p * (1.0 - p) / replicates);
    EXPECT_NEAR(static_cast<double>(covered_exact) / replicates, p, band);
    EXPECT_GE(static_cast<double>(covered_flat) / replicates, p - band);
    EXPECT_NEAR(sum_z2 / replicates, 1.0, 3.0 * std::sqrt(2.0 / replicates));
}

TEST(LatticeBayesianCubature, RandomShiftReplicatesObeyTheWorstCaseBound)
{
    // f has one Fourier mode in the dual lattice (an alias, h1) and one
    // outside (h2). The sample mean over the shifted lattice then has error
    // a1 cos(2 pi h1 . shift + phi1), so its mean square over uniform shifts
    // is a1^2 / 2 = sum over dual h != 0 of |f_hat(h)|^2, and the squared
    // posterior standard deviation times the RKHS norm bounds it.
    const long long n = 16;
    const std::vector<long long> z = {1, 3};
    const int order = 2;
    const std::vector<double> shape = {0.9, 0.9};
    // h1 = (3, -1): 3 * 1 - 1 * 3 = 0 mod 16; h2 = (1, 0): 1 mod 16.
    const Eigen::Vector2d h1(3.0, -1.0);
    const Eigen::Vector2d h2(1.0, 0.0);
    const double a1 = 0.7;
    const double a2 = 0.4;
    const double phi1 = 0.3;
    const double phi2 = 1.1;
    auto f = [&](const Eigen::Vector2d& x) {
        return 2.0 + a1 * std::cos(2.0 * kPi * h1.dot(x) + phi1) +
               a2 * std::cos(2.0 * kPi * h2.dot(x) + phi2);
    };
    const auto spec = makeSpec(order, shape, 1.0, 0.0);
    std::mt19937_64 generator(99);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const int replicates = 4000;
    double sum = 0.0;
    double sum_square = 0.0;
    double posterior_variance = 0.0;
    for (int r = 0; r < replicates; ++r) {
        Eigen::Vector2d shift(uniform(generator), uniform(generator));
        const LatticeBayesianCubature lattice(n, z, shift, spec);
        const Eigen::MatrixXd points = lattice.points();
        Eigen::VectorXd y(n);
        for (long long i = 0; i < n; ++i) {
            y[i] = f(points.row(i).transpose());
        }
        const auto result = lattice.integrate(y, true);
        const double error = result.mean - 2.0;
        sum += error;
        sum_square += error * error;
        posterior_variance = result.variance;
    }
    const double mean_square = sum_square / replicates;
    const double expected = a1 * a1 / 2.0;
    // Mean of a1^2 cos^2 has relative standard error sqrt(1/2 / replicates)
    // times 2 for the variance of cos^2 (variance of cos^2 is 1/8).
    const double standard_error = a1 * a1 * std::sqrt(0.125 / replicates);
    EXPECT_NEAR(mean_square, expected, 4.0 * standard_error);
    EXPECT_NEAR(sum / replicates, 0.0, 4.0 * a1 / std::sqrt(2.0 * replicates));
    // RKHS norm squared of f - mean: |f_hat|^2 / K_hat over both modes, with
    // K_hat(h) = prod eta_d / |h_d|^(2r) (zero coordinates give one).
    auto khat = [&](const Eigen::Vector2d& h) {
        double value = 1.0;
        for (int d = 0; d < 2; ++d) {
            if (h[d] != 0.0) {
                value *= shape[static_cast<std::size_t>(d)] /
                         std::pow(std::abs(h[d]), 2.0 * order);
            }
        }
        return value;
    };
    const double norm_squared =
        2.0 * (a1 * a1 / 4.0) / khat(h1) + 2.0 * (a2 * a2 / 4.0) / khat(h2);
    EXPECT_LE(mean_square - 4.0 * standard_error,
              posterior_variance * norm_squared);
}

TEST(LatticeBayesianCubature, FitRaisesTheMarginalLikelihood)
{
    const long long n = 64;
    const Eigen::VectorXd shape = Eigen::VectorXd::Constant(2, 1.0);
    const auto z =
        LatticeBayesianCubature::constructGeneratingVector(n, 2, shape);
    const LatticeBayesianCubature probe(n, z, Eigen::Vector2d(0.1, 0.2),
                                        makeSpec(2, {1.0, 1.0}, 1.0, 1e-8));
    const Eigen::MatrixXd points = probe.points();
    Eigen::VectorXd y(n);
    for (long long i = 0; i < n; ++i) {
        y[i] = std::exp(std::cos(2.0 * kPi * points(i, 0))) *
               (1.0 + 0.3 * std::sin(2.0 * kPi * points(i, 1)));
    }
    const auto initial = makeSpec(2, {1.0, 1.0}, 1.0, 1e-8);
    const auto fitted = LatticeBayesianCubature::fit(n, z, y, initial);
    const LatticeBayesianCubature before(n, z, Eigen::Vector2d(0.1, 0.2),
                                         initial);
    const LatticeBayesianCubature after(n, z, Eigen::Vector2d(0.1, 0.2),
                                        fitted);
    EXPECT_GE(after.logMarginalLikelihood(y, true),
              before.logMarginalLikelihood(y, true));
    // Local optimality along each coordinate of the search.
    const double best = after.logMarginalLikelihood(y, true);
    for (const double factor: {0.9, 1.1}) {
        auto scaled = fitted;
        scaled.scale *= factor;
        EXPECT_GE(best, LatticeBayesianCubature(n, z, Eigen::Vector2d(0.1, 0.2),
                                                scaled)
                                .logMarginalLikelihood(y, true) -
                            1e-6);
        auto shaped = fitted;
        shaped.shape *= factor;
        EXPECT_GE(best, LatticeBayesianCubature(n, z, Eigen::Vector2d(0.1, 0.2),
                                                shaped)
                                .logMarginalLikelihood(y, true) -
                            1e-6);
    }
}
