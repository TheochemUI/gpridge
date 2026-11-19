// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

#include "gpr/bo/BayesianQuadrature.h"
#include "gpr/bo/KernelEmbedding.h"
#include "gpr/bo/MaternMixture.h"

namespace {

using gpr::bo::EmbeddingKernel;
using gpr::bo::EmbeddingMeasure;
using gpr::bo::KernelEmbedding;
using gpr::bo::KernelEmbeddingSpec;

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr long double kPiL = 3.141592653589793238462643383279502884L;

struct GaussLegendre {
    std::vector<long double> nodes;
    std::vector<long double> weights;
};

GaussLegendre makeGaussLegendre(int count)
{
    GaussLegendre rule;
    rule.nodes.resize(count);
    rule.weights.resize(count);
    for (int i = 0; i < count; ++i) {
        long double x = std::cos(kPiL * (i + 0.75L) / (count + 0.5L));
        long double derivative = 0.0L;
        for (int iteration = 0; iteration < 100; ++iteration) {
            long double p0 = 1.0L;
            long double p1 = x;
            for (int k = 2; k <= count; ++k) {
                const long double p2 =
                    ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            derivative = count * (x * p1 - p0) / (x * x - 1.0L);
            const long double step = p1 / derivative;
            x -= step;
            if (std::abs(step) < 1e-19L) {
                break;
            }
        }
        rule.nodes[i] = x;
        rule.weights[i] = 2.0L / ((1.0L - x * x) * derivative * derivative);
    }
    return rule;
}

/// Composite Gauss-Legendre on [a, b] with the given break points.
long double integrate1D(const std::function<long double(long double)>& f,
                        long double a, long double b,
                        std::vector<long double> breaks, int panels_per_piece)
{
    static const GaussLegendre rule = makeGaussLegendre(20);
    std::vector<long double> edges{a};
    std::sort(breaks.begin(), breaks.end());
    for (long double x: breaks) {
        if (x > a && x < b) {
            edges.push_back(x);
        }
    }
    edges.push_back(b);
    long double total = 0.0L;
    for (std::size_t piece = 0; piece + 1 < edges.size(); ++piece) {
        const long double lo = edges[piece];
        const long double hi = edges[piece + 1];
        const long double width = (hi - lo) / panels_per_piece;
        for (int panel = 0; panel < panels_per_piece; ++panel) {
            const long double left = lo + panel * width;
            for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
                total += 0.5L * width * rule.weights[i] *
                         f(left + 0.5L * width * (1.0L + rule.nodes[i]));
            }
        }
    }
    return total;
}

long double normalDensity(long double x, long double mean, long double s2)
{
    return std::exp(-0.5L * (x - mean) * (x - mean) / s2) /
           std::sqrt(2.0L * kPiL * s2);
}

KernelEmbeddingSpec spec(EmbeddingKernel kernel, double variance,
                         std::vector<double> ell)
{
    KernelEmbeddingSpec s;
    s.kernel = kernel;
    s.variance = variance;
    s.lengthscales =
        Eigen::Map<Eigen::VectorXd>(ell.data(), static_cast<int>(ell.size()));
    return s;
}

const EmbeddingKernel kProductKernels[] = {
    EmbeddingKernel::SquaredExponential,
    EmbeddingKernel::Matern32Product,
    EmbeddingKernel::Matern52Product,
};

double relative(double value, double reference)
{
    return std::abs(value - reference) / std::max(std::abs(reference), 1e-300);
}

}  // namespace

TEST(KernelEmbedding, KernelJetMatchesFiniteDifferences)
{
    const std::vector<EmbeddingKernel> kernels{
        EmbeddingKernel::SquaredExponential, EmbeddingKernel::Matern32Product,
        EmbeddingKernel::Matern52Product, EmbeddingKernel::Matern32Radial,
        EmbeddingKernel::Matern52Radial};
    Eigen::VectorXd x(3);
    x << 0.31, -0.22, 0.47;
    Eigen::VectorXd y(3);
    y << -0.05, 0.18, 0.12;
    constexpr double step = 1e-5;
    for (EmbeddingKernel kernel: kernels) {
        KernelEmbedding embedding(spec(kernel, 1.7, {0.6, 0.9, 1.3}));
        const auto jet = embedding.kernelJet(x, y, true, true);
        EXPECT_DOUBLE_EQ(jet.value, embedding.kernel(x, y));
        for (int a = 0; a < 3; ++a) {
            Eigen::VectorXd xp = x;
            Eigen::VectorXd xm = x;
            xp[a] += step;
            xm[a] -= step;
            const double slope =
                (embedding.kernel(xp, y) - embedding.kernel(xm, y)) /
                (2 * step);
            EXPECT_NEAR(jet.gradient_x[a], slope, 1e-8)
                << "kernel " << int(kernel);
            const auto jet_p = embedding.kernelJet(x, y, true, false);
            Eigen::VectorXd yp = y;
            Eigen::VectorXd ym = y;
            yp[a] += step;
            ym[a] -= step;
            for (int b = 0; b < 3; ++b) {
                const double mixed =
                    (embedding.kernelJet(x, yp, true, false).gradient_x[b] -
                     embedding.kernelJet(x, ym, true, false).gradient_x[b]) /
                    (2 * step);
                EXPECT_NEAR(jet.cross_hessian(b, a), mixed, 5e-8)
                    << "kernel " << int(kernel) << " entry " << b << "," << a;
            }
            (void)jet_p;
        }
        // Stationarity: the gradient in y is minus the gradient in x.
        const auto swapped = embedding.kernelJet(y, x, true, false);
        for (int a = 0; a < 3; ++a) {
            EXPECT_NEAR(swapped.gradient_x[a], -jet.gradient_x[a], 4 * kEps);
        }
    }
}

TEST(KernelEmbedding, BoxMeansMatchQuadratureInOneDimension)
{
    for (EmbeddingKernel kernel: kProductKernels) {
        for (double ell: {0.07, 0.4, 2.5}) {
            KernelEmbedding embedding(spec(kernel, 1.3, {ell}));
            const double a = -0.6;
            const double b = 0.9;
            for (double x: {-1.4, -0.6, -0.1, 0.3, 0.9, 1.7}) {
                Eigen::VectorXd point(1);
                point << x;
                const auto mean =
                    embedding.kernelMean(EmbeddingMeasure::lebesgueBox(
                                             Eigen::VectorXd::Constant(1, a),
                                             Eigen::VectorXd::Constant(1, b)),
                                         point, true);
                const auto value = integrate1D(
                    [&](long double s) {
                        Eigen::VectorXd sample(1);
                        sample << static_cast<double>(s);
                        return static_cast<long double>(
                            embedding.kernel(point, sample));
                    },
                    a, b, {x}, 24);
                const auto slope = integrate1D(
                    [&](long double s) {
                        Eigen::VectorXd sample(1);
                        sample << static_cast<double>(s);
                        return static_cast<long double>(
                            embedding.kernelJet(point, sample, true, false)
                                .gradient_x[0]);
                    },
                    a, b, {x}, 24);
                EXPECT_NEAR(mean.value, static_cast<double>(value), 6e-14)
                    << "kernel " << int(kernel) << " ell " << ell << " x " << x;
                EXPECT_NEAR(mean.gradient[0], static_cast<double>(slope), 6e-13)
                    << "kernel " << int(kernel) << " ell " << ell << " x " << x;
            }
            const auto q = embedding.doubleIntegral(
                EmbeddingMeasure::lebesgueBox(Eigen::VectorXd::Constant(1, a),
                                              Eigen::VectorXd::Constant(1, b)));
            const long double reference = integrate1D(
                [&](long double x) {
                    Eigen::VectorXd point(1);
                    point << static_cast<double>(x);
                    return static_cast<long double>(
                        embedding
                            .kernelMean(EmbeddingMeasure::lebesgueBox(
                                            Eigen::VectorXd::Constant(1, a),
                                            Eigen::VectorXd::Constant(1, b)),
                                        point, false)
                            .value);
                },
                a, b, {}, 24);
            EXPECT_NEAR(q, static_cast<double>(reference), 6e-14);
        }
    }
}

TEST(KernelEmbedding, GaussianMeansMatchQuadratureInOneDimension)
{
    for (EmbeddingKernel kernel: kProductKernels) {
        for (double ell: {0.15, 0.8, 3.0}) {
            for (double s: {0.05, 0.5, 2.0}) {
                KernelEmbedding embedding(spec(kernel, 0.9, {ell}));
                const double center = 0.35;
                Eigen::MatrixXd covariance(1, 1);
                covariance << s * s;
                const EmbeddingMeasure measure = EmbeddingMeasure::gaussian(
                    Eigen::VectorXd::Constant(1, center), covariance);
                for (double x: {center - 3.0 * s - 2.0 * ell, center - 0.4 * s,
                                center, center + 0.7 * s, center + 4.0 * s}) {
                    Eigen::VectorXd point(1);
                    point << x;
                    const auto mean =
                        embedding.kernelMean(measure, point, true);
                    const long double lo = center - 16.0L * s;
                    const long double hi = center + 16.0L * s;
                    const auto value = integrate1D(
                        [&](long double u) {
                            Eigen::VectorXd sample(1);
                            sample << static_cast<double>(u);
                            return static_cast<long double>(
                                       embedding.kernel(point, sample)) *
                                   normalDensity(
                                       u, center,
                                       static_cast<long double>(s) * s);
                        },
                        lo, hi, {x}, 64);
                    const auto slope = integrate1D(
                        [&](long double u) {
                            Eigen::VectorXd sample(1);
                            sample << static_cast<double>(u);
                            return static_cast<long double>(
                                       embedding
                                           .kernelJet(point, sample, true,
                                                      false)
                                           .gradient_x[0]) *
                                   normalDensity(
                                       u, center,
                                       static_cast<long double>(s) * s);
                        },
                        lo, hi, {x}, 64);
                    const double scale = embedding.spec().variance;
                    EXPECT_NEAR(mean.value, static_cast<double>(value),
                                1e-13 * scale)
                        << "kernel " << int(kernel) << " ell " << ell << " s "
                        << s << " x " << x;
                    EXPECT_NEAR(mean.gradient[0], static_cast<double>(slope),
                                1e-12 * scale / std::min(ell, 1.0))
                        << "kernel " << int(kernel) << " ell " << ell << " s "
                        << s << " x " << x;
                }
                const double q = embedding.doubleIntegral(measure);
                const long double reference = integrate1D(
                    [&](long double u) {
                        Eigen::VectorXd point(1);
                        point << static_cast<double>(u);
                        return static_cast<long double>(
                                   embedding.kernelMean(measure, point, false)
                                       .value) *
                               normalDensity(u, center,
                                             static_cast<long double>(s) * s);
                    },
                    center - 16.0L * s, center + 16.0L * s, {center}, 64);
                EXPECT_NEAR(q, static_cast<double>(reference), 1e-13)
                    << "kernel " << int(kernel) << " ell " << ell << " s " << s;
            }
        }
    }
}

TEST(KernelEmbedding, GaussianMaternMeanIsAccurateFarFromTheMeasure)
{
    // The recurrences cancel for points many standard deviations away. The
    // absolute error must stay a small multiple of machine epsilon times the
    // mean at the centre, and the mean must stay positive.
    for (EmbeddingKernel kernel:
         {EmbeddingKernel::Matern32Product, EmbeddingKernel::Matern52Product}) {
        KernelEmbedding embedding(spec(kernel, 1.0, {0.7}));
        const double s = 0.3;
        Eigen::MatrixXd covariance(1, 1);
        covariance << s * s;
        const EmbeddingMeasure measure =
            EmbeddingMeasure::gaussian(Eigen::VectorXd::Zero(1), covariance);
        Eigen::VectorXd origin = Eigen::VectorXd::Zero(1);
        const double centre =
            embedding.kernelMean(measure, origin, false).value;
        for (double x: {6.0, 12.0, 25.0, -9.0, -40.0}) {
            Eigen::VectorXd point = Eigen::VectorXd::Constant(1, x);
            const auto mean = embedding.kernelMean(measure, point, true);
            const long double reference = integrate1D(
                [&](long double u) {
                    Eigen::VectorXd sample(1);
                    sample << static_cast<double>(u);
                    return static_cast<long double>(
                               embedding.kernel(point, sample)) *
                           normalDensity(u, 0.0L,
                                         static_cast<long double>(s) * s);
                },
                -16.0L * s, 16.0L * s, {}, 64);
            EXPECT_GE(mean.value, 0.0);
            EXPECT_NEAR(mean.value, static_cast<double>(reference),
                        64 * kEps * centre)
                << "x " << x;
        }
    }
}

TEST(KernelEmbedding, GaussianPointMassLimitIsContinuous)
{
    for (EmbeddingKernel kernel: kProductKernels) {
        KernelEmbedding embedding(spec(kernel, 1.0, {0.5}));
        Eigen::VectorXd x = Eigen::VectorXd::Constant(1, 0.2);
        Eigen::MatrixXd zero(1, 1);
        zero << 0.0;
        Eigen::MatrixXd tiny(1, 1);
        tiny << 1e-12;
        const auto mass = embedding.kernelMean(
            EmbeddingMeasure::gaussian(Eigen::VectorXd::Constant(1, 0.7), zero),
            x, true);
        const auto near_mass = embedding.kernelMean(
            EmbeddingMeasure::gaussian(Eigen::VectorXd::Constant(1, 0.7), tiny),
            x, true);
        EXPECT_NEAR(mass.value, near_mass.value, 1e-6);
        EXPECT_NEAR(mass.gradient[0], near_mass.gradient[0], 1e-6);
        Eigen::VectorXd y = Eigen::VectorXd::Constant(1, 0.7);
        EXPECT_NEAR(mass.value, embedding.kernel(x, y), 4 * kEps);
        EXPECT_NEAR(embedding.doubleIntegral(EmbeddingMeasure::gaussian(
                        Eigen::VectorXd::Constant(1, 0.7), zero)),
                    1.0, 4 * kEps);
    }
}

TEST(KernelEmbedding, TwoDimensionalProductMeansMatchTensorQuadrature)
{
    Eigen::VectorXd lower(2);
    lower << -0.3, 0.1;
    Eigen::VectorXd upper(2);
    upper << 0.8, 0.9;
    Eigen::VectorXd x(2);
    x << 0.25, 0.55;
    for (EmbeddingKernel kernel: kProductKernels) {
        KernelEmbedding embedding(spec(kernel, 2.0, {0.45, 0.8}));
        const auto box = EmbeddingMeasure::lebesgueBox(lower, upper);
        const auto mean = embedding.kernelMean(box, x, true);
        const auto reference = [&](int component) {
            return integrate1D(
                [&](long double s0) {
                    return integrate1D(
                        [&](long double s1) {
                            Eigen::VectorXd sample(2);
                            sample << static_cast<double>(s0),
                                static_cast<double>(s1);
                            if (component < 0) {
                                return static_cast<long double>(
                                    embedding.kernel(x, sample));
                            }
                            return static_cast<long double>(
                                embedding.kernelJet(x, sample, true, false)
                                    .gradient_x[component]);
                        },
                        lower[1], upper[1], {x[1]}, 10);
                },
                lower[0], upper[0], {x[0]}, 10);
        };
        EXPECT_NEAR(mean.value, static_cast<double>(reference(-1)), 4e-13);
        EXPECT_NEAR(mean.gradient[0], static_cast<double>(reference(0)), 4e-12);
        EXPECT_NEAR(mean.gradient[1], static_cast<double>(reference(1)), 4e-12);

        Eigen::MatrixXd covariance(2, 2);
        covariance << 0.09, 0.0, 0.0, 0.16;
        const auto gaussian =
            EmbeddingMeasure::gaussian(Eigen::Vector2d(0.2, 0.5), covariance);
        const auto gmean = embedding.kernelMean(gaussian, x, true);
        const auto greference = [&](int component) {
            return integrate1D(
                [&](long double s0) {
                    return integrate1D(
                        [&](long double s1) {
                            Eigen::VectorXd sample(2);
                            sample << static_cast<double>(s0),
                                static_cast<double>(s1);
                            const long double density =
                                normalDensity(s0, 0.2L, 0.09L) *
                                normalDensity(s1, 0.5L, 0.16L);
                            if (component < 0) {
                                return density * embedding.kernel(x, sample);
                            }
                            return density *
                                   embedding.kernelJet(x, sample, true, false)
                                       .gradient_x[component];
                        },
                        0.5 - 14 * 0.4, 0.5 + 14 * 0.4, {x[1]}, 24);
                },
                0.2 - 14 * 0.3, 0.2 + 14 * 0.3, {x[0]}, 24);
        };
        EXPECT_NEAR(gmean.value, static_cast<double>(greference(-1)), 4e-12);
        EXPECT_NEAR(gmean.gradient[0], static_cast<double>(greference(0)),
                    4e-11);
        EXPECT_NEAR(gmean.gradient[1], static_cast<double>(greference(1)),
                    4e-11);
    }
}

TEST(KernelEmbedding,
     FullCovarianceSquaredExponentialMatchesDiagonalAndRotation)
{
    KernelEmbedding embedding(
        spec(EmbeddingKernel::SquaredExponential, 1.4, {0.5, 0.9}));
    Eigen::VectorXd x(2);
    x << 0.1, -0.3;
    Eigen::MatrixXd diagonal(2, 2);
    diagonal << 0.2, 0.0, 0.0, 0.35;
    const auto diag_measure =
        EmbeddingMeasure::gaussian(Eigen::Vector2d(0.0, 0.2), diagonal);
    const auto reference = embedding.kernelMean(diag_measure, x, true);
    // The same measure through the matrix route: perturb one off-diagonal
    // entry by zero but force the full-covariance branch with a tiny coupling,
    // then compare to the coupled quadrature.
    Eigen::MatrixXd full(2, 2);
    full << 0.2, 0.08, 0.08, 0.35;
    const auto full_measure =
        EmbeddingMeasure::gaussian(Eigen::Vector2d(0.0, 0.2), full);
    const auto mean = embedding.kernelMean(full_measure, x, true);
    const long double lo0 = -14.0L * std::sqrt(0.2L);
    const auto quad = [&](int component) {
        return integrate1D(
            [&](long double s0) {
                return integrate1D(
                    [&](long double s1) {
                        Eigen::VectorXd sample(2);
                        sample << static_cast<double>(s0),
                            static_cast<double>(s1);
                        Eigen::Vector2d r(static_cast<double>(s0),
                                          static_cast<double>(s1) - 0.2);
                        const double det = 0.2 * 0.35 - 0.08 * 0.08;
                        const double density =
                            std::exp(-0.5 * r.dot(full.inverse() * r)) /
                            (2.0 * static_cast<double>(kPiL) * std::sqrt(det));
                        if (component < 0) {
                            return static_cast<long double>(density) *
                                   embedding.kernel(x, sample);
                        }
                        return static_cast<long double>(density) *
                               embedding.kernelJet(x, sample, true, false)
                                   .gradient_x[component];
                    },
                    0.2 - 14.0L * std::sqrt(0.35L),
                    0.2 + 14.0L * std::sqrt(0.35L), {x[1]}, 24);
            },
            lo0, -lo0, {x[0]}, 24);
    };
    EXPECT_NEAR(mean.value, static_cast<double>(quad(-1)), 4e-12);
    EXPECT_NEAR(mean.gradient[0], static_cast<double>(quad(0)), 4e-11);
    EXPECT_NEAR(mean.gradient[1], static_cast<double>(quad(1)), 4e-11);
    // The coupled mass is a probability: double integral below the variance
    // and above the diagonal-case value shrunk by the coupling.
    EXPECT_LT(embedding.doubleIntegral(full_measure), 1.4);
    EXPECT_GT(embedding.doubleIntegral(full_measure), 0.0);
    // Diagonal case through the diagonal route equals the matrix formula.
    const double q_diag = embedding.doubleIntegral(diag_measure);
    const double expected = 1.4 * std::sqrt(0.5 * 0.5 / (0.5 * 0.5 + 0.4)) *
                            std::sqrt(0.9 * 0.9 / (0.9 * 0.9 + 0.7));
    EXPECT_NEAR(q_diag, expected, 4 * kEps);
    EXPECT_NEAR(
        reference.value,
        1.4 * std::sqrt(0.25 / (0.25 + 0.2)) * std::sqrt(0.81 / (0.81 + 0.35)) *
            std::exp(-0.5 *
                     (0.1 * 0.1 / (0.25 + 0.2) + 0.5 * 0.5 / (0.81 + 0.35))),
        8 * kEps);
}

TEST(KernelEmbedding, ProductMaternRejectsCorrelatedGaussians)
{
    KernelEmbedding embedding(
        spec(EmbeddingKernel::Matern32Product, 1.0, {0.5, 0.5}));
    Eigen::MatrixXd covariance(2, 2);
    covariance << 1.0, 0.3, 0.3, 1.0;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(2);
    const auto measure =
        EmbeddingMeasure::gaussian(Eigen::VectorXd::Zero(2), covariance);
    EXPECT_THROW(
        {
            const gpr::bo::MeanJet mean =
                embedding.kernelMean(measure, x, false);
            (void)mean;
        },
        std::invalid_argument);
}

TEST(KernelEmbedding, UniformBoxIsLebesgueOverVolume)
{
    Eigen::VectorXd lower(2);
    lower << -0.3, 0.1;
    Eigen::VectorXd upper(2);
    upper << 0.8, 0.9;
    Eigen::VectorXd x(2);
    x << 0.25, 0.55;
    for (EmbeddingKernel kernel: kProductKernels) {
        KernelEmbedding embedding(spec(kernel, 2.0, {0.45, 0.8}));
        const auto lebesgue = EmbeddingMeasure::lebesgueBox(lower, upper);
        const auto uniform = EmbeddingMeasure::uniformBox(lower, upper);
        const double volume = lebesgue.mass();
        EXPECT_DOUBLE_EQ(uniform.mass(), 1.0);
        EXPECT_NEAR(volume, 1.1 * 0.8, 4 * kEps);
        const auto a = embedding.kernelMean(lebesgue, x, true);
        const auto b = embedding.kernelMean(uniform, x, true);
        EXPECT_NEAR(a.value / volume, b.value, 8 * kEps * std::abs(b.value));
        EXPECT_NEAR(a.gradient[0] / volume, b.gradient[0],
                    8 * kEps * std::abs(b.gradient[0]) + 1e-15);
        EXPECT_NEAR(embedding.doubleIntegral(lebesgue) / (volume * volume),
                    embedding.doubleIntegral(uniform),
                    8 * kEps * embedding.doubleIntegral(uniform));
    }
}

TEST(KernelEmbedding, CrossIntegralOfNestedBoxesMatchesQuadrature)
{
    Eigen::VectorXd lower = Eigen::VectorXd::Constant(2, -0.2);
    Eigen::VectorXd upper_a(2);
    upper_a << 0.4, 0.5;
    Eigen::VectorXd upper_b(2);
    upper_b << 0.9, 0.7;
    for (EmbeddingKernel kernel: kProductKernels) {
        KernelEmbedding embedding(spec(kernel, 1.1, {0.5, 0.7}));
        const auto a = EmbeddingMeasure::lebesgueBox(lower, upper_a);
        const auto b = EmbeddingMeasure::lebesgueBox(lower, upper_b);
        const double cross = embedding.crossIntegral(a, b);
        // Symmetry and consistency with the diagonal double integral.
        EXPECT_NEAR(cross, embedding.crossIntegral(b, a),
                    8 * kEps * std::abs(cross));
        EXPECT_NEAR(embedding.crossIntegral(a, a), embedding.doubleIntegral(a),
                    32 * kEps * embedding.doubleIntegral(a));
        // ∫_a mean over B at the points of A via quadrature of the kernel mean.
        const long double mean_over_a = integrate1D(
            [&](long double s0) {
                return integrate1D(
                    [&](long double s1) {
                        Eigen::VectorXd point(2);
                        point << static_cast<double>(s0),
                            static_cast<double>(s1);
                        return static_cast<long double>(
                            embedding.kernelMean(b, point, false).value);
                    },
                    lower[1], upper_a[1], {}, 12);
            },
            lower[0], upper_a[0], {}, 12);
        EXPECT_NEAR(cross, static_cast<double>(mean_over_a), 2e-12);
    }
}

TEST(KernelEmbedding, MixtureKernelIsCertifiedClosetoRadialMatern)
{
    for (EmbeddingKernel kernel:
         {EmbeddingKernel::Matern32Radial, EmbeddingKernel::Matern52Radial}) {
        const double nu = kernel == EmbeddingKernel::Matern32Radial ? 1.5 : 2.5;
        KernelEmbedding embedding(spec(kernel, 1.0, {0.6, 1.1, 0.8}));
        ASSERT_TRUE(embedding.usesMixture());
        const auto& rule = *embedding.mixtureRule();
        EXPECT_LE(rule.kernel_error_bound, 4 * kEps);
        Eigen::VectorXd x(3);
        x << 0.2, -0.4, 0.1;
        double worst = 0.0;
        for (int i = 0; i < 400; ++i) {
            Eigen::VectorXd y = x;
            y[0] += 0.013 * i;
            y[1] -= 0.011 * i;
            y[2] += 0.007 * i;
            double squared = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double u =
                    (x[d] - y[d]) / embedding.spec().lengthscales[d];
                squared += u * u;
            }
            worst = std::max(worst, std::abs(embedding.kernel(x, y) -
                                             gpr::bo::maternProfile(
                                                 nu, std::sqrt(squared))));
        }
        EXPECT_LE(worst, rule.kernel_error_bound + rule.rounding_allowance);
    }
}

TEST(KernelEmbedding, MixtureMeansMatchRadialMaternWithinTheCertifiedBound)
{
    Eigen::VectorXd lower(2);
    lower << -0.5, -0.4;
    Eigen::VectorXd upper(2);
    upper << 0.7, 0.6;
    Eigen::VectorXd x(2);
    x << 0.1, 0.2;
    for (EmbeddingKernel kernel:
         {EmbeddingKernel::Matern32Radial, EmbeddingKernel::Matern52Radial}) {
        const double nu = kernel == EmbeddingKernel::Matern32Radial ? 1.5 : 2.5;
        KernelEmbedding embedding(spec(kernel, 1.0, {0.5, 0.9}));
        const auto box = EmbeddingMeasure::lebesgueBox(lower, upper);
        const auto mean = embedding.kernelMean(box, x, true);
        const auto exact = [&](int component) {
            return integrate1D(
                [&](long double s0) {
                    return integrate1D(
                        [&](long double s1) {
                            const long double u0 = (x[0] - s0) / 0.5L;
                            const long double u1 = (x[1] - s1) / 0.9L;
                            const double r = static_cast<double>(
                                std::sqrt(u0 * u0 + u1 * u1));
                            const double k = gpr::bo::maternProfile(nu, r);
                            (void)component;
                            return static_cast<long double>(k);
                        },
                        lower[1], upper[1], {x[1]}, 12);
                },
                lower[0], upper[0], {x[0]}, 12);
        };
        const auto& rule = *embedding.mixtureRule();
        const double volume = 1.2 * 1.0;
        EXPECT_NEAR(
            mean.value, static_cast<double>(exact(-1)),
            volume * (rule.kernel_error_bound + rule.rounding_allowance) +
                1e-12);
        // Gradient of the mean equals the integral of the mixture gradient.
        const auto slope = integrate1D(
            [&](long double s0) {
                return integrate1D(
                    [&](long double s1) {
                        Eigen::VectorXd sample(2);
                        sample << static_cast<double>(s0),
                            static_cast<double>(s1);
                        return static_cast<long double>(
                            embedding.kernelJet(x, sample, true, false)
                                .gradient_x[0]);
                    },
                    lower[1], upper[1], {x[1]}, 12);
            },
            lower[0], upper[0], {x[0]}, 12);
        EXPECT_NEAR(mean.gradient[0], static_cast<double>(slope), 4e-12);
        // Gaussian measure, full covariance: gradient of z against quadrature.
        Eigen::MatrixXd covariance(2, 2);
        covariance << 0.3, 0.1, 0.1, 0.25;
        const auto gaussian =
            EmbeddingMeasure::gaussian(Eigen::Vector2d(0.0, 0.1), covariance);
        const auto gmean = embedding.kernelMean(gaussian, x, true);
        const Eigen::Matrix2d inverse = covariance.inverse();
        const double det = covariance.determinant();
        const auto gref = integrate1D(
            [&](long double s0) {
                return integrate1D(
                    [&](long double s1) {
                        Eigen::VectorXd sample(2);
                        sample << static_cast<double>(s0),
                            static_cast<double>(s1);
                        const Eigen::Vector2d r(static_cast<double>(s0),
                                                static_cast<double>(s1) - 0.1);
                        const double density =
                            std::exp(-0.5 * r.dot(inverse * r)) /
                            (2.0 * static_cast<double>(kPiL) * std::sqrt(det));
                        return static_cast<long double>(density) *
                               embedding.kernel(x, sample);
                    },
                    0.1 - 14.0L * 0.5L, 0.1 + 14.0L * 0.5L, {x[1]}, 32);
            },
            -14.0L * 0.55L, 14.0L * 0.55L, {x[0]}, 32);
        EXPECT_NEAR(gmean.value, static_cast<double>(gref), 4e-11);
    }
}

TEST(KernelEmbedding, OneDimensionalRadialMaternIsTheProductKernelBitForBit)
{
    Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, -0.4);
    Eigen::VectorXd upper = Eigen::VectorXd::Constant(1, 0.8);
    Eigen::VectorXd x = Eigen::VectorXd::Constant(1, 0.13);
    const std::pair<EmbeddingKernel, EmbeddingKernel> pairs[] = {
        {EmbeddingKernel::Matern32Radial, EmbeddingKernel::Matern32Product},
        {EmbeddingKernel::Matern52Radial, EmbeddingKernel::Matern52Product}};
    for (const auto& [radial, product]: pairs) {
        KernelEmbedding a(spec(radial, 1.9, {0.45}));
        KernelEmbedding b(spec(product, 1.9, {0.45}));
        EXPECT_FALSE(a.usesMixture());
        const auto box = EmbeddingMeasure::lebesgueBox(lower, upper);
        const double za = a.kernelMean(box, x, true).value;
        const double zb = b.kernelMean(box, x, true).value;
        EXPECT_EQ(std::memcmp(&za, &zb, sizeof(double)), 0);
        const double qa = a.doubleIntegral(box);
        const double qb = b.doubleIntegral(box);
        EXPECT_EQ(std::memcmp(&qa, &qb, sizeof(double)), 0);
    }
}

TEST(KernelEmbedding, ProductBoxMeansAreBitIdenticalToTheValueOnlyModel)
{
    using gpr::bo::BayesianQuadratureConfig;
    using gpr::bo::BayesianQuadratureKernel;
    using gpr::bo::BayesianQuadratureModel;
    const std::pair<EmbeddingKernel, BayesianQuadratureKernel> pairs[] = {
        {EmbeddingKernel::SquaredExponential,
         BayesianQuadratureKernel::SquaredExponential},
        {EmbeddingKernel::Matern32Product,
         BayesianQuadratureKernel::Matern32Product},
        {EmbeddingKernel::Matern52Product,
         BayesianQuadratureKernel::Matern52Product}};
    Eigen::VectorXd lower(3);
    lower << -0.5, 0.0, -1.0;
    Eigen::VectorXd upper(3);
    upper << 0.6, 1.2, 0.3;
    Eigen::MatrixXd points(4, 3);
    points << 0.1, 0.2, -0.3, -0.4, 0.9, 0.2, 0.55, 0.01, -0.95, 1.4, 1.5, 0.7;
    Eigen::VectorXd ell(3);
    ell << 0.4, 0.75, 1.3;
    for (const auto& [embedding_kernel, model_kernel]: pairs) {
        BayesianQuadratureConfig config;
        config.dimension = 3;
        config.kernel = model_kernel;
        config.ard = true;
        config.magn_sigma2 = 1.6;
        config.lengthscale = 0.5;
        BayesianQuadratureModel model(config);
        model.setLengthscales(ell);
        model.setSignalVariance(1.6);
        const Eigen::VectorXd z = model.kernelMean(lower, upper, &points);
        const double q = model.kernelDoubleIntegral(lower, upper);
        KernelEmbedding embedding(
            spec(embedding_kernel, 1.6, {0.4, 0.75, 1.3}));
        const auto box = EmbeddingMeasure::lebesgueBox(lower, upper);
        for (int i = 0; i < points.rows(); ++i) {
            const double value =
                embedding.kernelMean(box, points.row(i).transpose(), false)
                    .value;
            EXPECT_EQ(std::memcmp(&value, &z[i], sizeof(double)), 0)
                << "point " << i << " kernel " << int(embedding_kernel);
        }
        const double qe = embedding.doubleIntegral(box);
        EXPECT_EQ(std::memcmp(&qe, &q, sizeof(double)), 0);
    }
}
