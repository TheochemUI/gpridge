// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "FreeEnergyTestData.h"
#include "gpr/bo/FreeEnergySurrogate.h"

namespace {

using gpr::bo::FreeEnergyObservations;
using gpr::bo::FreeEnergySurrogate;
using gpr::bo::FreeEnergySurrogateConfig;
using gpr::bo::KramersRateConfig;
using gpr::bo::KramersRateSummary;

using RealMatrix = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
using RealVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;

const double kPi = std::acos(-1.0);

KramersRateConfig rateConfig(int samples, std::uint64_t seed, int dimension = 1)
{
    KramersRateConfig config;
    config.posterior_samples = samples;
    config.seed = seed;
    config.beta = 1.0;
    config.diffusion = Eigen::VectorXd::Ones(dimension);
    return config;
}

/// Dense long-double posterior of F and its Hessian entries on a path,
/// assembled from closed-form covariances at the fitted hyperparameters.
struct ReferencePosterior {
    RealVector mean;
    RealMatrix covariance;
};

using Operand = std::pair<Eigen::VectorXd, std::vector<int>>;

ReferencePosterior referencePosterior(const FreeEnergySurrogate& surrogate,
                                      const FreeEnergyObservations& data,
                                      const Eigen::MatrixXd& path)
{
    const int d = surrogate.dimension();
    const auto& config = surrogate.config();
    const double added = config.noise_variance + config.jitter_variance;
    std::vector<Operand> train;
    std::vector<long double> targets;
    std::vector<long double> noise;
    for (Eigen::Index i = 0; i < data.points.rows(); ++i) {
        train.push_back({data.points.row(i).transpose(), {}});
        targets.push_back(static_cast<long double>(data.values[i]) -
                          surrogate.priorMean());
        noise.push_back(data.value_noise[i] + added);
    }
    for (Eigen::Index i = 0; i < data.points.rows(); ++i) {
        if (data.gradient_present.empty() ||
            !data.gradient_present[static_cast<std::size_t>(i)]) {
            continue;
        }
        for (int k = 0; k < d; ++k) {
            train.push_back({data.points.row(i).transpose(), {k}});
            targets.push_back(data.gradients(i, k));
            noise.push_back(data.gradient_noise(i, k) +
                            surrogate.gradientNoiseVariance()[k]);
        }
    }
    std::vector<Operand> query;
    std::vector<bool> is_value;
    for (Eigen::Index p = 0; p < path.rows(); ++p) {
        query.push_back({path.row(p).transpose(), {}});
        is_value.push_back(true);
        for (int i = 0; i < d; ++i) {
            for (int j = i; j < d; ++j) {
                query.push_back({path.row(p).transpose(), {i, j}});
                is_value.push_back(false);
            }
        }
    }
    const auto cov = [&](const Operand& a, const Operand& b) {
        return fes_test::hermiteCovariance(a.second, a.first, b.second, b.first,
                                           surrogate.lengthscales(),
                                           surrogate.signalVariance());
    };
    const Eigen::Index n = static_cast<Eigen::Index>(train.size());
    const Eigen::Index q = static_cast<Eigen::Index>(query.size());
    RealMatrix k_train(n, n);
    RealMatrix k_cross(n, q);
    RealMatrix k_query(q, q);
    RealVector y(n);
    for (Eigen::Index a = 0; a < n; ++a) {
        y[a] = targets[static_cast<std::size_t>(a)];
        for (Eigen::Index b = 0; b < n; ++b) {
            k_train(a, b) = cov(train[static_cast<std::size_t>(a)],
                                train[static_cast<std::size_t>(b)]);
        }
        k_train(a, a) += noise[static_cast<std::size_t>(a)];
        for (Eigen::Index b = 0; b < q; ++b) {
            k_cross(a, b) = cov(train[static_cast<std::size_t>(a)],
                                query[static_cast<std::size_t>(b)]);
        }
    }
    for (Eigen::Index a = 0; a < q; ++a) {
        for (Eigen::Index b = 0; b < q; ++b) {
            k_query(a, b) = cov(query[static_cast<std::size_t>(a)],
                                query[static_cast<std::size_t>(b)]);
        }
    }
    const Eigen::LLT<RealMatrix> llt(k_train);
    ReferencePosterior out;
    out.mean = k_cross.transpose() * llt.solve(y);
    for (Eigen::Index a = 0; a < q; ++a) {
        if (is_value[static_cast<std::size_t>(a)]) {
            out.mean[a] += surrogate.priorMean();
        }
    }
    out.covariance = k_query - k_cross.transpose() * llt.solve(k_cross);
    return out;
}

struct ReferenceRate {
    std::vector<double> barriers;
    std::vector<double> rates;
};

/// Independent sampler of a two-point posterior (reactant, then saddle):
/// Mersenne-Twister normals, long-double factor.
ReferenceRate sampleReference(const ReferencePosterior& posterior, int d,
                              int draws)
{
    const Eigen::SelfAdjointEigenSolver<RealMatrix> eigen(posterior.covariance);
    const RealMatrix root =
        eigen.eigenvectors() *
        eigen.eigenvalues().cwiseMax(0.0L).cwiseSqrt().asDiagonal();
    const int stride = 1 + d * (d + 1) / 2;
    std::mt19937_64 engine(20260415ULL);
    std::normal_distribution<long double> normal;
    ReferenceRate out;
    RealVector z(posterior.mean.size());
    for (int draw = 0; draw < draws; ++draw) {
        for (Eigen::Index i = 0; i < z.size(); ++i)
            z[i] = normal(engine);
        const RealVector sample = posterior.mean + root * z;
        const auto hessian = [&](int point) {
            Eigen::MatrixXd h(d, d);
            int index = point * stride + 1;
            for (int i = 0; i < d; ++i) {
                for (int j = i; j < d; ++j) {
                    h(i, j) = h(j, i) = static_cast<double>(sample[index++]);
                }
            }
            return Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(h)
                .eigenvalues();
        };
        const Eigen::VectorXd a = hessian(0);
        const Eigen::VectorXd s = hessian(1);
        const double barrier = static_cast<double>(sample[stride] - sample[0]);
        if (barrier <= 0.0 || a.minCoeff() <= 0.0 || s[0] >= 0.0 ||
            (d > 1 && s[1] <= 0.0)) {
            continue;
        }
        out.barriers.push_back(barrier);
        out.rates.push_back(-s[0] / (2.0 * kPi) *
                            std::sqrt(a.prod() / std::abs(s.prod())) *
                            std::exp(-barrier));
    }
    return out;
}

double meanOf(const std::vector<double>& v)
{
    double sum = 0.0;
    for (const double x: v)
        sum += x;
    return sum / static_cast<double>(v.size());
}

double stdOf(const std::vector<double>& v)
{
    const double m = meanOf(v);
    double sum = 0.0;
    for (const double x: v)
        sum += (x - m) * (x - m);
    return std::sqrt(sum / static_cast<double>(v.size() - 1));
}

double quantileOf(std::vector<double> v, double p)
{
    std::sort(v.begin(), v.end());
    const double h = p * static_cast<double>(v.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(h));
    const auto hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (h - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

void expectPathPosteriorMatchesReference(const FreeEnergySurrogate& surrogate,
                                         const FreeEnergyObservations& data,
                                         const Eigen::MatrixXd& path)
{
    const auto posterior = surrogate.pathPosterior(path);
    const ReferencePosterior reference =
        referencePosterior(surrogate, data, path);
    ASSERT_EQ(posterior.mean.size(), reference.mean.size());
    const double scale = static_cast<double>(
        reference.covariance.diagonal().cwiseAbs().maxCoeff());
    for (Eigen::Index i = 0; i < posterior.mean.size(); ++i) {
        EXPECT_NEAR(posterior.mean[i], static_cast<double>(reference.mean[i]),
                    1e-7 * (1.0 + std::abs(posterior.mean[i])))
            << "mean " << i;
        for (Eigen::Index j = 0; j < posterior.mean.size(); ++j) {
            EXPECT_NEAR(posterior.covariance(i, j),
                        static_cast<double>(reference.covariance(i, j)),
                        1e-7 * scale)
                << "covariance " << i << ", " << j;
        }
    }
}

FreeEnergyObservations quarticData()
{
    return fes_test::observeQuartic(fes_test::linspace(-1.6, 1.6, 7), 4e-3,
                                    4e-3);
}

FreeEnergyObservations wellData()
{
    return fes_test::observeWell(fes_test::grid2(-1.6, 1.6, 7, -1.0, 1.0, 5),
                                 1e-4, 1e-4);
}

FreeEnergySurrogate trained(int dimension, const FreeEnergyObservations& data)
{
    FreeEnergySurrogate surrogate(dimension, FreeEnergySurrogateConfig{});
    surrogate.train(data);
    return surrogate;
}

Eigen::MatrixXd wellPath()
{
    Eigen::MatrixXd path = Eigen::MatrixXd::Zero(9, 2);
    path.col(0) = Eigen::VectorXd::LinSpaced(9, -1.0, 1.0);
    return path;
}

FreeEnergyObservations scaleEnergy(FreeEnergyObservations data, double factor)
{
    const double variance = factor * factor;
    data.values *= factor;
    data.gradients *= factor;
    data.value_noise *= variance;
    data.gradient_noise *= variance;
    return data;
}

FreeEnergySurrogateConfig scaleNoise(FreeEnergySurrogateConfig config,
                                     double factor)
{
    const double variance = factor * factor;
    config.noise_variance *= variance;
    config.jitter_variance *= variance;
    if (config.gradient_noise_variance.size() != 0) {
        config.gradient_noise_variance *= variance;
    }
    return config;
}

/// energy * [((x/l)^2 - 1)^2 + 2 (y/l)^2 + 2 (z/l)^2]. Hessian entries scale
/// as energy/l^2, so their product leaves the double range while the ratio
/// of the reactant and saddle determinants stays finite.
FreeEnergyObservations sharpWell(double energy, double length)
{
    const int nx = 7;
    const int ny = 3;
    const int nz = 3;
    Eigen::MatrixXd points(nx * ny * nz, 3);
    const Eigen::VectorXd xs =
        Eigen::VectorXd::LinSpaced(nx, -1.6 * length, 1.6 * length);
    const Eigen::VectorXd ys = Eigen::VectorXd::LinSpaced(ny, -length, length);
    const Eigen::VectorXd zs = Eigen::VectorXd::LinSpaced(nz, -length, length);
    int row = 0;
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                points(row, 0) = xs[i];
                points(row, 1) = ys[j];
                points(row, 2) = zs[k];
                ++row;
            }
        }
    }
    const double value_noise = 1e-4 * energy * energy;
    const double gradient_scale = energy / length;
    return fes_test::observe(
        points,
        [energy, length](const Eigen::VectorXd& p) {
            const double x = p[0] / length;
            const double y = p[1] / length;
            const double z = p[2] / length;
            return energy *
                   ((x * x - 1.0) * (x * x - 1.0) + 2.0 * y * y + 2.0 * z * z);
        },
        [gradient_scale, length](const Eigen::VectorXd& p) {
            const double x = p[0] / length;
            Eigen::Vector3d gradient;
            gradient[0] = gradient_scale * 4.0 * x * (x * x - 1.0);
            gradient[1] = gradient_scale * 4.0 * p[1] / length;
            gradient[2] = gradient_scale * 4.0 * p[2] / length;
            return gradient;
        },
        value_noise, 1e-4 * gradient_scale * gradient_scale);
}

FreeEnergySurrogateConfig sharpConfig(double energy)
{
    FreeEnergySurrogateConfig config;
    const double variance = 1e-4 * energy * energy;
    config.noise_variance = variance;
    config.jitter_variance = variance;
    return config;
}

}  // namespace

TEST(FreeEnergyRate, PathPosteriorMatchesDenseClosedForm)
{
    const FreeEnergyObservations quartic = quarticData();
    expectPathPosteriorMatchesReference(trained(1, quartic), quartic,
                                        fes_test::linspace(-1.0, 1.0, 5));
    const FreeEnergyObservations well = wellData();
    expectPathPosteriorMatchesReference(trained(2, well), well, wellPath());
}

TEST(FreeEnergyRate, HessianInertiaSeparatesMinimumAndSaddle)
{
    const FreeEnergySurrogate surrogate = trained(2, wellData());
    const auto modes = [&](double x) {
        return Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(
                   surrogate.meanHessian(Eigen::Vector2d(x, 0.0)))
            .eigenvalues();
    };
    const Eigen::VectorXd minimum = modes(-1.0);
    const Eigen::VectorXd saddle = modes(0.0);
    EXPECT_GT(minimum[0], 0.0);
    EXPECT_LT(saddle[0], 0.0);
    EXPECT_GT(saddle[1], 0.0);
    EXPECT_NEAR(minimum[0], 4.0, 0.2);
    EXPECT_NEAR(minimum[1], 8.0, 0.4);
    EXPECT_NEAR(saddle[0], -4.0, 0.2);
    EXPECT_NEAR(saddle[1], 4.0, 0.2);
}

TEST(FreeEnergyRate, BarrierUsesTheJointCovariance)
{
    const FreeEnergyObservations data =
        fes_test::observeQuartic(fes_test::linspace(-1.6, 1.6, 5), 2e-2, 2e-2);
    const FreeEnergySurrogate surrogate = trained(1, data);
    Eigen::MatrixXd path(3, 1);
    path << -1.0, 0.0, 1.0;
    const auto posterior = surrogate.pathPosterior(path);
    const double var_reactant = posterior.covariance(0, 0);
    const double var_saddle = posterior.covariance(2, 2);
    const double joint =
        var_reactant + var_saddle - 2.0 * posterior.covariance(0, 2);
    const double independent = var_reactant + var_saddle;
    // The sampled variance is held to 5% of the joint one; the independent
    // sum lies at least three such widths away, so it cannot pass.
    constexpr double tolerance = 0.05;
    ASSERT_GT(std::abs(joint - independent), 3.0 * tolerance * joint);

    const KramersRateSummary summary =
        surrogate.pathRate(path, 0, 2, rateConfig(20000, 2));
    ASSERT_EQ(summary.samples_accepted, summary.samples_requested);
    const double sampled = summary.barrier_std * summary.barrier_std;
    EXPECT_NEAR(sampled, joint, tolerance * joint);
    EXPECT_GT(std::abs(sampled - independent), tolerance * joint);
    EXPECT_NEAR(summary.barrier_mean, posterior.mean[2] - posterior.mean[0],
                4.0 * std::sqrt(joint / 20000.0));
}

TEST(FreeEnergyRate, MatchesDenseReferenceSampler)
{
    struct Case {
        int dimension;
        FreeEnergyObservations data;
        Eigen::MatrixXd path;
        int product;
    };
    const std::vector<Case> cases = {
        {1, quarticData(), fes_test::linspace(-1.0, 1.0, 11), 10},
        {2, wellData(), wellPath(), 8},
    };
    for (const auto& c: cases) {
        const FreeEnergySurrogate surrogate = trained(c.dimension, c.data);
        const KramersRateSummary summary = surrogate.pathRate(
            c.path, 0, c.product, rateConfig(8192, 11, c.dimension));
        Eigen::MatrixXd points(2, c.dimension);
        points.row(0) = c.path.row(0);
        points.row(1) = summary.saddle.transpose();
        const ReferencePosterior posterior =
            referencePosterior(surrogate, c.data, points);
        const ReferenceRate reference =
            sampleReference(posterior, c.dimension, 40000);
        ASSERT_GE(reference.rates.size(), 36000U);
        EXPECT_NEAR(static_cast<double>(summary.samples_accepted) /
                        summary.samples_requested,
                    static_cast<double>(reference.rates.size()) / 40000.0,
                    0.03);
        const double rate_std = stdOf(reference.rates);
        const double rate_error =
            rate_std * std::sqrt(1.0 / 8192.0 + 1.0 / 40000.0);
        EXPECT_NEAR(summary.rate_mean, meanOf(reference.rates),
                    4.0 * rate_error)
            << "dimension " << c.dimension;
        EXPECT_NEAR(summary.rate_std, rate_std, 0.05 * rate_std);
        EXPECT_NEAR(summary.rate_lower, quantileOf(reference.rates, 0.025),
                    0.1 * rate_std);
        EXPECT_NEAR(summary.rate_upper, quantileOf(reference.rates, 0.975),
                    0.1 * rate_std);
        const double barrier_std = stdOf(reference.barriers);
        EXPECT_NEAR(
            summary.barrier_mean, meanOf(reference.barriers),
            4.0 * barrier_std * std::sqrt(1.0 / 8192.0 + 1.0 / 40000.0));
        EXPECT_NEAR(summary.barrier_std, barrier_std, 0.05 * barrier_std);
        EXPECT_LT(summary.rate_lower, summary.rate_mean);
        EXPECT_GT(summary.rate_upper, summary.rate_mean);
    }
}

TEST(FreeEnergyRate, RecoversTheAnalyticKramersRate)
{
    const FreeEnergySurrogate surrogate = trained(2, wellData());
    const KramersRateSummary summary =
        surrogate.pathRate(wellPath(), 0, 8, rateConfig(4096, 3, 2));
    const double analytic =
        4.0 / (2.0 * kPi) * std::sqrt(32.0 / 16.0) * std::exp(-1.0);
    EXPECT_NEAR(summary.rate_mean, analytic, 0.05 * analytic);
    EXPECT_NEAR(summary.barrier_mean, 1.0, 0.02);
    EXPECT_NEAR(summary.prefactor_mean, analytic * std::exp(1.0),
                0.05 * analytic * std::exp(1.0));
    EXPECT_LT(summary.rate_lower, analytic);
    EXPECT_GT(summary.rate_upper, analytic);
}

TEST(FreeEnergyRate, DiagonalDiffusionScalesTheUnstableMode)
{
    // At the saddle H = diag(-4, 4), so the unstable mode of D H is the x
    // mode with rate -4 D_x; D_y enters nothing.
    const FreeEnergySurrogate surrogate = trained(2, wellData());
    KramersRateConfig config = rateConfig(4096, 3, 2);
    const KramersRateSummary unit =
        surrogate.pathRate(wellPath(), 0, 8, config);
    config.diffusion << 3.0, 0.25;
    const KramersRateSummary anisotropic =
        surrogate.pathRate(wellPath(), 0, 8, config);
    EXPECT_NEAR(anisotropic.rate_mean, 3.0 * unit.rate_mean,
                1e-3 * unit.rate_mean);
    EXPECT_NEAR(anisotropic.barrier_mean, unit.barrier_mean, 1e-12);
}

TEST(FreeEnergyRate, RescalingACoordinateWithItsDiffusionLeavesTheRate)
{
    // x' = 2 x: F, beta and the rate keep their units, the x gradient halves
    // and D_x' = 4 D_x.
    constexpr double factor = 2.0;
    const FreeEnergyObservations data = wellData();
    FreeEnergyObservations scaled = data;
    scaled.points.col(0) *= factor;
    scaled.gradients.col(0) /= factor;
    scaled.gradient_noise.col(0) /= factor * factor;
    FreeEnergySurrogateConfig ard;
    ard.ard = true;
    ard.tol_func = 1e-12;
    ard.tol_sol = 1e-12;
    FreeEnergySurrogate original(2, ard);
    original.train(data);
    FreeEnergySurrogate rescaled(2, ard);
    rescaled.train(scaled);
    KramersRateConfig config = rateConfig(4096, 3, 2);
    config.diffusion << 0.5, 2.0;
    const KramersRateSummary reference =
        original.pathRate(wellPath(), 0, 8, config);
    Eigen::MatrixXd path = wellPath();
    path.col(0) *= factor;
    config.diffusion[0] *= factor * factor;
    const KramersRateSummary summary = rescaled.pathRate(path, 0, 8, config);
    EXPECT_NEAR(summary.saddle[0], factor * reference.saddle[0], 1e-6);
    EXPECT_NEAR(summary.saddle[1], reference.saddle[1], 1e-6);
    // The two fits differ near 1e-5, enough to change the eigenvectors that
    // turn normals into posterior draws, so the sampled means are compared
    // within four standard errors.
    const double samples = config.posterior_samples;
    EXPECT_NEAR(summary.barrier_mean, reference.barrier_mean,
                4.0 * reference.barrier_std / std::sqrt(samples));
    EXPECT_NEAR(summary.rate_mean, reference.rate_mean,
                4.0 * reference.rate_std / std::sqrt(samples));
}

TEST(FreeEnergyRate, SeedsAreReproducible)
{
    const FreeEnergySurrogate surrogate = trained(1, quarticData());
    const Eigen::MatrixXd path = fes_test::linspace(-1.0, 1.0, 11);
    const KramersRateSummary first =
        surrogate.pathRate(path, 0, 10, rateConfig(512, 99));
    const KramersRateSummary again =
        surrogate.pathRate(path, 0, 10, rateConfig(512, 99));
    const KramersRateSummary other =
        surrogate.pathRate(path, 0, 10, rateConfig(512, 100));
    EXPECT_EQ(first.rate_mean, again.rate_mean);
    EXPECT_EQ(first.barrier_lower, again.barrier_lower);
    EXPECT_EQ(first.samples_accepted, again.samples_accepted);
    EXPECT_NE(first.rate_mean, other.rate_mean);
}

TEST(FreeEnergyRate, RejectsPathsWithoutASaddle)
{
    const FreeEnergySurrogate surrogate = trained(1, quarticData());
    Eigen::MatrixXd uphill(3, 1);
    uphill << -1.0, -1.1, -1.2;
    EXPECT_THROW((void)surrogate.pathRate(uphill, 0, 2, rateConfig(256, 1)),
                 gpr::bo::FreeEnergySaddleNotFoundError);
    // The search climbs from 0.75 to the saddle at 0, outside the path.
    Eigen::MatrixXd beside_saddle(3, 1);
    beside_saddle << 0.5, 0.75, 1.0;
    EXPECT_THROW(
        (void)surrogate.pathRate(beside_saddle, 0, 2, rateConfig(256, 1)),
        gpr::bo::FreeEnergySaddleNotFoundError);
}

TEST(FreeEnergyRate, TheSaddleIsTheStationaryPointNotTheHighestSample)
{
    // Neither interior point is the saddle at 0; the higher one, -0.3, lies
    // 0.17 below it.
    const FreeEnergySurrogate surrogate = trained(1, quarticData());
    Eigen::MatrixXd path(4, 1);
    path << -1.0, -0.3, 0.45, 1.0;
    const KramersRateConfig config = rateConfig(4096, 5);
    const KramersRateSummary summary = surrogate.pathRate(path, 0, 3, config);
    EXPECT_NEAR(summary.barrier_mean, 1.0, 0.02);
    ASSERT_EQ(summary.saddle.size(), 1);
    EXPECT_NEAR(summary.saddle[0], 0.0, 1e-3);
    EXPECT_LE(summary.saddle_gradient_norm, config.saddle_tolerance);
    Eigen::VectorXd value;
    Eigen::MatrixXd gradient;
    surrogate.predict(summary.saddle.transpose(), value, &gradient, nullptr);
    EXPECT_LE(std::abs(gradient(0, 0)) * surrogate.lengthscales()[0],
              config.saddle_tolerance * std::sqrt(surrogate.signalVariance()));
    EXPECT_LT(surrogate.meanHessian(summary.saddle)(0, 0), 0.0);
}

TEST(FreeEnergyRate, TheSaddleIsFoundOffTheSampledPoints)
{
    // A path through (0.2, 0.3): the saddle at the origin lies off every
    // path point, and the rate still matches the one on the axis.
    const FreeEnergySurrogate surrogate = trained(2, wellData());
    Eigen::MatrixXd path(3, 2);
    path << -1.0, 0.0, 0.2, 0.3, 1.0, 0.0;
    const KramersRateSummary off =
        surrogate.pathRate(path, 0, 2, rateConfig(4096, 3, 2));
    const KramersRateSummary on =
        surrogate.pathRate(wellPath(), 0, 8, rateConfig(4096, 3, 2));
    EXPECT_LT(off.saddle.norm(), 1e-3);
    EXPECT_NEAR(off.barrier_mean, on.barrier_mean, 1e-6);
    EXPECT_NEAR(off.rate_mean, on.rate_mean, 1e-6 * on.rate_mean);
}

TEST(FreeEnergyRate, RejectsANonPositiveBarrier)
{
    // The reactant (-1.45, 0) sits on the convex outer wall of the well,
    // F = 1.215 there, above the saddle at the origin.
    const FreeEnergySurrogate surrogate = trained(2, wellData());
    Eigen::MatrixXd path(3, 2);
    path << -1.45, 0.0, 0.0, 0.0, 1.0, 0.0;
    EXPECT_THROW((void)surrogate.pathRate(path, 0, 2, rateConfig(256, 1, 2)),
                 gpr::bo::FreeEnergyRateUnsupportedError);
}

TEST(FreeEnergyRate, RejectsInvalidRequests)
{
    const FreeEnergySurrogate surrogate = trained(1, quarticData());
    const Eigen::MatrixXd path = fes_test::linspace(-1.0, 1.0, 5);
    const auto rejects = [&](const Eigen::MatrixXd& p, int r, int q,
                             const KramersRateConfig& config) {
        EXPECT_THROW((void)surrogate.pathRate(p, r, q, config),
                     std::invalid_argument);
    };
    rejects(path, 0, 1, rateConfig(64, 1));
    rejects(path, 0, 5, rateConfig(64, 1));
    rejects(path, -1, 3, rateConfig(64, 1));
    rejects(path.topRows(2), 0, 1, rateConfig(64, 1));
    rejects(Eigen::MatrixXd::Zero(5, 2), 0, 4, rateConfig(64, 1));
    rejects(path, 0, 4, rateConfig(1, 1));
    KramersRateConfig config = rateConfig(64, 1);
    config.beta = 0.0;
    rejects(path, 0, 4, config);
    config = rateConfig(64, 1);
    config.diffusion[0] = std::nan("");
    rejects(path, 0, 4, config);
    config = rateConfig(64, 1);
    config.diffusion[0] = 0.0;
    rejects(path, 0, 4, config);
    rejects(path, 0, 4, rateConfig(64, 1, 2));
    config = rateConfig(64, 1);
    config.diffusion.resize(0);
    rejects(path, 0, 4, config);
    config = rateConfig(64, 1);
    config.credible_mass = 1.0;
    rejects(path, 0, 4, config);
    config = rateConfig(64, 1);
    config.saddle_tolerance = 0.0;
    rejects(path, 0, 4, config);
    const FreeEnergySurrogate untrained(1, {});
    EXPECT_THROW((void)untrained.pathRate(path, 0, 4, rateConfig(64, 1)),
                 std::logic_error);
}

TEST(FreeEnergyRate, EnergyRescaleLeavesTheSaddleFixed)
{
    // Scaled-Hessian eigenvalues have the unit of energy. Flooring them with
    // the signal variance changes the Newton step under a constant rescaling
    // of every energy and can stop the search short of the saddle.
    constexpr double factor = 1e16;
    const FreeEnergyObservations unit_data = wellData();
    const FreeEnergySurrogateConfig unit_config;
    FreeEnergySurrogate unit(2, unit_config);
    unit.train(unit_data);
    FreeEnergySurrogate scaled(2, scaleNoise(unit_config, factor));
    scaled.train(scaleEnergy(unit_data, factor));

    Eigen::MatrixXd path(3, 2);
    path << -1.0, 0.0, 0.35, 0.25, 1.0, 0.0;
    const KramersRateConfig rate = rateConfig(64, 3, 2);
    const KramersRateSummary unit_rate = unit.pathRate(path, 0, 2, rate);
    const KramersRateSummary scaled_rate = scaled.pathRate(path, 0, 2, rate);
    EXPECT_LT(unit_rate.saddle.norm(), 1e-3);
    EXPECT_NEAR(scaled_rate.saddle[0], unit_rate.saddle[0], 1e-4);
    EXPECT_NEAR(scaled_rate.saddle[1], unit_rate.saddle[1], 1e-4);
}

TEST(FreeEnergyRate, EigenvalueProductOverflowKeepsAFinitePrefactor)
{
    // Three Hessian eigenvalues near 1e106 overflow their product and still
    // have a finite determinant ratio, so the prefactor has to come from the
    // sum of log-diagonals.
    constexpr double energy = 1e102;
    constexpr double length = 1e-2;
    FreeEnergySurrogate surrogate(3, sharpConfig(energy));
    surrogate.train(sharpWell(energy, length));
    Eigen::MatrixXd path(3, 3);
    path.row(0) << -length, 0.0, 0.0;
    path.row(1) << 0.0, 0.0, 0.0;
    path.row(2) << length, 0.0, 0.0;
    const KramersRateSummary summary =
        surrogate.pathRate(path, 0, 2, rateConfig(128, 5, 3));
    const double curvature = energy / (length * length);
    const double analytic = 4.0 * curvature / (2.0 * kPi) * std::sqrt(2.0);
    EXPECT_LT(summary.saddle.norm(), 1e-3 * length);
    EXPECT_NEAR(summary.barrier_mean, energy, 0.05 * energy);
    EXPECT_NEAR(summary.prefactor_mean, analytic, 0.05 * analytic);
    EXPECT_EQ(summary.samples_accepted, summary.samples_requested);
}
