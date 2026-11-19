// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "gpr/bo/ConservativeFreeEnergyGP.h"
#include "gpr/bo/KernelEmbedding.h"

namespace {

using gpr::bo::ConservativeFreeEnergyGP;
using gpr::bo::EmbeddingKernel;
using gpr::bo::KernelEmbedding;
using gpr::bo::KernelEmbeddingSpec;
using gpr::bo::MeanForceObservation;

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

/// Free energy surface with a known gradient: A = cos(x) + y^2 / 2 + x y / 3.
double surface(const Eigen::VectorXd& p)
{
    return std::cos(p[0]) + 0.5 * p[1] * p[1] + p[0] * p[1] / 3.0;
}

Eigen::VectorXd surfaceGradient(const Eigen::VectorXd& p)
{
    Eigen::VectorXd g(2);
    g[0] = -std::sin(p[0]) + p[1] / 3.0;
    g[1] = p[1] + p[0] / 3.0;
    return g;
}

std::vector<MeanForceObservation> forceData(int count, double standard_error,
                                            double sign)
{
    std::vector<MeanForceObservation> data;
    for (int i = 0; i < count; ++i) {
        MeanForceObservation datum;
        Eigen::VectorXd p(2);
        p << -1.0 + 2.0 * radicalInverse(i + 1, 2),
            -1.0 + 2.0 * radicalInverse(i + 1, 3);
        datum.position = p;
        datum.force = sign * surfaceGradient(p);
        datum.standard_error = standard_error;
        data.push_back(datum);
    }
    return data;
}

/// Independent GP on each force component, the usual non-conservative model.
class IndependentForceModel {
public:
    IndependentForceModel(const KernelEmbedding& embedding,
                          const std::vector<MeanForceObservation>& data,
                          double noise_variance)
        : embedding_(embedding)
    {
        const Eigen::Index n = static_cast<Eigen::Index>(data.size());
        Eigen::MatrixXd gram(n, n);
        for (Eigen::Index i = 0; i < n; ++i) {
            points_.push_back(data[static_cast<std::size_t>(i)].position);
            for (Eigen::Index j = 0; j < n; ++j) {
                gram(i, j) = embedding.kernel(
                    data[static_cast<std::size_t>(i)].position,
                    data[static_cast<std::size_t>(j)].position);
            }
        }
        gram.diagonal().array() += noise_variance;
        const Eigen::LDLT<Eigen::MatrixXd> solver(gram);
        for (int c = 0; c < 2; ++c) {
            Eigen::VectorXd y(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                y[i] = data[static_cast<std::size_t>(i)].force[c];
            }
            alpha_[c] = solver.solve(y);
        }
    }

    Eigen::VectorXd force(const Eigen::VectorXd& x) const
    {
        Eigen::VectorXd result = Eigen::VectorXd::Zero(2);
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const double k = embedding_.kernel(x, points_[i]);
            for (int c = 0; c < 2; ++c) {
                result[c] += k * alpha_[c][static_cast<Eigen::Index>(i)];
            }
        }
        return result;
    }

    double lineIntegral(const Eigen::MatrixXd& path, int panels) const
    {
        // Composite midpoint-of-Simpson on each segment; the integrand is
        // smooth so a fixed fine rule suffices for a comparison of path
        // dependence.
        double total = 0.0;
        for (Eigen::Index k = 0; k + 1 < path.rows(); ++k) {
            const Eigen::VectorXd a = path.row(k).transpose();
            const Eigen::VectorXd b = path.row(k + 1).transpose();
            const Eigen::VectorXd d = b - a;
            double sum = force(a).dot(d) + force(b).dot(d);
            for (int i = 1; i < panels; ++i) {
                const double s = static_cast<double>(i) / panels;
                sum += (i % 2 == 0 ? 2.0 : 4.0) * force(a + s * d).dot(d);
            }
            total += sum / (3.0 * panels);
        }
        return total;
    }

private:
    KernelEmbedding embedding_;
    std::vector<Eigen::VectorXd> points_;
    Eigen::VectorXd alpha_[2];
};

}  // namespace

TEST(ConservativeFreeEnergyGP, RecoversTheFreeEnergyDifference)
{
    ConservativeFreeEnergyGP model(
        KernelEmbedding(
            spec(EmbeddingKernel::SquaredExponential, 4.0, {0.9, 0.9})),
        -1.0);
    model.setObservations(forceData(30, 1e-6, -1.0));
    Eigen::VectorXd a(2);
    a << -0.7, -0.4;
    Eigen::VectorXd b(2);
    b << 0.6, 0.5;
    const auto result = model.deltaF(a, b);
    const double exact = surface(b) - surface(a);
    EXPECT_NEAR(result.mean, exact, 4.0 * result.standard_deviation + 1e-9);
    EXPECT_NEAR(result.mean, exact, 1e-4);
    EXPECT_GE(result.variance, 0.0);
    // Reversing the endpoints flips the sign and keeps the variance.
    const auto reversed = model.deltaF(b, a);
    EXPECT_NEAR(reversed.mean, -result.mean, 1e-12);
    EXPECT_NEAR(reversed.variance, result.variance, 1e-12);
}

TEST(ConservativeFreeEnergyGP, ForceSignConventionsAgree)
{
    const auto embedding = KernelEmbedding(
        spec(EmbeddingKernel::Matern52Product, 3.0, {1.0, 1.0}));
    ConservativeFreeEnergyGP negative(embedding, -1.0);
    negative.setObservations(forceData(12, 1e-3, -1.0));
    ConservativeFreeEnergyGP positive(embedding, +1.0);
    positive.setObservations(forceData(12, 1e-3, +1.0));
    // A mean force F = -grad A with sign -1 and F = +grad A with sign +1
    // describe the same slope data.
    Eigen::VectorXd a = Eigen::VectorXd::Zero(2);
    Eigen::VectorXd b(2);
    b << 0.5, 0.2;
    EXPECT_NEAR(negative.deltaF(a, b).mean, positive.deltaF(a, b).mean, 1e-13);
}

TEST(ConservativeFreeEnergyGP, LineIntegralIsPathIndependent)
{
    const auto embedding = KernelEmbedding(
        spec(EmbeddingKernel::SquaredExponential, 4.0, {0.9, 0.9}));
    const auto data = forceData(14, 1e-4, -1.0);
    ConservativeFreeEnergyGP model(embedding, -1.0);
    model.setObservations(data);

    Eigen::MatrixXd straight(2, 2);
    straight << -0.8, -0.6, 0.7, 0.6;
    Eigen::MatrixXd detour(4, 2);
    detour << -0.8, -0.6, 0.7, -0.6, 0.7, 0.2, 0.7, 0.6;

    const double expected = model
                                .deltaF(Eigen::VectorXd(straight.row(0)),
                                        Eigen::VectorXd(straight.row(1)))
                                .mean;
    const int order = 40;
    const double conservative_straight = model.lineIntegral(straight, order);
    const double conservative_detour = model.lineIntegral(detour, order);
    // The posterior-mean slope is analytic along each straight segment, so a
    // 40-point Gauss-Legendre rule integrates it far below the posterior
    // standard deviation.
    EXPECT_NEAR(conservative_straight, expected, 1e-10);
    EXPECT_NEAR(conservative_detour, expected, 1e-10);
    EXPECT_NEAR(conservative_detour, conservative_straight, 1e-10);

    // Independent components are not path independent: fail-before.
    const IndependentForceModel baseline(embedding, data, 1e-8);
    const double baseline_straight = baseline.lineIntegral(straight, 200);
    const double baseline_detour = baseline.lineIntegral(detour, 200);
    EXPECT_GT(std::abs(baseline_straight - baseline_detour),
              1e4 * std::abs(conservative_detour - conservative_straight));
    EXPECT_GT(std::abs(baseline_straight - baseline_detour), 1e-6);
}

TEST(ConservativeFreeEnergyGP, ProfileIsConsistentWithDifferences)
{
    ConservativeFreeEnergyGP model(
        KernelEmbedding(
            spec(EmbeddingKernel::SquaredExponential, 4.0, {0.9, 0.9})),
        -1.0);
    model.setObservations(forceData(10, 1e-3, -1.0));
    Eigen::MatrixXd path(4, 2);
    path << -0.7, -0.5, -0.2, 0.0, 0.3, 0.1, 0.6, 0.5;
    const auto profile = model.profile(path);
    EXPECT_EQ(profile.mean[0], 0.0);
    for (Eigen::Index k = 1; k < path.rows(); ++k) {
        const auto d = model.deltaF(Eigen::VectorXd(path.row(0)),
                                    Eigen::VectorXd(path.row(k)));
        EXPECT_NEAR(profile.mean[k], d.mean, 1e-13);
        EXPECT_NEAR(profile.covariance(k, k), d.variance, 1e-13);
    }
    // Var(A_2 - A_1) = C_22 + C_11 - 2 C_12.
    const auto step = model.deltaF(Eigen::VectorXd(path.row(1)),
                                   Eigen::VectorXd(path.row(2)));
    EXPECT_NEAR(step.variance,
                profile.covariance(1, 1) + profile.covariance(2, 2) -
                    2.0 * profile.covariance(1, 2),
                1e-12);
    EXPECT_NEAR(step.mean, profile.mean[2] - profile.mean[1], 1e-13);
}

TEST(ConservativeFreeEnergyGP, PredictedForceMatchesTheTruth)
{
    ConservativeFreeEnergyGP model(
        KernelEmbedding(
            spec(EmbeddingKernel::SquaredExponential, 4.0, {0.9, 0.9})),
        -1.0);
    model.setObservations(forceData(30, 1e-6, -1.0));
    Eigen::VectorXd x(2);
    x << 0.15, -0.25;
    const Eigen::VectorXd force = model.force(x);
    EXPECT_NEAR((force + surfaceGradient(x)).norm(), 0.0, 1e-4);
    const auto gradient = model.gradient(x);
    EXPECT_EQ(gradient.covariance.rows(), 2);
    EXPECT_NEAR((gradient.covariance - gradient.covariance.transpose()).norm(),
                0.0, 1e-14);
    EXPECT_GE(gradient.covariance(0, 0), 0.0);
}

TEST(ConservativeFreeEnergyGP, TangentObservationsAreProjectedSlopes)
{
    // A tangent datum with mean force t . F equals the projection of the full
    // force vector at that point.
    const auto embedding = KernelEmbedding(
        spec(EmbeddingKernel::SquaredExponential, 4.0, {0.9, 0.9}));
    const auto full = forceData(8, 1e-3, -1.0);
    ConservativeFreeEnergyGP vector_model(embedding, -1.0);
    vector_model.setObservations(full);

    std::vector<MeanForceObservation> projected;
    for (const auto& datum: full) {
        for (int axis = 0; axis < 2; ++axis) {
            MeanForceObservation slope = datum;
            slope.tangent = Eigen::VectorXd::Unit(2, axis);
            slope.mean_force = datum.force[axis];
            projected.push_back(slope);
        }
    }
    ConservativeFreeEnergyGP tangent_model(embedding, -1.0);
    tangent_model.setObservations(projected);
    Eigen::VectorXd a(2);
    a << -0.3, 0.2;
    Eigen::VectorXd b(2);
    b << 0.4, -0.1;
    EXPECT_NEAR(vector_model.deltaF(a, b).mean, tangent_model.deltaF(a, b).mean,
                1e-13);
    EXPECT_NEAR(vector_model.deltaF(a, b).variance,
                tangent_model.deltaF(a, b).variance, 1e-13);
}

TEST(ConservativeFreeEnergyGP, VarianceReductionMatchesRefit)
{
    const auto embedding = KernelEmbedding(
        spec(EmbeddingKernel::Matern52Product, 3.0, {1.0, 1.0}));
    const auto data = forceData(8, 1e-2, -1.0);
    ConservativeFreeEnergyGP before(embedding, -1.0);
    before.setObservations(data);
    Eigen::VectorXd a(2);
    a << -0.5, -0.5;
    Eigen::VectorXd b(2);
    b << 0.5, 0.5;
    Eigen::VectorXd position(2);
    position << 0.1, -0.2;
    Eigen::VectorXd tangent(2);
    tangent << 0.6, 0.8;
    const double reduction =
        before.varianceReduction(a, b, position, tangent, 1e-2);

    auto extended = data;
    MeanForceObservation extra;
    extra.position = position;
    extra.tangent = tangent;
    extra.mean_force = 0.1;
    extra.standard_error = 1e-2;
    extended.push_back(extra);
    ConservativeFreeEnergyGP after(embedding, -1.0);
    after.setObservations(extended);
    const double kappa = std::max(before.process().conditionNumber(),
                                  after.process().conditionNumber());
    EXPECT_NEAR(reduction,
                before.deltaF(a, b).variance - after.deltaF(a, b).variance,
                256.0 * kappa * kEps * 4.0);
    EXPECT_GT(reduction, 0.0);
}

TEST(ConservativeFreeEnergyGP, ReplicateCoverageOfTheDifference)
{
    // Draw slope data and the difference jointly from the prior, condition,
    // and check the 95% interval over 500 replicates.
    const auto embedding = KernelEmbedding(
        spec(EmbeddingKernel::SquaredExponential, 2.0, {0.8, 0.8}));
    std::vector<MeanForceObservation> layout;
    for (int i = 0; i < 6; ++i) {
        MeanForceObservation datum;
        Eigen::VectorXd p(2);
        p << -1.0 + 2.0 * radicalInverse(i + 1, 2),
            -1.0 + 2.0 * radicalInverse(i + 1, 3);
        datum.position = p;
        datum.tangent = Eigen::Vector2d(0.6, 0.8);
        datum.standard_error = 1e-2;
        layout.push_back(datum);
    }
    ConservativeFreeEnergyGP template_model(embedding, +1.0);
    template_model.setObservations(layout);
    Eigen::VectorXd a(2);
    a << -0.6, -0.2;
    Eigen::VectorXd b(2);
    b << 0.5, 0.4;
    const auto& process = template_model.process();
    gpr::bo::FunctionalTerm upper;
    upper.point = b;
    gpr::bo::FunctionalTerm lower;
    lower.point = a;
    lower.coefficient = -1.0;
    const gpr::bo::LinearFunctional difference{upper, lower};
    const auto vectors = process.vectors(difference);
    const Eigen::Index n = process.size();
    Eigen::MatrixXd joint(n + 1, n + 1);
    joint.topLeftCorner(n, n) = process.gram();
    joint.topRightCorner(n, 1) = vectors.covariance;
    joint.bottomLeftCorner(1, n) = vectors.covariance.transpose();
    joint(n, n) = process.covariance(difference, difference);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(joint);
    const Eigen::VectorXd root = eigen.eigenvalues().cwiseMax(0.0).cwiseSqrt();

    std::mt19937_64 generator(19112026);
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
            data[static_cast<std::size_t>(i)].mean_force = sample[i];
        }
        ConservativeFreeEnergyGP model(embedding, +1.0);
        model.setObservations(data);
        const auto result = model.deltaF(a, b);
        const double z = (sample[n] - result.mean) / result.standard_deviation;
        covered += std::abs(z) <= 1.959963984540054 ? 1 : 0;
        sum_z += z;
        sum_z2 += z * z;
    }
    const double p = 0.95;
    EXPECT_NEAR(static_cast<double>(covered) / replicates, p,
                3.0 * std::sqrt(p * (1.0 - p) / replicates));
    EXPECT_NEAR(sum_z / replicates, 0.0, 3.0 / std::sqrt(replicates));
    EXPECT_NEAR(sum_z2 / replicates, 1.0, 3.0 * std::sqrt(2.0 / replicates));
}

TEST(ConservativeFreeEnergyGP, PathTangentsAreSecondOrderAccurate)
{
    auto build = [](int count) {
        Eigen::MatrixXd path(count, 2);
        for (int k = 0; k < count; ++k) {
            // Nonuniform parameter, so chord lengths differ.
            const double s =
                1.5 * std::pow(static_cast<double>(k) / (count - 1), 1.3);
            path(k, 0) = std::cos(s);
            path(k, 1) = std::sin(s);
        }
        return path;
    };
    auto error = [&](int count) {
        const Eigen::MatrixXd path = build(count);
        const Eigen::MatrixXd tangents =
            ConservativeFreeEnergyGP::pathTangents(path);
        double worst = 0.0;
        for (int k = 0; k < count; ++k) {
            const double s =
                1.5 * std::pow(static_cast<double>(k) / (count - 1), 1.3);
            const Eigen::Vector2d exact(-std::sin(s), std::cos(s));
            worst =
                std::max(worst, (tangents.row(k).transpose() - exact).norm());
        }
        return worst;
    };
    const double coarse = error(20);
    const double fine = error(40);
    // Second order: halving the spacing divides the error by about four.
    EXPECT_LT(fine, coarse / 3.0);
    EXPECT_LT(fine, 5e-3);
}
