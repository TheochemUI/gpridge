// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../../../gpr/linalg/LinalgThreads.h"
#include "../../../gpr/ml/AtomicInducingPosterior.h"
#include "../../../managers/MpiLifetime.h"

namespace {
using gpr::AtomicEnvironments;
using gpr::AtomicInducingPosterior;
using gpr::Observation;
using gpr::SpeciesEnvironmentKernel;
using Matrix = gpr::EigenMatrix;
using Vector = Eigen::VectorXd;

AtomicEnvironments descriptor(const Vector& x)
{
    AtomicEnvironments result;
    result.atomic_numbers = {78, 78, 29, 78};
    result.values.resize(4, 2);
    result.values << x(0), 0.5 * x(1) * x(1), x(1) + 0.2 * x(2), std::sin(x(0)),
        x(2), 0.2 * x(0) * x(1), -0.6, 0.9;
    result.jacobians.assign(4, Matrix::Zero(3, 2));
    result.jacobians[0](0, 0) = 1.0;
    result.jacobians[0](1, 1) = x(1);
    result.jacobians[1](0, 1) = std::cos(x(0));
    result.jacobians[1](1, 0) = 1.0;
    result.jacobians[1](2, 0) = 0.2;
    result.jacobians[2](0, 1) = 0.2 * x(1);
    result.jacobians[2](1, 1) = 0.2 * x(0);
    result.jacobians[2](2, 0) = 1.0;
    return result;
}

gpr::SupportedAtomicEnvironments supportedDescriptor(const Vector& x)
{
    auto full = descriptor(x);
    gpr::SupportedAtomicEnvironments result;
    result.atomic_numbers = std::move(full.atomic_numbers);
    result.values = std::move(full.values);
    result.dimensions = x.size();
    for (const auto& jacobian: full.jacobians) {
        std::vector<Eigen::Index> support;
        for (Eigen::Index row = 0; row < jacobian.rows(); ++row)
            if ((jacobian.row(row).array() != 0.0).any())
                support.push_back(row);
        Matrix compact(support.size(), jacobian.cols());
        for (std::size_t row = 0; row < support.size(); ++row)
            compact.row(row) = jacobian.row(support[row]);
        result.support.push_back(std::move(support));
        result.jacobians.push_back(std::move(compact));
    }
    return result;
}

Observation observations(Eigen::Index count = 7)
{
    Observation result;
    result.R.resize(count, 3);
    result.E.resize(1, count);
    result.G.resize(count, 3);
    for (Eigen::Index row = 0; row < count; ++row) {
        const double x = -0.4 + 0.021 * row;
        const double y = 0.3 * std::cos(0.7 * row);
        const double z = -0.2 + 0.031 * row;
        result.R.row(row) << x, y, z;
        result.E(0, row) =
            7.0 + 0.3 * x * x + std::cos(y) + 0.4 * z * z + 0.2 * x * y * z;
        result.G.row(row) << 0.6 * x + 0.2 * y * z, -std::sin(y) + 0.2 * x * z,
            0.8 * z + 0.2 * x * y;
    }
    return result;
}

AtomicInducingPosterior::Basis basis()
{
    AtomicInducingPosterior::Basis result;
    result.atomic_numbers = {78, 29, 78, 29, 78};
    result.values.resize(5, 2);
    result.values << -0.5, 0.2, -0.7, 0.4, 0.4, -0.3, 0.5, -0.2, -0.6, 0.9;
    return result;
}

Vector parameters(const AtomicInducingPosterior& model)
{
    return model.initialParameters(1.3, {{29, 0.75}, {78, 1.1}}, 0.17, 0.11);
}

Matrix queryPositions()
{
    Matrix result(3, 3);
    result << 0.2, -0.1, 0.4, -0.7, 0.3, 0.15, 0.5, 0.0, -0.25;
    return result;
}

std::vector<AtomicEnvironments> environments(const Matrix& positions)
{
    std::vector<AtomicEnvironments> result;
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        result.push_back(descriptor(positions.row(row).transpose()));
    return result;
}

Vector stack(const Observation& observation, double reference = 0.0)
{
    const auto n = observation.R.rows(), d = observation.R.cols();
    Vector result(n * (d + 1));
    for (Eigen::Index row = 0; row < n; ++row)
        result(row) = observation.E.data()[row] - reference;
    for (Eigen::Index column = 0; column < d; ++column)
        result.segment((column + 1) * n, n) = observation.G.col(column);
    return result;
}

void expectNear(const Matrix& actual, const Matrix& expected,
                double tolerance = 2e-10)
{
    ASSERT_EQ(actual.rows(), expected.rows());
    ASSERT_EQ(actual.cols(), expected.cols());
    EXPECT_LE((actual - expected).norm(),
              tolerance * std::max(1.0, expected.norm()));
}

void expectIdentical(const Matrix& actual, const Matrix& expected)
{
    ASSERT_EQ(actual.rows(), expected.rows());
    ASSERT_EQ(actual.cols(), expected.cols());
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(),
                          actual.size() * sizeof(double)),
              0);
}

// This reference factors Q+noise in the complete observation space. Its
// covariance blocks use the established differentiated atomic kernel.
struct DenseReference {
    double objective, trace_penalty;
    Vector mean;
    Matrix covariance;
};

DenseReference denseReference(
    const Observation& data, const Vector& theta, const Matrix& queries,
    double jitter = 0.0, std::optional<double> energy_reference = std::nullopt)
{
    const auto centers = basis();
    const double magnitude = std::exp(theta(0));
    const SpeciesEnvironmentKernel::LengthScales lengths{
        {29, std::exp(theta(1))}, {78, std::exp(theta(2))}};
    std::vector<AtomicEnvironments> inducing;
    for (Eigen::Index row = 0; row < centers.values.rows(); ++row)
        inducing.push_back({{centers.atomic_numbers[row]},
                            centers.values.row(row),
                            {Matrix::Zero(0, centers.values.cols())}});
    const auto train = environments(data.R), query = environments(queries);
    const auto block = [&](const AtomicEnvironments& left,
                           const AtomicEnvironments& right) {
        return SpeciesEnvironmentKernel::energyGradientBlock(
            left, right, lengths, magnitude);
    };
    const auto joint = [&](const auto& left, const auto& right, Eigen::Index dl,
                           Eigen::Index dr) {
        const Eigen::Index nl = left.size(), nr = right.size();
        Matrix result(nl * (dl + 1), nr * (dr + 1));
        for (Eigen::Index i = 0; i < nl; ++i)
            for (Eigen::Index j = 0; j < nr; ++j) {
                const Matrix pair = block(left[i], right[j]);
                for (Eigen::Index a = 0; a <= dl; ++a)
                    for (Eigen::Index b = 0; b <= dr; ++b)
                        result(a * nl + i, b * nr + j) = pair(a, b);
            }
        return result;
    };
    Matrix c = joint(inducing, inducing, 0, 0);
    c.diagonal().array() += magnitude * jitter;
    const Eigen::LLT<Matrix> cf(c);
    if (cf.info() != Eigen::Success)
        throw std::runtime_error("reference basis is singular");
    const Matrix f = joint(train, inducing, data.R.cols(), 0);
    const Matrix k = joint(train, train, data.R.cols(), data.R.cols());
    const Matrix q = f * cf.solve(f.transpose());
    Vector noise = Vector::Constant(k.rows(), std::exp(theta(4)));
    noise.head(data.R.rows()).setConstant(std::exp(theta(3)));
    Matrix noisy = q;
    noisy.diagonal() += noise;
    const Eigen::LLT<Matrix> factor(noisy);
    if (factor.info() != Eigen::Success)
        throw std::runtime_error("reference data covariance is singular");
    const double reference = energy_reference.value_or(data.E.data()[0]);
    const Vector y = stack(data, reference);
    const Vector alpha = factor.solve(y);
    const Matrix lower = factor.matrixL();
    DenseReference result;
    result.trace_penalty =
        0.5 * (k.diagonal() - q.diagonal()).cwiseQuotient(noise).sum();
    result.objective =
        0.5 * (y.dot(alpha) + 2.0 * lower.diagonal().array().log().sum() +
               y.size() * std::log(2.0 * std::numbers::pi)) +
        result.trace_penalty;
    const Matrix fq = joint(query, inducing, queries.cols(), 0);
    const Matrix projected = fq * cf.solve(f.transpose());
    result.mean = projected * alpha;
    result.mean.head(queries.rows()).array() += reference;
    result.covariance = joint(query, query, queries.cols(), queries.cols()) -
                        projected * factor.solve(projected.transpose());
    return result;
}

AtomicEnvironments valuesDescriptor(const Vector& x)
{
    AtomicEnvironments result;
    result.atomic_numbers = {78, 78, 29, 78};
    result.values.resize(4, 2);
    result.values << x(0), 0.5 * x(1) * x(1), x(1) + 0.2 * x(2), std::sin(x(0)),
        x(2), 0.2 * x(0) * x(1), -0.6, 0.9;
    return result;
}

TEST(AtomicInducingPosteriorTest, EnergyMarginalUsesOnlyValuesAndKeepsAllRows)
{
    const auto data = observations();
    int full_calls = 0, values_calls = 0;
    const auto full = [&](const Vector& x) {
        ++full_calls;
        return descriptor(x);
    };
    const auto values = [&](const Vector& x) {
        ++values_calls;
        return valuesDescriptor(x);
    };
    AtomicInducingPosterior model;
    model.prepare(data, full, basis(), 1e-5, std::nullopt, values);
    const Vector theta = parameters(model);
    ASSERT_TRUE(model.fit(theta));
    EXPECT_EQ(model.observationCount(), data.R.rows() * (data.R.cols() + 1));
    full_calls = values_calls = 0;
    const Matrix positions = queryPositions();
    Eigen::RowVectorXd energy;
    model.calculateEnergyVariance(positions, energy);
    EXPECT_EQ(full_calls, 0);
    EXPECT_EQ(values_calls, positions.rows());
    ASSERT_EQ(energy.size(), positions.rows());
    Observation joint;
    joint.R = positions;
    model.calculateVariance(joint);
    expectNear(energy, joint.E, 1e-11);
    const auto dense = denseReference(data, theta, positions, 1e-5);
    const Matrix expected =
        dense.covariance.diagonal().head(positions.rows()).transpose();
    expectNear(energy, expected);

    // Preparing without a values descriptor clears the optional query route.
    model.prepare(data, full, basis(), 1e-5);
    ASSERT_TRUE(model.fit(theta));
    full_calls = values_calls = 0;
    Eigen::RowVectorXd fallback;
    model.calculateEnergyVariance(positions, fallback);
    EXPECT_EQ(full_calls, positions.rows());
    EXPECT_EQ(values_calls, 0);
    expectIdentical(energy, fallback);
    model.invalidate();
    EXPECT_THROW(model.calculateEnergyVariance(positions, fallback),
                 std::logic_error);
}

TEST(AtomicInducingPosteriorTest, EnergyMarginalRetainsUnresolvedPriorVariance)
{
    const auto values = [](const Vector& x) {
        AtomicEnvironments result;
        result.atomic_numbers = {78};
        result.values = x.transpose();
        return result;
    };
    const auto full = [values](const Vector& x) {
        auto result = values(x);
        result.jacobians = {Matrix::Ones(1, 1)};
        return result;
    };
    Observation data;
    data.R = Matrix::Zero(1, 1);
    data.E = Matrix::Zero(1, 1);
    data.G = Matrix::Zero(1, 1);
    AtomicInducingPosterior::Basis centers{{78}, Matrix::Zero(1, 1)};
    AtomicInducingPosterior model;
    model.prepare(data, full, centers, 0.0, std::nullopt, values);
    const Vector theta = model.initialParameters(1.0, {{78, 0.7}}, 0.2, 0.3);
    ASSERT_TRUE(model.fit(theta));
    const Matrix positions = Matrix::Constant(1, 1, 2.0);
    Eigen::RowVectorXd energy;
    model.calculateEnergyVariance(positions, energy);
    const double cross = std::exp(-0.5 * 4.0 / (0.7 * 0.7));
    const double expected = 1.0 - (5.0 / 6.0) * cross * cross;
    ASSERT_GT(expected, 0.99);
    EXPECT_NEAR(energy(0), expected, 1e-14);
    Observation joint;
    joint.R = positions;
    model.calculateVariance(joint);
    EXPECT_NEAR(energy(0), joint.E(0, 0), 1e-14);
}

TEST(AtomicInducingPosteriorTest, EnergyMarginalRejectsInvalidValuesAndState)
{
    int invalid = 0;
    const auto values = [&](const Vector& x) {
        auto result = valuesDescriptor(x);
        if (invalid == 1)
            result.values(0, 0) = std::numeric_limits<double>::quiet_NaN();
        if (invalid == 2) result.values.conservativeResize(4, 1);
        if (invalid == 3) result.atomic_numbers.clear();
        if (invalid == 4) result.atomic_numbers[0] = 1;
        return result;
    };
    AtomicInducingPosterior model;
    model.prepare(observations(), descriptor, basis(), 0.0, std::nullopt,
                  values);
    Vector theta = parameters(model);
    ASSERT_TRUE(model.fit(theta));
    Eigen::RowVectorXd energy;
    for (invalid = 1; invalid <= 4; ++invalid) {
        SCOPED_TRACE(invalid);
        EXPECT_THROW(model.calculateEnergyVariance(queryPositions(), energy),
                     std::invalid_argument);
    }
    invalid = 0;
    EXPECT_THROW(model.calculateEnergyVariance(Matrix::Zero(1, 2), energy),
                 std::invalid_argument);
    model.calculateEnergyVariance(Matrix::Zero(0, 3), energy);
    EXPECT_EQ(energy.size(), 0);
    theta(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(model.fit(theta));
    EXPECT_THROW(model.calculateEnergyVariance(queryPositions(), energy),
                 std::logic_error);
}

TEST(AtomicInducingPosteriorTest, SupportedRowsPreserveTheCompletePosterior)
{
    AtomicInducingPosterior supported, dense;
    const auto data = observations();
    const auto forbidden = [](const Vector&) -> AtomicEnvironments {
        throw std::runtime_error("dense descriptor must not be called");
    };
    supported.prepare(data, forbidden, basis(), 1e-5, std::nullopt, {},
                      supportedDescriptor);
    dense.prepare(data, descriptor, basis(), 1e-5);
    EXPECT_EQ(supported.observationCount(), data.R.rows() * 4);
    EXPECT_EQ(supported.cachedJacobianElements(),
              dense.cachedJacobianElements());
    const Vector theta = parameters(dense);
    const auto actual = supported.evaluate(theta),
               expected = dense.evaluate(theta);
    EXPECT_EQ(actual.value, expected.value);
    EXPECT_EQ(actual.trace_penalty, expected.trace_penalty);
    expectIdentical(actual.gradient, expected.gradient);
    ASSERT_TRUE(supported.fit(theta));
    ASSERT_TRUE(dense.fit(theta));
    Observation a, b;
    a.R = b.R = queryPositions();
    supported.calculatePotential(a);
    dense.calculatePotential(b);
    expectIdentical(a.E, b.E);
    expectIdentical(a.G, b.G);
    supported.calculateVariance(a);
    dense.calculateVariance(b);
    expectIdentical(a.E, b.E);
    expectIdentical(a.G, b.G);
    Matrix ca, cb;
    supported.calculateCovariance(a.R, ca);
    dense.calculateCovariance(b.R, cb);
    expectIdentical(ca, cb);
    const Vector weights = Vector::LinSpaced(ca.rows(), -0.4, 0.8);
    EXPECT_EQ(supported.functionalVariance(a.R, weights),
              dense.functionalVariance(b.R, weights));
    Eigen::RowVectorXd energy;
    supported.calculateEnergyVariance(a.R, energy);
    expectNear(energy, b.E);
    EXPECT_EQ(supported.inverseCartesianLengthScale(a.R.row(0).transpose()),
              dense.inverseCartesianLengthScale(b.R.row(0).transpose()));
}

TEST(AtomicInducingPosteriorTest,
     SupportedRowsRejectInvalidLayoutsAndClearState)
{
    const auto data = observations();
    AtomicInducingPosterior model;
    for (int fault = 0; fault < 7; ++fault) {
        model.prepare(data, {}, basis(), 0.0, std::nullopt, {},
                      supportedDescriptor);
        ASSERT_TRUE(model.fit(parameters(model)));
        const auto broken = [fault](const Vector& x) {
            auto result = supportedDescriptor(x);
            switch (fault) {
                case 0:
                    ++result.dimensions;
                    break;
                case 1:
                    result.support.pop_back();
                    break;
                case 2:
                    result.support[0].push_back(2);
                    break;
                case 3:
                    result.support[0][1] = result.support[0][0];
                    break;
                case 4:
                    result.support[0][1] = x.size();
                    break;
                case 5:
                    result.support[0][0] = -1;
                    break;
                case 6:
                    result.jacobians[0](0, 0) =
                        std::numeric_limits<double>::quiet_NaN();
                    break;
            }
            return result;
        };
        EXPECT_THROW(
            model.prepare(data, {}, basis(), 0.0, std::nullopt, {}, broken),
            std::invalid_argument);
        EXPECT_FALSE(model.built());
        EXPECT_EQ(model.observationCount(), 0);
    }
    int calls = 0;
    const auto counted = [&calls](const Vector& x) {
        ++calls;
        return supportedDescriptor(x);
    };
    model.prepare(data, {}, basis(), 0.0, std::nullopt, {}, counted);
    const int prepared_calls = calls;
    model.prepare(data, descriptor, basis());
    ASSERT_TRUE(model.fit(parameters(model)));
    Observation query;
    query.R = queryPositions();
    model.calculatePotential(query);
    EXPECT_EQ(calls, prepared_calls);
    model.invalidate();
    EXPECT_THROW(model.calculatePotential(query), std::logic_error);
}

TEST(AtomicInducingPosteriorTest, PendingEvaluationPreservesTheFittedPosterior)
{
    AtomicInducingPosterior cached, direct;
    const auto data = observations();
    cached.prepare(data, descriptor, basis());
    direct.prepare(data, descriptor, basis());
    const Vector theta = parameters(cached);
    const auto objective = cached.evaluate(theta);
    ASSERT_TRUE(std::isfinite(objective.value));
    ASSERT_TRUE(cached.fit(theta));
    ASSERT_TRUE(direct.fit(theta));
    Observation actual, expected;
    actual.R = expected.R = queryPositions();
    cached.calculatePotential(actual);
    direct.calculatePotential(expected);
    expectIdentical(actual.E, expected.E);
    expectIdentical(actual.G, expected.G);

    Vector other = theta;
    other(1) += 0.3;
    ASSERT_TRUE(std::isfinite(cached.evaluate(other).value));
    cached.calculatePotential(actual);
    expectIdentical(actual.E, expected.E);
    expectIdentical(actual.G, expected.G);
    ASSERT_TRUE(cached.fit(other));
    ASSERT_TRUE(direct.fit(other));
    cached.calculateVariance(actual);
    direct.calculateVariance(expected);
    expectIdentical(actual.E, expected.E);
    expectIdentical(actual.G, expected.G);
}

TEST(AtomicInducingPosteriorTest, PendingEvaluationRequiresExactParameters)
{
    AtomicInducingPosterior cached, direct;
    const auto data = observations();
    cached.prepare(data, descriptor, basis());
    direct.prepare(data, descriptor, basis());
    const Vector theta = parameters(cached);
    for (const double change: {0.3, 1e-13}) {
        ASSERT_TRUE(std::isfinite(cached.evaluate(theta).value));
        Vector changed = theta;
        changed(1) += change;
        ASSERT_NE(changed(1), theta(1));
        ASSERT_TRUE(cached.fit(changed));
        ASSERT_TRUE(direct.fit(changed));
        Observation actual, expected;
        actual.R = expected.R = queryPositions();
        cached.calculatePotential(actual);
        direct.calculatePotential(expected);
        expectIdentical(actual.E, expected.E);
        expectIdentical(actual.G, expected.G);
        cached.calculateVariance(actual);
        direct.calculateVariance(expected);
        expectIdentical(actual.E, expected.E);
        expectIdentical(actual.G, expected.G);
    }
}

TEST(AtomicInducingPosteriorTest, PendingEvaluationCannotSurviveStateChanges)
{
    AtomicInducingPosterior cached, direct;
    const auto data = observations();
    cached.prepare(data, descriptor, basis());
    const Vector theta = parameters(cached);
    ASSERT_TRUE(std::isfinite(cached.evaluate(theta).value));
    auto changed = data;
    changed.E(0, 2) += 1.0;
    changed.G(4, 1) -= 0.7;
    cached.prepare(changed, descriptor, basis());
    direct.prepare(changed, descriptor, basis());
    ASSERT_TRUE(cached.fit(theta));
    ASSERT_TRUE(direct.fit(theta));
    Observation actual, expected;
    actual.R = expected.R = queryPositions();
    cached.calculatePotential(actual);
    direct.calculatePotential(expected);
    expectIdentical(actual.E, expected.E);
    expectIdentical(actual.G, expected.G);

    ASSERT_TRUE(std::isfinite(cached.evaluate(theta).value));
    cached.invalidate();
    EXPECT_FALSE(cached.fit(theta));
    EXPECT_FALSE(cached.built());
    cached.prepare(data, descriptor, basis());
    ASSERT_TRUE(std::isfinite(cached.evaluate(theta).value));
    Vector invalid = theta;
    invalid(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(std::isfinite(cached.evaluate(invalid).value));
    EXPECT_FALSE(cached.fit(invalid));
    EXPECT_FALSE(cached.built());
    EXPECT_THROW(cached.calculatePotential(actual), std::logic_error);
    EXPECT_TRUE(cached.fit(theta));
}

TEST(AtomicInducingPosteriorTest,
     ConcurrentLocalEvaluationsKeepIndependentResults)
{
    AtomicInducingPosterior model;
    model.prepare(observations(), descriptor, basis());
    const Vector theta = parameters(model);
    Vector other = theta;
    other(1) += 0.2;
    const auto expected = model.evaluate(theta);
    const auto expected_other = model.evaluate(other);
    auto first = std::async(std::launch::async,
                            [&model, theta] { return model.evaluate(theta); });
    auto second = std::async(std::launch::async,
                             [&model, other] { return model.evaluate(other); });
    const auto actual = first.get(), actual_other = second.get();
    EXPECT_NEAR(actual.value, expected.value, 1e-12);
    EXPECT_NEAR(actual_other.value, expected_other.value, 1e-12);
    expectNear(actual.gradient, expected.gradient, 1e-12);
    expectNear(actual_other.gradient, expected_other.gradient, 1e-12);
    ASSERT_TRUE(model.fit(theta));
    Observation prediction;
    prediction.R = queryPositions();
    model.calculatePotential(prediction);
    const auto reference = denseReference(observations(), theta, prediction.R);
    expectNear(stack(prediction), reference.mean);
}

TEST(AtomicInducingPosteriorTest,
     VariationalObjectiveMatchesCompleteDenseReference)
{
    const auto data = observations();
    for (double jitter: {0.0, 1e-5}) {
        AtomicInducingPosterior model;
        model.prepare(data, descriptor, basis(), jitter);
        EXPECT_EQ(model.parameterSpecies(), (std::vector<int>{29, 78}));
        EXPECT_EQ(model.observationCount(), data.R.rows() * 4);
        EXPECT_EQ(model.inducingCount(), 5);
        const Vector theta = parameters(model);
        const auto actual = model.evaluate(theta);
        const auto expected =
            denseReference(data, theta, queryPositions(), jitter);
        EXPECT_NEAR(actual.value, expected.objective, 2e-9);
        EXPECT_NEAR(actual.trace_penalty, expected.trace_penalty, 2e-9);
        EXPECT_GT(actual.trace_penalty, 1.0);
    }
}

TEST(AtomicInducingPosteriorTest, ExplicitEnergyReferenceMatchesDensePosterior)
{
    const auto data = observations();
    for (const double reference: {data.E.mean(), data.E.maxCoeff()}) {
        AtomicInducingPosterior model;
        model.prepare(data, descriptor, basis(), 1e-5, reference);
        const Vector theta = parameters(model);
        const auto expected =
            denseReference(data, theta, queryPositions(), 1e-5, reference);
        const auto actual = model.evaluate(theta);
        EXPECT_NEAR(actual.value, expected.objective, 2e-9);
        EXPECT_NEAR(actual.trace_penalty, expected.trace_penalty, 2e-9);
        ASSERT_TRUE(model.fit(theta));
        Observation prediction;
        prediction.R = queryPositions();
        model.calculatePotential(prediction);
        expectNear(stack(prediction), expected.mean);
        Matrix covariance;
        model.calculateCovariance(prediction.R, covariance);
        expectNear(covariance, expected.covariance);
    }
    for (const double invalid: {std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::quiet_NaN()}) {
        AtomicInducingPosterior model;
        model.prepare(data, descriptor, basis());
        ASSERT_TRUE(model.fit(parameters(model)));
        EXPECT_THROW(model.prepare(data, descriptor, basis(), 0.0, invalid),
                     std::invalid_argument);
        EXPECT_FALSE(model.built());
        EXPECT_EQ(model.observationCount(), 0);
    }
}

TEST(AtomicInducingPosteriorTest,
     EveryLogHyperparameterDerivativeMatchesDenseDifference)
{
    const auto data = observations();
    AtomicInducingPosterior model;
    model.prepare(data, descriptor, basis(), 1e-5);
    const Vector theta = parameters(model);
    const auto actual = model.evaluate(theta);
    constexpr double step = 1e-6;
    for (Eigen::Index parameter = 0; parameter < theta.size(); ++parameter) {
        SCOPED_TRACE(parameter);
        Vector plus = theta, minus = theta;
        plus(parameter) += step;
        minus(parameter) -= step;
        const double expected =
            (denseReference(data, plus, queryPositions(), 1e-5).objective -
             denseReference(data, minus, queryPositions(), 1e-5).objective) /
            (2.0 * step);
        EXPECT_NEAR(actual.gradient(parameter), expected,
                    3e-6 * std::max(1.0, std::abs(expected)));
    }
}

TEST(AtomicInducingPosteriorTest,
     PreparedTraceMatchesDenseAcrossGeometrySpeciesAndNoiseChanges)
{
    AtomicInducingPosterior model;
    auto data = observations(5);
    for (const double shift: {0.0, 0.6}) {
        data.R.col(0).array() += shift;
        data.R.col(1).array() -= 0.5 * shift;
        model.prepare(data, descriptor, basis(), 1e-5);
        EXPECT_EQ(model.observationCount(), data.R.rows() * 4);
        for (const bool emphasize_forces: {false, true}) {
            const Vector theta = model.initialParameters(
                emphasize_forces ? 0.7 : 1.8,
                {{29, emphasize_forces ? 0.4 : 1.5},
                 {78, emphasize_forces ? 1.4 : 0.35}},
                emphasize_forces ? 0.8 : 0.013, emphasize_forces ? 0.007 : 0.9);
            const auto actual = model.evaluate(theta);
            const auto expected =
                denseReference(data, theta, queryPositions(), 1e-5);
            ASSERT_TRUE(std::isfinite(actual.value));
            EXPECT_NEAR(actual.value, expected.objective,
                        2e-10 * std::max(1.0, std::abs(expected.objective)));
            EXPECT_NEAR(actual.trace_penalty, expected.trace_penalty,
                        2e-10 * std::max(1.0, expected.trace_penalty));
            constexpr double step = 1e-6;
            for (Eigen::Index parameter = 0; parameter < theta.size();
                 ++parameter) {
                SCOPED_TRACE(parameter);
                Vector plus = theta, minus = theta;
                plus(parameter) += step;
                minus(parameter) -= step;
                const double derivative =
                    (denseReference(data, plus, queryPositions(), 1e-5)
                         .objective -
                     denseReference(data, minus, queryPositions(), 1e-5)
                         .objective) /
                    (2.0 * step);
                EXPECT_NEAR(actual.gradient(parameter), derivative,
                            3e-6 * std::max(1.0, std::abs(derivative)));
            }
        }
    }
}

TEST(AtomicInducingPosteriorTest,
     PreparedTraceRetainsCancelingAndUnresolvedForceChannels)
{
    Observation data;
    data.R = Matrix::Zero(1, 7);
    data.E = Matrix::Zero(1, 1);
    data.G = Matrix::Zero(1, 7);
    AtomicInducingPosterior model;
    for (const double residual: {0.0, 1.0}) {
        const auto linear = [residual](const Vector& x) {
            Matrix common = Matrix::Zero(7, 2);
            common.row(0) << 0.1, 0.2;
            common.row(2) << 1.0 / 3.0, 0.7;
            common.row(5) << -0.2, 0.4;
            AtomicEnvironments environment;
            environment.atomic_numbers.assign(5, 78);
            environment.values.resize(5, 2);
            for (const double coefficient: {1.0, 2.0, -1.0, -2.0})
                environment.jacobians.push_back(coefficient * common);
            Matrix last = Matrix::Zero(7, 2);
            last.row(6) << residual * 0.125, residual * -0.25;
            environment.jacobians.push_back(last);
            for (Eigen::Index atom = 0; atom < 5; ++atom)
                environment.values.row(atom) =
                    x.transpose() * environment.jacobians[atom];
            return environment;
        };
        model.prepare(data, linear, {{78}, Matrix::Zero(1, 2)});
        EXPECT_EQ(model.observationCount(), 8);
        for (const double length: {0.003, 0.001})
            for (const double noise: {0.2, 1e-4}) {
                const Vector theta =
                    model.initialParameters(1.3, {{78, length}}, 0.1, noise);
                const auto actual = model.evaluate(theta);
                ASSERT_TRUE(std::isfinite(actual.value));
                const double magnitude = std::exp(theta(0));
                const double fitted_length = std::exp(theta(1));
                const double energy_noise = std::exp(theta(2));
                const double gradient_noise = std::exp(theta(3));
                const double energy_variance = 25.0 * magnitude;
                const double trace =
                    0.5 * magnitude * residual * residual *
                    (0.125 * 0.125 + 0.25 * 0.25) /
                    (fitted_length * fitted_length * gradient_noise);
                const double expected =
                    trace + 0.5 * (std::log(energy_variance + energy_noise) +
                                   7.0 * std::log(gradient_noise) +
                                   8.0 * std::log(2.0 * std::numbers::pi));
                EXPECT_NEAR(actual.value, expected,
                            2e-10 * std::max(1.0, std::abs(expected)));
                EXPECT_NEAR(actual.trace_penalty, trace,
                            2e-10 * std::max(1.0, trace));
                EXPECT_NEAR(actual.gradient(1), -2.0 * trace,
                            residual == 0.0 ? 1e-14 : 2e-10 * trace);
                EXPECT_NEAR(actual.gradient(3), 3.5 - trace,
                            2e-10 * std::max(1.0, trace));
            }
    }
}

TEST(AtomicInducingPosteriorTest, MeanAndAllForceComponentsMatchDenseReference)
{
    const auto data = observations();
    AtomicInducingPosterior model;
    model.prepare(data, descriptor, basis());
    const Vector theta = parameters(model);
    ASSERT_TRUE(model.fit(theta));
    Observation query;
    query.R = queryPositions();
    model.calculatePotential(query);
    ASSERT_EQ(query.E.rows(), 1);
    ASSERT_EQ(query.E.cols(), query.R.rows());
    ASSERT_EQ(query.G.rows(), query.R.rows());
    ASSERT_EQ(query.G.cols(), query.R.cols());
    expectNear(stack(query), denseReference(data, theta, query.R).mean);
    constexpr double step = 1e-6;
    for (Eigen::Index row = 0; row < query.R.rows(); ++row)
        for (Eigen::Index coordinate = 0; coordinate < query.R.cols();
             ++coordinate) {
            Observation plus, minus;
            plus.R = minus.R = query.R.row(row);
            plus.R(0, coordinate) += step;
            minus.R(0, coordinate) -= step;
            model.calculatePotential(plus);
            model.calculatePotential(minus);
            EXPECT_NEAR(query.G(row, coordinate),
                        (plus.E(0, 0) - minus.E(0, 0)) / (2.0 * step), 2e-8);
        }
}

TEST(AtomicInducingPosteriorTest,
     VarianceCovarianceAndFunctionalRetainPriorResidual)
{
    const auto data = observations();
    AtomicInducingPosterior model;
    model.prepare(data, descriptor, basis());
    const Vector theta = parameters(model);
    ASSERT_TRUE(model.fit(theta));
    Observation query;
    query.R = queryPositions();
    model.calculateVariance(query);
    ASSERT_EQ(query.E.rows(), 1);
    ASSERT_EQ(query.E.cols(), query.R.rows());
    Matrix covariance;
    model.calculateCovariance(query.R, covariance);
    const auto expected = denseReference(data, theta, query.R);
    expectNear(covariance, expected.covariance);
    expectNear(stack(query), covariance.diagonal());
    expectNear(covariance, covariance.transpose(), 1e-14);
    Eigen::SelfAdjointEigenSolver<Matrix> eigensolver(covariance);
    ASSERT_EQ(eigensolver.info(), Eigen::Success);
    EXPECT_GE(eigensolver.eigenvalues().minCoeff(), -1e-11);
    const Vector weights = Vector::LinSpaced(covariance.rows(), -0.8, 0.6);
    EXPECT_NEAR(model.functionalVariance(query.R, weights),
                weights.dot(covariance * weights), 2e-10);
    EXPECT_DOUBLE_EQ(
        model.functionalVariance(query.R, Vector::Zero(weights.size())), 0.0);
}

TEST(AtomicInducingPosteriorTest, LatentEnergyCentersDoNotEraseUnresolvedForces)
{
    for (double scale: {1.0, 1e-11}) {
        const auto linear = [scale](const Vector& x) {
            AtomicEnvironments result{{78},
                                      Matrix::Constant(1, 1, scale * x(0)),
                                      {Matrix::Constant(1, 1, scale)}};
            return result;
        };
        Observation data;
        data.R = Matrix::Zero(2, 1);
        data.E = Matrix::Zero(1, 2);
        data.G = Matrix::Constant(2, 1, 0.2);
        AtomicInducingPosterior model;
        model.prepare(data, linear, {{78}, Matrix::Zero(1, 1)});
        const Vector theta =
            model.initialParameters(1.4, {{78, 0.8}}, 0.1, 0.2);
        ASSERT_TRUE(model.fit(theta));
        Observation query;
        query.R = Matrix::Zero(1, 1);
        model.calculateVariance(query);
        const double unresolved = 1.4 * scale * scale / (0.8 * 0.8);
        EXPECT_GT(query.G(0, 0), 0.0);
        EXPECT_NEAR(query.G(0, 0), unresolved, unresolved * 1e-14);
        Matrix covariance;
        model.calculateCovariance(query.R, covariance);
        EXPECT_NEAR(covariance(1, 1), unresolved, unresolved * 1e-14);
        Vector weights(2);
        weights << 0.0, 1.0;
        EXPECT_NEAR(model.functionalVariance(query.R, weights), unresolved,
                    unresolved * 1e-14);
    }
}

TEST(AtomicInducingPosteriorTest,
     CancelingEnvironmentJacobiansRetainZeroVariance)
{
    const std::vector<std::vector<double>> cases{{1.0, 2.0, -3.0},
                                                 {1.0, 2.0, -1.0, -2.0}};
    for (const auto& coefficients: cases)
        for (const double requested_length: {0.003, 0.001}) {
            const auto linear = [coefficients](const Vector& x) {
                AtomicEnvironments result;
                result.atomic_numbers.assign(coefficients.size(), 78);
                result.values.resize(coefficients.size(), 1);
                for (std::size_t atom = 0; atom < coefficients.size(); ++atom) {
                    result.values(atom, 0) = coefficients[atom] * x(0);
                    result.jacobians.push_back(
                        Matrix::Constant(1, 1, coefficients[atom]));
                }
                return result;
            };
            Observation data;
            data.R = Matrix::Zero(1, 1);
            data.E = Matrix::Zero(1, 1);
            data.G = Matrix::Zero(1, 1);
            AtomicInducingPosterior model;
            model.prepare(data, linear, {{78}, Matrix::Zero(1, 1)});
            const Vector theta = model.initialParameters(
                1.0, {{78, requested_length}}, 0.1, 0.2);
            const auto objective = model.evaluate(theta);
            ASSERT_TRUE(std::isfinite(objective.value));
            EXPECT_NEAR(objective.gradient(1), 0.0, 1e-14);
            ASSERT_TRUE(model.fit(theta));
            Observation query;
            query.R = data.R;
            ASSERT_NO_THROW(model.calculateVariance(query));
            EXPECT_NEAR(query.G(0, 0), 0.0, 1e-14);
            Matrix covariance;
            ASSERT_NO_THROW(model.calculateCovariance(query.R, covariance));
            EXPECT_NEAR(covariance(1, 1), 0.0, 1e-14);
            Vector weights(2);
            weights << 0.0, 1.0;
            EXPECT_NEAR(model.functionalVariance(query.R, weights), 0.0, 1e-14);

            // Distinct neighboring environments also use the same contraction;
            // the scalar analytic kernel supplies an independent posterior.
            const long double length = std::exp(theta(1));
            const long double inverse = 1.0L / (length * length);
            query.R(0, 0) = static_cast<double>(length * 1e-3L);
            const long double x = query.R(0, 0);
            long double prior = 0.0L, cross = 0.0L;
            for (const long double a: coefficients) {
                const long double feature = a * x;
                cross -= inverse * feature * a *
                         std::exp(-0.5L * inverse * feature * feature);
                for (const long double b: coefficients) {
                    const long double delta = (a - b) * x;
                    const long double distance = inverse * delta * delta;
                    prior += inverse * a * b * (1.0L - distance) *
                             std::exp(-0.5L * distance);
                }
            }
            const long double atoms = coefficients.size();
            const long double system =
                1.0L + atoms * atoms / std::exp(theta(2));
            const double expected = static_cast<double>(
                prior + cross * cross * (1.0L / system - 1.0L));
            ASSERT_GT(expected, 0.0);
            model.calculateVariance(query);
            const double tolerance = 2e-10 * std::max(1.0, expected);
            EXPECT_NEAR(query.G(0, 0), expected, tolerance);
            model.calculateCovariance(query.R, covariance);
            EXPECT_NEAR(covariance(1, 1), expected, tolerance);
            EXPECT_NEAR(model.functionalVariance(query.R, weights), expected,
                        tolerance);
        }
}

TEST(AtomicInducingPosteriorTest, CompleteRawGradientRowsAffectConditioning)
{
    auto data = observations();
    AtomicInducingPosterior model;
    model.prepare(data, descriptor, basis());
    const Vector theta = parameters(model);
    ASSERT_TRUE(model.fit(theta));
    Observation original;
    original.R = queryPositions();
    model.calculatePotential(original);
    data.G.col(2).array() += 0.7;
    model.prepare(data, descriptor, basis());
    ASSERT_TRUE(model.fit(theta));
    Observation changed;
    changed.R = original.R;
    model.calculatePotential(changed);
    EXPECT_GT((stack(changed) - stack(original)).norm(), 1e-3);
    expectNear(stack(changed), denseReference(data, theta, changed.R).mean);
}

TEST(AtomicInducingPosteriorTest,
     RejectedParametersAndPreparationClearFittedState)
{
    AtomicInducingPosterior model;
    const auto data = observations();
    model.prepare(data, descriptor, basis());
    const Vector theta = parameters(model);
    for (Eigen::Index index: {Eigen::Index(3), Eigen::Index(4)})
        for (double invalid:
             {-1000.0, 1000.0, std::numeric_limits<double>::infinity(),
              std::numeric_limits<double>::quiet_NaN()}) {
            ASSERT_TRUE(model.fit(theta));
            Vector bad = theta;
            bad(index) = invalid;
            EXPECT_TRUE(std::isinf(model.evaluate(bad).value));
            EXPECT_FALSE(model.fit(bad));
            EXPECT_FALSE(model.built());
            Observation query;
            query.R = queryPositions();
            EXPECT_THROW(model.calculatePotential(query), std::logic_error);
        }
    ASSERT_TRUE(model.fit(theta));
    auto incomplete = data;
    incomplete.G.conservativeResize(incomplete.G.rows(), 2);
    EXPECT_THROW(model.prepare(incomplete, descriptor, basis()),
                 std::invalid_argument);
    EXPECT_FALSE(model.built());
    EXPECT_EQ(model.observationCount(), 0);
    model.prepare(data, descriptor, basis());
    ASSERT_TRUE(model.fit(theta));
    const auto broken = [](const Vector&) -> AtomicEnvironments {
        throw std::runtime_error("descriptor failure");
    };
    EXPECT_THROW(model.prepare(data, broken, basis()), std::runtime_error);
    EXPECT_FALSE(model.built());
    EXPECT_EQ(model.inducingCount(), 0);
}

TEST(AtomicInducingPosteriorTest,
     BasisIsOwnedAndRepreparationInvalidatesFactors)
{
    AtomicInducingPosterior model;
    auto centers = basis();
    model.prepare(observations(), descriptor, centers);
    const Vector theta = parameters(model);
    const auto reference = model.evaluate(theta);
    centers.values.setConstant(100.0);
    const auto repeated = model.evaluate(theta);
    EXPECT_EQ(std::memcmp(&reference.value, &repeated.value, sizeof(double)),
              0);
    expectIdentical(reference.gradient, repeated.gradient);
    ASSERT_TRUE(model.fit(theta));
    auto singular = basis();
    singular.values.row(2) = singular.values.row(0);
    model.prepare(observations(), descriptor, singular);
    EXPECT_FALSE(model.built());
    EXPECT_FALSE(model.fit(theta));
    EXPECT_FALSE(model.built());
}

TEST(AtomicInducingPosteriorTest, PredictionArithmeticMatchesDenseConditioning)
{
    struct RestoreMode {
        std::optional<std::string> original;
        RestoreMode()
        {
            if (const char* value = std::getenv("GPR_PREDICT_SUM"))
                original = value;
        }
        ~RestoreMode()
        {
            if (original)
                setenv("GPR_PREDICT_SUM", original->c_str(), 1);
            else
                unsetenv("GPR_PREDICT_SUM");
        }
    } restore;
    AtomicInducingPosterior model;
    const auto data = observations();
    model.prepare(data, descriptor, basis());
    const Vector theta = parameters(model);
    ASSERT_TRUE(model.fit(theta));
    const auto reference = denseReference(data, theta, queryPositions());
    for (const char* mode: {"compensated", "scheme1", "scheme2"}) {
        SCOPED_TRACE(mode);
        ASSERT_EQ(setenv("GPR_PREDICT_SUM", mode, 1), 0);
        Observation query;
        query.R = queryPositions();
        model.calculatePotential(query);
        expectNear(stack(query), reference.mean);
    }
}

TEST(AtomicInducingPosteriorTest, CartesianStencilScaleUsesFittedAtomicLengths)
{
    AtomicInducingPosterior model;
    model.prepare(observations(), descriptor, basis());
    Vector theta = parameters(model);
    ASSERT_TRUE(model.fit(theta));
    const Vector position = queryPositions().row(0).transpose();
    const auto environment = descriptor(position);
    double expected = 0.0;
    for (std::size_t atom = 0; atom < environment.jacobians.size(); ++atom) {
        const double length =
            environment.atomic_numbers[atom] == 29 ? 0.75 : 1.1;
        expected =
            std::max(expected, environment.jacobians[atom].norm() / length);
    }
    EXPECT_GT(expected, 0.0);
    EXPECT_NEAR(model.inverseCartesianLengthScale(position), expected, 1e-13);
    theta.segment(1, 2).array() += std::log(3.0);
    ASSERT_TRUE(model.fit(theta));
    EXPECT_NEAR(model.inverseCartesianLengthScale(position), expected / 3.0,
                1e-13);
    model.invalidate();
    EXPECT_THROW(model.inverseCartesianLengthScale(position), std::logic_error);
}

TEST(AtomicInducingPosteriorTest, EigenThreadSettingsPreserveCompactArithmetic)
{
    struct RestoreThreads {
        int value = Eigen::nbThreads();
        ~RestoreThreads()
        {
            Eigen::setNbThreads(value);
        }
    } restore;
    constexpr Eigen::Index dimensions = 192, centers = 96, atoms = 12;
    const auto sparse = [](const Vector& x) {
        AtomicEnvironments result;
        result.atomic_numbers.assign(atoms, 78);
        result.values.resize(atoms, 1);
        result.jacobians.assign(atoms, Matrix::Zero(dimensions, 1));
        for (Eigen::Index atom = 0; atom < atoms; ++atom) {
            result.values(atom, 0) = 2.0 * atom + x(3 * atom);
            result.jacobians[atom](3 * atom, 0) = 1.0;
        }
        return result;
    };
    Observation data;
    data.R.resize(3, dimensions);
    data.E.resize(1, 3);
    data.E << 0.0, 0.2, -0.1;
    data.G = Matrix::Zero(3, dimensions);
    for (Eigen::Index row = 0; row < data.R.rows(); ++row)
        for (Eigen::Index coordinate = 0; coordinate < dimensions; ++coordinate)
            data.R(row, coordinate) = 0.01 * coordinate + 0.03 * row;
    AtomicInducingPosterior::Basis inducing;
    inducing.atomic_numbers.assign(centers, 78);
    inducing.values = Vector::LinSpaced(centers, 0.0, 0.4 * (centers - 1));
    AtomicInducingPosterior model;
    model.prepare(data, sparse, inducing);
    const Vector theta = model.initialParameters(1.3, {{78, 0.35}}, 0.17, 0.11);
    Eigen::setNbThreads(1);
    const auto single = model.evaluate(theta);
    ASSERT_TRUE(model.fit(theta));
    Observation expected;
    expected.R = data.R;
    model.calculatePotential(expected);
    Eigen::setNbThreads(4);
    const auto threaded = model.evaluate(theta);
    EXPECT_EQ(std::memcmp(&single.value, &threaded.value, sizeof(double)), 0);
    expectIdentical(single.gradient, threaded.gradient);
    ASSERT_TRUE(model.fit(theta));
    Observation actual;
    actual.R = data.R;
    model.calculatePotential(actual);
    expectIdentical(actual.E, expected.E);
    expectIdentical(actual.G, expected.G);
}

TEST(AtomicInducingPosteriorTest,
     ConcurrentFitsRestoreEigenThreadsAndStayDeterministic)
{
    struct RestoreThreads {
        int value = Eigen::nbThreads();
        ~RestoreThreads()
        {
            Eigen::setNbThreads(value);
        }
    } restore;
    constexpr Eigen::Index dimensions = 192, centers = 96, atoms = 12;
    const auto sparse = [](const Vector& x) {
        AtomicEnvironments result;
        result.atomic_numbers.assign(atoms, 78);
        result.values.resize(atoms, 1);
        result.jacobians.assign(atoms, Matrix::Zero(dimensions, 1));
        for (Eigen::Index atom = 0; atom < atoms; ++atom) {
            result.values(atom, 0) = 2.0 * atom + x(3 * atom);
            result.jacobians[atom](3 * atom, 0) = 1.0;
        }
        return result;
    };
    Observation data0;
    data0.R.resize(3, dimensions);
    data0.E.resize(1, 3);
    data0.E << 0.0, 0.2, -0.1;
    data0.G = Matrix::Zero(3, dimensions);
    for (Eigen::Index row = 0; row < data0.R.rows(); ++row)
        for (Eigen::Index coordinate = 0; coordinate < dimensions; ++coordinate)
            data0.R(row, coordinate) = 0.01 * coordinate + 0.03 * row;
    Observation data1 = data0;
    data1.E << 0.1, -0.15, 0.25;
    data1.R.array() += 0.02;

    AtomicInducingPosterior::Basis inducing;
    inducing.atomic_numbers.assign(centers, 78);
    inducing.values = Vector::LinSpaced(centers, 0.0, 0.4 * (centers - 1));

    AtomicInducingPosterior ref_model0;
    ref_model0.prepare(data0, sparse, inducing);
    const Vector theta0 =
        ref_model0.initialParameters(1.3, {{78, 0.35}}, 0.17, 0.11);

    AtomicInducingPosterior ref_model1;
    ref_model1.prepare(data1, sparse, inducing);
    const Vector theta1 =
        ref_model1.initialParameters(1.1, {{78, 0.42}}, 0.13, 0.09);

    Eigen::setNbThreads(1);
    const auto ref_eval0 = ref_model0.evaluate(theta0);
    ASSERT_TRUE(ref_model0.fit(theta0));
    Observation ref_pot0;
    ref_pot0.R = data0.R;
    ref_model0.calculatePotential(ref_pot0);

    const auto ref_eval1 = ref_model1.evaluate(theta1);
    ASSERT_TRUE(ref_model1.fit(theta1));
    Observation ref_pot1;
    ref_pot1.R = data1.R;
    ref_model1.calculatePotential(ref_pot1);

    constexpr int kConfiguredThreads = 4;
    constexpr int kRounds = 16;
    Eigen::setNbThreads(kConfiguredThreads);
    const int expected_threads = Eigen::nbThreads();
#ifdef _OPENMP
    ASSERT_EQ(expected_threads, kConfiguredThreads);
#else
    // Without OpenMP Eigen has no thread team to restrict, so this build has
    // nothing for the guard to save or restore. State that, do not skip.
    ASSERT_EQ(expected_threads, 1);
#endif

    std::mutex start_mutex;
    std::condition_variable start_cv;
    int arrived = 0;
    int generation = 0;
    auto sync_start = [&]() {
        std::unique_lock<std::mutex> lock(start_mutex);
        const int my_gen = generation;
        if (++arrived == 2) {
            arrived = 0;
            ++generation;
            start_cv.notify_all();
        } else {
            start_cv.wait(lock, [&]() { return generation != my_gen; });
        }
    };

    for (int round = 0; round < kRounds; ++round) {
        AtomicInducingPosterior::Objective eval0, eval1;
        bool fit0 = false, fit1 = false;
        Observation pot0, pot1;
        pot0.R = data0.R;
        pot1.R = data1.R;

        std::thread t0([&]() {
            AtomicInducingPosterior model;
            model.prepare(data0, sparse, inducing);
            sync_start();
            eval0 = model.evaluate(theta0);
            fit0 = model.fit(theta0);
            if (fit0) model.calculatePotential(pot0);
        });
        std::thread t1([&]() {
            AtomicInducingPosterior model;
            model.prepare(data1, sparse, inducing);
            sync_start();
            eval1 = model.evaluate(theta1);
            fit1 = model.fit(theta1);
            if (fit1) model.calculatePotential(pot1);
        });
        t0.join();
        t1.join();

        EXPECT_EQ(Eigen::nbThreads(), expected_threads) << "round=" << round;
        EXPECT_TRUE(fit0);
        EXPECT_TRUE(fit1);
        EXPECT_EQ(std::memcmp(&ref_eval0.value, &eval0.value, sizeof(double)),
                  0);
        EXPECT_EQ(std::memcmp(&ref_eval1.value, &eval1.value, sizeof(double)),
                  0);
        expectIdentical(eval0.gradient, ref_eval0.gradient);
        expectIdentical(eval1.gradient, ref_eval1.gradient);
        expectIdentical(pot0.E, ref_pot0.E);
        expectIdentical(pot0.G, ref_pot0.G);
        expectIdentical(pot1.E, ref_pot1.E);
        expectIdentical(pot1.G, ref_pot1.G);
    }
}

// calculatePotential runs the descriptor while it holds the serial Eigen
// guard, so a descriptor callback executes inside the guard's scope. These
// tests use that to place two callers at known points of the guard, which the
// randomized concurrent tests above cannot do.
namespace guard_probe {
struct RestoreThreads {
    int value = Eigen::nbThreads();
    ~RestoreThreads()
    {
        Eigen::setNbThreads(value);
    }
};

constexpr int kTeam = 4;

// Eigen's thread count is a settable team only in an OpenMP build.
void configureTeam()
{
    Eigen::setNbThreads(kTeam);
#ifdef _OPENMP
    ASSERT_EQ(Eigen::nbThreads(), kTeam);
#else
    ASSERT_EQ(Eigen::nbThreads(), 1)
        << "Eigen runs one thread without OpenMP; there is no team for the "
           "guard to save, restrict or restore in this build";
#endif
}

int expectedRestoredThreads()
{
#ifdef _OPENMP
    return kTeam;
#else
    return 1;
#endif
}

AtomicInducingPosterior fitted(SpeciesEnvironmentKernel::Descriptor callback)
{
    AtomicInducingPosterior model;
    model.prepare(observations(), std::move(callback), basis());
    if (!model.fit(parameters(model))) throw std::runtime_error("fit failed");
    return model;
}

Observation singleQuery()
{
    Observation image;
    image.R = queryPositions().topRows(1);
    return image;
}
}  // namespace guard_probe

TEST(AtomicInducingPosteriorTest, GuardKeepsEigenSerialWhileAnotherCallerWaits)
{
    using namespace std::chrono_literals;
    guard_probe::RestoreThreads restore;

    std::mutex m;
    std::condition_variable cv;
    bool armed = false, a_inside = false, b_inside = false, a_done = false;
    bool b_entered_while_a_inside = false;
    int threads_seen_by_b = -1;

    std::thread::id a_id, b_id;
    const auto probe = [&](const Vector& x) {
        if (armed) {
            std::unique_lock<std::mutex> lock(m);
            if (std::this_thread::get_id() == a_id) {
                a_inside = true;
                cv.notify_all();
                // A correct guard keeps B out until A has left, so this wait
                // runs to its deadline. An unsynchronized guard lets B in at
                // once.
                cv.wait_for(lock, 300ms, [&]() { return b_inside; });
                b_entered_while_a_inside = b_inside;
            } else if (std::this_thread::get_id() == b_id) {
                b_inside = true;
                cv.notify_all();
                cv.wait(lock, [&]() { return a_done; });
                threads_seen_by_b = Eigen::nbThreads();
            }
        }
        return descriptor(x);
    };
    auto model_a = guard_probe::fitted(probe);
    auto model_b = guard_probe::fitted(probe);

    guard_probe::configureTeam();
    if (::testing::Test::HasFatalFailure()) return;

    auto image_a = guard_probe::singleQuery();
    auto image_b = guard_probe::singleQuery();
    {
        std::lock_guard<std::mutex> lock(m);
        armed = true;
    }
    std::thread a([&]() {
        {
            std::lock_guard<std::mutex> lock(m);
            a_id = std::this_thread::get_id();
        }
        model_a.calculatePotential(image_a);
        std::lock_guard<std::mutex> lock(m);
        a_done = true;
        cv.notify_all();
    });
    std::thread b([&]() {
        {
            std::unique_lock<std::mutex> lock(m);
            cv.wait(lock, [&]() { return a_inside; });
            b_id = std::this_thread::get_id();
        }
        model_b.calculatePotential(image_b);
    });
    a.join();
    b.join();

    EXPECT_FALSE(b_entered_while_a_inside)
        << "a second caller entered the guarded section while the first held "
           "it";
    EXPECT_EQ(threads_seen_by_b, 1)
        << "the second caller must see one Eigen thread inside its own guard";
    EXPECT_EQ(Eigen::nbThreads(), guard_probe::expectedRestoredThreads());
}

TEST(AtomicInducingPosteriorTest,
     GuardIsReleasedAndThreadsRestoredWhenTheScopeUnwinds)
{
    using namespace std::chrono_literals;
    guard_probe::RestoreThreads restore;

    std::atomic<bool> armed{false};
    std::atomic<int> threads_inside_throw{-1};
    const auto probe = [&](const Vector& x) {
        if (armed.load()) {
            threads_inside_throw = Eigen::nbThreads();
            throw std::runtime_error("descriptor failed under the guard");
        }
        return descriptor(x);
    };
    auto thrower = guard_probe::fitted(probe);
    auto bystander = guard_probe::fitted(descriptor);

    guard_probe::configureTeam();
    if (::testing::Test::HasFatalFailure()) return;

    auto image = guard_probe::singleQuery();
    armed = true;
    EXPECT_THROW(thrower.calculatePotential(image), std::runtime_error);
    armed = false;
    // The throw happened with the guard held, so the callback saw one thread.
    EXPECT_EQ(threads_inside_throw.load(), 1);
    EXPECT_EQ(Eigen::nbThreads(), guard_probe::expectedRestoredThreads());

    // A different thread must be able to take the process-wide guard. If the
    // unwind had left it held, this call would block for good.
    std::promise<int> done;
    auto result = done.get_future();
    std::thread other([&]() {
        auto query = guard_probe::singleQuery();
        bystander.calculatePotential(query);
        done.set_value(Eigen::nbThreads());
    });
    const bool released = result.wait_for(30s) == std::future_status::ready;
    EXPECT_TRUE(released) << "the guard stayed held after an exception";
    if (released) {
        other.join();
        EXPECT_EQ(result.get(), guard_probe::expectedRestoredThreads());
    } else {
        other.detach();
    }
}

TEST(AtomicInducingPosteriorTest,
     ProductionScaleRepeatedEnvironmentsPreserveRegularizedDirections)
{
    constexpr Eigen::Index atoms = 343, moving = 175, dimensions = 3 * moving;
    constexpr double noise = 1e-4, jitter = 1e-10;
    const auto repeated = [](const Vector& x) {
        AtomicEnvironments result;
        result.atomic_numbers.assign(atoms, 78);
        result.values = Matrix::Zero(atoms, 4);
        result.values.col(0).setOnes();
        result.jacobians.assign(atoms, Matrix::Zero(dimensions, 4));
        for (Eigen::Index atom = 0; atom < moving; ++atom) {
            Eigen::Vector4d value;
            value << 1.0, x.segment<3>(3 * atom);
            const double norm = value.norm();
            result.values.row(atom) = value.transpose() / norm;
            for (Eigen::Index axis = 0; axis < 3; ++axis)
                result.jacobians[atom].row(3 * atom + axis) =
                    (Eigen::Vector4d::Unit(axis + 1) / norm -
                     value * x(3 * atom + axis) / (norm * norm * norm))
                        .transpose();
        }
        return result;
    };
    Observation data;
    data.R = Matrix::Zero(1, dimensions);
    data.E = Matrix::Constant(1, 1, 7.0);
    data.G = Matrix::Zero(1, dimensions);
    AtomicInducingPosterior::Basis centers;
    centers.atomic_numbers = {78, 78};
    centers.values = Matrix::Zero(2, 4);
    centers.values.col(0).setOnes();
    AtomicInducingPosterior model;
    model.prepare(data, repeated, centers, jitter);
    EXPECT_EQ(model.cachedJacobianElements(),
              static_cast<std::size_t>(dimensions * 4));
    EXPECT_LT(model.cachedJacobianElements(),
              static_cast<std::size_t>(atoms * dimensions * 4));
    const Vector theta =
        model.initialParameters(1.0, {{78, 1.0}}, noise, noise);
    const auto objective = model.evaluate(theta);
    ASSERT_TRUE(std::isfinite(objective.value));
    EXPECT_TRUE(objective.gradient.allFinite());
    ASSERT_TRUE(model.fit(theta));
    ASSERT_EQ(model.observationCount(), dimensions + 1);
    ASSERT_EQ(model.inducingCount(), 2);

    // Two repeated centers have one observed sum and one jitter-regularized
    // difference. The energy cross covariance scales with every atom, while
    // all Cartesian derivative channels retain their unresolved prior.
    const double prior_energy = static_cast<double>(atoms * atoms);
    const double projected_energy = prior_energy * 2.0 / (2.0 + jitter);
    const double residual_energy = prior_energy * jitter / (2.0 + jitter);
    const double trace_penalty = 0.5 * (dimensions + residual_energy) / noise;
    const double expected_objective =
        0.5 *
            (std::log(projected_energy + noise) + dimensions * std::log(noise) +
             (dimensions + 1) * std::log(2.0 * std::numbers::pi)) +
        trace_penalty;
    EXPECT_NEAR(objective.value, expected_objective, 1e-5);
    EXPECT_NEAR(objective.trace_penalty, trace_penalty, 1e-5);
    EXPECT_NEAR(
        objective.gradient(0),
        trace_penalty + 0.5 * projected_energy / (projected_energy + noise),
        1e-5);
    EXPECT_NEAR(objective.gradient(1), -dimensions / noise, 1e-5);
    EXPECT_NEAR(
        objective.gradient(2),
        0.5 * (noise / (projected_energy + noise) - residual_energy / noise),
        1e-5);
    EXPECT_NEAR(objective.gradient(3), 0.5 * dimensions * (1.0 - 1.0 / noise),
                1e-5);
    Observation query;
    query.R = data.R;
    model.calculatePotential(query);
    EXPECT_DOUBLE_EQ(query.E(0, 0), data.E(0, 0));
    EXPECT_EQ(query.G.norm(), 0.0);
    model.calculateVariance(query);
    EXPECT_NEAR(
        query.E(0, 0),
        residual_energy + noise * projected_energy / (projected_energy + noise),
        2e-8);
    ASSERT_EQ(query.G.cols(), dimensions);
    for (Eigen::Index coordinate = 0; coordinate < dimensions; ++coordinate)
        EXPECT_NEAR(query.G(0, coordinate), 1.0, 1e-12);
    Vector difference = Vector::Zero(dimensions + 1);
    difference(1) = 1.0;
    difference(4) = -1.0;
    EXPECT_NEAR(model.functionalVariance(data.R, difference), 0.0, 1e-10);
    Matrix joint;
    model.calculateCovariance(data.R, joint);
    EXPECT_NEAR(joint(1, 4), 1.0, 1e-12);
    EXPECT_NEAR(joint(1, 2), 0.0, 1e-12);
    EXPECT_NEAR(joint(0, 0), query.E(0, 0), 2e-8);
    model.invalidate();
    EXPECT_EQ(model.cachedJacobianElements(), 0U);
}

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
void initializeMpi()
{
    static int argc = 0;
    static char** argv = nullptr;
    static gpr::MpiLifetime lifetime(argc, argv);
}

TEST(AtomicInducingPosteriorTest, SupportedRowsPreserveProcessPartitions)
{
    initializeMpi();
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    AtomicInducingPosterior local, distributed(world);
    const auto data = observations();
    local.prepare(data, descriptor, basis());
    distributed.prepare(data, {}, basis(), 0.0, std::nullopt, {},
                        supportedDescriptor);
    const Vector theta = parameters(local);
    const auto expected = local.evaluate(theta),
               actual = distributed.evaluate(theta);
    EXPECT_EQ(actual.value, expected.value);
    EXPECT_EQ(actual.trace_penalty, expected.trace_penalty);
    expectIdentical(actual.gradient, expected.gradient);
    ASSERT_TRUE(local.fit(theta));
    ASSERT_TRUE(distributed.fit(theta));
    Observation a, b;
    a.R = b.R = queryPositions();
    local.calculatePotential(a);
    distributed.calculatePotential(b);
    expectIdentical(a.E, b.E);
    expectIdentical(a.G, b.G);
    const auto broken = [rank = world->view().rank](const Vector& x) {
        auto result = supportedDescriptor(x);
        if (rank == 0) result.support[0][0] = -1;
        return result;
    };
    EXPECT_THROW(
        distributed.prepare(data, {}, basis(), 0.0, std::nullopt, {}, broken),
        std::exception);
    EXPECT_FALSE(distributed.built());
    EXPECT_EQ(distributed.observationCount(), 0);
}

TEST(AtomicInducingPosteriorTest, FitReuseRequiresEveryRankToHoldTheEvaluation)
{
    initializeMpi();
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    AtomicInducingPosterior cached(world), uncached(world), direct;
    const auto data = observations();
    cached.prepare(data, descriptor, basis());
    uncached.prepare(data, descriptor, basis());
    direct.prepare(data, descriptor, basis());
    const Vector theta = parameters(cached);
    ASSERT_TRUE(std::isfinite(cached.evaluate(theta).value));
    auto& selected = world->view().rank == 0 ? uncached : cached;
    ASSERT_TRUE(selected.fit(theta));
    ASSERT_TRUE(direct.fit(theta));
    Observation actual, expected;
    actual.R = expected.R = queryPositions();
    selected.calculatePotential(actual);
    direct.calculatePotential(expected);
    expectIdentical(actual.E, expected.E);
    expectIdentical(actual.G, expected.G);
    selected.calculateVariance(actual);
    direct.calculateVariance(expected);
    expectIdentical(actual.E, expected.E);
    expectIdentical(actual.G, expected.G);

    ASSERT_TRUE(std::isfinite(cached.evaluate(theta).value));
    ASSERT_TRUE(cached.fit(theta));
    cached.calculateVariance(actual);
    expectIdentical(actual.E, expected.E);
    expectIdentical(actual.G, expected.G);
    ASSERT_TRUE(std::isfinite(cached.evaluate(theta).value));
    Vector invalid = theta;
    if (world->view().rank == 0)
        invalid(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(cached.fit(invalid));
    EXPECT_FALSE(cached.built());
}

TEST(AtomicInducingPosteriorTest, ProcessPartitionsMatchLocalArithmeticExactly)
{
    initializeMpi();
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    for (Eigen::Index count: {1, 7, 37}) {
        SCOPED_TRACE(count);
        AtomicInducingPosterior local, distributed(world);
        const auto data = observations(count);
        local.prepare(data, descriptor, basis());
        distributed.prepare(data, descriptor, basis());
        const Vector theta = parameters(local);
        const auto expected = local.evaluate(theta),
                   actual = distributed.evaluate(theta);
        EXPECT_EQ(std::memcmp(&expected.value, &actual.value, sizeof(double)),
                  0);
        EXPECT_EQ(std::memcmp(&expected.trace_penalty, &actual.trace_penalty,
                              sizeof(double)),
                  0);
        expectIdentical(actual.gradient, expected.gradient);
        ASSERT_TRUE(local.fit(theta));
        ASSERT_TRUE(distributed.fit(theta));
        Observation wanted, received;
        wanted.R = received.R = queryPositions();
        local.calculatePotential(wanted);
        distributed.calculatePotential(received);
        expectIdentical(received.E, wanted.E);
        expectIdentical(received.G, wanted.G);
        local.calculateVariance(wanted);
        distributed.calculateVariance(received);
        expectIdentical(received.E, wanted.E);
        expectIdentical(received.G, wanted.G);
        Matrix expected_covariance, actual_covariance;
        local.calculateCovariance(wanted.R, expected_covariance);
        distributed.calculateCovariance(received.R, actual_covariance);
        expectIdentical(actual_covariance, expected_covariance);
        if (world->view().rank == 0) {
            // Queries on a collective fit do not require other participants.
            distributed.calculatePotential(received);
            distributed.calculateVariance(received);
        }
    }
}

TEST(AtomicInducingPosteriorTest,
     ProductionShapePreservesReproducibleThreadAndProcessArithmetic)
{
    initializeMpi();
    struct RestorePolicy {
        int threads = gpr::linalg::configuredLinalgThreads();
        gpr::linalg::DistributedFactorization mode =
            gpr::linalg::distributedFactorization();
        ~RestorePolicy()
        {
            gpr::linalg::configureDistributedFactorization(mode);
            gpr::linalg::configureLinalgThreads(threads);
        }
    } restore;
    constexpr Eigen::Index atoms = 343, moving = 175, dimensions = 525,
                           centers = 96, configurations = 7;
    const auto complete = [](const Vector& x) {
        AtomicEnvironments result;
        result.atomic_numbers.assign(atoms, 78);
        result.values.resize(atoms, 1);
        result.jacobians.assign(atoms, Matrix::Zero(dimensions, 1));
        for (Eigen::Index atom = 0; atom < atoms; ++atom) {
            result.values(atom, 0) = 0.1 * atom;
            if (atom < moving) {
                result.values(atom, 0) +=
                    x(3 * atom) + 0.7 * x(3 * atom + 1) - 0.2 * x(3 * atom + 2);
                result.jacobians[atom].block<3, 1>(3 * atom, 0) << 1.0, 0.7,
                    -0.2;
            }
        }
        return result;
    };
    Observation data;
    data.R.resize(configurations, dimensions);
    data.E.resize(1, configurations);
    data.G.resize(configurations, dimensions);
    for (Eigen::Index row = 0; row < configurations; ++row) {
        data.E(0, row) = 0.2 * std::cos(0.7 * row);
        for (Eigen::Index coordinate = 0; coordinate < dimensions;
             ++coordinate) {
            data.R(row, coordinate) =
                0.02 * std::sin(0.13 * coordinate + 0.3 * row);
            data.G(row, coordinate) =
                0.01 * std::cos(0.2 * coordinate - 0.4 * row);
        }
    }
    AtomicInducingPosterior::Basis inducing;
    inducing.atomic_numbers.assign(centers, 78);
    inducing.values = Vector::LinSpaced(centers, -0.2, 34.4);
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    AtomicInducingPosterior local, distributed(world);
    local.prepare(data, complete, inducing, 1e-8);
    distributed.prepare(data, complete, inducing, 1e-8);
    const Vector theta = local.initialParameters(1.3, {{78, 0.3}}, 0.17, 0.11);
    gpr::linalg::configureDistributedFactorization(
        gpr::linalg::DistributedFactorization::Reproducible);
    gpr::linalg::configureLinalgThreads(1);
    const auto expected = local.evaluate(theta);
    ASSERT_TRUE(std::isfinite(expected.value));
    ASSERT_TRUE(local.fit(theta));
    Observation wanted, received;
    wanted.R = received.R = data.R.topRows(1);
    local.calculatePotential(wanted);
    Observation expected_variance;
    expected_variance.R = wanted.R;
    local.calculateVariance(expected_variance);
    for (const int threads: {1, 4}) {
        SCOPED_TRACE(threads);
        gpr::linalg::configureLinalgThreads(threads);
        EXPECT_EQ(Eigen::nbThreads(), 1);
#ifdef GPR_HAVE_OPENBLAS
        EXPECT_EQ(gpr::linalg::blasThreadCount(), 1);
#endif
        const auto actual = distributed.evaluate(theta);
        EXPECT_EQ(std::memcmp(&expected.value, &actual.value, sizeof(double)),
                  0);
        EXPECT_EQ(std::memcmp(&expected.trace_penalty, &actual.trace_penalty,
                              sizeof(double)),
                  0);
        expectIdentical(actual.gradient, expected.gradient);
        ASSERT_TRUE(distributed.fit(theta));
        distributed.calculatePotential(received);
        expectIdentical(received.E, wanted.E);
        expectIdentical(received.G, wanted.G);
        distributed.calculateVariance(received);
        expectIdentical(received.E, expected_variance.E);
        expectIdentical(received.G, expected_variance.G);
    }
}

TEST(AtomicInducingPosteriorTest, SingleParticipantFailureInvalidatesEveryFit)
{
    initializeMpi();
    auto world = std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    AtomicInducingPosterior model(world);
    model.prepare(observations(), descriptor, basis());
    const Vector theta = parameters(model);
    ASSERT_TRUE(model.fit(theta));
    Vector invalid = theta;
    if (world->view().rank == 0)
        invalid(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(model.fit(invalid));
    EXPECT_FALSE(model.built());
    const auto broken = [rank = world->view().rank](const Vector& x) {
        if (rank == 0) throw std::runtime_error("descriptor failure");
        return descriptor(x);
    };
    EXPECT_THROW(model.prepare(observations(), broken, basis()),
                 std::runtime_error);
    EXPECT_FALSE(model.built());
    EXPECT_EQ(model.observationCount(), 0);
    const double reference = world->view().rank == 0
                                 ? std::numeric_limits<double>::quiet_NaN()
                                 : 0.0;
    EXPECT_THROW(
        model.prepare(observations(), descriptor, basis(), 0.0, reference),
        std::exception);
    EXPECT_FALSE(model.built());
    EXPECT_EQ(model.observationCount(), 0);
}
#endif
}  // namespace
