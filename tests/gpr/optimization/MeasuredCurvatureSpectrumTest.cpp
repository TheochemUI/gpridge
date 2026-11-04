// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <limits>

#include "../../../gpr/optimization/MeasuredCurvatureSpectrum.h"
#include "../../../gpr/optimization/PhysicalCurvatureBasis.h"
#include "../../../gpr/optimization/StencilIndex.h"

namespace {
gpr::optim::StencilIndex measuredIndex(const Eigen::Vector3d& curvatures,
                                       double resolution)
{
    gpr::optim::StencilIndex index;
    index.valid = true;
    index.curvatures = curvatures;
    index.modes = Eigen::MatrixXd::Identity(9, 9).leftCols(3);
    index.hessian =
        index.modes * curvatures.asDiagonal() * index.modes.transpose();
    index.resolution = resolution;
    return index;
}
}  // namespace

TEST(StencilIndex, AdaptiveStepsReuseTheRetainedHalfStencil)
{
    const auto index = measuredIndex(Eigen::Vector3d(-2.0, 0.0, 1.0), 0.02);
    for (const double weak: {-1e-4, 1e-4}) {
        SCOPED_TRACE(weak);
        Eigen::MatrixXd hessian = index.hessian;
        hessian(1, 1) = weak;
        std::vector<Eigen::VectorXd> retained;
        const auto measure = [&](const Eigen::MatrixXd& points) {
            for (Eigen::Index j = 0; j < points.cols(); ++j) {
                for (const auto& point: retained)
                    EXPECT_FALSE(
                        (point.array() == points.col(j).array()).all());
                retained.emplace_back(points.col(j));
            }
            Eigen::MatrixXd gradients = (hessian * points).transpose();
            gradients.col(1).array() +=
                100.0 * points.row(1).transpose().array().cube();
            return gradients;
        };
        const auto certificate = gpr::optim::certifyAdaptiveStencilIndex(
            index, Eigen::VectorXd::Zero(9), Eigen::Vector3d::Ones(), 0.01,
            measure);
        EXPECT_EQ(retained.size(), 10);
        EXPECT_EQ(certificate.first_order, weak > 0.0);
        EXPECT_EQ(certificate.higher_order, weak < 0.0);
        EXPECT_NEAR(certificate.hessian(1, 1), weak, 1e-17);
    }
}

TEST(StencilIndex, AdaptiveStepResolvesOffDiagonalWeakBlockError)
{
    gpr::optim::StencilIndex index;
    index.valid = true;
    index.curvatures.resize(6);
    index.curvatures << -2.0, 0.0, 0.0, 1.0, 2.0, 3.0;
    index.modes = Eigen::MatrixXd::Identity(9, 6);
    index.hessian =
        index.modes * index.curvatures.asDiagonal() * index.modes.transpose();
    index.resolution = 0.02;
    Eigen::MatrixXd hessian = index.hessian;
    hessian(1, 1) = 1e-4;
    hessian(2, 2) = 0.01;
    std::vector<Eigen::VectorXd> retained;
    const auto measure = [&](const Eigen::MatrixXd& points) {
        for (Eigen::Index j = 0; j < points.cols(); ++j) {
            for (const auto& point: retained)
                EXPECT_FALSE((point.array() == points.col(j).array()).all());
            retained.emplace_back(points.col(j));
        }
        Eigen::MatrixXd gradients = (hessian * points).transpose();
        // The potential 160*x1*x2^3 gives off-diagonal stencil uncertainty.
        gradients.col(1).array() +=
            160.0 * points.row(2).transpose().array().cube();
        gradients.col(2).array() += 480.0 *
                                    points.row(2).transpose().array().square() *
                                    points.row(1).transpose().array();
        return gradients;
    };
    const auto coarse =
        gpr::optim::certifyStencilIndex(index, Eigen::VectorXd::Zero(9),
                                        Eigen::Vector3d::Ones(), 0.01, measure);
    EXPECT_EQ(retained.size(), 8);
    EXPECT_GT(coarse.weak_lower, 0.0);
    EXPECT_LE(coarse.weak_block_lower, 0.0);
    EXPECT_LE(coarse.positive_lower, 0.0);
    retained.clear();
    const auto certificate = gpr::optim::certifyAdaptiveStencilIndex(
        index, Eigen::VectorXd::Zero(9), Eigen::Vector3d::Ones(), 0.01,
        measure);
    EXPECT_EQ(retained.size(), 12);
    EXPECT_EQ(certificate.refined_positive_modes, 2);
    EXPECT_TRUE(certificate.first_order);
    EXPECT_FALSE(certificate.higher_order);
    EXPECT_GT(certificate.positive_lower, 0.0);
    EXPECT_LT(certificate.weak_block_error, coarse.weak_block_error);
    EXPECT_NEAR((certificate.hessian - hessian).norm(), 0.0, 1e-14);
}

TEST(StencilIndex, AdaptiveComplementMeasuresOnlyTheNewMode)
{
    const auto index = measuredIndex(Eigen::Vector3d(-2.0, 0.0, 0.021), 0.02);
    Eigen::MatrixXd hessian = index.hessian;
    hessian(1, 1) = 0.0005;
    hessian(1, 2) = hessian(2, 1) = 0.002;
    Eigen::Index calls = 0;
    const auto measure = [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
        calls += points.cols();
        return (hessian * points).transpose();
    };
    const auto certificate = gpr::optim::certifyAdaptiveStencilIndex(
        index, Eigen::VectorXd::Zero(9), Eigen::Vector3d::Ones(), 0.01,
        measure);
    EXPECT_EQ(calls, 8);
    EXPECT_EQ(certificate.refined_positive_modes, 2);
    EXPECT_TRUE(certificate.first_order);
    EXPECT_FALSE(certificate.higher_order);
    EXPECT_GT(certificate.positive_lower, 0.0003);
    EXPECT_NEAR((certificate.hessian - hessian).norm(), 0.0, 1e-14);
}

TEST(StencilIndex, AdaptiveRoundoffPlateauStaysUnresolved)
{
    const auto index = measuredIndex(Eigen::Vector3d(-2.0, 0.0, 1.0), 0.02);
    Eigen::Index calls = 0;
    const auto measure = [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
        calls += points.cols();
        return (index.hessian * points).transpose();
    };
    const auto certificate = gpr::optim::certifyAdaptiveStencilIndex(
        index, Eigen::VectorXd::Zero(9), Eigen::Vector3d::Ones(), 0.01,
        measure);
    EXPECT_EQ(calls, 6);
    EXPECT_FALSE(certificate.first_order);
    EXPECT_FALSE(certificate.higher_order);
    EXPECT_LE(certificate.positive_lower, 0.0);
}

TEST(StencilIndex, AdaptiveCoincidentRequestsAreMeasuredOnce)
{
    const auto index = measuredIndex(Eigen::Vector3d(-2.0, 0.0, 1.0), 0.02);
    Eigen::Index calls = 0;
    const auto measure = [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
        calls += points.cols();
        return Eigen::MatrixXd::Zero(points.cols(), points.rows());
    };
    const auto certificate = gpr::optim::certifyAdaptiveStencilIndex(
        index, Eigen::VectorXd::Ones(9), Eigen::Vector3d::Ones(), 1e-30,
        measure);
    EXPECT_EQ(calls, 1);
    EXPECT_FALSE(certificate.first_order);
    EXPECT_FALSE(certificate.higher_order);
}

TEST(StencilIndex, DirectionalErrorResolvesAWeakNegativeModeInANoisyBlock)
{
    constexpr double step = 0.01;
    for (const double weak: {-1e-4, 0.0, 1e-4}) {
        SCOPED_TRACE(weak);
        const auto index = measuredIndex(Eigen::Vector3d(-2.0, weak, 0.2), 0.3);
        Eigen::Index calls = 0;
        const auto measure = [&](const Eigen::MatrixXd& points) {
            calls += points.cols();
            Eigen::MatrixXd gradients = (index.hessian * points).transpose();
            // A quartic potential contributes truncation only on the stiff
            // mode. The complete weak-block error exceeds the soft curvature.
            gradients.col(2).array() +=
                4000.0 * points.row(2).transpose().array().cube();
            return gradients;
        };
        const auto refined = gpr::optim::refineWeakModes(
            Eigen::VectorXd::Zero(9), Eigen::Vector3d::Ones(),
            index.modes.rightCols(2), step, measure);
        ASSERT_TRUE(refined.valid);
        EXPECT_GT(refined.error, std::abs(weak));
        calls = 0;
        const auto certificate = gpr::optim::certifyStencilIndex(
            index, Eigen::VectorXd::Zero(9), Eigen::Vector3d::Ones(), step,
            measure);
        EXPECT_EQ(calls, 8);
        EXPECT_EQ(certificate.higher_order, weak < 0.0);
        EXPECT_EQ(certificate.first_order, weak > 0.0);
        if (weak < 0.0) {
            EXPECT_LT(certificate.negative_pair_upper, -9e-5);
            EXPECT_NEAR(std::abs(certificate.escape(1)), 1.0, 1e-14);
        } else if (weak > 0.0) {
            EXPECT_GT(certificate.positive_lower, 9e-5);
        } else {
            EXPECT_LE(certificate.positive_lower, 0.0);
            EXPECT_GE(certificate.negative_pair_upper, 0.0);
        }
        EXPECT_NEAR((certificate.hessian - index.hessian).norm(), 0.0, 1e-12);
    }
}

TEST(StencilIndex, NegativePairRetainsCouplingToThePrimaryMode)
{
    const auto index = measuredIndex(Eigen::Vector3d(-0.02, -1e-4, 0.2), 0.001);
    Eigen::MatrixXd hessian = index.hessian;
    hessian(0, 1) = hessian(1, 0) = 0.02;
    const auto measure = [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
        return (hessian * points).transpose();
    };
    const auto certificate =
        gpr::optim::certifyStencilIndex(index, Eigen::VectorXd::Zero(9),
                                        Eigen::Vector3d::Ones(), 0.01, measure);
    EXPECT_FALSE(certificate.first_order);
    EXPECT_FALSE(certificate.higher_order);
    EXPECT_GT(certificate.negative_pair_upper, 0.0);
    EXPECT_NEAR(certificate.hessian(0, 1), 0.02, 1e-14);
}

TEST(StencilIndex, PositiveRestrictionRetainsCouplingToTheResolvedTail)
{
    const auto index = measuredIndex(Eigen::Vector3d(-2.0, 0.005, 0.02), 0.01);
    Eigen::MatrixXd hessian = index.hessian;
    hessian(1, 2) = hessian(2, 1) = 0.02;
    const auto measure = [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
        return (hessian * points).transpose();
    };
    const auto certificate =
        gpr::optim::certifyStencilIndex(index, Eigen::VectorXd::Zero(9),
                                        Eigen::Vector3d::Ones(), 0.01, measure);
    EXPECT_FALSE(certificate.first_order);
    EXPECT_LT(certificate.positive_lower, 0.0);
    EXPECT_NEAR(certificate.hessian(1, 2), 0.02, 1e-14);
}

TEST(StencilIndex, RefiningTheLowestModeDoesNotCertifyAMinimum)
{
    const auto index = measuredIndex(Eigen::Vector3d(0.0, 1.0, 2.0), 0.01);
    for (const double curvature: {-0.005, 0.0, 0.005}) {
        SCOPED_TRACE(curvature);
        Eigen::MatrixXd hessian = index.hessian;
        hessian(0, 0) = curvature;
        Eigen::Index calls = 0;
        const auto measure =
            [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
            calls += points.cols();
            return (hessian * points).transpose();
        };
        const auto certificate = gpr::optim::certifyStencilIndex(
            index, Eigen::VectorXd::Zero(9), Eigen::Vector3d::Ones(), 0.01,
            measure);
        EXPECT_EQ(calls, 4);
        EXPECT_EQ(certificate.first_order, curvature < 0.0);
        EXPECT_FALSE(certificate.higher_order);
        EXPECT_NEAR(certificate.negative_upper, curvature, 1e-12);
        EXPECT_GT(certificate.positive_lower, 0.98);
    }
}

TEST(StencilIndex, ResolvedSpectrumNeedsNoAdditionalOracleCalls)
{
    const auto index = measuredIndex(Eigen::Vector3d(-2.0, 1.0, 2.0), 0.01);
    Eigen::Index calls = 0;
    const auto measure = [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
        calls += points.cols();
        return (index.hessian * points).transpose();
    };
    const auto certificate =
        gpr::optim::certifyStencilIndex(index, Eigen::VectorXd::Zero(9),
                                        Eigen::Vector3d::Ones(), 0.01, measure);
    EXPECT_TRUE(certificate.first_order);
    EXPECT_FALSE(certificate.higher_order);
    EXPECT_EQ(calls, 0);
}

TEST(StencilIndex, NonfiniteRefinementCannotCertifyAStationaryPoint)
{
    const auto index = measuredIndex(Eigen::Vector3d(-2.0, 0.0, 1.0), 0.01);
    const auto measure = [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
        return Eigen::MatrixXd::Constant(
            points.cols(), points.rows(),
            std::numeric_limits<double>::quiet_NaN());
    };
    const auto certificate =
        gpr::optim::certifyStencilIndex(index, Eigen::VectorXd::Zero(9),
                                        Eigen::Vector3d::Ones(), 0.01, measure);
    EXPECT_FALSE(certificate.first_order);
    EXPECT_FALSE(certificate.higher_order);
}

TEST(StencilIndex, SignedWeakBlockUsesTheSameMeasurementsAndCompleteTail)
{
    for (double coupling: {0.0, 0.1}) {
        SCOPED_TRACE(coupling);
        gpr::optim::StencilIndex index;
        index.valid = true;
        index.curvatures.resize(5);
        index.curvatures << -2.0, 0.0, 0.0, 0.0, 1.0;
        index.resolution = 0.02;
        index.modes = Eigen::MatrixXd::Identity(9, 9).leftCols(5);
        index.hessian = index.modes * index.curvatures.asDiagonal() *
                        index.modes.transpose();
        Eigen::MatrixXd hessian = index.hessian;
        hessian.block<3, 3>(1, 1).setConstant(0.009);
        hessian.diagonal().segment<3>(1).setConstant(0.01);
        hessian(1, 4) = hessian(4, 1) = coupling;
        Eigen::Index calls = 0;
        const auto measure =
            [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
            calls += points.cols();
            return (hessian * points).transpose();
        };
        const auto certificate = gpr::optim::certifyStencilIndex(
            index, Eigen::VectorXd::Zero(9), Eigen::Vector3d::Ones(), 0.01,
            measure);
        EXPECT_EQ(calls, 12);
        EXPECT_EQ(certificate.first_order, coupling == 0.0);
        if (coupling == 0.0) {
            EXPECT_GT(certificate.positive_lower, 0.00099);
            EXPECT_LE(certificate.positive_lower, 0.001);
        } else {
            EXPECT_LT(certificate.positive_lower, 0.0);
        }
    }
}

TEST(StencilIndex, RotatedEnvelopeBoundsEverySymmetricErrorAndTailVertex)
{
    Eigen::Matrix3d block;
    block << 1.0, 0.9, 0.9, 0.9, 1.0, 0.9, 0.9, 0.9, 1.0;
    Eigen::Matrix3d errors;
    errors << 0.002, 0.003, 0.005, 0.003, 0.02, 0.004, 0.005, 0.004, 0.001;
    Eigen::Matrix<double, 1, 3> coupling;
    coupling << 0.005, 0.01, 0.02;
    const Eigen::VectorXd tail = Eigen::VectorXd::Constant(1, 0.5);
    for (double scale: {1e-6, 1.0, 1e6}) {
        SCOPED_TRACE(scale);
        const double bound = gpr::optim::rotatedPositiveRestrictionLowerBound(
            scale * block, scale * errors, scale * coupling, scale * tail, 0.0);
        ASSERT_GT(bound, 0.0);
        for (unsigned vertex = 0; vertex < 512; ++vertex) {
            Eigen::Matrix4d actual = Eigen::Matrix4d::Zero();
            actual.topLeftCorner<3, 3>() = block;
            actual(3, 3) = tail(0);
            unsigned bit = 0;
            for (Eigen::Index i = 0; i < 3; ++i)
                for (Eigen::Index j = i; j < 3; ++j) {
                    const double error =
                        (vertex & (1u << bit++)) ? errors(i, j) : -errors(i, j);
                    actual(i, j) += error;
                    actual(j, i) = actual(i, j);
                }
            for (Eigen::Index i = 0; i < 3; ++i)
                actual(i, 3) = actual(3, i) =
                    (vertex & (1u << bit++)) ? coupling(i) : -coupling(i);
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> spectrum(
                scale * actual, Eigen::EigenvaluesOnly);
            ASSERT_EQ(spectrum.info(), Eigen::Success);
            EXPECT_LE(bound, spectrum.eigenvalues()(0));
        }
    }
}

TEST(MeasuredCurvatureSpectrum, RejectedPairDoesNotHideNewNegativeEvidence)
{
    constexpr Eigen::Index dimension = 12;
    constexpr double step = 0.01;
    const Eigen::MatrixXd identity =
        Eigen::MatrixXd::Identity(dimension, dimension);
    for (double scale: {1e-6, 1.0, 1e6}) {
        Eigen::VectorXd diagonal = Eigen::VectorXd::Ones(dimension);
        diagonal.head(3) << -4.0, 0.1, -0.5;
        std::size_t calls = 0;
        const auto gradient = [&](const Eigen::VectorXd& x) -> Eigen::VectorXd {
            Eigen::VectorXd value = diagonal.cwiseProduct(x);
            // The quartic force makes the coarse positive mode look negative.
            value(1) -= 0.3 * x(1) * x(1) * x(1) / (step * step);
            return scale * value;
        };
        const auto measure = [&](const Eigen::MatrixXd& positions) {
            calls += positions.rows();
            Eigen::MatrixXd gradients(positions.rows(), dimension);
            for (Eigen::Index row = 0; row < positions.rows(); ++row)
                gradients.row(row) = gradient(positions.row(row)).transpose();
            return gradients;
        };
        const auto coarse = [&](const Eigen::MatrixXd& basis) {
            Eigen::MatrixXd action(dimension, basis.cols());
            for (Eigen::Index j = 0; j < basis.cols(); ++j)
                action.col(j) = (gradient(step * basis.col(j)) -
                                 gradient(-step * basis.col(j))) /
                                (2.0 * step);
            return gpr::optim::analyzeMeasuredCurvature(basis, action);
        };
        gpr::optim::NegativeRitzPairRefinement schedule;
        const auto misleading = coarse(identity.leftCols(2));
        ASSERT_TRUE(schedule.shouldRefine(misleading, dimension));
        const auto rejected = gpr::optim::refineMeasuredCurvature(
            Eigen::VectorXd::Zero(dimension), misleading.modes, step, measure);
        ASSERT_TRUE(rejected.valid);
        EXPECT_GT(rejected.curvatures(1), 0.0);
        EXPECT_GT(rejected.negative_pair_upper_bound, 0.0);
        schedule.rejected(misleading, rejected);
        EXPECT_FALSE(schedule.shouldRefine(misleading, dimension));
        Eigen::MatrixXd expanded(dimension, 3);
        expanded << identity.leftCols(2), identity.col(3);
        EXPECT_FALSE(schedule.shouldRefine(coarse(expanded), dimension));
        EXPECT_EQ(calls, 8u);

        expanded.conservativeResize(dimension, 4);
        expanded.col(3) = identity.col(2);
        const auto negative = coarse(expanded);
        ASSERT_TRUE(schedule.shouldRefine(negative, dimension));
        const auto confirmed = gpr::optim::refineMeasuredCurvature(
            Eigen::VectorXd::Zero(dimension), negative.modes.leftCols(2), step,
            measure);
        ASSERT_TRUE(confirmed.valid);
        EXPECT_LT(confirmed.negative_pair_upper_bound, -0.49 * scale);
        EXPECT_EQ(calls, 16u);
        EXPECT_FALSE(schedule.shouldRefine(negative, 8));
    }
}

TEST(MeasuredCurvatureSpectrum,
     PriorScalePreservesUnitsAndOrthogonalCoordinates)
{
    Eigen::Matrix4d rotation = Eigen::Matrix4d::Identity();
    rotation.block<2, 2>(1, 1) << 0.6, -0.8, 0.8, 0.6;
    Eigen::Matrix2d column_rotation;
    column_rotation << 0.8, -0.6, 0.6, 0.8;
    Eigen::Matrix4d prior;
    prior << -4, 2, 3, 4, 2, 1, 5, 6, 3, 5, 7, 8, 4, 6, 8, 9;
    const Eigen::MatrixXd basis = Eigen::Matrix4d::Identity().leftCols(2);
    const Eigen::MatrixXd predicted = prior * basis;
    Eigen::MatrixXd noise = Eigen::MatrixXd::Ones(4, 2);
    noise -= predicted *
             (predicted.cwiseProduct(noise).sum() / predicted.squaredNorm());
    const Eigen::MatrixXd action = 2.5 * predicted + noise;
    for (const double units: {1e-150, 1.0, 1e150}) {
        SCOPED_TRACE(units);
        const double gain = gpr::optim::measuredCurvaturePriorScale(
            units * prior, basis, units * action);
        EXPECT_NEAR(gain, 2.5, 2e-15);
        EXPECT_NEAR(gpr::optim::measuredCurvaturePriorScale(
                        units * rotation * prior * rotation.transpose(),
                        rotation * basis * column_rotation,
                        units * rotation * action * column_rotation),
                    gain, 2e-15);
        const double error = (action - gain * predicted).squaredNorm();
        EXPECT_LT(error, (action - (gain - 0.1) * predicted).squaredNorm());
        EXPECT_LT(error, (action - (gain + 0.1) * predicted).squaredNorm());
    }
}

TEST(MeasuredCurvatureSpectrum, WavenumberSetsTheCurvatureOfADisplacement)
{
    // One hydrogen moving along x at 50 cm^-1: mass 1.008 amu.
    Eigen::VectorXd masses(2);
    masses << 1.008, 15.999;
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
    direction(0) = 1.0;
    const double light =
        gpr::optim::curvatureAtWavenumber(50.0, direction, masses);
    EXPECT_NEAR(light, 3.6773913171220107e-06 * 2500.0 * 1.008, 1e-15);
    // The same wavenumber on the oxygen is stiffer by the mass ratio, and
    // the length of the direction does not enter.
    direction.setZero();
    direction(4) = 3.0;
    EXPECT_NEAR(gpr::optim::curvatureAtWavenumber(50.0, direction, masses),
                light * 15.999 / 1.008, 1e-14);
    EXPECT_EQ(gpr::optim::curvatureAtWavenumber(50.0, direction, {}), 0.0);
    EXPECT_EQ(gpr::optim::curvatureAtWavenumber(0.0, direction, masses), 0.0);
}

TEST(MeasuredCurvatureSpectrum, CompletionProposesItsUnmeasuredNegativeMode)
{
    Eigen::Vector4d diagonal(-4.0, 1.0, -2.0, 3.0);
    const Eigen::Matrix4d prior = diagonal.asDiagonal();
    const Eigen::MatrixXd basis = Eigen::Matrix4d::Identity().leftCols(2);
    const Eigen::MatrixXd completed =
        gpr::optim::completeMeasuredHessian(prior, basis, prior * basis);
    const auto second = gpr::optim::completedSecondMode(completed, basis);
    ASSERT_TRUE(second.valid);
    EXPECT_NEAR(second.curvature, -2.0, 1e-14);
    ASSERT_EQ(second.unmeasured.size(), 4);
    EXPECT_NEAR(std::abs(second.unmeasured(2)), 1.0, 1e-14);
}

TEST(MeasuredCurvatureSpectrum, MeasuredColumnOverridesTheModelSign)
{
    // The model places a second negative curvature along the third axis;
    // the measured column there is positive. The completion reproduces the
    // measurement and has one negative curvature.
    Eigen::Vector4d diagonal(-4.0, 1.0, -2.0, 3.0);
    const Eigen::Matrix4d prior = diagonal.asDiagonal();
    Eigen::MatrixXd basis = Eigen::MatrixXd::Zero(4, 3);
    basis(0, 0) = basis(1, 1) = basis(2, 2) = 1.0;
    Eigen::MatrixXd action = prior * basis;
    action(2, 2) = 5.0;
    const Eigen::MatrixXd completed =
        gpr::optim::completeMeasuredHessian(prior, basis, action);
    const auto second = gpr::optim::completedSecondMode(completed, basis);
    ASSERT_TRUE(second.valid);
    EXPECT_NEAR(second.curvature, 1.0, 1e-14);
}

TEST(MeasuredCurvatureSpectrum, SecondModeInsideTheSpanProposesNothing)
{
    Eigen::Vector4d diagonal(-4.0, -2.0, 1.0, 3.0);
    const Eigen::Matrix4d prior = diagonal.asDiagonal();
    const Eigen::MatrixXd basis = Eigen::Matrix4d::Identity().leftCols(2);
    const Eigen::MatrixXd completed =
        gpr::optim::completeMeasuredHessian(prior, basis, prior * basis);
    const auto second = gpr::optim::completedSecondMode(completed, basis);
    ASSERT_TRUE(second.valid);
    EXPECT_NEAR(second.curvature, -2.0, 1e-14);
    EXPECT_EQ(second.unmeasured.size(), 0);
}

TEST(MeasuredCurvatureSpectrum, AdditionalModeDoesNotReprobeKnownNegativeMode)
{
    Eigen::Matrix4d completed = Eigen::Vector4d(-1, 1, 3, -4).asDiagonal();
    completed(0, 2) = completed(2, 0) = 0.125;
    const Eigen::MatrixXd basis = Eigen::Matrix4d::Identity().leftCols(2);
    const auto sorted = gpr::optim::completedSecondMode(completed, basis);
    ASSERT_TRUE(sorted.valid);
    ASSERT_EQ(sorted.unmeasured.size(), 4);
    EXPECT_NEAR(std::abs(sorted.unmeasured(2)), 1.0, 1e-14);
    const auto probe = gpr::optim::completedAdditionalNegativeMode(
        completed, basis, basis.col(0));
    ASSERT_TRUE(probe.valid);
    ASSERT_EQ(probe.unmeasured.size(), 4);
    EXPECT_NEAR(probe.curvature, -4.0, 1e-14);
    EXPECT_NEAR(std::abs(probe.unmeasured(3)), 1.0, 1e-14);
    EXPECT_NEAR(probe.mode.dot(completed * basis.col(0)), 0.0, 1e-14);
}

TEST(MeasuredCurvatureSpectrum, SchurProbeAccountsForCouplingToNegativeMode)
{
    Eigen::Matrix3d completed;
    completed << -1, 2, 0, 2, -1, 0, 0, 0, 5;
    const Eigen::MatrixXd basis = Eigen::Matrix3d::Identity().leftCols(1);
    const auto probe = gpr::optim::completedAdditionalNegativeMode(
        completed, basis, basis.col(0));
    ASSERT_TRUE(probe.valid);
    EXPECT_NEAR(probe.curvature, 3.0 / 5.0, 1e-14);
    EXPECT_NEAR(probe.mode.dot(completed * basis.col(0)), 0.0, 1e-14);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(completed);
    EXPECT_GT(spectrum.eigenvalues()(1), 0.0);
}

TEST(MeasuredCurvatureSpectrum, SchurProbePreservesRotationAndCurvatureScale)
{
    Eigen::Matrix4d rotation;
    rotation << 0.6, 0.8, 0, 0, -0.8, 0.6, 0, 0, 0, 0, 0.8, 0.6, 0, 0, -0.6,
        0.8;
    Eigen::Matrix4d completed = Eigen::Vector4d(-1, 1, 3, -4).asDiagonal();
    completed(0, 2) = completed(2, 0) = 0.125;
    completed = (rotation * completed * rotation.transpose()).eval();
    const Eigen::MatrixXd basis = rotation.leftCols(2);
    for (int exponent: {-500, 0, 500}) {
        const double scale = std::ldexp(1.0, exponent);
        const auto probe = gpr::optim::completedAdditionalNegativeMode(
            scale * completed, basis, -7.0 * basis.col(0));
        ASSERT_TRUE(probe.valid);
        ASSERT_EQ(probe.unmeasured.size(), 4);
        EXPECT_NEAR(probe.curvature / scale, -4.0, 1e-13);
        EXPECT_NEAR(std::abs(probe.unmeasured.dot(rotation.col(3))), 1.0,
                    1e-13);
    }
}

TEST(MeasuredCurvatureSpectrum, SchurProbeRefusesUnresolvedPivots)
{
    Eigen::Matrix3d completed = Eigen::Matrix3d::Identity();
    const Eigen::MatrixXd basis = Eigen::Matrix3d::Identity().leftCols(1);
    EXPECT_FALSE(gpr::optim::completedAdditionalNegativeMode(completed, basis,
                                                             basis.col(0))
                     .valid);
    completed(0, 0) = -std::numeric_limits<double>::epsilon();
    EXPECT_FALSE(gpr::optim::completedAdditionalNegativeMode(completed, basis,
                                                             basis.col(0))
                     .valid);
    completed(0, 0) = -1.0;
    EXPECT_FALSE(gpr::optim::completedAdditionalNegativeMode(
                     completed, basis, Eigen::Vector3d::Zero())
                     .valid);
    completed(1, 1) = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(gpr::optim::completedAdditionalNegativeMode(completed, basis,
                                                             basis.col(0))
                     .valid);
}

TEST(MeasuredCurvatureSpectrum, PriorScaleCannotChangeMeasuredColumns)
{
    Eigen::Matrix4d prior;
    prior << -4, 2, 3, 4, 2, 1, 5, 6, 3, 5, 7, 8, 4, 6, 8, 9;
    const Eigen::MatrixXd basis = Eigen::Matrix4d::Identity().leftCols(2);
    const Eigen::MatrixXd action = 3.0 * prior * basis;
    const double gain =
        gpr::optim::measuredCurvaturePriorScale(prior, basis, action);
    ASSERT_NEAR(gain, 3.0, 1e-15);
    const Eigen::MatrixXd completed =
        gpr::optim::completeMeasuredHessian(gain * prior, basis, action);
    EXPECT_LT((completed * basis - action).norm(), 1e-13);
    EXPECT_LT((completed - 3.0 * prior).norm(), 1e-13);
    const auto measured = gpr::optim::analyzeMeasuredCurvature(basis, action);
    ASSERT_TRUE(measured.valid);
    EXPECT_GT(measured.curvatures(1), 0.0);
    EXPECT_FALSE(
        gpr::optim::NegativeRitzPairRefinement{}.shouldRefine(measured, 20));
}

TEST(MeasuredCurvatureSpectrum, PriorScaleRequiresHeldOutPrediction)
{
    const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(3, 3);
    const Eigen::MatrixXd basis = identity.leftCols(2);
    Eigen::MatrixXd action = basis;
    action.col(0) *= 0.5;
    action.col(1) *= 1.5;
    EXPECT_DOUBLE_EQ(
        gpr::optim::measuredCurvaturePriorScale(identity, basis, action), 1.0);
    action.col(0) *= 3.0;
    EXPECT_NEAR(
        gpr::optim::measuredCurvaturePriorScale(identity, basis, action), 1.5,
        1e-15);
    EXPECT_DOUBLE_EQ(gpr::optim::measuredCurvaturePriorScale(
                         identity, basis.leftCols(1), action.leftCols(1)),
                     1.0);
    Eigen::MatrixXd rank_one = identity;
    rank_one(1, 1) = 0.0;
    EXPECT_DOUBLE_EQ(
        gpr::optim::measuredCurvaturePriorScale(rank_one, basis, action), 1.0);
}

TEST(MeasuredCurvatureSpectrum, UnidentifiedPriorScaleRetainsItsMagnitude)
{
    const Eigen::MatrixXd prior = Eigen::MatrixXd::Identity(4, 4);
    const Eigen::MatrixXd basis = prior.leftCols(2);
    for (const Eigen::MatrixXd action:
         {Eigen::MatrixXd(-basis), Eigen::MatrixXd::Zero(4, 2).eval()})
        EXPECT_DOUBLE_EQ(
            gpr::optim::measuredCurvaturePriorScale(prior, basis, action), 1.0);
    EXPECT_DOUBLE_EQ(gpr::optim::measuredCurvaturePriorScale(
                         Eigen::MatrixXd::Zero(4, 4), basis, basis),
                     1.0);
    EXPECT_DOUBLE_EQ(
        gpr::optim::measuredCurvaturePriorScale(prior, basis, basis.topRows(3)),
        1.0);
    Eigen::MatrixXd invalid = prior;
    invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_DOUBLE_EQ(
        gpr::optim::measuredCurvaturePriorScale(invalid, basis, basis), 1.0);
}

TEST(MeasuredCurvatureSpectrum, PriorScaleRemovesArtificialNegativeCompletion)
{
    Eigen::Matrix3d hessian;
    hessian << -4, 0, 0, 0, 1, 2, 0, 2, 5;
    const Eigen::MatrixXd prior = 0.5 * hessian;
    const Eigen::MatrixXd basis = Eigen::Matrix3d::Identity().leftCols(2);
    const Eigen::MatrixXd action = hessian * basis;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> raw(
        gpr::optim::completeMeasuredHessian(prior, basis, action));
    ASSERT_EQ(raw.info(), Eigen::Success);
    EXPECT_LT(raw.eigenvalues()(1), 0.0);
    const double gain =
        gpr::optim::measuredCurvaturePriorScale(prior, basis, action);
    ASSERT_NEAR(gain, 2.0, 1e-15);
    const Eigen::MatrixXd completed =
        gpr::optim::completeMeasuredHessian(gain * prior, basis, action);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> scaled(completed);
    ASSERT_EQ(scaled.info(), Eigen::Success);
    EXPECT_GT(scaled.eigenvalues()(1), 0.17);
    EXPECT_LT((completed - hessian).norm(), 1e-14);
}

TEST(MeasuredCurvatureSpectrum,
     CompletionPreservesMeasuredColumnsAndPriorComplement)
{
    Eigen::Matrix4d rotation = Eigen::Matrix4d::Identity();
    rotation.block<2, 2>(1, 1) << 0.6, -0.8, 0.8, 0.6;
    Eigen::Matrix4d reference;
    reference << -4, 2, 3, 4, 2, 1, 5, 6, 3, 5, 7, 8, 4, 6, 8, 9;
    Eigen::Matrix4d prior = reference;
    prior.topLeftCorner<2, 2>() *= -3;
    prior.topRightCorner<2, 2>().setZero();
    prior.bottomLeftCorner<2, 2>().setZero();
    const Eigen::MatrixXd basis = rotation.leftCols(2);
    const Eigen::MatrixXd action = rotation * reference.leftCols(2);
    const Eigen::MatrixXd rotated_prior =
        rotation * prior * rotation.transpose();
    const Eigen::MatrixXd completed =
        gpr::optim::completeMeasuredHessian(rotated_prior, basis, action);
    ASSERT_EQ(completed.rows(), 4);
    EXPECT_LT((completed - completed.transpose()).norm(), 1e-14);
    EXPECT_LT((completed * basis - action).norm(), 1e-13);
    EXPECT_LT((completed - rotation * reference * rotation.transpose()).norm(),
              1e-13);
    const Eigen::MatrixXd complement = rotation.rightCols(2);
    EXPECT_LT(
        (complement.transpose() * (completed - rotated_prior) * complement)
            .norm(),
        1e-13);

    Eigen::Matrix2d skew;
    skew << 0, 0.1, -0.1, 0;
    const Eigen::MatrixXd inconsistent = gpr::optim::completeMeasuredHessian(
        rotated_prior, basis, action + basis * skew);
    EXPECT_LT((inconsistent - completed).norm(), 1e-13);
    EXPECT_EQ(
        gpr::optim::completeMeasuredHessian(rotated_prior, 2 * basis, action)
            .size(),
        0);
}

TEST(MeasuredCurvatureSpectrum, InvalidPriorRetainsMeasuredResidualFallback)
{
    const Eigen::Matrix4d physical = Eigen::Matrix4d::Identity();
    const Eigen::MatrixXd basis = physical.leftCols(2);
    Eigen::Matrix4d hessian = Eigen::Matrix4d::Identity();
    hessian(0, 0) = -4;
    hessian(1, 2) = hessian(2, 1) = 2;
    const Eigen::MatrixXd action = hessian * basis;
    const auto measured = gpr::optim::analyzeMeasuredCurvature(basis, action);
    const Eigen::VectorXd reference =
        gpr::optim::nextMeasuredCurvatureDirection(basis, action, measured,
                                                   physical, {});
    Eigen::Matrix4d invalid = hessian;
    invalid(3, 3) = std::numeric_limits<double>::quiet_NaN();
    const Eigen::VectorXd fallback = gpr::optim::nextMeasuredCurvatureDirection(
        basis, action, measured, physical, {}, invalid);
    ASSERT_EQ(fallback.size(), 4);
    EXPECT_EQ((fallback - reference).norm(), 0.0);
}

TEST(MeasuredCurvatureSpectrum, CompletedPriorFindsHiddenModeInOneProbe)
{
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(6, 4);
    const Eigen::MatrixXd basis = physical.leftCols(2);
    Eigen::MatrixXd prior = Eigen::MatrixXd::Zero(6, 6);
    prior.diagonal().head(4) << -4, 1, 10, 1;
    Eigen::MatrixXd hessian = prior;
    hessian(1, 2) = hessian(2, 1) = 2;
    hessian(1, 3) = hessian(3, 1) = 1;
    // Motion outside the physical space cannot rank a probe within it.
    hessian(1, 5) = hessian(5, 1) = 100;
    const Eigen::MatrixXd action = hessian * basis;
    const auto measured = gpr::optim::analyzeMeasuredCurvature(basis, action);
    ASSERT_GT(measured.curvatures(1), 0.0);
    const Eigen::VectorXd direction =
        gpr::optim::nextMeasuredCurvatureDirection(basis, action, measured,
                                                   physical, {}, prior);
    ASSERT_EQ(direction.size(), 6);
    EXPECT_LT((basis.transpose() * direction).norm(), 1e-14);
    EXPECT_LT(
        (direction - physical * (physical.transpose() * direction)).norm(),
        1e-14);
    EXPECT_NEAR(direction.norm(), 1.0, 1e-14);
    Eigen::MatrixXd expanded(6, 3);
    expanded << basis, direction;
    const auto resolved =
        gpr::optim::analyzeMeasuredCurvature(expanded, hessian * expanded);
    ASSERT_TRUE(resolved.valid);
    EXPECT_LT(resolved.curvatures(1), -0.1);

    // Prior curvature cannot replace an independent physical measurement.
    Eigen::MatrixXd positive = hessian;
    positive(1, 1) = 5;
    const auto contradicted =
        gpr::optim::analyzeMeasuredCurvature(expanded, positive * expanded);
    ASSERT_TRUE(contradicted.valid);
    EXPECT_GT(contradicted.curvatures(1), 0.0);
}

TEST(MeasuredCurvatureSpectrum, TransportPreservesDirectionOrder)
{
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(3, 2);
    Eigen::MatrixXd directions(3, 2);
    directions << 0.6, 0.0, 0.0, 1.0, 0.8, 0.0;
    const Eigen::MatrixXd transported =
        gpr::optim::transportPhysicalDirections(directions, physical);
    ASSERT_EQ(transported.cols(), 2);
    EXPECT_NEAR(std::abs(transported.col(0).dot(physical.col(0))), 1.0, 1e-14);
    EXPECT_NEAR(std::abs(transported.col(1).dot(physical.col(1))), 1.0, 1e-14);
    EXPECT_LT(
        (transported.transpose() * transported - Eigen::Matrix2d::Identity())
            .norm(),
        1e-14);
    EXPECT_LT((transported * transported.transpose() -
               physical * physical.transpose())
                  .norm(),
              1e-14);
    directions.col(1) = directions.col(0);
    EXPECT_EQ(
        gpr::optim::transportPhysicalDirections(directions, physical).cols(),
        0);
}

TEST(MeasuredCurvatureSpectrum, ResidualBlockPreservesThePhysicalQuadraticForm)
{
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(9, 6);
    const Eigen::MatrixXd basis = physical.leftCols(3);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(9, 9);
    hessian.diagonal().head(6) << -2, 1, 2, 3, 4, 5;
    hessian(1, 4) = hessian(4, 1) = 2;
    hessian(0, 5) = hessian(5, 0) = 3;
    hessian(1, 8) = hessian(8, 1) = 100;
    const Eigen::MatrixXd action = hessian * basis;
    const auto spectrum = gpr::optim::analyzeMeasuredCurvature(basis, action);
    const Eigen::MatrixXd block = gpr::optim::nextMeasuredCurvatureDirections(
        basis, action, spectrum, physical, {}, 2);
    ASSERT_EQ(block.rows(), 9);
    ASSERT_EQ(block.cols(), 2);
    EXPECT_LT((block.transpose() * block - Eigen::Matrix2d::Identity()).norm(),
              1e-14);
    EXPECT_LT((basis.transpose() * block).norm(), 1e-14);
    EXPECT_LT((block - physical * (physical.transpose() * block)).norm(),
              1e-14);
    EXPECT_NEAR(std::abs(block(4, 0)), 1.0, 1e-14);
    EXPECT_NEAR(std::abs(block(5, 1)), 1.0, 1e-14);
    const Eigen::MatrixXd remainder =
        gpr::optim::nextMeasuredCurvatureDirections(basis, action, spectrum,
                                                    physical, {}, 20);
    ASSERT_EQ(remainder.cols(), 3);
    Eigen::MatrixXd complete(9, 6);
    complete << basis, remainder;
    EXPECT_LT(
        (complete.transpose() * complete - Eigen::MatrixXd::Identity(6, 6))
            .norm(),
        1e-14);
    const Eigen::VectorXd coefficients = Eigen::VectorXd::LinSpaced(6, -1, 2);
    const Eigen::VectorXd displacement = complete * coefficients;
    EXPECT_NEAR(coefficients.dot(complete.transpose() * hessian * complete *
                                 coefficients),
                displacement.dot(hessian * displacement), 1e-13);
}

TEST(MeasuredCurvatureSpectrum, ResolvesNegativePairWithAnisotropicStencilError)
{
    const Eigen::Matrix2d basis = Eigen::Matrix2d::Identity();
    Eigen::Matrix2d action;
    action << -3.0, 1e-3, -1e-3, -2e-4;
    Eigen::Matrix2d truncation = Eigen::Matrix2d::Zero();
    truncation.diagonal() << 1e-4, -5e-5;
    const auto measured = gpr::optim::analyzeRefinedMeasuredCurvature(
        basis, action + truncation, action + 4.0 * truncation);
    ASSERT_TRUE(measured.valid);
    EXPECT_GT(measured.resolution, std::abs(measured.curvatures(1)));
    EXPECT_LT(measured.negative_pair_upper_bound, 0.0);
    for (const double first: {-1.0, 1.0})
        for (const double second: {-1.0, 1.0})
            for (const double off: {-1.0, 1.0}) {
                Eigen::Matrix2d possible;
                possible << -3.0 + first * 1e-4, off * 1e-3, off * 1e-3,
                    -2e-4 + second * 5e-5;
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> exact(
                    possible);
                ASSERT_EQ(exact.info(), Eigen::Success);
                EXPECT_LE(exact.eigenvalues()(1),
                          measured.negative_pair_upper_bound);
            }
}

TEST(MeasuredCurvatureSpectrum, CouplingErrorCanObscureNegativeDiagonalSigns)
{
    const Eigen::Matrix2d basis = Eigen::Matrix2d::Identity();
    Eigen::Matrix2d action;
    action << -3.0, 1e-3, -1e-3, -5e-8;
    const auto measured =
        gpr::optim::analyzeRefinedMeasuredCurvature(basis, action, action);
    ASSERT_TRUE(measured.valid);
    EXPECT_LT(measured.curvatures(1), 0.0);
    EXPECT_TRUE(std::isfinite(measured.negative_pair_upper_bound));
    EXPECT_GE(measured.negative_pair_upper_bound, 0.0);
}

TEST(MeasuredCurvatureSpectrum, RefinedRitzPairRejectsIndexOneInALargerSpace)
{
    const Eigen::VectorXd center = Eigen::VectorXd::Zero(12);
    Eigen::MatrixXd measured_basis = Eigen::MatrixXd::Identity(12, 6);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(12, 12);
    hessian(0, 0) = -12.0;
    hessian(5, 5) = -0.01;
    const auto measured = gpr::optim::analyzeMeasuredCurvature(
        measured_basis, hessian * measured_basis);
    ASSERT_TRUE(measured.valid);
    ASSERT_LT(measured.curvatures(1), 0.0);
    std::size_t calls = 0;
    const auto evaluate = [&](const Eigen::MatrixXd& positions) {
        calls += static_cast<std::size_t>(positions.rows());
        Eigen::MatrixXd gradients = positions * hessian;
        gradients.col(5).array() += 100.0 * positions.col(5).array().cube();
        return gradients;
    };
    const auto refined = gpr::optim::refineMeasuredCurvature(
        center, measured.modes.leftCols(2), 0.01, evaluate);
    ASSERT_TRUE(refined.valid);
    EXPECT_EQ(calls, 8u);
    EXPECT_NEAR(refined.curvatures(1), -0.01, 1e-12);
    EXPECT_LT(refined.negative_pair_upper_bound, 0.0);
    EXPECT_GE(refined.negative_pair_upper_bound, -0.01);
}

TEST(MeasuredCurvatureSpectrum,
     DirectRitzRefinementRejectsASpuriousNegativePair)
{
    const Eigen::VectorXd center = Eigen::VectorXd::Zero(12);
    const Eigen::MatrixXd pair = Eigen::MatrixXd::Identity(12, 2);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(12, 12);
    hessian(0, 0) = -12.0;
    hessian(1, 1) = 0.01;
    const auto evaluate = [&](const Eigen::MatrixXd& positions) {
        Eigen::MatrixXd gradients = positions * hessian;
        gradients.col(1).array() -= 200.0 * positions.col(1).array().cube();
        return gradients;
    };
    const auto refined =
        gpr::optim::refineMeasuredCurvature(center, pair, 0.01, evaluate);
    ASSERT_TRUE(refined.valid);
    EXPECT_NEAR(refined.curvatures(1), 0.01, 1e-12);
    EXPECT_GT(refined.negative_pair_upper_bound, 0.0);
}

TEST(MeasuredCurvatureSpectrum,
     RefinedWeakSpaceCertifiesTheCompletePositiveComplement)
{
    Eigen::Matrix4d exact = Eigen::Matrix4d::Zero();
    exact.diagonal() << -2.0, 0.01, 0.02, 1.0;
    Eigen::Matrix4d coarse = exact;
    coarse(0, 3) = 0.05;
    coarse(3, 0) = -0.05;
    const auto complete = gpr::optim::analyzeMeasuredCurvature(
        Eigen::Matrix4d::Identity(), coarse);
    ASSERT_TRUE(complete.valid);
    ASSERT_GT(complete.resolution, complete.curvatures(2));
    gpr::optim::RefinedCurvatureActions refined;
    refined.basis = complete.modes.middleCols(1, 2);
    refined.action = exact * refined.basis;
    refined.error = Eigen::MatrixXd::Zero(4, 2);
    const double lower =
        gpr::optim::refinedIndexOnePositiveLowerBound(complete, 4, refined);
    EXPECT_GT(lower, 0.0);
    EXPECT_LE(lower, 0.01);

    EXPECT_LE(
        gpr::optim::refinedIndexOnePositiveLowerBound(complete, 5, refined),
        0.0);
    const gpr::optim::RefinedCurvatureActions incomplete{
        refined.basis.leftCols(1), refined.action.leftCols(1),
        refined.error.leftCols(1)};
    EXPECT_LE(
        gpr::optim::refinedIndexOnePositiveLowerBound(complete, 4, incomplete),
        0.0);
}

TEST(MeasuredCurvatureSpectrum,
     PositiveRefinedDiagonalsCannotHideNegativeCoupling)
{
    Eigen::Matrix4d coarse = Eigen::Matrix4d::Zero();
    coarse.diagonal() << -2.0, 0.01, 0.02, 1.0;
    coarse(0, 3) = 0.05;
    coarse(3, 0) = -0.05;
    const auto complete = gpr::optim::analyzeMeasuredCurvature(
        Eigen::Matrix4d::Identity(), coarse);
    Eigen::Matrix4d exact = coarse.diagonal().asDiagonal();
    exact(1, 3) = exact(3, 1) = 0.2;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> reference(exact);
    ASSERT_LT(reference.eigenvalues()(1), 0.0);
    const gpr::optim::RefinedCurvatureActions refined{
        complete.modes.middleCols(1, 2),
        exact * complete.modes.middleCols(1, 2), Eigen::MatrixXd::Zero(4, 2)};
    EXPECT_LE(
        gpr::optim::refinedIndexOnePositiveLowerBound(complete, 4, refined),
        0.0);
}

TEST(MeasuredCurvatureSpectrum, RefinedPositiveCurvatureMustExceedItsOwnError)
{
    Eigen::Matrix3d action = Eigen::Matrix3d::Zero();
    action.diagonal() << -2.0, 0.01, 1.0;
    const auto complete = gpr::optim::analyzeMeasuredCurvature(
        Eigen::Matrix3d::Identity(), action);
    const gpr::optim::RefinedCurvatureActions refined{
        complete.modes.middleCols(1, 1),
        action * complete.modes.middleCols(1, 1),
        0.02 * complete.modes.middleCols(1, 1)};
    EXPECT_LE(
        gpr::optim::refinedIndexOnePositiveLowerBound(complete, 3, refined),
        0.0);
}

TEST(MeasuredCurvatureSpectrum, SignedWeakCouplingsPreservePositiveCurvature)
{
    Eigen::Matrix4d coarse = Eigen::Matrix4d::Zero();
    coarse.diagonal() << -10.0, 0.01, 0.02, 0.03;
    auto complete = gpr::optim::analyzeMeasuredCurvature(
        Eigen::Matrix4d::Identity(), coarse);
    complete.resolution = 3.0;
    Eigen::Matrix4d exact = Eigen::Matrix4d::Zero();
    exact(0, 0) = -10.0;
    exact.bottomRightCorner<3, 3>().setConstant(0.9);
    exact.diagonal().tail<3>().setOnes();
    const Eigen::MatrixXd basis = complete.modes.rightCols(3);
    for (const double error: {0.0, 0.01}) {
        Eigen::MatrixXd truncation = Eigen::MatrixXd::Zero(4, 3);
        truncation.bottomRows(3).setConstant(error);
        const gpr::optim::RefinedCurvatureActions refined{basis, exact * basis,
                                                          truncation};
        const double lower =
            gpr::optim::refinedIndexOnePositiveLowerBound(complete, 4, refined);
        EXPECT_GT(lower, 0.069);
        for (unsigned vertex = 0; vertex < 64; ++vertex) {
            Eigen::Matrix3d possible = exact.bottomRightCorner<3, 3>();
            unsigned bit = 0;
            for (Eigen::Index i = 0; i < 3; ++i)
                for (Eigen::Index j = i; j < 3; ++j) {
                    const double entry =
                        (vertex & (1u << bit++)) ? error : -error;
                    possible(i, j) += entry;
                    if (j != i) possible(j, i) += entry;
                }
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(
                possible);
            ASSERT_EQ(spectrum.info(), Eigen::Success);
            EXPECT_LE(lower, spectrum.eigenvalues()(0));
        }
    }
}

#include "../../../gpr/optimization/SmoothedCurvatureSpectrum.h"
#include "../../../gpr/optimization/StationaryCurvature.h"

namespace {

Eigen::MatrixXd rotationBasis(Eigen::Index d, unsigned seed)
{
    std::srand(seed);
    const Eigen::MatrixXd random = Eigen::MatrixXd::Random(d, d);
    return Eigen::HouseholderQR<Eigen::MatrixXd>(random).householderQ();
}

}  // namespace

TEST(SmoothedCurvatureSpectrum, ExactColumnsWithExactPriorReturnTheHessian)
{
    const Eigen::Index d = 5;
    const Eigen::MatrixXd basis = rotationBasis(d, 3);
    Eigen::VectorXd curvatures(d);
    curvatures << -6.0, 0.4, 1.5, 3.0, 8.0;
    const Eigen::MatrixXd hessian =
        basis * curvatures.asDiagonal() * basis.transpose();
    std::vector<gpr::optim::MeasuredHessianColumn> columns;
    for (Eigen::Index j = 0; j < 2; ++j) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(d);
        direction(j) = 1.0;
        columns.push_back({direction, hessian * direction,
                           Eigen::VectorXd::Constant(d, 1.0e-8), false});
    }
    const auto smoothed = gpr::optim::smoothMeasuredCurvature(hessian, columns);
    ASSERT_TRUE(smoothed.valid);
    // Measurements agree with the prior to well within stencil noise: the
    // marginal puts the prior variance at zero and the spectrum is exact.
    EXPECT_EQ(
        smoothed.prior_coupling_variance + smoothed.prior_absolute_variance,
        0.0);
    EXPECT_LT((smoothed.curvatures - curvatures).norm(), 1e-9);
    EXPECT_LT(smoothed.spreads.maxCoeff(), 1e-9);
    EXPECT_LT((smoothed.hessian - hessian).norm(), 1e-9);
}

TEST(SmoothedCurvatureSpectrum, MeasuredColumnsOverrideAndConditionAWrongPrior)
{
    const Eigen::Index d = 6;
    const Eigen::MatrixXd basis = rotationBasis(d, 11);
    Eigen::VectorXd curvatures(d);
    curvatures << -5.0, 0.8, 2.0, 2.5, 4.0, 9.0;
    const Eigen::MatrixXd hessian =
        basis * curvatures.asDiagonal() * basis.transpose();
    // The prior is the truth plus a symmetric perturbation of scale 0.3.
    std::srand(5);
    Eigen::MatrixXd noise = 0.3 * Eigen::MatrixXd::Random(d, d);
    noise = (0.5 * (noise + noise.transpose())).eval();
    const Eigen::MatrixXd prior = hessian + noise;
    const Eigen::VectorXd variance = Eigen::VectorXd::Constant(d, 1e-6);
    std::vector<gpr::optim::MeasuredHessianColumn> columns;
    const Eigen::MatrixXd measured = rotationBasis(d, 7).leftCols(3);
    for (Eigen::Index j = 0; j < 3; ++j)
        columns.push_back(
            {measured.col(j), hessian * measured.col(j), variance, false});
    const auto smoothed = gpr::optim::smoothMeasuredCurvature(prior, columns);
    ASSERT_TRUE(smoothed.valid);
    EXPECT_GT(
        smoothed.prior_coupling_variance + smoothed.prior_absolute_variance,
        0.0);
    // The measured columns are reproduced to stencil precision.
    EXPECT_LT((smoothed.hessian * measured - hessian * measured).norm(), 1e-2);
    // Condition the full entry covariance in physical coordinates against
    // all measured actions. Eigenvalue errors correlate unmeasured entries
    // with measured entries, so both blocks follow the Gaussian posterior.
    const Eigen::Index entries = d * (d + 1) / 2;
    const Eigen::Index observations = d * measured.cols();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> prior_modes(prior);
    ASSERT_EQ(prior_modes.info(), Eigen::Success);
    Eigen::MatrixXd loading(entries, d);
    Eigen::VectorXd coupling(entries);
    Eigen::MatrixXd observation = Eigen::MatrixXd::Zero(observations, entries);
    Eigen::Index entry = 0;
    for (Eigen::Index a = 0; a < d; ++a) {
        for (Eigen::Index b = a; b < d; ++b, ++entry) {
            loading.row(entry) = prior_modes.eigenvectors().row(a).array() *
                                 prior_modes.eigenvectors().row(b).array();
            coupling(entry) =
                smoothed.prior_coupling_variance * (a == b ? 1.0 : 0.5);
            for (Eigen::Index j = 0; j < measured.cols(); ++j) {
                observation(j * d + a, entry) = measured(b, j);
                if (a != b) observation(j * d + b, entry) = measured(a, j);
            }
        }
    }
    const Eigen::VectorXd eigenvalue_variance =
        Eigen::VectorXd::Constant(d, smoothed.prior_absolute_variance) +
        smoothed.prior_relative_variance *
            prior_modes.eigenvalues().array().square().matrix();
    Eigen::MatrixXd covariance =
        loading * eigenvalue_variance.asDiagonal() * loading.transpose();
    covariance.diagonal() += coupling;
    const Eigen::MatrixXd cross = covariance * observation.transpose();
    Eigen::MatrixXd measured_covariance = observation * cross;
    measured_covariance.diagonal().array() += 1e-6;
    const Eigen::MatrixXd difference = (hessian - prior) * measured;
    const Eigen::Map<const Eigen::VectorXd> residual(difference.data(),
                                                     observations);
    const Eigen::VectorXd correction =
        cross * measured_covariance.ldlt().solve(residual);
    Eigen::MatrixXd expected = prior;
    entry = 0;
    for (Eigen::Index a = 0; a < d; ++a) {
        for (Eigen::Index b = a; b < d; ++b, ++entry) {
            expected(a, b) += correction(entry);
            if (a != b) expected(b, a) += correction(entry);
        }
    }
    EXPECT_LT((smoothed.hessian - expected).norm(), 1e-9);
    const Eigen::MatrixXd complement =
        Eigen::MatrixXd::Identity(d, d) - measured * measured.transpose();
    EXPECT_GT((complement * (expected - prior) * complement).norm(), 1e-3);
    // The eigenvalue prior includes absolute and relative variance, plus
    // coupling noise. Every term contributes to the spectral uncertainty.
    const double entry_variance =
        noise.array().square().sum() / static_cast<double>(d * d);
    EXPECT_GT(
        smoothed.prior_coupling_variance + smoothed.prior_absolute_variance,
        0.1 * entry_variance);
    EXPECT_LT(
        smoothed.prior_coupling_variance + smoothed.prior_absolute_variance,
        10.0 * entry_variance);
    for (Eigen::Index k = 0; k < d; ++k) {
        EXPECT_LE(smoothed.floors(k), smoothed.spreads(k) + 1e-12);
        EXPECT_LE(smoothed.spreads(k),
                  std::sqrt(smoothed.prior_coupling_variance +
                            eigenvalue_variance.maxCoeff()) +
                      1e-12);
    }
    // Measuring along a posterior mode removes that mode's residual from
    // the span and takes the eigenvalue to stencil precision.
    const Eigen::VectorXd next =
        gpr::optim::nextSmoothedCurvatureDirection(smoothed, 1);
    ASSERT_EQ(next.size(), d);
    EXPECT_NEAR(next.norm(), 1.0, 1e-12);
    EXPECT_LT((measured.transpose() * next).norm(), 1e-10);
    columns.push_back({next, hessian * next, variance, false});
    const auto refined = gpr::optim::smoothMeasuredCurvature(prior, columns);
    ASSERT_TRUE(refined.valid);
    EXPECT_LT(refined.spreads(1), smoothed.spreads(1));
    const Eigen::VectorXd again =
        gpr::optim::nextSmoothedCurvatureDirection(refined, 1);
    if (again.size() == d)
        EXPECT_LT((refined.measured_span.transpose() * again).norm(), 1e-10);
}

TEST(SmoothedCurvatureSpectrum, ZeroPriorLeavesTheUnmeasuredBlockUncertain)
{
    const Eigen::Index d = 4;
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(d, d);
    hessian.diagonal() << -3.0, 1.0, 2.0, 5.0;
    hessian(2, 3) = hessian(3, 2) = 0.5;
    std::vector<gpr::optim::MeasuredHessianColumn> columns;
    Eigen::VectorXd e0 = Eigen::VectorXd::Unit(d, 0),
                    e1 = Eigen::VectorXd::Unit(d, 1);
    columns.push_back(
        {e0, hessian * e0, Eigen::VectorXd::Constant(d, 1e-6), false});
    columns.push_back(
        {e1, hessian * e1, Eigen::VectorXd::Constant(d, 1e-6), false});
    const auto smoothed = gpr::optim::smoothMeasuredCurvature(
        Eigen::MatrixXd::Zero(d, d), columns);
    ASSERT_TRUE(smoothed.valid);
    // The measured mode is sharp in the mean matrix; the unmeasured block
    // sits at zero with a spread of the measured entries' scale, and its
    // samples reach below the measured lowest eigenvalue, so the sorted
    // lowest eigenvalue carries a spread of its own.
    EXPECT_NEAR(smoothed.mean_curvatures(0), -3.0, 1e-3);
    EXPECT_NEAR(smoothed.curvatures(0), -3.0, 3.0 * smoothed.spreads(0) + 1e-3);
    EXPECT_GT(smoothed.spreads(2), 0.5);
    EXPECT_EQ(gpr::optim::softestUnmeasuredDirection(smoothed).size(), d);
    // The complete measured span reproduces the Hessian exactly.
    for (Eigen::Index j = 2; j < d; ++j) {
        const Eigen::VectorXd e = Eigen::VectorXd::Unit(d, j);
        columns.push_back(
            {e, hessian * e, Eigen::VectorXd::Constant(d, 1e-6), false});
    }
    const auto complete = gpr::optim::smoothMeasuredCurvature(
        Eigen::MatrixXd::Zero(d, d), columns);
    ASSERT_TRUE(complete.valid);
    EXPECT_LT((complete.hessian - hessian).norm(), 1e-4);
    EXPECT_EQ(gpr::optim::nextSmoothedCurvatureDirection(complete, 1).size(),
              0);
}

TEST(SmoothedCurvatureSpectrum, RejectsNonOrthonormalOrMismatchedColumns)
{
    const Eigen::Index d = 3;
    const Eigen::MatrixXd prior = Eigen::MatrixXd::Identity(d, d);
    std::vector<gpr::optim::MeasuredHessianColumn> columns;
    columns.push_back({2.0 * Eigen::VectorXd::Unit(d, 0),
                       Eigen::VectorXd::Unit(d, 0), Eigen::VectorXd::Ones(d),
                       false});
    EXPECT_FALSE(gpr::optim::smoothMeasuredCurvature(prior, columns).valid);
    columns.clear();
    columns.push_back({Eigen::VectorXd::Unit(d, 0), Eigen::VectorXd::Unit(d, 0),
                       Eigen::VectorXd::Zero(d), false});
    EXPECT_FALSE(gpr::optim::smoothMeasuredCurvature(prior, columns).valid);
    columns.clear();
    columns.push_back({Eigen::VectorXd::Unit(d, 0), Eigen::VectorXd::Unit(2, 0),
                       Eigen::VectorXd::Ones(d), false});
    EXPECT_FALSE(gpr::optim::smoothMeasuredCurvature(prior, columns).valid);
}

TEST(SmoothedCurvatureSpectrum, EigenvalueErrorsConditionUnmeasuredEntries)
{
    Eigen::Matrix2d prior;
    prior << 1.0, -3.0, -3.0, 1.0;
    Eigen::Vector2d residual(0.25, 1.0);
    std::vector<gpr::optim::MeasuredHessianColumn> columns{
        {Eigen::Vector2d::UnitX(), prior.col(0) + residual,
         Eigen::Vector2d::Constant(0.1), false}};
    const auto posterior = gpr::optim::smoothMeasuredCurvature(prior, columns);
    ASSERT_TRUE(posterior.valid);
    ASSERT_GT(
        posterior.prior_absolute_variance + posterior.prior_relative_variance,
        0.0);

    // The unique entries (00, 01, 11) share the two eigenvalue errors.
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(prior);
    Eigen::Matrix<double, 3, 2> loading;
    for (Eigen::Index k = 0; k < 2; ++k) {
        const auto mode = eig.eigenvectors().col(k);
        loading.col(k) << mode(0) * mode(0), mode(0) * mode(1),
            mode(1) * mode(1);
    }
    const Eigen::Vector2d error_variance =
        Eigen::Vector2d::Constant(posterior.prior_absolute_variance) +
        posterior.prior_relative_variance *
            eig.eigenvalues().array().square().matrix();
    Eigen::Matrix3d covariance =
        loading * error_variance.asDiagonal() * loading.transpose();
    covariance.diagonal() +=
        posterior.prior_coupling_variance * Eigen::Vector3d(1.0, 0.5, 1.0);
    const Eigen::Matrix2d measured =
        covariance.topLeftCorner<2, 2>() + 0.1 * Eigen::Matrix2d::Identity();
    const Eigen::Vector3d expected =
        covariance.leftCols<2>() * measured.ldlt().solve(residual);
    EXPECT_GT(std::abs(expected(2)), 0.01);
    EXPECT_NEAR(posterior.hessian(0, 0) - prior(0, 0), expected(0), 1e-12);
    EXPECT_NEAR(posterior.hessian(0, 1) - prior(0, 1), expected(1), 1e-12);
    EXPECT_NEAR(posterior.hessian(1, 1) - prior(1, 1), expected(2), 1e-12);
}

TEST(SmoothedCurvatureSpectrum, ErrorFactorsMatchTheJointConditionalCovariance)
{
    Eigen::Matrix<double, 3, 2> loading;
    loading << 0.5, 0.5, 0.5, -0.5, 0.5, 0.5;
    loading.col(0) *= std::sqrt(1.5);
    loading.col(1) *= std::sqrt(5.0 / 3.0);
    const Eigen::Vector3d coupling(0.4, 0.2, 0.4);
    const Eigen::Vector3d precision(10.0, 10.0, 0.0);
    const auto conditioned = gpr::optim::detail::conditionEntryErrors(
        loading, coupling, precision, Eigen::Vector3d(10.0, 0.0, 0.0));
    ASSERT_TRUE(conditioned.valid);
    Eigen::Matrix3d prior = loading * loading.transpose();
    prior.diagonal() += coupling;
    const Eigen::Matrix2d observed =
        prior.topLeftCorner<2, 2>() + 0.1 * Eigen::Matrix2d::Identity();
    const Eigen::Matrix<double, 3, 2> gain =
        observed.ldlt().solve(prior.topRows<2>()).transpose();
    const Eigen::Matrix3d expected = prior - gain * prior.topRows<2>();
    Eigen::Matrix3d actual = conditioned.correlated_factor *
                             conditioned.correlated_factor.transpose();
    actual.diagonal() +=
        conditioned.independent_deviation.array().square().matrix();
    EXPECT_LT((conditioned.mean - gain.col(0)).norm(), 1e-12);
    EXPECT_LT((actual - expected).norm(), 1e-12);
    EXPECT_GT(actual(0, 2), 0.0);
}

TEST(SmoothedCurvatureSpectrum, CompleteMeasurementsRetainNoncommutingCurvature)
{
    Eigen::Matrix2d prior;
    prior << 1.0, -3.0, -3.0, 1.0;
    Eigen::Matrix2d hessian;
    hessian << 2.0, 1.0, 1.0, 0.0;
    std::vector<gpr::optim::MeasuredHessianColumn> columns;
    for (Eigen::Index j = 0; j < 2; ++j)
        columns.push_back({Eigen::Vector2d::Unit(j), hessian.col(j),
                           Eigen::Vector2d::Constant(1e-16), false});
    const auto posterior = gpr::optim::smoothMeasuredCurvature(prior, columns);
    ASSERT_TRUE(posterior.valid);
    // Eigenvalue errors cannot change the difference of the two diagonal
    // entries. The measured contrast requires coupling variance.
    EXPECT_GT(posterior.prior_coupling_variance, 0.0);
    EXPECT_LT((posterior.hessian - hessian).norm(), 1e-10);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> exact(hessian);
    EXPECT_LT((posterior.mean_curvatures - exact.eigenvalues()).norm(), 1e-10);
}

TEST(SmoothedCurvatureSpectrum, JointEvidenceMatchesDenseGaussianLikelihood)
{
    gpr::optim::detail::StructuredEntryMarginal evidence;
    evidence.loading.resize(3, 2);
    evidence.loading << 0.5, 0.5, 0.5, -0.5, 0.5, 0.5;
    evidence.lambda_squared = Eigen::Vector2d(4.0, 16.0);
    evidence.coupling = Eigen::Vector3d(1.0, 0.5, 1.0);
    evidence.noise = Eigen::Vector3d(0.1, 0.05, 0.1);
    evidence.residual = Eigen::Vector3d(1.0, 4.0, -1.0);
    const std::vector<double> variances{0.5, 0.25, 0.4};
    const Eigen::Vector2d eigenvalue_variance =
        (variances[0] + variances[1] * evidence.lambda_squared.array())
            .matrix();
    Eigen::Matrix3d covariance = evidence.loading *
                                 eigenvalue_variance.asDiagonal() *
                                 evidence.loading.transpose();
    covariance.diagonal() += evidence.noise + variances[2] * evidence.coupling;
    const Eigen::LLT<Eigen::Matrix3d> factor(covariance);
    ASSERT_EQ(factor.info(), Eigen::Success);
    const double expected =
        -0.5 * (2.0 * factor.matrixLLT().diagonal().array().log().sum() +
                evidence.residual.dot(factor.solve(evidence.residual)));
    EXPECT_NEAR(evidence(variances), expected, 1e-12);
    EXPECT_NEAR(evidence.normalizedLogLikelihood(variances),
                expected + 0.5 * evidence.noise.array().log().sum(), 1e-12);
}

TEST(SmoothedCurvatureSpectrum, LatentEvidenceMatchesAugmentedSquareRoot)
{
    Eigen::MatrixXd base(6, 3);
    base << 1.0, 0.2, 0.3, 0.4, 1.0, -0.2, 0.1, -0.5, 1.0, 0.7, 0.6, -0.3, -0.2,
        0.8, 0.5, 0.3, -0.4, 0.9;
    Eigen::VectorXd observation(6);
    observation << 1.0, 4.0, -1.0, 0.5, -2.0, 3.0;
    for (const double scale: {1e-6, 1.0, 1e6}) {
        SCOPED_TRACE(scale);
        const Eigen::MatrixXd design = scale * base;
        const auto latent =
            gpr::optim::detail::latentGaussianEvidence(design, observation);
        const auto reference = gpr::optim::detail::latentGaussianFactor(design);
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(9);
        rhs.head(6) = observation;
        const Eigen::VectorXd mean = reference.solve(rhs);
        const double logdet = 2.0 * reference.matrixQR()
                                        .topRows(3)
                                        .diagonal()
                                        .cwiseAbs()
                                        .array()
                                        .log()
                                        .sum();
        EXPECT_EQ(latent.gram_factor, scale < 1e6);
        EXPECT_LT((latent.mean - mean).norm(), 1e-12 * (1.0 + mean.norm()));
        EXPECT_NEAR(latent.log_determinant, logdet,
                    1e-12 * (1.0 + std::abs(logdet)));
        EXPECT_NEAR(
            (observation - design * latent.mean).squaredNorm() +
                latent.mean.squaredNorm(),
            (observation - design * mean).squaredNorm() + mean.squaredNorm(),
            1e-12 * (1.0 + observation.squaredNorm()));
    }
}

TEST(SmoothedCurvatureSpectrum, PreciseRankDeficientEvidenceRetainsSquareRoot)
{
    Eigen::MatrixXd design(3, 2);
    design << 1e8, 1e8, 0.0, 0.0, 1e8, 1e8;
    const Eigen::Vector3d observation(1.0, 4.0, -1.0);
    const auto latent =
        gpr::optim::detail::latentGaussianEvidence(design, observation);
    EXPECT_FALSE(latent.gram_factor);
    ASSERT_TRUE(latent.mean.allFinite());
    EXPECT_NEAR(latent.log_determinant, std::log1p(4e16), 1e-12);
    EXPECT_NEAR((observation - design * latent.mean).squaredNorm() +
                    latent.mean.squaredNorm(),
                observation.squaredNorm(), 1e-12);
}

TEST(SmoothedCurvatureSpectrum, CouplingCompressionPreservesJointEvidence)
{
    for (const double scale: {1e-6, 1.0, 1e6}) {
        SCOPED_TRACE(scale);
        gpr::optim::detail::StructuredEntryMarginal evidence;
        evidence.loading.resize(6, 3);
        evidence.loading << 1.0, 0.2, 0.3, 0.4, 1.0, -0.2, 0.1, -0.5, 1.0, 0.7,
            0.6, -0.3, -0.2, 0.8, 0.5, 0.3, -0.4, 0.9;
        evidence.lambda_squared =
            scale * scale * Eigen::Vector3d(1.0, 4.0, 9.0);
        evidence.coupling = Eigen::VectorXd::Constant(6, 0.5);
        evidence.coupling.head(3).setOnes();
        evidence.noise.resize(6);
        evidence.noise << 0.01, 0.03, 0.02, 0.04, 0.07, 0.03;
        evidence.noise *= scale * scale;
        evidence.residual.resize(6);
        evidence.residual << 1.0, 4.0, -1.0, 0.5, -2.0, 3.0;
        evidence.residual *= scale;
        for (const double coupling: {0.0, 1e-8, 0.4, 1e8}) {
            const double fixed = scale * scale * coupling;
            const auto reduced = evidence.atFixedCoupling(fixed);
            ASSERT_EQ(reduced.loading.rows(), evidence.loading.cols());
            for (const double absolute: {0.0, 0.5, 1e8}) {
                for (const double relative: {0.0, 0.25, 1e8}) {
                    const std::vector<double> variances{
                        scale * scale * absolute, relative, fixed};
                    const double full =
                        evidence.normalizedLogLikelihood(variances);
                    EXPECT_NEAR(reduced.normalizedLogLikelihood(variances),
                                full, 1e-11 * (1.0 + std::abs(full)));
                    EXPECT_NEAR(reduced(variances), evidence(variances),
                                1e-11 * (1.0 + std::abs(evidence(variances))));
                }
            }
        }
    }
}

TEST(SmoothedCurvatureSpectrum, JointEvidenceFitIsInvariantUnderCurvatureUnits)
{
    Eigen::Matrix2d prior;
    prior << 1.0, -3.0, -3.0, 1.0;
    Eigen::Matrix2d hessian;
    hessian << 2.0, 1.0, 1.0, 0.0;
    // In the prior eigenbasis the independent residuals are (4, 1, -4).
    // Matching their squared values gives v_abs=14, v_rel=0 and
    // v_cpl=2-noise; derive_structured_hessian_conditioning.py verifies it.
    const double noise = 0.1;
    for (const double scale: {1.0, 1e-6, 1e6}) {
        SCOPED_TRACE(scale);
        const double variance_scale = scale * scale;
        std::vector<gpr::optim::MeasuredHessianColumn> columns;
        for (Eigen::Index j = 0; j < 2; ++j)
            columns.push_back(
                {Eigen::Vector2d::Unit(j), scale * hessian.col(j),
                 Eigen::Vector2d::Constant(variance_scale * noise), false});
        const auto posterior =
            gpr::optim::smoothMeasuredCurvature(scale * prior, columns);
        ASSERT_TRUE(posterior.valid);
        EXPECT_NEAR(posterior.prior_absolute_variance / variance_scale, 14.0,
                    1e-5);
        EXPECT_NEAR(posterior.prior_relative_variance, 0.0, 1e-5);
        EXPECT_NEAR(posterior.prior_coupling_variance / variance_scale,
                    2.0 - noise, 1e-5);
    }
}

TEST(SmoothedCurvatureSpectrum,
     PreciseObservationPreservesUnmeasuredUncertainty)
{
    Eigen::Matrix<double, 3, 2> loading;
    loading << 0.5, 0.5, 0.5, -0.5, 0.5, 0.5;
    for (const double variance: {1e-8, 1e-16, 1e-24, 1e-32}) {
        SCOPED_TRACE(variance);
        const Eigen::Vector3d precision(1.0 / variance, 0.0, 0.0);
        const auto conditioned = gpr::optim::detail::conditionEntryErrors(
            loading, Eigen::Vector3d::Zero(), precision, precision);
        ASSERT_TRUE(conditioned.valid);
        Eigen::Matrix3d covariance = conditioned.correlated_factor *
                                     conditioned.correlated_factor.transpose();
        covariance.diagonal() +=
            conditioned.independent_deviation.array().square().matrix();
        // The off-diagonal entry is independent of the observed diagonal.
        // Its variance remains one half at every observation precision.
        EXPECT_NEAR(covariance(1, 1), 0.5, 1e-12);
        EXPECT_NEAR(conditioned.mean(1), 0.0, 1e-12);
        EXPECT_NEAR(covariance(0, 0) / variance, 1.0 / (1.0 + 2.0 * variance),
                    1e-12);
    }
}

TEST(SmoothedCurvatureSpectrum, StationaryCurvatureFollowsTheCubicModel)
{
    // Exact quadratic: the curvature at the stationary point is the
    // measured one; a tilted cubic with a residual gradient has no
    // stationary point along the mode and leaves the sign undetermined;
    // a small gradient resolves it, and the force target is where the
    // discriminant exceeds zero by its own one-spread error.
    const auto flat = gpr::optim::stationaryCurvaturePosterior(-0.1, 1e-6, 0.05,
                                                               1e-9, 0.0, 1e-9);
    ASSERT_TRUE(flat.valid);
    EXPECT_NEAR(flat.lower, -0.1, 1e-4);
    EXPECT_NEAR(flat.upper, -0.1, 1e-4);
    EXPECT_EQ(flat.undetermined, 0.0);
    const auto tilted = gpr::optim::stationaryCurvaturePosterior(
        -0.1, 1e-3, 0.05, 1e-4, 2.0, 1e-3);
    ASSERT_TRUE(tilted.valid);
    EXPECT_GT(tilted.undetermined, 0.9);
    EXPECT_FALSE(tilted.upper < 0.0);
    // Evaluate the uncertainty at the target force. The cubic-error term
    // decreases as the midpoint approaches stationarity.
    const double discriminant_spread =
        std::sqrt(4e-8 + 1.6e-7 + std::pow(0.002 * tilted.force_target, 2));
    EXPECT_NEAR(0.01 - 4.0 * tilted.force_target, discriminant_spread, 1e-12);
    const auto quiet = gpr::optim::stationaryCurvaturePosterior(
        -0.1, 1e-3, 0.001, 1e-5, 2.0, 1e-3);
    ASSERT_TRUE(quiet.valid);
    EXPECT_LT(quiet.upper, 0.0);
    EXPECT_NEAR(quiet.upper, -std::sqrt(0.01 - 0.004), 5e-3);
}

TEST(SmoothedCurvatureSpectrum, UncertainCubicHasAResolvableForceTarget)
{
    constexpr double c = -0.00106646, c_spread = 8.6e-7;
    constexpr double b = 0.00820472, b_spread = 2.20789;
    constexpr double f_spread = 8.6e-9;
    const auto posterior = gpr::optim::stationaryCurvaturePosterior(
        c, c_spread, -0.00678072, f_spread, b, b_spread);
    ASSERT_TRUE(posterior.valid);
    EXPECT_GT(posterior.upper, 0.0);
    ASSERT_TRUE(posterior.force_decidable);
    ASSERT_GT(posterior.force_target, f_spread);
    ASSERT_LT(posterior.force_target, 1e-6);
    const auto margin = [&](double f) {
        return c * c - 2.0 * std::abs(b) * f -
               2.0 * std::sqrt(std::pow(c * c_spread, 2) +
                               std::pow(b * f_spread, 2) +
                               std::pow(f * b_spread, 2));
    };
    EXPECT_NEAR(margin(posterior.force_target), 0.0, 1e-20);
    EXPECT_GT(margin(0.5 * posterior.force_target), 0.0);
    EXPECT_LT(margin(2.0 * posterior.force_target), 0.0);
    const auto closer = gpr::optim::stationaryCurvaturePosterior(
        c, c_spread, -0.001, f_spread, b, b_spread);
    EXPECT_DOUBLE_EQ(closer.force_target, posterior.force_target);
    const auto zero_cubic = gpr::optim::stationaryCurvaturePosterior(
        c, 0.0, 0.001, 0.0, 0.0, b_spread);
    EXPECT_DOUBLE_EQ(zero_cubic.force_target, c * c / (2.0 * b_spread));
}

TEST(SmoothedCurvatureSpectrum, MeasuredCubicRetainsMixedAxisTerms)
{
    // E(x,y) = x^3/6 + x^2 y - 3 x y^2/2 + 2 y^3/3.
    // The second gradient derivative along u is T[u,u].
    const auto quadratic = [](const Eigen::Vector2d& u) {
        return Eigen::Vector2d(
            u.x() * u.x() + 4.0 * u.x() * u.y() - 3.0 * u.y() * u.y(),
            2.0 * u.x() * u.x() - 6.0 * u.x() * u.y() + 4.0 * u.y() * u.y());
    };
    const Eigen::Vector2d mode(0.6, 0.8);
    for (double angle: {0.0, 0.37}) {
        Eigen::Matrix2d axes;
        axes << std::cos(angle), -std::sin(angle), std::sin(angle),
            std::cos(angle);
        for (double axis_sign: {-1.0, 1.0}) {
            for (double mode_sign: {-1.0, 1.0}) {
                const Eigen::Vector2d direction = mode_sign * mode;
                double value = 0.0;
                for (Eigen::Index j = 0; j < 2; ++j) {
                    const Eigen::Vector2d axis =
                        (j == 0 ? axis_sign : 1.0) * axes.col(j);
                    const Eigen::Vector2d action = quadratic(axis);
                    value += gpr::optim::measuredCubicColumnContribution(
                        direction.dot(axis), direction.dot(action),
                        axis.dot(action));
                }
                EXPECT_NEAR(value, mode_sign * 0.536, 1e-14);
            }
        }
    }
}

TEST(SmoothedCurvatureSpectrum, StationaryPosteriorIgnoresModeOrientation)
{
    for (double force: {0.0, 0.001, 0.05}) {
        const auto positive = gpr::optim::stationaryCurvaturePosterior(
            -0.1, 1e-3, force, 1e-4, 2.0, 1e-3);
        const auto negative = gpr::optim::stationaryCurvaturePosterior(
            -0.1, 1e-3, -force, 1e-4, -2.0, 1e-3);
        ASSERT_TRUE(positive.valid);
        ASSERT_TRUE(negative.valid);
        EXPECT_EQ(positive.lower, negative.lower);
        EXPECT_EQ(positive.upper, negative.upper);
        EXPECT_EQ(positive.undetermined, negative.undetermined);
        EXPECT_EQ(positive.force_target, negative.force_target);
        EXPECT_EQ(positive.force_decidable, negative.force_decidable);
    }
}

TEST(SmoothedCurvatureSpectrum, AxisStencilCubicIsOddInTheMode)
{
    // E = sum_j T_jjj x_j^3 / 6 + sum_{j!=k} T_jjk x_j^2 x_k / 2: the cubic
    // the axis stencils retain. Its coefficient along v is T[v, v, v].
    const Eigen::Matrix3d axes = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d second_differences;    // column j is T[u_j, u_j, .]
    second_differences << 1.3, -0.4, 0.2,  //
        0.7, -0.9, 0.5,                    //
        -0.6, 0.8, 1.1;
    const Eigen::Vector3d mode = Eigen::Vector3d(0.3, -0.5, 0.8).normalized();
    double expected = 0.0;  // T[v, v, v] with T_ijk = 0 for distinct i, j, k
    for (Eigen::Index j = 0; j < 3; ++j) {
        for (Eigen::Index k = 0; k < 3; ++k) {
            const double t = second_differences(k, j);  // T_jjk
            expected += (j == k ? 1.0 : 3.0) * mode(j) * mode(j) * mode(k) * t;
        }
    }
    const double forward =
        gpr::optim::axisStencilDirectionalCubic(axes, second_differences, mode);
    const double reversed = gpr::optim::axisStencilDirectionalCubic(
        axes, second_differences, -mode);
    EXPECT_NEAR(forward, expected, 1e-14);
    EXPECT_NEAR(reversed, -expected, 1e-14);
    // The stationarity floor sqrt(2 max(b f, 0)) must not depend on the sign
    // of the mode: f flips with the mode, so b must flip with it too.
    const Eigen::Vector3d gradient(0.2, -0.1, 0.4);
    EXPECT_NEAR(forward * gradient.dot(mode), reversed * gradient.dot(-mode),
                1e-14);
    // Reversing a measured axis leaves its second difference unchanged.
    EXPECT_NEAR(gpr::optim::axisStencilDirectionalCubic(
                    -axes, second_differences, mode),
                forward, 1e-14);
}

TEST(MeasuredCurvatureSpectrum, CompleteIndexZeroExpansionReturnsItsHessian)
{
    // Four physical directions inside six Cartesian coordinates; the two
    // excluded directions carry no curvature.
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(6, 6).leftCols(4);
    Eigen::MatrixXd exact = Eigen::MatrixXd::Zero(6, 6);
    exact.topLeftCorner(4, 4) << 2.0, 0.3, 0.0, 0.0, 0.3, 1.0, 0.1, 0.0, 0.0,
        0.1, 0.5, 0.0, 0.0, 0.0, 0.0, 0.008;
    const Eigen::MatrixXd hessian = gpr::optim::measuredIndexZeroHessian(
        physical, physical, exact * physical);
    ASSERT_EQ(hessian.rows(), 6);
    ASSERT_EQ(hessian.cols(), 6);
    EXPECT_LT((hessian - exact).norm(), 1e-12);
}

TEST(MeasuredCurvatureSpectrum, IndexZeroHessianFollowsARotatedPhysicalSpan)
{
    // The physical span is rotated off the coordinate axes and the measured
    // basis is a different orthonormal frame of that span; the assembled
    // Hessian must be the physical block in Cartesian coordinates, with no
    // curvature along the excluded directions.
    Eigen::MatrixXd frame(6, 6);
    for (Eigen::Index i = 0; i < 6; ++i)
        for (Eigen::Index j = 0; j < 6; ++j)
            frame(i, j) = std::sin(0.7 * (i + 1) + 1.3 * (j + 1) * (i + 2));
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(frame);
    const Eigen::MatrixXd q = qr.householderQ();
    const Eigen::MatrixXd physical = q.leftCols(4);
    Eigen::Matrix4d block;
    block << 2.0, 0.3, 0.0, 0.1, 0.3, 1.0, 0.2, 0.0, 0.0, 0.2, 0.5, 0.05, 0.1,
        0.0, 0.05, 0.02;
    const Eigen::MatrixXd exact = physical * block * physical.transpose();
    Eigen::Matrix4d turn = Eigen::Matrix4d::Identity();
    turn.topLeftCorner<2, 2>() << std::cos(0.4), -std::sin(0.4), std::sin(0.4),
        std::cos(0.4);
    const Eigen::MatrixXd basis = physical * turn;
    const Eigen::MatrixXd hessian =
        gpr::optim::measuredIndexZeroHessian(basis, physical, exact * basis);
    ASSERT_EQ(hessian.rows(), 6);
    EXPECT_LT((hessian - exact).norm(), 1e-12);
    EXPECT_LT((hessian * q.rightCols(2)).norm(), 1e-12);
}

TEST(MeasuredCurvatureSpectrum, IndexZeroHessianAdmitsCurvatureWithinResolution)
{
    // An asymmetric action has a resolution of half its antisymmetric part;
    // a lowest curvature within that resolution is not a measured negative,
    // and one beyond it is.
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(3, 3);
    Eigen::Matrix3d action = Eigen::Matrix3d::Zero();
    action.diagonal() << -0.004, 0.5, 1.0;
    action(1, 2) = 0.01;
    action(2, 1) = -0.01;
    const auto spectrum = gpr::optim::analyzeMeasuredCurvature(physical, action);
    ASSERT_TRUE(spectrum.valid);
    ASSERT_GT(spectrum.resolution, 0.004);
    EXPECT_EQ(gpr::optim::measuredIndexZeroHessian(physical, physical, action)
                  .rows(),
              3);
    action(0, 0) = -2.0 * spectrum.resolution;
    EXPECT_EQ(
        gpr::optim::measuredIndexZeroHessian(physical, physical, action).size(),
        0);
}

TEST(MeasuredCurvatureSpectrum, IncompleteExpansionHasNoIndexZeroHessian)
{
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(6, 6).leftCols(4);
    const Eigen::MatrixXd exact = Eigen::VectorXd::LinSpaced(6, 0.1, 0.6)
                                      .asDiagonal()
                                      .toDenseMatrix();
    const Eigen::MatrixXd basis = physical.leftCols(3);
    EXPECT_EQ(gpr::optim::measuredIndexZeroHessian(basis, physical,
                                                   exact * basis)
                  .size(),
              0);
}

TEST(MeasuredCurvatureSpectrum, ResolvedNegativeCurvatureHasNoIndexZeroHessian)
{
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(4, 4);
    Eigen::Matrix4d exact = Eigen::Matrix4d::Zero();
    exact.diagonal() << -0.5, 0.2, 0.4, 1.0;
    EXPECT_EQ(gpr::optim::measuredIndexZeroHessian(physical, physical,
                                                   exact * physical)
                  .size(),
              0);
}

namespace {

// Two Bofill updates, in the order a sequential probe applies the central
// differences. The second update keeps its own secant and drops the first.
Eigen::MatrixXd sequentialBofillPair(const Eigen::MatrixXd& prior,
                                     const Eigen::MatrixXd& displacements,
                                     const Eigen::MatrixXd& changes)
{
    Eigen::MatrixXd matrix = 0.5 * (prior + prior.transpose());
    for (Eigen::Index column = 0; column < displacements.cols(); ++column) {
        const Eigen::VectorXd s = displacements.col(column);
        const Eigen::VectorXd y = changes.col(column);
        const Eigen::VectorXd residual = y - matrix * s;
        const double rs = residual.dot(s);
        const double ss = s.squaredNorm();
        const double rr = residual.squaredNorm();
        if (!(ss > 0.0) || !(rr > 0.0)) continue;
        const double phi = rs * rs / (rr * ss);
        Eigen::MatrixXd update =
            (1.0 - phi) *
            ((residual * s.transpose() + s * residual.transpose()) / ss -
             rs / (ss * ss) * s * s.transpose());
        if (std::abs(rs) > 0.0)
            update += phi * residual * residual.transpose() / rs;
        if (update.allFinite()) matrix += 0.5 * (update + update.transpose());
    }
    return matrix;
}

}  // namespace

TEST(MeasuredCurvatureSpectrum, CartesianSecantsMatchBothDirections)
{
    Eigen::Matrix<double, 6, 6> generator;
    generator << 1, 2, 0, -1, 0.5, 0, 0, -3, 1, 0, 0, 2, 4, 0, 0.5, -2, 0, 1,
        0, 1, 0, 2, -1, 0, 0, 0, 3, 0, -0.25, 1, 1, 0, 0, 0, 2, 0.5;
    const Eigen::MatrixXd hessian = generator + generator.transpose();
    Eigen::MatrixXd displacements(6, 2);
    displacements.col(0) << 0.2, -0.1, 0.05, 0.0, 0.3, -0.2;
    displacements.col(1) << -0.1, 0.4, 0.2, -0.3, 0.0, 0.1;
    const Eigen::MatrixXd changes = hessian * displacements;
    Eigen::MatrixXd prior = Eigen::MatrixXd::Identity(6, 6);
    prior.diagonal() << 4, -1, 2, 0.5, 3, -2;
    prior(0, 5) = prior(5, 0) = 0.3;

    const Eigen::MatrixXd sequential =
        sequentialBofillPair(prior, displacements, changes);
    EXPECT_GT((sequential * displacements.col(0) - changes.col(0)).norm(), 0.5);
    EXPECT_LT((sequential * displacements.col(1) - changes.col(1)).norm(),
              1e-12);

    const Eigen::VectorXd no_position;
    const Eigen::MatrixXd completed = gpr::optim::completeCartesianSecants(
        prior, displacements, changes, 0.0, no_position, 1.0);
    ASSERT_EQ(completed.rows(), 6);
    EXPECT_LT((completed * displacements.col(0) - changes.col(0)).norm(),
              1e-10);
    EXPECT_LT((completed * displacements.col(1) - changes.col(1)).norm(),
              1e-10);
    EXPECT_LT((completed - completed.transpose()).norm(), 1e-12);

    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> factorization(displacements);
    ASSERT_EQ(factorization.rank(), 2);
    const Eigen::MatrixXd basis =
        factorization.householderQ() * Eigen::MatrixXd::Identity(6, 2);
    const Eigen::MatrixXd complement =
        Eigen::MatrixXd::Identity(6, 6) - basis * basis.transpose();
    EXPECT_GT((complement * (sequential - prior) * complement).norm(), 1.0);
    EXPECT_LT((complement * (completed - prior) * complement).norm(), 1e-10);
    const Eigen::MatrixXd full =
        factorization.householderQ() * Eigen::MatrixXd::Identity(6, 6);
    for (Eigen::Index k = 2; k < 6; ++k) {
        const Eigen::VectorXd direction = full.col(k);
        EXPECT_NEAR(direction.dot(completed * direction),
                    direction.dot(prior * direction), 1e-10);
    }

    EXPECT_EQ(gpr::optim::completeCartesianSecants(prior, Eigen::MatrixXd(6, 0),
                                                   Eigen::MatrixXd(6, 0), 0.0,
                                                   no_position, 1.0)
                  .size(),
              0);
    Eigen::MatrixXd nonfinite = displacements;
    nonfinite(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr::optim::completeCartesianSecants(prior, nonfinite, changes,
                                                   0.0, no_position, 1.0)
                  .size(),
              0);
}

TEST(MeasuredCurvatureSpectrum, SecantRankThresholdMatchesTheNoise)
{
    const double unit = gpr::optim::measuredSecantUnitRoundoff();
    const double gamma6 = (6.0 * unit) / (1.0 - 6.0 * unit);
    EXPECT_DOUBLE_EQ(gpr::optim::householderColumnPivotFloor(6, 1), gamma6);
    const double gamma12 = (12.0 * unit) / (1.0 - 12.0 * unit);
    EXPECT_DOUBLE_EQ(gpr::optim::householderColumnPivotFloor(6, 2), gamma12);
    EXPECT_DOUBLE_EQ(
        gpr::optim::householderColumnPivotFloor(100000000, 100000000), 1.0);

    Eigen::MatrixXd displacements(2, 1);
    displacements << 3.0, 0.0;
    Eigen::MatrixXd changes(2, 1);
    changes << 4.0, 0.0;
    Eigen::VectorXd position(2);
    position << 0.0, 5.0;
    const double gradient_error = 1.0e-6;
    const double rho = 2.0 * gradient_error / 4.0 + 2.0 * unit * 5.0 / 3.0;
    EXPECT_DOUBLE_EQ(gpr::optim::measuredSecantNoiseRatio(
                         gradient_error, position, displacements, changes),
                     rho);
    const double floor = gpr::optim::householderColumnPivotFloor(2, 1);
    EXPECT_DOUBLE_EQ(gpr::optim::measuredSecantRankThreshold(
                         gradient_error, 1.0, position, displacements, changes),
                     std::max(floor, rho));
    EXPECT_DOUBLE_EQ(gpr::optim::measuredSecantRankThreshold(
                         gradient_error, 0.5, position, displacements, changes),
                     std::max(floor, rho / 0.5));
    EXPECT_DOUBLE_EQ(gpr::optim::measuredSecantRankThreshold(
                         gradient_error, 0.0, position, displacements, changes),
                     gpr::optim::measuredSecantRankThreshold(
                         gradient_error, 1.0, position, displacements, changes));
}

TEST(MeasuredCurvatureSpectrum, NearDependentSecantFollowsTheNoise)
{
    Eigen::Matrix<double, 6, 6> generator;
    generator << 1, 2, 0, -1, 0.5, 0, 0, -3, 1, 0, 0, 2, 4, 0, 0.5, -2, 0, 1,
        0, 1, 0, 2, -1, 0, 0, 0, 3, 0, -0.25, 1, 1, 0, 0, 0, 2, 0.5;
    const Eigen::MatrixXd hessian = generator + generator.transpose();
    Eigen::MatrixXd displacements(6, 2);
    displacements.col(0) << 0.2, -0.1, 0.05, 0.0, 0.3, -0.2;
    Eigen::VectorXd independent(6);
    independent << -0.1, 0.4, 0.2, -0.3, 0.0, 0.1;
    // One part in 1e10 of an independent direction. The ratio is above
    // unit roundoff, so a roundoff error model keeps the column, and
    // below 1e-8, so a gradient error that large drops it.
    constexpr double dependence = 1.0e-10;
    displacements.col(1) = displacements.col(0) + dependence * independent;
    const Eigen::MatrixXd changes = hessian * displacements;
    Eigen::MatrixXd prior = Eigen::MatrixXd::Identity(6, 6);
    const Eigen::VectorXd no_position;

    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> roundoff(displacements);
    roundoff.setThreshold(gpr::optim::measuredSecantRankThreshold(
        0.0, 1.0, no_position, displacements, changes));
    EXPECT_EQ(roundoff.rank(), 2);

    const double change_norm = changes.col(0).norm() < changes.col(1).norm()
                                   ? changes.col(0).norm()
                                   : changes.col(1).norm();
    constexpr double drop_ratio = 1.0e-8;
    const double gradient_error = 0.5 * drop_ratio * change_norm;
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> dropped(displacements);
    dropped.setThreshold(gpr::optim::measuredSecantRankThreshold(
        gradient_error, 1.0, no_position, displacements, changes));
    EXPECT_EQ(dropped.rank(), 1);

    const Eigen::MatrixXd kept = gpr::optim::completeCartesianSecants(
        prior, displacements, changes, gradient_error, no_position, 1.0);
    ASSERT_EQ(kept.rows(), 6);
    const double kept_residual =
        (kept * displacements.col(0) - changes.col(0)).norm();
    EXPECT_LE(kept_residual, drop_ratio * changes.col(0).norm());
    const double missed = (changes.col(1) - changes.col(0)).norm();
    const double dropped_residual =
        (kept * displacements.col(1) - changes.col(1)).norm();
    EXPECT_GT(dropped_residual, kept_residual);
    // H s1 - y1 = (H s0 - y0) + H (s1 - s0) - (y1 - y0), so the residual
    // stays within the matched-column error plus the action on the step
    // that was dropped.
    const Eigen::VectorXd step =
        displacements.col(1) - displacements.col(0);
    const double gap = std::abs(dropped_residual - missed);
    EXPECT_LE(gap, kept_residual + kept.norm() * step.norm());
}

TEST(MeasuredCurvatureSpectrum, SymmetricProbeKeepsTheForcePrecision)
{
    const double unit = gpr::optim::measuredSecantUnitRoundoff();
    Eigen::MatrixXd rows(2, 3);
    rows << 3.0, 4.0, 0.0, 0.0, 6.0, 8.0;
    // Row norms 5 and 10: the larger bounds the rounding of both.
    EXPECT_DOUBLE_EQ(gpr::optim::measuredSecantGradientError(0.0, 0.01, rows),
                     10.0 * unit);
    EXPECT_DOUBLE_EQ(gpr::optim::measuredSecantGradientError(1.0e-3, 0.01, rows),
                     1.0e-5);
    Eigen::MatrixXd nonfinite = rows;
    nonfinite(1, 2) = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(
        gpr::optim::measuredSecantGradientError(0.0, 0.01, nonfinite)));

    Eigen::Matrix<double, 6, 6> generator;
    generator << 1, 2, 0, -1, 0.5, 0, 0, -3, 1, 0, 0, 2, 4, 0, 0.5, -2, 0, 1,
        0, 1, 0, 2, -1, 0, 0, 0, 3, 0, -0.25, 1, 1, 0, 0, 0, 2, 0.5;
    const Eigen::MatrixXd hessian = generator + generator.transpose();
    Eigen::MatrixXd displacements(6, 2);
    displacements.col(0) << 0.2, -0.1, 0.05, 0.0, 0.3, -0.2;
    Eigen::VectorXd independent(6);
    independent << -0.1, 0.4, 0.2, -0.3, 0.0, 0.1;
    // One part in 1e12 of an independent direction. The pivot ratio, near
    // 1e-12, is above the Householder floor of about 12 u.
    displacements.col(1) = displacements.col(0) + 1.0e-12 * independent;
    const Eigen::MatrixXd changes = hessian * displacements;
    // Each secant is the difference of two gradients on a background of
    // norm 1e6. Their rounding is a relative secant error of about
    // 2 u 1e6 / ||y||, near 1e-10, above that pivot ratio.
    Eigen::VectorXd background = Eigen::VectorXd::Zero(6);
    background(2) = 1.0e6;
    Eigen::MatrixXd gradients(4, 6);
    for (Eigen::Index pair = 0; pair < 2; ++pair) {
        gradients.row(2 * pair) =
            (background + 0.5 * changes.col(pair)).transpose();
        gradients.row(2 * pair + 1) =
            (background - 0.5 * changes.col(pair)).transpose();
    }
    const double floored =
        gpr::optim::measuredSecantGradientError(0.0, 0.01, gradients);
    EXPECT_GT(floored, 0.0);
    const Eigen::VectorXd no_position;

    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> unfloored(displacements);
    unfloored.setThreshold(gpr::optim::measuredSecantRankThreshold(
        0.0, 1.0, no_position, displacements, changes));
    EXPECT_EQ(unfloored.rank(), 2);
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> kept(displacements);
    kept.setThreshold(gpr::optim::measuredSecantRankThreshold(
        floored, 1.0, no_position, displacements, changes));
    EXPECT_EQ(kept.rank(), 1);
}
