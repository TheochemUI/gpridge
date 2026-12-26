// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../../gpr/auxiliary/ForceNorm.h"
#include "../../../gpr/auxiliary/MinImage.h"
#include "../../../gpr/neb/ClimbingBarrier.h"
#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/NEBPath.h"
#include "../../../gpr/potentials/AnalyticalPotentials.h"

namespace {

TEST(NEBPathTest, ExplicitForceNormDistinguishesAccumulatedAtomicForces)
{
    const Eigen::VectorXd initial = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd endpoint = initial;
    endpoint(0) = 2.0;
    gpr::neb::NEBPath path(initial, endpoint, 1);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).gradient = Eigen::VectorXd::Zero(6);
        path.image(i).energy = i == 1 ? 1.0 : 0.0;
    }
    path.image(1).gradient << 0.03, 0.04, 0.0, -0.03, -0.04, 0.0;
    path.enableClimbingImage();
    path.computeNEBForces();
    EXPECT_NEAR(path.saddleForce(1), 0.05, 1e-15);
    path.setConvergenceForceNorm(ConvergenceNormType::L2_NORM);
    EXPECT_NEAR(path.saddleForce(1), std::sqrt(2.0) * 0.05, 1e-15);
    EXPECT_GT(path.saddleForce(1), 0.06);
    EXPECT_NEAR(path.nebForceMagnitude(1), path.saddleForce(1), 1e-15);
    auto copied = path;
    EXPECT_DOUBLE_EQ(copied.saddleForce(1), path.saddleForce(1));
    path.setConvergenceForceNorm(ConvergenceNormType::LINF_NORM);
    EXPECT_DOUBLE_EQ(path.saddleForce(1), 0.04);
    path.setConvergenceForceNorm(std::nullopt);
    EXPECT_NEAR(path.saddleForce(1), 0.05, 1e-15);
}

TEST(NEBPathTest, SaddleConvergenceUsesAtomicVectors)
{
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(6);
    gradient << 0.04, 0.04, 0.0, 0.01, 0.0, 0.0;
    const double expected = std::sqrt(2.0) * 0.04;
    EXPECT_NEAR(gpr::neb::saddleForceMagnitude(gradient), expected, 1e-15);
    gradient.head<3>() << expected, 0.0, 0.0;
    EXPECT_NEAR(gpr::neb::saddleForceMagnitude(gradient), expected, 1e-15);
}

TEST(NEBPathTest, ClimbingReflectionCannotCertifyPhysicalForce)
{
    Eigen::VectorXd tangent = Eigen::VectorXd::Zero(6);
    const double angle = std::acos(-1.0) / 8.0;
    tangent(0) = std::cos(angle);
    tangent(3) = std::sin(angle);
    const Eigen::VectorXd initial = Eigen::VectorXd::Zero(6);
    gpr::neb::NEBPath path(initial, 2.0 * tangent, 1);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = i == 1 ? 1.0 : 0.0;
        path.image(i).gradient = Eigen::VectorXd::Zero(6);
        path.image(i).evaluated = true;
    }
    path.image(1).gradient(0) = 0.06;
    path.enableClimbingImage();
    path.computeNEBForces();
    EXPECT_LT(gpr::neb::saddleForceMagnitude(path.nebForce(1)), 0.0514221);
    EXPECT_NEAR(path.saddleForce(1), 0.06, 1e-15);
}

TEST(NEBPathTest, SaddleForceSupportsToySurfacesAndRejectsInvalidGradients)
{
    Eigen::VectorXd gradient(2);
    gradient << 0.03, 0.04;
    EXPECT_NEAR(gpr::neb::saddleForceMagnitude(gradient), 0.05, 1e-15);
    gradient(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr::neb::saddleForceMagnitude(gradient),
              std::numeric_limits<double>::infinity());
    EXPECT_EQ(gpr::neb::saddleForceMagnitude(Eigen::VectorXd()),
              std::numeric_limits<double>::infinity());
}

TEST(NEBPathTest, StoppingNormPreservesFiniteForcesAcrossExponents)
{
    using Norm = ConvergenceNormType;
    for (const double scale: {0x1p-600, 0x1p600}) {
        SCOPED_TRACE(scale);
        Eigen::VectorXd force(6);
        force << 3, 4, 0, 0, -12, 0;
        force *= scale;
        EXPECT_DOUBLE_EQ(gpr::neb::saddleForceMagnitude(force), 12 * scale);
        EXPECT_DOUBLE_EQ(gpr::forceNorm(force, Norm::L2_NORM), 13 * scale);
        EXPECT_DOUBLE_EQ(gpr::forceDualNorm(force, Norm::L2_NORM), 13 * scale);
        EXPECT_DOUBLE_EQ(gpr::forceDualNorm(force, Norm::MAX_FORCE_ON_ATOM),
                         17 * scale);
        EXPECT_DOUBLE_EQ(gpr::forceNorm(force, Norm::LINF_NORM), 12 * scale);
        EXPECT_DOUBLE_EQ(gpr::forceDualNorm(force, Norm::LINF_NORM),
                         19 * scale);
        Eigen::MatrixXd rows = Eigen::MatrixXd::Ones(2, 6);
        rows.row(1) = force.transpose();
        EXPECT_DOUBLE_EQ(gpr::forceNorm(rows.row(1), Norm::MAX_FORCE_ON_ATOM),
                         12 * scale);
        EXPECT_DOUBLE_EQ(
            gpr::forceDualNorm(-rows.row(1), Norm::MAX_FORCE_ON_ATOM),
            17 * scale);
        EXPECT_DOUBLE_EQ(gpr::forceNorm(-rows.row(1), Norm::L2_NORM),
                         13 * scale);
    }
}

TEST(NEBPathTest, AtomicNormIncludesTheLastPartialBatch)
{
    using Norm = ConvergenceNormType;
    Eigen::VectorXd force = Eigen::VectorXd::Zero(3 * 129);
    force.head<3>() << 3, -4, 0;
    force.tail<3>() << 0, 5, 12;
    EXPECT_DOUBLE_EQ(gpr::forceNorm(force, Norm::MAX_FORCE_ON_ATOM), 13);
    EXPECT_DOUBLE_EQ(gpr::forceDualNorm(force, Norm::MAX_FORCE_ON_ATOM), 18);
    force(3) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isinf(gpr::forceNorm(force, Norm::MAX_FORCE_ON_ATOM)));
    EXPECT_TRUE(std::isinf(gpr::forceDualNorm(force, Norm::MAX_FORCE_ON_ATOM)));
    force.setZero(5);
    EXPECT_TRUE(std::isinf(gpr::forceNorm(force, Norm::MAX_FORCE_ON_ATOM)));
    EXPECT_TRUE(std::isinf(gpr::forceDualNorm(force, Norm::MAX_FORCE_ON_ATOM)));
}

TEST(NEBPathTest, LinearInterpolation)
{
    Eigen::VectorXd initial(2), final_state(2);
    initial << 0.0, 0.0;
    final_state << 1.0, 1.0;

    gpr::neb::NEBPath path(initial, final_state, 3);
    ASSERT_EQ(path.numImages(), 5);
    ASSERT_EQ(path.numIntermediate(), 3);

    // Endpoints
    EXPECT_NEAR(path.image(0).positions(0), 0.0, 1e-15);
    EXPECT_NEAR(path.image(4).positions(0), 1.0, 1e-15);
    EXPECT_TRUE(path.image(0).is_endpoint);
    EXPECT_TRUE(path.image(4).is_endpoint);

    // Intermediate images linearly interpolated
    EXPECT_NEAR(path.image(2).positions(0), 0.5, 1e-15);
    EXPECT_NEAR(path.image(2).positions(1), 0.5, 1e-15);
}

TEST(NEBPathTest, IntermediatePositionsMatrix)
{
    Eigen::VectorXd init(4), fin(4);
    init << 0, 0, 0, 0;
    fin << 1, 1, 1, 1;

    gpr::neb::NEBPath path(init, fin, 2);
    auto R = path.intermediatePositions();
    ASSERT_EQ(R.rows(), 2);
    ASSERT_EQ(R.cols(), 4);
}

TEST(NEBPathTest, ExplicitImageMatrixConstructorMarksEndpoints)
{
    gpr::EigenMatrix image_positions(3, 2);
    image_positions << 0.0, 0.0, 0.5, 0.25, 1.0, 1.0;

    gpr::neb::NEBPath path(image_positions, 0.2);

    ASSERT_EQ(path.numImages(), 3);
    EXPECT_TRUE(path.image(0).is_endpoint);
    EXPECT_FALSE(path.image(1).is_endpoint);
    EXPECT_TRUE(path.image(2).is_endpoint);
    EXPECT_NEAR(path.image(1).positions(0), 0.5, 1e-15);
    EXPECT_NEAR(path.image(1).positions(1), 0.25, 1e-15);
    EXPECT_EQ(path.image(1).gradient.size(), 2);
}

TEST(NEBPathTest, ExplicitImageMatrixConstructorRejectsInvalidShape)
{
    gpr::EigenMatrix one_row(1, 2);
    one_row << 0.0, 0.0;
    EXPECT_THROW(
        {
            gpr::neb::NEBPath path(one_row);
            (void)path;
        },
        std::invalid_argument);

    gpr::EigenMatrix zero_cols(2, 0);
    EXPECT_THROW(
        {
            gpr::neb::NEBPath path(zero_cols);
            (void)path;
        },
        std::invalid_argument);
}

TEST(NEBPathTest, NEBForcesCompute)
{
    // 1D path on a quadratic potential E = x^2
    // 5 images: x = -1, -0.5, 0, 0.5, 1
    Eigen::VectorXd init(1), fin(1);
    init << -1.0;
    fin << 1.0;

    gpr::neb::NEBPath path(init, fin, 3, 1.0);

    // Set energies and gradients for E = x^2
    for (int i = 0; i < path.numImages(); ++i) {
        double x = path.image(i).positions(0);
        path.image(i).energy = x * x;
        path.image(i).gradient.resize(1);
        path.image(i).gradient(0) = 2.0 * x;  // dE/dx
    }

    path.computeNEBForces();

    // At the middle image (x=0), the true force is zero and spring forces
    // should be balanced (equal distances).
    EXPECT_TRUE(std::isfinite(path.nebForce(2)(0)));
}

TEST(NEBPathTest, HighestEnergyImage)
{
    Eigen::VectorXd init(1), fin(1);
    init << 0.0;
    fin << 2.0;

    gpr::neb::NEBPath path(init, fin, 3, 1.0);

    // Set energies: quadratic barrier at x=1
    for (int i = 0; i < path.numImages(); ++i) {
        double x = path.image(i).positions(0);
        path.image(i).energy = -(x - 1.0) * (x - 1.0) + 1.0;
    }

    int hi = path.highestEnergyImageIndex();
    // Image at x=1 (index 2) should have highest energy
    EXPECT_EQ(hi, 2);
}

TEST(NEBPathTest, HighestEnergyImageReturnsSentinelWithoutInteriorImages)
{
    Eigen::VectorXd init(1), fin(1);
    init << 0.0;
    fin << 1.0;

    gpr::neb::NEBPath path(init, fin, 0, 0.1);

    EXPECT_EQ(path.numIntermediate(), 0);
    EXPECT_EQ(path.highestEnergyImageIndex(), -1);
}

TEST(NEBPathTest, ClimbingImage)
{
    Eigen::VectorXd init(1), fin(1);
    init << 0.0;
    fin << 2.0;

    gpr::neb::NEBPath path(init, fin, 3, 1.0);

    for (int i = 0; i < path.numImages(); ++i) {
        double x = path.image(i).positions(0);
        path.image(i).energy = -(x - 1.0) * (x - 1.0) + 1.0;
        path.image(i).gradient.resize(1);
        path.image(i).gradient(0) = -2.0 * (x - 1.0);
    }

    path.enableClimbingImage();
    EXPECT_TRUE(path.image(2).is_climbing);

    path.computeNEBForces();
    // Climbing image force should be finite
    EXPECT_TRUE(std::isfinite(path.nebForce(2)(0)));
}

TEST(NEBPathTest, MonotonicBandKeepsTheSpringWhenClimbingIsEnabled)
{
    // Positions 0, 1, 3, 6 and energies 0, 0.5, 1, 2. The highest interior
    // image sits below the product, so it is not a barrier. Climbing would
    // drop its spring; with a zero gradient the force would be 0 instead of
    // k*(d+ - d-) = 2*(3 - 2).
    gpr::EigenMatrix image_positions(4, 1);
    image_positions << 0.0, 1.0, 3.0, 6.0;
    gpr::neb::NEBPath path(image_positions, 2.0);
    path.setSpringBounds(2.0, 0.2);
    path.setEnergyWeightedSprings(false);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).gradient = Eigen::VectorXd::Zero(1);
        path.image(i).evaluated = true;
    }
    path.image(0).energy = 0.0;
    path.image(1).energy = 0.5;
    path.image(2).energy = 1.0;
    path.image(3).energy = 2.0;

    path.enableClimbingImage();
    EXPECT_FALSE(path.image(1).is_climbing);
    EXPECT_FALSE(path.image(2).is_climbing);
    path.computeNEBForces();
    EXPECT_NEAR(path.nebForce(2)(0), 2.0, 1.0e-15);

    // Tying the higher endpoint is not strictly above it.
    path.image(2).energy = 2.0;
    path.enableClimbingImage();
    EXPECT_FALSE(path.image(1).is_climbing);
    EXPECT_FALSE(path.image(2).is_climbing);
    path.computeNEBForces();
    EXPECT_NEAR(path.nebForce(2)(0), 2.0, 1.0e-15);

    // A barrier strictly above both endpoints still drops that image's spring.
    path.image(0).energy = 0.0;
    path.image(1).energy = 5.0;
    path.image(2).energy = 1.0;
    path.image(3).energy = 0.0;
    path.enableClimbingImage();
    EXPECT_TRUE(path.image(1).is_climbing);
    EXPECT_FALSE(path.image(2).is_climbing);
    path.computeNEBForces();
    EXPECT_NEAR(path.nebForce(1)(0), 0.0, 1.0e-15);
    EXPECT_NEAR(path.nebForce(2)(0), 2.0, 1.0e-15);
}

TEST(NEBPathTest, MonotonicBandKeepsTheSpringWhenOieRefreshMarksTheClimb)
{
    // GP-OIE, the default mode, refreshes the marker in
    // refreshOieClimbingImageMarker before the ungated loop. The same
    // band as above: the highest interior image is not a barrier, so the
    // refresh must not drop its spring. With a zero gradient that force
    // is k*(d+ - d-) = 2*(3 - 2).
    gpr::EigenMatrix image_positions(4, 1);
    image_positions << 0.0, 1.0, 3.0, 6.0;
    gpr::neb::NEBPath path(image_positions, 2.0);
    path.setSpringBounds(2.0, 0.2);
    path.setEnergyWeightedSprings(false);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).gradient = Eigen::VectorXd::Zero(1);
        path.image(i).evaluated = true;
    }
    path.image(0).energy = 0.0;
    path.image(1).energy = 0.5;
    path.image(2).energy = 1.0;
    path.image(3).energy = 2.0;

    gpr::neb::detail::refreshOieClimbingImageMarker(/*ci_active=*/true, path);
    EXPECT_FALSE(path.image(1).is_climbing);
    EXPECT_FALSE(path.image(2).is_climbing);
    path.computeNEBForces();
    EXPECT_NEAR(path.nebForce(2)(0), 2.0, 1.0e-15);

    // The variance overload is the activation refresh. It must not mark
    // this band either.
    const std::vector<double> variances(
        static_cast<std::size_t>(path.numImages()), 0.0);
    gpr::neb::detail::refreshOieClimbingImageMarker(
        /*ci_active=*/true, path, variances, /*confidence_width=*/0.0,
        /*variance_ceiling=*/std::numeric_limits<double>::infinity());
    EXPECT_FALSE(path.image(1).is_climbing);
    EXPECT_FALSE(path.image(2).is_climbing);
    path.computeNEBForces();
    EXPECT_NEAR(path.nebForce(2)(0), 2.0, 1.0e-15);

    // Tying the higher endpoint is not strictly above it.
    path.image(2).energy = 2.0;
    gpr::neb::detail::refreshOieClimbingImageMarker(/*ci_active=*/true, path);
    EXPECT_FALSE(path.image(1).is_climbing);
    EXPECT_FALSE(path.image(2).is_climbing);
    path.computeNEBForces();
    EXPECT_NEAR(path.nebForce(2)(0), 2.0, 1.0e-15);

    // A barrier strictly above both endpoints still drops that image's spring.
    path.image(0).energy = 0.0;
    path.image(1).energy = 5.0;
    path.image(2).energy = 1.0;
    path.image(3).energy = 0.0;
    gpr::neb::detail::refreshOieClimbingImageMarker(/*ci_active=*/true, path);
    EXPECT_TRUE(path.image(1).is_climbing);
    EXPECT_FALSE(path.image(2).is_climbing);
    path.computeNEBForces();
    EXPECT_NEAR(path.nebForce(1)(0), 0.0, 1.0e-15);
    EXPECT_NEAR(path.nebForce(2)(0), 2.0, 1.0e-15);
}

TEST(NEBPathTest, NoInteriorBarrierNeedsFiniteEndpointsAndAFiniteMaximum)
{
    // A climbing-only stop with no climber reads the whole-band force only
    // when the band is known to have no barrier.
    gpr::EigenMatrix image_positions(4, 1);
    image_positions << 0.0, 1.0, 2.0, 3.0;
    gpr::neb::NEBPath path(image_positions, 1.0);
    const auto set = [&](double e0, double e1, double e2, double e3) {
        path.image(0).energy = e0;
        path.image(1).energy = e1;
        path.image(2).energy = e2;
        path.image(3).energy = e3;
    };
    using gpr::neb::detail::bandHasNoInteriorBarrier;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    set(0.0, 0.5, 1.0, 2.0);
    EXPECT_TRUE(bandHasNoInteriorBarrier(path));
    set(2.0, 1.0, 0.5, 0.0);
    EXPECT_TRUE(bandHasNoInteriorBarrier(path));
    set(0.0, 2.0, 1.0, 2.0);
    EXPECT_TRUE(bandHasNoInteriorBarrier(path)) << "a tie is not a barrier";
    set(1.0, 0.5, 0.7, 1.0);
    EXPECT_TRUE(bandHasNoInteriorBarrier(path));

    set(0.0, 5.0, 1.0, 0.0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path));
    set(1.0, 1.5, 0.7, 1.0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path));

    set(nan, 0.5, 1.0, 2.0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path));
    set(0.0, 0.5, 1.0, inf);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path));
    // -inf is not a finite endpoint. The highest interior energy, 1, is
    // not above the finite endpoint, 2, but the barrier stays unknown.
    set(-inf, 0.5, 1.0, 2.0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path))
        << "a -inf endpoint leaves the barrier unknown";
    set(0.0, nan, nan, 2.0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path));
    set(0.0, nan, 1.0, 2.0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path))
        << "one non-finite interior leaves the barrier unknown";
    set(0.0, 0.5, inf, 2.0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path));
    set(0.0, 0.5, -inf, 2.0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path));
    set(0.0, 5.0, nan, 0.0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path));

    gpr::EigenMatrix two_positions(2, 1);
    two_positions << 0.0, 1.0;
    gpr::neb::NEBPath two(two_positions, 1.0);
    two.image(0).energy = 0.0;
    two.image(1).energy = 1.0;
    EXPECT_FALSE(bandHasNoInteriorBarrier(two));
}

TEST(NEBPathTest, LinearRampWithNonStationaryEndpointKeepsSpring)
{
    // A genuine monotonic ramp V(x) = x has equal slope at the endpoint and
    // at image 2; it has no interior barrier and keeps the spring.
    gpr::EigenMatrix image_positions(4, 1);
    image_positions << 0.0, 1.0, 2.0, 3.0;
    gpr::neb::NEBPath path(image_positions, 2.0);
    path.setEnergyWeightedSprings(false);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = static_cast<double>(i);
        path.image(i).gradient = Eigen::VectorXd::Constant(1, 1.0);
        path.image(i).evaluated = true;
    }

    EXPECT_TRUE(gpr::neb::detail::bandHasNoInteriorBarrier(path));
    path.enableClimbingImage();
    EXPECT_FALSE(path.image(1).is_climbing);
    EXPECT_FALSE(path.image(2).is_climbing);
}

/// One-dimensional band at x = 0, 1, 2, ... with an energy and a slope at
/// every image.
gpr::neb::NEBPath bandWithSlopes(const std::vector<double>& energies,
                                 const std::vector<double>& slopes)
{
    const int n = static_cast<int>(energies.size());
    gpr::EigenMatrix image_positions(n, 1);
    for (int i = 0; i < n; ++i)
        image_positions(i, 0) = i;
    gpr::neb::NEBPath path(image_positions, 2.0);
    path.setEnergyWeightedSprings(false);
    for (int i = 0; i < n; ++i) {
        const auto k = static_cast<std::size_t>(i);
        path.image(i).energy = energies[k];
        path.image(i).gradient = Eigen::VectorXd::Constant(1, slopes[k]);
        path.image(i).evaluated = true;
    }
    return path;
}

/// The image that enableClimbingImage marks, or -1.
int climberOf(gpr::neb::NEBPath path)
{
    path.enableClimbingImage();
    return gpr::neb::detail::activeClimbingMarkerIndex(path);
}

/// Energy and slope of a surface in one dimension.
using Surface = std::function<std::pair<double, double>(double)>;

/// V(x) = tanh(x): a slope that ends on a plateau.
std::pair<double, double> plateau(double x)
{
    const double value = std::tanh(x);
    return {value, 1.0 - value * value};
}

/// V(x) = (1 - cos(pi x)) / 2 + 1.5 x: minima and barriers in turn, each pair
/// higher than the one before.
std::pair<double, double> staircase(double x)
{
    return {0.5 * (1.0 - std::cos(M_PI * x)) + 1.5 * x,
            0.5 * M_PI * std::sin(M_PI * x) + 1.5};
}

/// V(x) = 1 + 0.02 x + 0.2 x^2 - 0.2 x^4: the top of a barrier with a minimum
/// at -0.050. The maximum at 0.731 is higher than the one at -0.681.
std::pair<double, double> crown(double x)
{
    return {1.0 + x * (0.02 + x * (0.2 - 0.2 * x * x)),
            0.02 + x * (0.4 - 0.8 * x * x)};
}

/// A rise of the energy between two places. It is gone at the second one.
struct Hump {
    double from;
    double to;
    double height;
};

/// A slope that ends at an energy of 1, level from its foot on, with humps on
/// top of it.
Surface terrace(double foot, const std::vector<Hump>& humps)
{
    return [foot, humps](double x) {
        double energy = std::min(x / foot, 1.0);
        double slope = x < foot ? 1.0 / foot : 0.0;
        for (const Hump& hump: humps) {
            if (x <= hump.from || x >= hump.to) continue;
            const double width = hump.to - hump.from;
            const double phase = M_PI * (x - hump.from) / width;
            energy += hump.height * std::sin(phase) * std::sin(phase);
            slope += hump.height * M_PI / width * std::sin(2.0 * phase);
        }
        return std::pair{energy, slope};
    };
}

/// A band on a surface, measured at every image.
gpr::neb::NEBPath bandOn(const std::vector<double>& places,
                         const Surface& surface)
{
    const int n = static_cast<int>(places.size());
    gpr::EigenMatrix image_positions(n, 1);
    for (int i = 0; i < n; ++i)
        image_positions(i, 0) = places[static_cast<std::size_t>(i)];
    gpr::neb::NEBPath path(image_positions, 2.0);
    path.setEnergyWeightedSprings(false);
    for (int i = 0; i < n; ++i) {
        const auto [energy, slope] =
            surface(places[static_cast<std::size_t>(i)]);
        path.image(i).energy = energy;
        path.image(i).gradient = Eigen::VectorXd::Constant(1, slope);
        path.image(i).evaluated = true;
    }
    return path;
}

struct BracketRun {
    gpr::neb::detail::BarrierBracket bracket;
    std::vector<double> places;  ///< Every place that was asked for.
};

/// Looks for the barrier beside the higher endpoint. The surface answers the
/// first accepted requests and refuses the rest.
BracketRun bracketOn(gpr::neb::NEBPath& path, const Surface& surface,
                     int accepted = std::numeric_limits<int>::max())
{
    BracketRun run;
    run.bracket = gpr::neb::detail::bracketBarrier(
        path, [&](int, gpr::neb::Image& point) {
            const double place = point.positions(0);
            run.places.push_back(place);
            if (static_cast<int>(run.places.size()) > accepted) return false;
            const auto [energy, slope] = surface(place);
            point.energy = energy;
            point.gradient = Eigen::VectorXd::Constant(1, slope);
            return true;
        });
    return run;
}

TEST(NEBPathTest, BarrierBesideAHigherEndpointAtRestIsHidden)
{
    using gpr::neb::detail::bandHasNoInteriorBarrier;
    using gpr::neb::detail::hiddenBarrierEndpoint;
    // Endothermic with the barrier between image 2 and the product, and the
    // same band read from the other side. No image lies above both endpoints,
    // so none climbs.
    const auto late =
        bandWithSlopes({0.0, 0.5, 1.0, 2.0}, {0.0, 0.5, 1.0, 0.0});
    EXPECT_EQ(hiddenBarrierEndpoint(late), 3);
    EXPECT_FALSE(bandHasNoInteriorBarrier(late));
    EXPECT_EQ(climberOf(late), -1);
    const auto early =
        bandWithSlopes({2.0, 1.0, 0.5, 0.0}, {0.0, -1.0, -0.5, 0.0});
    EXPECT_EQ(hiddenBarrierEndpoint(early), 0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(early));
    EXPECT_EQ(climberOf(early), -1);

    // Another image may be the highest, and the energy may fall from the last
    // image into an intermediate minimum.
    EXPECT_EQ(hiddenBarrierEndpoint(
                  bandWithSlopes({0.0, 1.0, 0.5, 2.0}, {0.0, 0.0, 1.0, 0.0})),
              3);
    EXPECT_EQ(hiddenBarrierEndpoint(
                  bandWithSlopes({0.0, 0.5, 1.0, 2.0}, {0.0, 0.5, -1.0, 0.0})),
              3);

    // Of two endpoints with one energy, the endpoint beside the higher image.
    EXPECT_EQ(hiddenBarrierEndpoint(
                  bandWithSlopes({1.0, 0.5, 0.7, 1.0}, {0.0, 0.0, 0.0, 0.0})),
              3);
    EXPECT_EQ(hiddenBarrierEndpoint(
                  bandWithSlopes({1.0, 0.7, 0.5, 1.0}, {0.0, 0.0, 0.0, 0.0})),
              0);

    // An image above both endpoints shows the barrier and climbs.
    const auto shown =
        bandWithSlopes({0.0, 0.5, 2.5, 2.0}, {0.0, 0.5, 0.0, 0.0});
    EXPECT_EQ(hiddenBarrierEndpoint(shown), -1);
    EXPECT_FALSE(bandHasNoInteriorBarrier(shown));
    EXPECT_EQ(climberOf(shown), 2);
}

TEST(NEBPathTest, EndpointAtRestFollowsTheForceToleranceOfTheSearch)
{
    // V(x) = tanh(x) rises to a plateau and has no minimum at x = 2. The
    // force there is 0.0707, so a search to 0.05 sees an endpoint on a slope,
    // and a search to 0.1 sees one at rest.
    using gpr::neb::detail::bandHasNoInteriorBarrier;
    using gpr::neb::detail::hiddenBarrierEndpoint;
    auto path = bandOn({-2.0, -1.0, 0.0, 1.0, 2.0}, plateau);
    EXPECT_NEAR(path.saddleForce(4), 0.0706508, 1.0e-7);
    EXPECT_DOUBLE_EQ(path.convergenceForceTolerance(),
                     gpr::neb::GPNEBConfig{}.conv_tol);
    EXPECT_EQ(hiddenBarrierEndpoint(path), -1);
    EXPECT_TRUE(bandHasNoInteriorBarrier(path));

    path.setConvergenceForceTolerance(0.1);
    EXPECT_EQ(hiddenBarrierEndpoint(path), 4);
    EXPECT_FALSE(bandHasNoInteriorBarrier(path));

    // Without a measured force it is not known to be at rest.
    path.image(4).evaluated = false;
    EXPECT_EQ(hiddenBarrierEndpoint(path), -1);
}

TEST(NEBPathTest, EndpointOfASteepeningRiseIsNotAtRest)
{
    // V(x) = x^2 / 2 between 0.4 and 0.6. Every force of the band passes a
    // tolerance of 1, but the slope only grows toward the product: 0.533 at
    // image 2, 0.567 on the way and 0.6 at the end.
    using gpr::neb::detail::bandHasNoInteriorBarrier;
    using gpr::neb::detail::hiddenBarrierEndpoint;
    const Surface bowl = [](double x) { return std::pair{0.5 * x * x, x}; };
    const std::vector<double> places{0.4, 1.4 / 3.0, 1.6 / 3.0, 0.6};
    auto path = bandOn(places, bowl);
    path.setConvergenceForceTolerance(1.0);
    EXPECT_EQ(hiddenBarrierEndpoint(path), -1);
    EXPECT_TRUE(bandHasNoInteriorBarrier(path));
    EXPECT_TRUE(bracketOn(path, bowl).places.empty());

    auto reversed = bandOn({places.rbegin(), places.rend()}, bowl);
    reversed.setConvergenceForceTolerance(1.0);
    EXPECT_EQ(hiddenBarrierEndpoint(reversed), -1);
    EXPECT_TRUE(bandHasNoInteriorBarrier(reversed));

    // The endpoint counts as one at rest again when the energy flattens
    // toward it, when it does not rise from the image, and as long as the
    // slope at the image is not measured.
    const auto hidden = [&path](double slope, double endpoint_slope) {
        path.image(2).gradient(0) = slope;
        path.image(3).gradient(0) = endpoint_slope;
        return hiddenBarrierEndpoint(path);
    };
    EXPECT_EQ(hidden(0.58, 0.6), 3);
    EXPECT_EQ(hidden(0.533, 0.55), 3);
    EXPECT_EQ(hidden(-0.01, 0.6), 3);
    EXPECT_EQ(hidden(0.533, 0.6), -1);
    path.image(2).evaluated = false;
    EXPECT_EQ(hiddenBarrierEndpoint(path), 3);
}

TEST(NEBPathTest, EnergyFallingIntoTheHigherEndpointIsABarrier)
{
    // The endpoint force, 0.5, is far above the tolerance. The energy falls
    // into the endpoint, so a barrier lies in front of it.
    using gpr::neb::detail::bandHasNoInteriorBarrier;
    using gpr::neb::detail::hiddenBarrierEndpoint;
    const auto product =
        bandWithSlopes({0.0, 0.5, 1.0, 2.0}, {0.0, 0.5, 1.0, -0.5});
    EXPECT_EQ(hiddenBarrierEndpoint(product), 3);
    EXPECT_FALSE(bandHasNoInteriorBarrier(product));
    const auto rising_product =
        bandWithSlopes({0.0, 0.5, 1.0, 2.0}, {0.0, 0.5, 1.0, 0.5});
    EXPECT_EQ(hiddenBarrierEndpoint(rising_product), -1);
    EXPECT_TRUE(bandHasNoInteriorBarrier(rising_product));

    const auto reactant =
        bandWithSlopes({2.0, 1.0, 0.5, 0.0}, {0.5, -1.0, -0.5, 0.0});
    EXPECT_EQ(hiddenBarrierEndpoint(reactant), 0);
    EXPECT_FALSE(bandHasNoInteriorBarrier(reactant));
    const auto rising_reactant =
        bandWithSlopes({2.0, 1.0, 0.5, 0.0}, {-0.5, -1.0, -0.5, 0.0});
    EXPECT_EQ(hiddenBarrierEndpoint(rising_reactant), -1);
    EXPECT_TRUE(bandHasNoInteriorBarrier(rising_reactant));
}

TEST(NEBPathTest, LevelWithTheEndpointNeedsASmallRiseAndASmallSlope)
{
    // The tolerance is 0.05, and the image stands 1 from the endpoint.
    const auto level = [](double energy, double slope, double endpoint_slope) {
        return gpr::neb::detail::levelWithEndpoint(
            bandWithSlopes({0.0, energy, 2.0}, {0.0, slope, endpoint_slope}),
            /*index=*/1, /*end=*/2);
    };
    EXPECT_TRUE(level(1.96, 0.04, 0.0));
    EXPECT_TRUE(level(1.96, -0.04, 0.0));
    EXPECT_FALSE(level(1.94, 0.04, 0.0));
    EXPECT_FALSE(level(1.96, 0.06, 0.0));
    EXPECT_FALSE(level(1.96, -0.06, 0.0));
    // An image above the endpoint is level with it within the same limits.
    EXPECT_TRUE(level(2.04, -0.04, 0.0));
    EXPECT_FALSE(level(2.06, -0.04, 0.0));
    EXPECT_FALSE(level(3.0, 0.0, 0.0));
    // The slope of an endpoint that is not at rest widens both limits. An
    // endpoint that the energy falls into has none toward the image.
    EXPECT_TRUE(level(1.94, 0.06, 0.02));
    EXPECT_FALSE(level(1.94, 0.04, -0.02));

    // An image that is level by its energy alone falls toward the endpoint,
    // or the energy rises from it.
    const auto falls = [](double energy, double slope) {
        return gpr::neb::detail::fallsTowardEndpoint(
            bandWithSlopes({0.0, energy, 2.0}, {0.0, slope, 0.0}),
            /*index=*/1, /*end=*/2);
    };
    EXPECT_TRUE(falls(1.96, -0.06));
    EXPECT_TRUE(falls(2.04, -0.06));
    EXPECT_FALSE(falls(1.96, -0.04));
    EXPECT_FALSE(falls(1.96, 0.06));
    EXPECT_FALSE(falls(1.94, -0.06));
}

TEST(NEBPathTest, ImageAtRestInTheWellIsLevelWithTheEndpoint)
{
    // Two atoms move by 1 from the image to the endpoint, both with the same
    // force. The slope along the segment is sqrt(2) times that force.
    const auto level = [](double energy, double atomic_slope) {
        gpr::EigenMatrix places = gpr::EigenMatrix::Zero(3, 6);
        places.col(0) << 0.0, 1.0, 2.0;
        places.col(3) = places.col(0);
        places.col(4).setConstant(2.0);
        gpr::neb::NEBPath path(places, 2.0);
        const double energies[] = {0.0, energy, 2.0};
        const double slopes[] = {0.0, atomic_slope, 0.0};
        for (int i = 0; i < 3; ++i) {
            path.image(i).energy = energies[i];
            path.image(i).gradient = Eigen::VectorXd::Zero(6);
            path.image(i).gradient(0) = slopes[i];
            path.image(i).gradient(3) = slopes[i];
            path.image(i).evaluated = true;
        }
        return gpr::neb::detail::levelWithEndpoint(path, /*index=*/1,
                                                   /*end=*/2);
    };
    // The energy falls from 2.075 by 0.08 on the way to the endpoint. With a
    // force of 0.04 the image is at rest, with 0.06 it is not. From 2.09 the
    // same slope does not reach down to the endpoint.
    EXPECT_TRUE(level(2.075, -0.04));
    EXPECT_FALSE(level(2.075, -0.06));
    EXPECT_FALSE(level(2.09, -0.04));
    // Below the endpoint the image is level with it while the mean slope, over
    // a length of sqrt(2), passes the tolerance as well.
    EXPECT_TRUE(level(1.94, -0.04));
    EXPECT_TRUE(level(1.94, 0.04));
    EXPECT_FALSE(level(1.94, 0.06));
    EXPECT_FALSE(level(1.92, -0.04));
    EXPECT_FALSE(level(1.92, 0.04));
}

TEST(NEBPathTest, ImageLevelWithTheEndpointDoesNotShowTheBarrier)
{
    using gpr::neb::detail::bandHasNoInteriorBarrier;
    using gpr::neb::detail::hiddenBarrierEndpoint;
    using gpr::neb::detail::showsBarrier;
    // The image lies above both endpoints and 1 from the product.
    const auto band = [](double energy, double slope) {
        return bandWithSlopes({0.0, 1.0, energy, 2.0}, {0.0, 1.0, slope, 0.0});
    };
    // On the flanks and at the top of a barrier it shows it, also of a low
    // one.
    for (const auto& path: {band(2.5, -0.7), band(2.5, 0.7), band(2.02, 0.0),
                            band(2.02, -0.01)}) {
        SCOPED_TRACE(path.image(2).energy);
        EXPECT_TRUE(showsBarrier(path, 2));
        EXPECT_EQ(hiddenBarrierEndpoint(path), -1);
        EXPECT_FALSE(bandHasNoInteriorBarrier(path));
    }
    // In the well of the product it does not, and the barrier is in front of
    // it. A prediction does not say that.
    auto level = band(2.02, -0.03);
    EXPECT_FALSE(showsBarrier(level, 2));
    EXPECT_EQ(hiddenBarrierEndpoint(level), 3);
    EXPECT_FALSE(bandHasNoInteriorBarrier(level));
    auto predicted = level;
    predicted.image(2).evaluated = false;
    EXPECT_TRUE(showsBarrier(predicted, 2));
    EXPECT_EQ(hiddenBarrierEndpoint(predicted), -1);
    // Without a barrier in front of it the band stops as a whole.
    level.ruleOutBarrierBeside(3);
    EXPECT_EQ(hiddenBarrierEndpoint(level), -1);
    EXPECT_TRUE(bandHasNoInteriorBarrier(level));
    EXPECT_DOUBLE_EQ(gpr::neb::detail::climbingStopForce(level, 2, 0.3, true),
                     0.3);

    // The lower endpoint hides a barrier in the same way when the two are
    // nearly level with each other.
    auto reactant =
        bandWithSlopes({1.99, 2.02, 1.0, 2.0}, {0.0, 0.04, 0.0, 0.0});
    EXPECT_FALSE(showsBarrier(reactant, 1));
    EXPECT_EQ(hiddenBarrierEndpoint(reactant), 0);
    reactant.ruleOutBarrierBeside(0);
    EXPECT_EQ(hiddenBarrierEndpoint(reactant), 3);
}

TEST(NEBPathTest, BracketPutsTheImageAboveBothEndpoints)
{
    // The last barrier stands at 1.404, only 0.009 above the product at
    // 1.596. The first middle of the gap, 1.098, lies on its flank.
    const double shift = std::asin(3.0 / M_PI) / M_PI;
    const double product = 2.0 - shift;
    auto path = bandOn({-shift, 0.6, product}, staircase);
    ASSERT_EQ(gpr::neb::detail::hiddenBarrierEndpoint(path), 2);
    const auto run = bracketOn(path, staircase);

    ASSERT_EQ(run.places.size(), 2u);
    const double first = 0.5 * (0.6 + product);
    EXPECT_NEAR(run.places[0], first, 1.0e-12);
    EXPECT_NEAR(run.places[1], 0.5 * (first + product), 1.0e-12);
    EXPECT_EQ(run.bracket.image, 1);
    EXPECT_EQ(run.bracket.measured, 2);
    EXPECT_TRUE(run.bracket.found);

    EXPECT_DOUBLE_EQ(path.image(1).positions(0), run.places[1]);
    EXPECT_DOUBLE_EQ(path.image(1).energy, staircase(run.places[1]).first);
    EXPECT_TRUE(path.image(1).evaluated);
    EXPECT_GT(path.image(1).energy, path.image(2).energy);
    EXPECT_EQ(climberOf(path), 1);
    EXPECT_EQ(gpr::neb::detail::hiddenBarrierEndpoint(path), -1);
    // The barrier is shown, so there is nothing left to look for.
    EXPECT_TRUE(bracketOn(path, staircase).places.empty());
}

TEST(NEBPathTest, BracketRulesABarrierOutWhereASlopeEndsOnAPlateau)
{
    using gpr::neb::detail::bandHasNoInteriorBarrier;
    auto path = bandOn({-2.0, -1.0, 0.0, 1.0, 2.0}, plateau);
    path.setConvergenceForceTolerance(0.1);
    ASSERT_FALSE(bandHasNoInteriorBarrier(path));
    const auto run = bracketOn(path, plateau);

    // The slope at 1.5 is still above the limit of 0.171. The points at 1.75
    // and 1.875 are level with the endpoint, and so is the one that looks into
    // the gap between 1.5 and 1.75.
    EXPECT_EQ(run.places, (std::vector<double>{1.5, 1.75, 1.875, 1.625}));
    EXPECT_EQ(run.bracket.image, -1);
    EXPECT_EQ(run.bracket.measured, 4);
    EXPECT_FALSE(run.bracket.found);
    // The image is back in its place, and the band counts as one without a
    // barrier.
    EXPECT_DOUBLE_EQ(path.image(3).positions(0), 1.0);
    EXPECT_DOUBLE_EQ(path.image(3).energy, std::tanh(1.0));
    EXPECT_TRUE(path.image(3).evaluated);
    EXPECT_TRUE(path.barrierRuledOutBeside(4));
    EXPECT_FALSE(path.barrierRuledOutBeside(0));
    EXPECT_TRUE(bandHasNoInteriorBarrier(path));
    EXPECT_TRUE(bracketOn(path, plateau).places.empty());
}

TEST(NEBPathTest, BracketLooksIntoEveryGapBesideTheEndpoint)
{
    // The product is at rest with an energy of 1. The barriers are narrow
    // enough to hide between two images or points that are level with it.
    using gpr::neb::detail::hiddenBarrierEndpoint;
    std::vector<double> twenty(20);
    std::iota(twenty.begin(), twenty.end(), 0.0);
    struct Case {
        const char* barrier;
        Surface surface;
        std::vector<double> band;
        std::vector<double> measured;
        int climber;  ///< Image that ends up on the barrier, or -1.
    };
    const std::vector<Case> cases = {
        {"between the image and the first level point",
         terrace(1.5, {{1.0, 1.5, 1.0}}),
         {0.0, 1.0, 2.0},
         {1.5, 1.75, 1.25},
         1},
        {"behind a dip",
         terrace(2.0, {{2.0, 2.75, -1.0}, {2.75, 3.0, 1.0}}),
         {0.0, 1.0, 2.0, 3.0},
         {1.5, 1.75, 1.875, 2.5, 2.75, 2.875},
         2},
        {"in front of a level image",
         terrace(2.0, {{1.0, 2.0, 1.0}}),
         {0.0, 1.0, 2.0, 3.0},
         {1.5},
         1},
        {"in front of seventeen level images",
         terrace(1.5, {{1.0, 1.5, 1.0}}),
         twenty,
         {1.5, 1.75, 1.25},
         1},
        {"between two level images",
         terrace(2.0, {{2.0, 3.0, 1.0}}),
         {0.0, 1.0, 2.0, 3.0, 4.0},
         {1.5, 1.75, 1.875, 2.5},
         2},
        {"between the last level image and the endpoint",
         terrace(2.0, {{3.0, 4.0, 1.0}}),
         {0.0, 1.0, 2.0, 3.0, 4.0},
         {1.5, 1.75, 1.875, 2.5, 3.5},
         3},
        {"in front of the only image",
         terrace(1.0, {{0.0, 1.0, 1.0}}),
         {0.0, 1.0, 2.0},
         {0.5},
         1},
        {"in front of an image that lies 6e-5 above the endpoint",
         terrace(1.5, {{1.0, 2.0, 1.0}}),
         {0.0, 1.0, 2.0 - 5.0 / 2048, 3.0},
         {1.5 - 5.0 / 4096},
         1},
        {"in front of a point that lies 6e-5 above the endpoint",
         terrace(1.5, {{1.0, 2.0 + 5.0 / 2048, 1.0}}),
         {0.0, 1.0, 3.0},
         {2.0, 2.5, 1.5},
         1},
        {"in front of an image that falls toward the endpoint",
         terrace(1.9, {{1.0, 1.9, 1.0}, {1.9, 2.5, -0.02}}),
         {0.0, 1.0, 2.0, 3.0},
         {1.5},
         1},
        {"in front of a point that falls toward the endpoint",
         terrace(1.4, {{1.0, 1.4, 1.0}, {1.4, 2.0, -0.02}}),
         {0.0, 1.0, 2.0},
         {1.5, 1.25},
         1},
        {"between a level point and one that falls toward the endpoint",
         terrace(1.5, {{1.5, 1.72, 1.0}, {1.72, 2.0, -0.01}}),
         {0.0, 1.0, 2.0},
         {1.5, 1.75, 1.625},
         1},
        {"between a level image and a point that falls toward the endpoint",
         terrace(2.0, {{2.0, 2.45, 1.0}, {2.45, 2.9, -0.02}}),
         {0.0, 1.0, 2.0, 3.0},
         {1.5, 1.75, 1.875, 2.5, 2.25},
         2},
        {"none, one level image",
         terrace(1.5, {}),
         {0.0, 1.0, 2.0, 3.0},
         {1.5, 1.75, 1.25, 1.375, 2.5},
         -1},
        {"none, only a level image",
         terrace(0.5, {}),
         {0.0, 1.0, 2.0},
         {0.5, 0.75, 0.25, 0.375, 1.5},
         -1},
    };
    for (const Case& c: cases) {
        for (const bool backward: {false, true}) {
            SCOPED_TRACE(std::string(c.barrier) +
                         (backward ? ", backward" : ""));
            const double length = c.band.back();
            const auto mirrored = [&](std::vector<double> places) {
                if (backward)
                    for (double& place: places)
                        place = length - place;
                return places;
            };
            const Surface surface = [&](double x) {
                const auto [energy, slope] =
                    c.surface(backward ? length - x : x);
                return std::pair{energy, backward ? -slope : slope};
            };
            std::vector<double> band = mirrored(c.band);
            if (backward) std::reverse(band.begin(), band.end());
            const int last = static_cast<int>(band.size()) - 1;
            const int climber =
                backward && c.climber > 0 ? last - c.climber : c.climber;

            auto path = bandOn(band, surface);
            ASSERT_EQ(hiddenBarrierEndpoint(path), backward ? 0 : last);
            const auto run = bracketOn(path, surface);
            EXPECT_EQ(run.places, mirrored(c.measured));
            EXPECT_EQ(run.bracket.measured,
                      static_cast<int>(c.measured.size()));
            EXPECT_EQ(run.bracket.image, climber);
            EXPECT_EQ(run.bracket.found, climber > 0);
            EXPECT_EQ(climberOf(path), climber);
            EXPECT_EQ(hiddenBarrierEndpoint(path), -1);

            // Every other image is in its place, also one that has moved.
            if (climber > 0)
                band[static_cast<std::size_t>(climber)] = run.places.back();
            for (int i = 0; i <= last; ++i) {
                const double place = band[static_cast<std::size_t>(i)];
                EXPECT_DOUBLE_EQ(path.image(i).positions(0), place) << i;
                EXPECT_DOUBLE_EQ(path.image(i).energy, surface(place).first)
                    << i;
                EXPECT_TRUE(path.image(i).evaluated) << i;
            }
        }
    }
}

TEST(NEBPathTest, ShoulderBelowTheHighestImageIsNotTheBarrier)
{
    // The energy rests on a shoulder of 0.24 at 2, passes its maximum of 0.26
    // at 3.47 and falls to the product at 6. The highest image, at 4, is
    // already in the well of the product. The one on the shoulder is at rest
    // above both endpoints, and the barrier is still in front of it.
    using gpr::neb::detail::bandHasNoInteriorBarrier;
    using gpr::neb::detail::showsBarrier;
    struct Knot {
        double energy, slope;
    };
    const std::vector<Knot> knots = {
        {0.0, 0.0}, {0.24, 0.0}, {0.25, -0.04}, {0.22, 0.0}};
    const Surface surface = [&knots](double x) {
        // The cubic through the energies and slopes at both ends.
        const int left = std::clamp(static_cast<int>(x / 2.0), 0, 2);
        const Knot& a = knots[static_cast<std::size_t>(left)];
        const Knot& b = knots[static_cast<std::size_t>(left + 1)];
        const double t = x / 2.0 - left;
        const double bend =
            3.0 * (b.energy - a.energy) - 2.0 * (2.0 * a.slope + b.slope);
        const double cubic =
            2.0 * (a.energy - b.energy) + 2.0 * (a.slope + b.slope);
        return std::pair{
            a.energy + t * (2.0 * a.slope + t * (bend + t * cubic)),
            a.slope + t * (bend + 1.5 * t * cubic)};
    };
    auto path = bandOn({0.0, 2.0, 4.0, 6.0}, surface);
    ASSERT_EQ(path.highestEnergyImageIndex(), 2);
    ASSERT_TRUE(showsBarrier(path, 1));
    ASSERT_FALSE(showsBarrier(path, 2));
    EXPECT_FALSE(bandHasNoInteriorBarrier(path));
    ASSERT_EQ(gpr::neb::detail::hiddenBarrierEndpoint(path), 3);

    const auto run = bracketOn(path, surface);
    EXPECT_EQ(run.places, (std::vector<double>{3.0}));
    EXPECT_TRUE(run.bracket.found);
    // The image on the shoulder goes up to the measured point and climbs.
    EXPECT_EQ(run.bracket.image, 1);
    EXPECT_EQ(climberOf(path), 1);
    EXPECT_NEAR(path.image(1).energy, 0.255, 1.0e-12);
    EXPECT_GT(path.image(1).energy, path.image(2).energy);
}

TEST(NEBPathTest, BracketMeasuresAPredictedSideOfTheGapWhereItStands)
{
    // One image in front of the last one has a wrong prediction.
    struct Case {
        const char* predicted;
        Surface surface;
        int image;
        double prediction;  ///< Its energy. The slope is predicted as zero.
        std::vector<double> measured;
        int climber;
    };
    const std::vector<Case> cases = {
        {"behind the barrier, but in front of it",
         terrace(2.5, {{2.5, 3.0, 1.0}}),
         2,
         1.0,
         {2.0, 2.5, 2.75},
         2},
        {"in front of the barrier, but behind it",
         terrace(0.5, {{0.0, 0.5, 1.0}}),
         1,
         0.5,
         {1.0, 0.5, 0.75, 0.25},
         1},
        {"in front of the barrier, but on it",
         terrace(2.0, {{0.5, 1.5, 1.0}}),
         1,
         0.5,
         {1.0},
         1},
    };
    for (const Case& c: cases) {
        SCOPED_TRACE(c.predicted);
        auto path = bandOn({0.0, 1.0, 2.0, 3.0, 4.0}, c.surface);
        gpr::neb::Image& predicted = path.image(c.image);
        predicted.energy = c.prediction;
        predicted.gradient(0) = 0.0;
        predicted.evaluated = false;
        const auto band = path;

        const auto run = bracketOn(path, c.surface);
        EXPECT_EQ(run.places, c.measured);
        EXPECT_EQ(run.bracket.measured, static_cast<int>(c.measured.size()));
        EXPECT_TRUE(run.bracket.found);
        EXPECT_EQ(run.bracket.image, c.climber);
        EXPECT_EQ(climberOf(path), c.climber);
        EXPECT_TRUE(path.image(c.climber).evaluated);

        // Without a true energy at that image nothing is known.
        auto refused = band;
        const auto nothing = bracketOn(refused, c.surface, /*accepted=*/0);
        EXPECT_EQ(nothing.places.size(), 1u);
        EXPECT_EQ(nothing.bracket.measured, 0);
        EXPECT_EQ(nothing.bracket.image, -1);
        EXPECT_FALSE(nothing.bracket.found);
        EXPECT_FALSE(refused.image(c.image).evaluated);
        EXPECT_EQ(gpr::neb::detail::hiddenBarrierEndpoint(refused), 4);
    }

    // A side that was measured keeps its values when no barrier is there.
    const Surface slope = terrace(1.5, {});
    auto path = bandOn({0.0, 1.0, 2.0, 3.0}, slope);
    path.image(1).evaluated = false;
    path.image(1).energy = 0.5;
    const auto run = bracketOn(path, slope);
    EXPECT_EQ(run.places,
              (std::vector<double>{1.0, 1.5, 1.75, 1.25, 1.375, 2.5}));
    EXPECT_FALSE(run.bracket.found);
    EXPECT_EQ(run.bracket.image, -1);
    EXPECT_TRUE(path.image(1).evaluated);
    EXPECT_DOUBLE_EQ(path.image(1).positions(0), 1.0);
    EXPECT_DOUBLE_EQ(path.image(1).energy, slope(1.0).first);
    EXPECT_TRUE(gpr::neb::detail::bandHasNoInteriorBarrier(path));
}

TEST(NEBPathTest, LevelMinimumInTheGapDoesNotRuleTheBarrierOut)
{
    // The middle of the gap, x = 2, is a minimum with the energy of the
    // product at x = 3. The barrier stands between the two.
    const Surface surface = [](double x) {
        if (x < 2.0) return std::pair{x, 1.0};
        const double s = std::sin(M_PI * x);
        return std::pair{2.0 + 0.5 * s * s,
                         0.5 * M_PI * std::sin(2.0 * M_PI * x)};
    };
    auto path = bandOn({0.0, 1.0, 3.0}, surface);
    const auto run = bracketOn(path, surface);
    EXPECT_EQ(run.places, (std::vector<double>{2.0, 2.5}));
    EXPECT_EQ(run.bracket.image, 1);
    EXPECT_TRUE(run.bracket.found);
    EXPECT_DOUBLE_EQ(path.image(1).energy, 2.5);
}

TEST(NEBPathTest, BracketGivesUpAfterSixteenHalvings)
{
    // The energy rises with a slope of 1 up to a product at rest. No point is
    // level with it, and none lies above it.
    const Surface cusp = [](double x) {
        return std::pair{x, x < 3.0 ? 1.0 : 0.0};
    };
    auto path = bandOn({0.0, 1.0, 3.0}, cusp);
    const auto run = bracketOn(path, cusp);
    EXPECT_EQ(run.places.size(), 16u);
    EXPECT_EQ(run.bracket.image, -1);
    EXPECT_EQ(run.bracket.measured, 16);
    EXPECT_FALSE(run.bracket.found);
    EXPECT_DOUBLE_EQ(path.image(1).positions(0), 1.0);
    EXPECT_TRUE(gpr::neb::detail::bandHasNoInteriorBarrier(path));
}

TEST(NEBPathTest, RefusedPointLeavesTheImageAtItsLastMeasurement)
{
    const double shift = std::asin(3.0 / M_PI) / M_PI;
    const double product = 2.0 - shift;
    const auto band = bandOn({-shift, 0.6, product}, staircase);
    const double first = 0.5 * (0.6 + product);
    for (const int accepted: {0, 1}) {
        SCOPED_TRACE(accepted);
        auto path = band;
        const auto run = bracketOn(path, staircase, accepted);
        EXPECT_EQ(run.places.size(), static_cast<std::size_t>(accepted) + 1);
        EXPECT_EQ(run.bracket.measured, accepted);
        EXPECT_EQ(run.bracket.image, accepted > 0 ? 1 : -1);
        EXPECT_FALSE(run.bracket.found);
        const double place = accepted > 0 ? first : 0.6;
        EXPECT_NEAR(path.image(1).positions(0), place, 1.0e-12);
        EXPECT_NEAR(path.image(1).energy, staircase(place).first, 1.0e-12);
        EXPECT_TRUE(path.image(1).evaluated);
        // A refusal says nothing about the barrier.
        EXPECT_EQ(gpr::neb::detail::hiddenBarrierEndpoint(path), 2);
    }

    // An image whose energy is a prediction has nothing to start from.
    auto predicted = band;
    predicted.image(1).evaluated = false;
    EXPECT_TRUE(bracketOn(predicted, staircase).places.empty());
}

TEST(NEBPathTest, StopForceNeedsAnImageOnTheBarrier)
{
    using gpr::neb::detail::climbingStopForce;
    using gpr::neb::detail::stopForceBeforeClimbing;
    const double inf = std::numeric_limits<double>::infinity();
    const double band_force = 0.3;
    // Image 2 is quiet, and both endpoints are at rest.
    const auto band = [](double e1, double e2) {
        return bandWithSlopes({0.0, e1, e2, 2.0}, {0.0, 0.0, 0.01, 0.0});
    };
    const auto stop = [&](const gpr::neb::NEBPath& path, int climbing,
                          bool climber_only) {
        return climbingStopForce(path, climbing, band_force, climber_only);
    };

    // Above both endpoints the climbing image stands for the saddle.
    EXPECT_DOUBLE_EQ(stop(band(0.5, 2.5), 2, true), 0.01);
    EXPECT_DOUBLE_EQ(stop(band(0.5, 2.5), 2, false), band_force);
    auto searched = band(0.5, 1.0);
    searched.ruleOutBarrierBeside(3);
    const auto ramp =
        bandWithSlopes({0.0, 1.0, 2.0, 3.0}, {1.0, 1.0, 1.0, 1.0});
    for (const bool climber_only: {true, false}) {
        // Below the product it does not, however small its force is, and
        // however close it is.
        EXPECT_EQ(stop(band(0.5, 1.0), 2, climber_only), inf);
        EXPECT_EQ(stop(band(1.0, 0.5), 2, climber_only), inf);
        EXPECT_EQ(stop(band(0.5, 2.0), 2, climber_only), inf);
        // No image climbs although one lies above both endpoints, or an
        // energy is unknown.
        EXPECT_EQ(stop(band(0.5, 2.5), -1, climber_only), inf);
        EXPECT_EQ(stop(band(std::numeric_limits<double>::quiet_NaN(), 1.0), -1,
                       climber_only),
                  inf);
        // A band without a barrier stops as a whole.
        EXPECT_DOUBLE_EQ(stop(ramp, -1, climber_only), band_force);
        EXPECT_DOUBLE_EQ(stop(searched, 2, climber_only), band_force);
    }

    // Before climbing is on, a band stops as a whole when its highest image
    // stands on the barrier without a true force. An image on the slope of
    // the barrier has to climb first.
    EXPECT_DOUBLE_EQ(stopForceBeforeClimbing(band(0.5, 2.5), band_force),
                     band_force);
    auto on_the_slope = band(0.5, 2.5);
    on_the_slope.image(2).gradient(0) = 0.7;
    EXPECT_DOUBLE_EQ(stopForceBeforeClimbing(on_the_slope, band_force), 0.7);
    // In the well of the product it is not on the barrier, and neither is an
    // image below the product.
    on_the_slope.image(2).gradient(0) = -0.7;
    EXPECT_EQ(stopForceBeforeClimbing(on_the_slope, band_force), inf);
    EXPECT_EQ(stopForceBeforeClimbing(band(0.5, 1.0), band_force), inf);
    EXPECT_EQ(stopForceBeforeClimbing(band(1.0, 0.5), band_force), inf);
    EXPECT_DOUBLE_EQ(stopForceBeforeClimbing(ramp, band_force), band_force);
    EXPECT_DOUBLE_EQ(stopForceBeforeClimbing(searched, band_force), band_force);
}

TEST(NEBPathTest, ImageInTheWellOfAnEndpointDoesNotStandOnTheBarrier)
{
    using gpr::neb::detail::climbingStopForce;
    using gpr::neb::detail::standsOnBarrier;
    const auto certified = [](const gpr::neb::NEBPath& path) {
        return gpr::neb::detail::hasTruePesSaddleEnergyCertificate(
            path, /*saddle_index=*/1, /*force_quiet_tol=*/0.05);
    };
    const double inf = std::numeric_limits<double>::infinity();
    const double shift = std::asin(3.0 / M_PI) / M_PI;
    const double barrier = 1.0 + shift;
    const double product = 2.0 - shift;
    // Seen from the product, the barrier is 0.009 high. An image close to the
    // top and one close to the product lie above both endpoints, and the
    // force is below the tolerance of 0.05 at each.
    for (const double off: {-0.005, 0.005}) {
        for (const bool backward: {false, true}) {
            SCOPED_TRACE(std::to_string(off) + (backward ? ", backward" : ""));
            const auto band = [&](double place) {
                return backward ? bandOn({product, place, -shift}, staircase)
                                : bandOn({-shift, place, product}, staircase);
            };
            const auto top = band(barrier + off);
            EXPECT_EQ(climberOf(top), 1);
            EXPECT_LT(top.saddleForce(1), 0.05);
            EXPECT_TRUE(standsOnBarrier(top, 1));
            EXPECT_TRUE(certified(top));
            EXPECT_DOUBLE_EQ(climbingStopForce(top, 1, 0.3, true),
                             top.saddleForce(1));

            auto well = band(product + off);
            EXPECT_EQ(climberOf(well), 1);
            EXPECT_LT(well.saddleForce(1), 0.05);
            EXPECT_FALSE(standsOnBarrier(well, 1));
            EXPECT_FALSE(certified(well));
            EXPECT_EQ(climbingStopForce(well, 1, 0.3, true), inf);
            EXPECT_EQ(climbingStopForce(well, 1, 0.3, false), inf);

            // Without a slope the energies alone decide.
            well.image(1).gradient.resize(0);
            EXPECT_TRUE(standsOnBarrier(well, 1));
            EXPECT_TRUE(certified(well));
        }
    }
}

TEST(NEBPathTest, ImageOnTheFlankOfTheBarrierClimbsTowardTheSaddle)
{
    // Image 2 is the only measured one of the band. Predictions stand between
    // it and the endpoints.
    const auto band = [](double energy, double slope) {
        auto path = bandWithSlopes({0.0, 1.0, energy, 0.5, -1.0},
                                   {0.0, 1.0, slope, -1.0, 0.0});
        path.image(1).evaluated = false;
        path.image(3).evaluated = false;
        return path;
    };
    const auto climbs = [](const gpr::neb::NEBPath& path) {
        return gpr::neb::detail::climbsTowardTruePesSaddle(
            path, /*climbing_index=*/2, /*force_quiet_tol=*/0.05);
    };
    const auto is_saddle = [](const gpr::neb::NEBPath& path) {
        return gpr::neb::detail::hasTruePesSaddleEnergyCertificate(
            path, /*saddle_index=*/2, /*force_quiet_tol=*/0.05);
    };
    // On the flank the slope leads down past the energy of the reactant. That
    // is no saddle, and the force takes the image up.
    const auto flank = band(13.0, 200.0);
    EXPECT_TRUE(climbs(flank));
    EXPECT_FALSE(is_saddle(flank));
    // At the top of the barrier it has arrived.
    const auto top = band(13.0, 0.01);
    EXPECT_TRUE(climbs(top));
    EXPECT_TRUE(is_saddle(top));
    // At rest in the well of the reactant it does neither.
    const auto well = band(0.02, 0.03);
    EXPECT_FALSE(climbs(well));
    EXPECT_FALSE(is_saddle(well));
    // Beside a higher measured image it does neither as well.
    auto beside = flank;
    beside.image(3).energy = 14.0;
    EXPECT_TRUE(climbs(beside));
    beside.image(3).evaluated = true;
    EXPECT_FALSE(climbs(beside));
    EXPECT_FALSE(is_saddle(beside));
}

TEST(NEBPathTest, WellOfAnEndpointReachesAcrossLevelImages)
{
    // Image 1 lies 0.02 above the product and 2 away from it. Image 2 stands
    // between them.
    using gpr::neb::detail::restsInEndpointWell;
    using gpr::neb::detail::standsOnBarrier;
    const auto band = [](double slope, double energy_beside) {
        return bandWithSlopes({0.0, 2.02, energy_beside, 2.0},
                              {0.0, slope, 0.0, 0.0});
    };
    // The slope at image 1 leads down to the energy of the product. Image 2 is
    // level with the product, or higher than image 1.
    for (const double beside: {1.98, 2.01, 2.5}) {
        SCOPED_TRACE(beside);
        EXPECT_TRUE(restsInEndpointWell(band(-0.03, beside), 1));
        EXPECT_FALSE(standsOnBarrier(band(-0.03, beside), 1));
        // At the top of a barrier hardly any slope is left.
        EXPECT_FALSE(restsInEndpointWell(band(-0.005, beside), 1));
        EXPECT_TRUE(standsOnBarrier(band(-0.005, beside), 1));
    }
    // A minimum below the product separates the two.
    const auto separated = band(-0.03, 1.8);
    EXPECT_FALSE(restsInEndpointWell(separated, 1));
    // The prediction of one does not, and neither does one on the other side
    // of image 1, where the band has folded.
    auto predicted = separated;
    predicted.image(2).evaluated = false;
    EXPECT_TRUE(restsInEndpointWell(predicted, 1));
    auto folded = separated;
    folded.image(2).positions(0) = 0.5;
    EXPECT_TRUE(restsInEndpointWell(folded, 1));
}

TEST(NEBPathTest, PredictedMinimumDoesNotKeepTheBracketAway)
{
    // Image 2 is at rest, 6e-5 above the product at x = 3, and the barrier
    // stands in front of it. Image 3 between the two is level with the
    // product, but has the energy of a minimum.
    using gpr::neb::detail::hiddenBarrierEndpoint;
    using gpr::neb::detail::standsOnBarrier;
    const Surface surface = terrace(1.5, {{1.0, 2.0 + 5.0 / 2048, 1.0}});
    auto path = bandOn({0.0, 1.0, 2.0, 2.5, 3.0}, surface);
    path.image(3).energy = 0.5;
    EXPECT_TRUE(standsOnBarrier(path, 2));
    EXPECT_EQ(hiddenBarrierEndpoint(path), -1);

    path.image(3).evaluated = false;
    EXPECT_FALSE(standsOnBarrier(path, 2));
    EXPECT_EQ(hiddenBarrierEndpoint(path), 4);
    const auto run = bracketOn(path, surface);
    EXPECT_EQ(run.places, (std::vector<double>{2.5, 1.5}));
    EXPECT_EQ(run.bracket.image, 1);
    EXPECT_TRUE(run.bracket.found);
    EXPECT_EQ(climberOf(path), 1);
}

TEST(NEBPathTest, ImageOnAPlateauAsHighAsTheEndpointIsInItsWell)
{
    // The image stands 1 from the product, without a slope. A rise of 5e-5,
    // a thousandth of the force tolerance on this way, tells it apart.
    using gpr::neb::detail::hiddenBarrierEndpoint;
    using gpr::neb::detail::standsOnBarrier;
    const auto band = [](double rise) {
        return bandWithSlopes({0.0, 1.0, 2.0 + rise, 2.0},
                              {0.0, 1.0, 0.0, 0.0});
    };
    for (const double rise: {1.0e-12, 1.0e-8, 4.0e-5}) {
        SCOPED_TRACE(rise);
        EXPECT_FALSE(standsOnBarrier(band(rise), 2));
        EXPECT_EQ(climberOf(band(rise)), -1);
        EXPECT_EQ(hiddenBarrierEndpoint(band(rise)), 3);
    }
    EXPECT_TRUE(standsOnBarrier(band(6.0e-5), 2));
    EXPECT_EQ(climberOf(band(6.0e-5)), 2);
    EXPECT_EQ(hiddenBarrierEndpoint(band(6.0e-5)), -1);

    // In a folded band a lower image stands between the two, which are 2
    // apart. The rise still has to exceed 1e-4.
    const auto folded = [](double rise) {
        return bandWithSlopes({0.0, 2.0 + rise, 1.0, 2.0},
                              {0.0, 0.0, 1.0, 0.0});
    };
    for (const double rise: {1.0e-12, 9.0e-5}) {
        SCOPED_TRACE(rise);
        EXPECT_FALSE(standsOnBarrier(folded(rise), 1));
        EXPECT_EQ(climberOf(folded(rise)), -1);
        EXPECT_EQ(hiddenBarrierEndpoint(folded(rise)), 3);
    }
    EXPECT_TRUE(standsOnBarrier(folded(1.1e-4), 1));
    EXPECT_EQ(climberOf(folded(1.1e-4)), 1);
}

TEST(NEBPathTest, ImageLeavesAMinimumForTheHigherMaximumBesideIt)
{
    using gpr::neb::detail::leaveMinimum;
    const double minimum = -0.0502;
    const Eigen::MatrixXd hessian =
        Eigen::MatrixXd::Constant(1, 1, 0.4 - 2.4 * minimum * minimum);
    // The quartic of a segment is the surface itself, so the image comes
    // within one of the 64 steps of the maximum. The right neighbour, and in
    // the second band the product, lies above the image.
    const std::vector<std::vector<double>> bands{
        {-1.6, -1.0, minimum, 0.9, 1.6}, {-1.6, -1.0, minimum, 0.9}};
    for (const auto& forward: bands) {
        for (const bool backward: {false, true}) {
            SCOPED_TRACE(std::to_string(forward.size()) +
                         (backward ? " images, backward" : " images"));
            std::vector<double> places = forward;
            if (backward) std::reverse(places.begin(), places.end());
            auto path = bandOn(places, crown);
            const int last = path.numImages() - 1;
            const int resting = backward ? last - 2 : 2;
            EXPECT_TRUE(leaveMinimum(path, resting, hessian));
            EXPECT_NEAR(path.image(resting).positions(0), 0.731, 0.95 / 64);
            EXPECT_FALSE(path.image(resting).evaluated);
            for (int i = 0; i <= last; ++i) {
                if (i == resting) continue;
                EXPECT_DOUBLE_EQ(path.image(i).positions(0),
                                 places[static_cast<std::size_t>(i)]);
                EXPECT_TRUE(path.image(i).evaluated);
            }
        }
    }
}

TEST(NEBPathTest, ImageStaysInAMinimumWithoutAHigherMaximumBesideIt)
{
    using gpr::neb::detail::leaveMinimum;
    const auto expectStays = [](gpr::neb::NEBPath path, int resting,
                                double curvature, bool climbs) {
        const double place = path.image(resting).positions(0);
        EXPECT_EQ(leaveMinimum(path, resting,
                               Eigen::MatrixXd::Constant(1, 1, curvature)),
                  climbs);
        EXPECT_DOUBLE_EQ(path.image(resting).positions(0), place);
        EXPECT_TRUE(path.image(resting).evaluated);
    };
    const double minimum = -0.0502;
    const double curvature = 0.4 - 2.4 * minimum * minimum;
    // Image 4 is at the higher maximum. It climbs in the place of image 2.
    expectStays(bandOn({-1.6, -0.6, minimum, 0.3, 0.731, 1.6}, crown), 2,
                curvature, true);
    // Without a slope nothing is known about the way to a neighbour.
    auto unknown = bandOn({-1.6, minimum, 1.6}, crown);
    unknown.image(0).gradient.resize(0);
    unknown.image(2).gradient.resize(0);
    expectStays(unknown, 1, curvature, false);
    // In a bowl the energy rises up to the endpoints.
    const Surface bowl = [](double x) { return std::pair{x * x, 2.0 * x}; };
    expectStays(bandOn({-1.0, 0.0, 1.0}, bowl), 1, 2.0, false);
    expectStays(bandOn({-2.0, -1.0, 0.0, 1.0, 2.0}, bowl), 2, 2.0, false);
}

TEST(NEBPathTest, ImageDisplacementTakesTheMinimumImage)
{
    gpr::EigenMatrix images(3, 3);
    images.row(0) << 0.2, 0.0, 0.0;
    images.row(1) << 3.8, 0.0, 0.0;
    images.row(2) << 3.8, 0.3, 0.0;
    gpr::neb::NEBPath path(images, 1.0);
    const auto expectDisplacement = [&path](int from, int to, double x,
                                            double y) {
        const Eigen::VectorXd segment = path.imageDisplacement(from, to);
        ASSERT_EQ(segment.size(), 3);
        EXPECT_NEAR(segment(0), x, 1.0e-12) << from << " to " << to;
        EXPECT_NEAR(segment(1), y, 1.0e-12) << from << " to " << to;
        EXPECT_NEAR(segment(2), 0.0, 1.0e-12) << from << " to " << to;
    };
    expectDisplacement(0, 1, 3.6, 0.0);
    std::array<double, 9> cell{};
    cell[0] = 4.0;
    path.setPeriodicCell(cell);
    expectDisplacement(0, 1, -0.4, 0.0);
    expectDisplacement(1, 0, 0.4, 0.0);
    expectDisplacement(1, 2, 0.0, 0.3);
}

TEST(NEBPathTest, WeightedSpringsIncludeTheHighestEndpoint)
{
    gpr::EigenMatrix positions(4, 1);
    positions << 0.0, 1.0, 3.0, 6.0;
    gpr::neb::NEBPath path(positions, 2.0);
    const std::array<double, 4> energies{0.0, 1.0, 2.0, 4.0};
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = energies[i];
        path.image(i).gradient = Eigen::VectorXd::Zero(1);
        path.image(i).evaluated = true;
    }
    // The segment energies are 1/4, 1/2 and 1 of the full span.
    path.setSpringBounds(2.0, 0.25);
    path.computeNEBForces();
    EXPECT_DOUBLE_EQ(path.nebForce(1)(0), 1.5625);
    EXPECT_DOUBLE_EQ(path.nebForce(2)(0), 3.75);

    // A zero floor really removes the spring at the reference energy.
    path.setSpringBounds(2.0, 0.0);
    path.image(1).energy = 0.0;
    path.computeNEBForces();
    EXPECT_DOUBLE_EQ(path.nebForce(1)(0), 2.0);
    EXPECT_DOUBLE_EQ(path.nebForce(2)(0), 4.0);
    path.setSpringBounds(0.0, 0.0);
    path.computeNEBForces();
    EXPECT_DOUBLE_EQ(path.nebForce(1)(0), 0.0);
    EXPECT_DOUBLE_EQ(path.nebForce(2)(0), 0.0);
}

TEST(NEBPathTest, FiniteChordsSurviveAnUnrepresentableSquare)
{
    const double length = std::ldexp(1.0, 530);
    gpr::EigenMatrix positions(3, 2);
    positions << 0.0, 0.0, 0.0, 0.5 * length, 0.0, 1.5 * length;
    gpr::neb::NEBPath path(positions, 1.0 / length);
    path.setEnergyWeightedSprings(false);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = i;
        path.image(i).gradient = Eigen::VectorXd::Zero(2);
    }
    EXPECT_DOUBLE_EQ(path.tangentAt(1)(1), 1.0);
    path.computeNEBForces();
    EXPECT_DOUBLE_EQ(path.nebForce(1)(1), 0.5);

    // The metric doubles the chord and its dual force component.
    path.setSpringCoordinates({1}, {4.0});
    path.computeNEBForces();
    EXPECT_DOUBLE_EQ(path.nebForce(1)(1), 2.0);
}

TEST(NEBPathTest, IncompleteEnergyProfileUsesNominalSpring)
{
    // A predicted (unevaluated) energy does not weight the springs: the
    // weighting is reserved for fully measured profiles; a GP-OIE band's
    // resolution is set at refinement time by the chord-leak
    // equidistribution instead.
    gpr::EigenMatrix image_positions(4, 1);
    image_positions << 0.0, 1.0, 3.0, 6.0;
    gpr::neb::NEBPath path(image_positions, 2.0);
    path.setSpringBounds(2.0, 0.2);

    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).gradient = Eigen::VectorXd::Zero(1);
        path.image(i).energy = 0.0;
        path.image(i).evaluated = true;
    }
    path.image(2).energy = 100.0;
    path.image(2).evaluated = false;

    path.computeNEBForces();

    EXPECT_NEAR(path.nebForce(1)(0), 2.0, 1.0e-15);
}

TEST(NEBPathTest, CompleteEnergyProfileUsesEnergyWeightedSpring)
{
    gpr::EigenMatrix image_positions(4, 1);
    image_positions << 0.0, 1.0, 3.0, 6.0;
    gpr::neb::NEBPath path(image_positions, 2.0);
    path.setSpringBounds(2.0, 0.2);

    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).gradient = Eigen::VectorXd::Zero(1);
        path.image(i).energy = 0.0;
        path.image(i).evaluated = true;
    }
    path.image(2).energy = 100.0;

    path.computeNEBForces();

    EXPECT_NEAR(path.nebForce(1)(0), 3.8, 1.0e-15);
}

TEST(NEBPathTest, SurrogateBandKeepsNominalSpringOnCompleteProfile)
{
    // A surrogate-relaxed band is certified by measuring every image at the
    // geometry the relaxation left; the spring law must not change when the
    // last predicted row becomes a measured one.
    gpr::EigenMatrix image_positions(4, 1);
    image_positions << 0.0, 1.0, 3.0, 6.0;
    gpr::neb::NEBPath path(image_positions, 2.0);
    path.setSpringBounds(2.0, 0.2);
    path.setEnergyWeightedSprings(false);

    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).gradient = Eigen::VectorXd::Zero(1);
        path.image(i).energy = 0.0;
        path.image(i).evaluated = true;
    }
    path.image(2).energy = 100.0;
    path.image(2).evaluated = false;
    path.computeNEBForces();
    const double predicted = path.nebForce(1)(0);

    path.image(2).evaluated = true;
    path.computeNEBForces();

    EXPECT_NEAR(predicted, 2.0, 1.0e-15);
    EXPECT_NEAR(path.nebForce(1)(0), predicted, 1.0e-15);
}

TEST(NEBPathTest, ExothermicWeightedSpringUsesLowerEndpointReference)
{
    gpr::EigenMatrix image_positions(4, 1);
    image_positions << 0.0, 1.0, 3.0, 6.0;
    gpr::neb::NEBPath path(image_positions, 2.0);
    path.setSpringBounds(2.0, 0.2);

    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).gradient = Eigen::VectorXd::Zero(1);
        path.image(i).evaluated = true;
    }
    path.image(0).energy = 0.0;
    path.image(1).energy = 0.0;
    path.image(2).energy = 100.0;
    path.image(3).energy = -10.0;

    path.computeNEBForces();

    // eOn weights the first spring from E_ref=min(E_reactant, E_product).
    EXPECT_NEAR(path.nebForce(1)(0), 40.0 / 11.0, 1.0e-15);
}

TEST(NEBPathTest, NonFiniteEnergyReturnsSizedZeroGradient)
{
    Eigen::VectorXd init(2), fin(2);
    init << 0.0, 0.0;
    fin << 2.0, 0.0;
    gpr::neb::NEBPath path(init, fin, 1, 1.0);
    ASSERT_EQ(path.numImages(), 3);

    path.image(0).energy = 0.0;
    path.image(1).energy = std::numeric_limits<double>::quiet_NaN();
    path.image(2).energy = 1.0;
    path.image(1).gradient = Eigen::VectorXd::Constant(2, 4.0);
    path.image(1).evaluated = true;

    std::feclearexcept(FE_INVALID);
    const Eigen::VectorXd tangent = path.tangentAt(1);
    ASSERT_EQ(tangent.size(), 2);
    EXPECT_DOUBLE_EQ(tangent(0), 0.0);
    EXPECT_DOUBLE_EQ(tangent(1), 0.0);
    EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);

    std::feclearexcept(FE_INVALID);
    path.computeNEBForces();
    EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
    const Eigen::VectorXd& force = path.nebForce(1);
    ASSERT_EQ(force.size(), 2);
    EXPECT_DOUBLE_EQ(force(0), 0.0);
    EXPECT_DOUBLE_EQ(force(1), 0.0);
}

TEST(NEBPathTest, NonFiniteNeighbourDoesNotInvalidateAFiniteImage)
{
    // A quiet NaN or infinity anywhere on the band used to reach
    // std::min/std::max before the per-image finite check. The finite
    // image whose own triple is finite keeps the unweighted spring.
    gpr::EigenMatrix image_positions(4, 1);
    image_positions << 0.0, 1.0, 3.0, 6.0;
    gpr::neb::NEBPath path(image_positions, 2.0);
    path.setSpringBounds(2.0, 0.2);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).gradient = Eigen::VectorXd::Zero(1);
        path.image(i).energy = 0.0;
        path.image(i).evaluated = true;
    }
    path.image(2).energy = 1.0;
    path.image(3).energy = std::numeric_limits<double>::quiet_NaN();

    std::feclearexcept(FE_INVALID);
    path.computeNEBForces();
    EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
    EXPECT_NEAR(path.nebForce(1)(0), 2.0, 1.0e-15);
    EXPECT_DOUBLE_EQ(path.nebForce(2)(0), 0.0);

    path.image(3).energy = 0.0;
    path.image(2).energy = 0.0;
    path.image(0).energy = std::numeric_limits<double>::infinity();
    std::feclearexcept(FE_INVALID);
    path.computeNEBForces();
    EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
    EXPECT_DOUBLE_EQ(path.nebForce(1)(0), 0.0);
    EXPECT_NEAR(path.nebForce(2)(0), 2.0, 1.0e-15);

    path.image(0).energy = 0.0;
    path.image(2).energy = std::numeric_limits<double>::quiet_NaN();
    std::feclearexcept(FE_INVALID);
    path.computeNEBForces();
    EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
    EXPECT_DOUBLE_EQ(path.nebForce(1)(0), 0.0);
    EXPECT_DOUBLE_EQ(path.nebForce(2)(0), 0.0);
}

TEST(NEBPathTest, FiniteTangentBranchesStayValid)
{
    // Ascent, descent, and the extremum blend. The NaN guard returns
    // before these, so they need their own calls, including the
    // std::min/std::max of absolute energy differences.
    gpr::EigenMatrix image_positions(3, 2);
    image_positions << 0.0, 0.0, 1.0, 0.0, 1.0, 1.0;
    gpr::neb::NEBPath path(image_positions, 1.0);
    path.setSpringBounds(1.0, 0.1);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).gradient = Eigen::VectorXd::Zero(2);
        path.image(i).evaluated = true;
    }

    path.image(0).energy = 0.0;
    path.image(1).energy = 1.0;
    path.image(2).energy = 3.0;
    std::feclearexcept(FE_INVALID);
    path.computeNEBForces();
    EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
    Eigen::VectorXd tau = path.tangentAt(1);
    EXPECT_NEAR(tau(0), 0.0, 1.0e-15);
    EXPECT_NEAR(tau(1), 1.0, 1.0e-15);
    EXPECT_NEAR(path.nebForce(1)(0), 0.0, 1.0e-15);
    EXPECT_NEAR(path.nebForce(1)(1), 0.6, 1.0e-15);

    path.image(0).energy = 3.0;
    path.image(1).energy = 1.0;
    path.image(2).energy = 0.0;
    std::feclearexcept(FE_INVALID);
    path.computeNEBForces();
    EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
    tau = path.tangentAt(1);
    EXPECT_NEAR(tau(0), 1.0, 1.0e-15);
    EXPECT_NEAR(tau(1), 0.0, 1.0e-15);
    EXPECT_NEAR(path.nebForce(1)(0), -0.6, 1.0e-15);
    EXPECT_NEAR(path.nebForce(1)(1), 0.0, 1.0e-15);

    path.image(0).energy = 0.0;
    path.image(1).energy = 5.0;
    path.image(2).energy = 1.0;
    std::feclearexcept(FE_INVALID);
    path.computeNEBForces();
    EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
    tau = path.tangentAt(1);
    const double norm = std::sqrt(41.0);
    EXPECT_NEAR(tau(0), 4.0 / norm, 1.0e-15);
    EXPECT_NEAR(tau(1), 5.0 / norm, 1.0e-15);
    EXPECT_NEAR(path.nebForce(1)(0), 0.0, 1.0e-15);
    EXPECT_NEAR(path.nebForce(1)(1), 0.0, 1.0e-15);
}

TEST(NEBPathTest, TangentAtEndpointIsZeroAndInteriorIsNormalised)
{
    Eigen::VectorXd init(2), fin(2);
    init << 0.0, 0.0;
    fin << 2.0, 0.0;
    gpr::neb::NEBPath path(init, fin, 3, 1.0);

    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = static_cast<double>(i);
    }

    EXPECT_NEAR(path.tangentAt(0).norm(), 0.0, 1e-15);
    EXPECT_NEAR(path.tangentAt(path.numImages() - 1).norm(), 0.0, 1e-15);
    EXPECT_NEAR(path.tangentAt(2).norm(), 1.0, 1e-15);
    EXPECT_GT(path.tangentAt(2)(0), 0.0);
}

TEST(NEBPathTest, InitializeIDPPPreservesRigidTranslationPath)
{
    Eigen::VectorXd init(6), fin(6);
    init << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    fin << 1.0, 1.0, 0.0, 2.0, 1.0, 0.0;
    gpr::neb::NEBPath path(init, fin, 3, 1.0);

    path.initializeIDPP(2, false);

    for (int i = 0; i < path.numImages(); ++i) {
        const double t = static_cast<double>(i) / (path.numImages() - 1);
        Eigen::VectorXd expected = (1.0 - t) * init + t * fin;
        EXPECT_NEAR((path.image(i).positions - expected).norm(), 0.0, 1e-14)
            << "image " << i;
    }
    EXPECT_TRUE(path.image(0).is_endpoint);
    EXPECT_TRUE(path.image(path.numImages() - 1).is_endpoint);
}

TEST(NEBPathTest, SetFromObservationMapsRowsToImages)
{
    Eigen::VectorXd init(2), fin(2);
    init << 0.0, 0.0;
    fin << 3.0, 3.0;
    gpr::neb::NEBPath path(init, fin, 3, 1.0);

    gpr::Observation obs;
    obs.R.resize(2, 2);
    obs.R << 1.0, 1.0, 2.0, 2.0;
    obs.E.resize(2, 1);
    obs.E << 10.0, 20.0;
    obs.G.resize(2, 2);
    obs.G << -1.0, -2.0, -3.0, -4.0;

    path.setFromObservation(obs, 1);

    EXPECT_TRUE(path.image(1).evaluated);
    EXPECT_TRUE(path.image(2).evaluated);
    EXPECT_FALSE(path.image(3).evaluated);
    EXPECT_NEAR(path.image(1).energy, 10.0, 1e-15);
    EXPECT_NEAR(path.image(2).energy, 20.0, 1e-15);
    EXPECT_NEAR(path.image(1).gradient(0), -1.0, 1e-15);
    EXPECT_NEAR(path.image(1).gradient(1), -2.0, 1e-15);
    EXPECT_NEAR(path.image(2).gradient(0), -3.0, 1e-15);
    EXPECT_NEAR(path.image(2).gradient(1), -4.0, 1e-15);
}

TEST(NEBPathTest, ReparametrizeByMetricArcLengthUsesPullbackMetric)
{
    gpr::EigenMatrix image_positions(5, 2);
    image_positions << 0.0, 0.0, 0.50, 0.0, 1.00, 0.0, 1.50, 0.0, 2.00, 0.0;
    gpr::neb::NEBPath path(image_positions, 0.1);

    std::vector<Eigen::MatrixXd> metric_factors(path.numImages() - 1);
    for (int i = 0; i < path.numImages() - 1; ++i) {
        metric_factors[i] = Eigen::MatrixXd::Identity(2, 2);
    }
    metric_factors[1](0, 0) = 4.0;
    metric_factors[2](0, 0) = 4.0;

    const double before = path.reparametrizeByMetricArcLength(metric_factors);

    EXPECT_GT(before, 0.0);
    EXPECT_NEAR(path.image(1).positions(0), 0.6875, 1.0e-12);
    EXPECT_NEAR(path.image(2).positions(0), 1.00, 1.0e-12);
    EXPECT_NEAR(path.image(3).positions(0), 1.3125, 1.0e-12);
    EXPECT_FALSE(path.image(1).evaluated);
    EXPECT_FALSE(path.image(2).evaluated);
    EXPECT_FALSE(path.image(3).evaluated);
}

TEST(NEBPathTest, AnchoredReparametrizationPreservesTrueSaddleImage)
{
    gpr::EigenMatrix image_positions(5, 1);
    image_positions << 0.0, 0.1, 1.0, 1.2, 4.0;
    gpr::neb::NEBPath path(image_positions, 0.1);

    path.image(2).energy = 3.5;
    path.image(2).gradient(0) = -0.25;
    path.image(2).evaluated = true;

    const double before = path.reparametrizeByArcLengthKeepingImage(2);

    EXPECT_GT(before, 0.0);
    EXPECT_NEAR(path.image(1).positions(0), 0.5, 1.0e-12);
    EXPECT_NEAR(path.image(2).positions(0), 1.0, 1.0e-15);
    EXPECT_NEAR(path.image(3).positions(0), 2.5, 1.0e-12);
    EXPECT_DOUBLE_EQ(path.image(2).energy, 3.5);
    EXPECT_DOUBLE_EQ(path.image(2).gradient(0), -0.25);
    EXPECT_TRUE(path.image(2).evaluated);
    EXPECT_FALSE(path.image(1).evaluated);
    EXPECT_FALSE(path.image(3).evaluated);
}

TEST(NEBPathTest, AnchoredMetricReparametrizationUsesSubchainMetric)
{
    gpr::EigenMatrix image_positions(5, 1);
    image_positions << 0.0, 0.1, 1.0, 1.2, 4.0;
    gpr::neb::NEBPath path(image_positions, 0.1);

    std::vector<Eigen::MatrixXd> metric_factors(path.numImages() - 1);
    for (int i = 0; i < path.numImages() - 1; ++i) {
        metric_factors[i] = Eigen::MatrixXd::Identity(1, 1);
    }
    metric_factors[2](0, 0) = 9.0;

    path.image(2).energy = 4.0;
    path.image(2).gradient(0) = 0.75;
    path.image(2).evaluated = true;

    const double before =
        path.reparametrizeByMetricArcLengthKeepingImage(metric_factors, 2);

    EXPECT_GT(before, 0.0);
    EXPECT_NEAR(path.image(1).positions(0), 0.5, 1.0e-12);
    EXPECT_NEAR(path.image(2).positions(0), 1.0, 1.0e-15);
    EXPECT_NEAR(path.image(3).positions(0), 1.7, 1.0e-12);
    EXPECT_DOUBLE_EQ(path.image(2).energy, 4.0);
    EXPECT_DOUBLE_EQ(path.image(2).gradient(0), 0.75);
    EXPECT_TRUE(path.image(2).evaluated);
    EXPECT_FALSE(path.image(1).evaluated);
    EXPECT_FALSE(path.image(3).evaluated);
}

TEST(NEBPathTest, InverseDistanceMetricFactorsUseMidpointJacobian)
{
    gpr::EigenMatrix image_positions(2, 6);
    image_positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0,
        0.0;
    gpr::neb::NEBPath path(image_positions, 0.1);

    const auto factors = path.inverseDistanceSegmentMetricFactors(2);

    ASSERT_EQ(factors.size(), 1u);
    ASSERT_EQ(factors[0].rows(), 1);
    ASSERT_EQ(factors[0].cols(), 6);
    const Eigen::VectorXd delta =
        path.image(1).positions - path.image(0).positions;
    EXPECT_NEAR((factors[0] * delta).norm(), 1.0 / (1.5 * 1.5), 1.0e-14);
}

// Jacobian of q = 1/r at the minimum-image midpoint, the same r the
// geodesic IDPP coordinate uses once setPeriodicCell has installed a lattice.
Eigen::VectorXd minimumImageInverseDistanceRow(
    const gpr::geometry::PairBox& box, const Eigen::VectorXd& left,
    const Eigen::VectorXd& right)
{
    const Eigen::VectorXd mid =
        left +
        0.5 * gpr::geometry::flatMinimumImageDisplacement(&box, left, right);
    Eigen::VectorXd row = Eigen::VectorXd::Zero(left.size());
    const Eigen::Vector3d d =
        box.displacement(mid.segment<3>(0), mid.segment<3>(3));
    const double r2 = d.squaredNorm();
    const Eigen::Vector3d grad = d / (r2 * std::sqrt(r2));
    row.segment<3>(0) = grad;
    row.segment<3>(3) = -grad;
    return row;
}

TEST(NEBPathTest, PeriodicInverseDistanceMetricUsesMinimumImage)
{
    auto expect_row = [](const gpr::neb::NEBPath& path,
                         const gpr::geometry::PairBox& box) {
        const auto factors = path.inverseDistanceSegmentMetricFactors(2);
        ASSERT_EQ(factors.size(), 1u);
        ASSERT_EQ(factors[0].rows(), 1);
        ASSERT_EQ(factors[0].cols(), path.image(0).positions.size());
        const Eigen::VectorXd expected = minimumImageInverseDistanceRow(
            box, path.image(0).positions, path.image(1).positions);
        const Eigen::Vector3d cartesian_mid_b =
            0.5 * (path.image(0).positions.segment<3>(3) +
                   path.image(1).positions.segment<3>(3));
        const Eigen::Vector3d cartesian_mid_a =
            0.5 * (path.image(0).positions.segment<3>(0) +
                   path.image(1).positions.segment<3>(0));
        const Eigen::Vector3d cartesian = cartesian_mid_b - cartesian_mid_a;
        const double cart_r2 = cartesian.squaredNorm();
        const Eigen::Vector3d cart_grad =
            cartesian / (cart_r2 * std::sqrt(cart_r2));
        EXPECT_GT((expected.segment<3>(0) - cart_grad).norm(), 1.0e-2);
        EXPECT_NEAR(factors[0](0, 0), expected(0), 1.0e-10);
        EXPECT_NEAR(factors[0](0, 1), expected(1), 1.0e-10);
        EXPECT_NEAR(factors[0](0, 2), expected(2), 1.0e-10);
        EXPECT_NEAR(factors[0](0, 3), expected(3), 1.0e-10);
        EXPECT_NEAR(factors[0](0, 4), expected(4), 1.0e-10);
        EXPECT_NEAR(factors[0](0, 5), expected(5), 1.0e-10);
    };

    // Atom B is stored across the cell edge. The Cartesian average sits
    // near the box centre; the chord midpoint is the short image.
    {
        std::array<double, 9> cell{};
        cell[0] = cell[4] = cell[8] = 10.0;
        gpr::EigenMatrix images(2, 6);
        images.row(0) << 0.0, 0.0, 0.0, 0.4, 0.0, 0.0;
        images.row(1) << 0.0, 0.0, 0.0, 9.8, 0.0, 0.0;
        gpr::neb::NEBPath path(images, 1.0);
        path.setPeriodicCell(cell);
        expect_row(path, gpr::geometry::PairBox(cell));
    }

    // The Cartesian midpoint matches the minimum-image midpoint, and the
    // pair still straddles the boundary, so only the pair vector differs.
    {
        std::array<double, 9> cell{};
        cell[0] = cell[4] = cell[8] = 10.0;
        gpr::EigenMatrix images(2, 6);
        images.row(0) << 0.2, 0.0, 0.0, 9.9, 0.0, 0.0;
        images.row(1) << 0.3, 0.0, 0.0, 9.7, 0.0, 0.0;
        gpr::neb::NEBPath path(images, 1.0);
        path.setPeriodicCell(cell);
        expect_row(path, gpr::geometry::PairBox(cell));
    }

    // Open z stays Cartesian. The periodic x leg still takes the short image.
    {
        std::array<double, 9> cell{};
        cell[0] = cell[4] = 10.0;
        gpr::EigenMatrix images(2, 6);
        images.row(0) << 0.0, 0.0, 0.0, 0.4, 0.0, 1.0;
        images.row(1) << 0.0, 0.0, 0.0, 9.8, 0.0, 5.0;
        gpr::neb::NEBPath path(images, 1.0);
        path.setPeriodicCell(cell);
        expect_row(path, gpr::geometry::PairBox(cell));
        const auto factors = path.inverseDistanceSegmentMetricFactors(2);
        const Eigen::VectorXd expected = minimumImageInverseDistanceRow(
            gpr::geometry::PairBox(cell), path.image(0).positions,
            path.image(1).positions);
        EXPECT_NEAR(factors[0](0, 2), expected(2), 1.0e-10);
        EXPECT_NEAR(factors[0](0, 5), expected(5), 1.0e-10);
        EXPECT_NEAR(expected(5), -expected(2), 1.0e-12);
        EXPECT_GT(std::abs(expected(2)), 1.0e-3);
    }
}

TEST(NEBPathTest, InverseDistanceMetricFactorsExcludeFrozenFrozenPairs)
{
    gpr::EigenMatrix image_positions(2, 9);
    image_positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0,
        0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0;
    gpr::neb::NEBPath path(image_positions, 0.1);

    const std::vector<char> moving_atoms = {1, 0, 0};
    const auto factors =
        path.inverseDistanceSegmentMetricFactors(3, moving_atoms);

    ASSERT_EQ(factors.size(), 1u);
    EXPECT_EQ(factors[0].rows(), 2);
    EXPECT_EQ(factors[0].cols(), 9);
}

TEST(NEBPathTest, MetricSpacingDeviationTracksConstantPullbackArc)
{
    gpr::EigenMatrix image_positions(5, 2);
    image_positions << 0.0, 0.0, 0.20, 0.0, 0.70, 0.0, 1.40, 0.0, 2.00, 0.0;
    gpr::neb::NEBPath path(image_positions, 0.1);

    std::vector<Eigen::MatrixXd> metric_factors(path.numImages() - 1);
    for (int i = 0; i < path.numImages() - 1; ++i) {
        metric_factors[i] = Eigen::MatrixXd::Identity(2, 2);
        metric_factors[i](0, 0) = 4.0;
    }

    EXPECT_GT(path.maxMetricSpacingDeviation(metric_factors), 0.0);
    path.reparametrizeByMetricArcLength(metric_factors);
    EXPECT_NEAR(path.maxMetricSpacingDeviation(metric_factors), 0.0,
                std::sqrt(std::numeric_limits<double>::epsilon()));
}

TEST(NEBPathTest, InverseDistanceGeodesicReparametrizationSpacesBondInverse)
{
    gpr::EigenMatrix image_positions(5, 6);
    image_positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 0.0,
        0.0, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 3.5, 0.0, 0.0, 0.0,
        0.0, 0.0, 4.0, 0.0, 0.0;
    gpr::neb::NEBPath path(image_positions, 0.1);

    const double before =
        path.reparametrizeByInverseDistanceGeodesicArcLength(2);

    EXPECT_GT(before, 0.0);
    const double q0 = 1.0;
    const double q4 = 0.25;
    const double q_tol =
        std::numeric_limits<double>::epsilon() *
        static_cast<double>(image_positions.cols() + path.numImages());
    for (int i = 1; i < path.numImages() - 1; ++i) {
        const double q_expected =
            q0 + static_cast<double>(i) * (q4 - q0) /
                     static_cast<double>(path.numImages() - 1);
        const double bond = (path.image(i).positions.segment<3>(3) -
                             path.image(i).positions.segment<3>(0))
                                .norm();
        EXPECT_NEAR(1.0 / bond, q_expected, q_tol);
        EXPECT_FALSE(path.image(i).evaluated);
    }
}

TEST(NEBPathTest, AnchoredInverseDistanceGeodesicReparametrizationKeepsSaddle)
{
    gpr::EigenMatrix image_positions(5, 6);
    image_positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.05, 0.0,
        0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.8, 0.0, 0.0, 0.0,
        0.0, 0.0, 4.0, 0.0, 0.0;
    gpr::neb::NEBPath path(image_positions, 0.1);
    path.image(2).energy = 4.25;
    path.image(2).gradient.setConstant(-0.125);
    path.image(2).evaluated = true;

    const double before =
        path.reparametrizeByInverseDistanceGeodesicArcLengthKeepingImage(2, {},
                                                                         2);

    EXPECT_GT(before, 0.0);
    EXPECT_NEAR(path.image(2).positions(3), 2.0, 1.0e-15);
    EXPECT_DOUBLE_EQ(path.image(2).energy, 4.25);
    EXPECT_DOUBLE_EQ(path.image(2).gradient(0), -0.125);
    EXPECT_TRUE(path.image(2).evaluated);

    const double q_left_expected = 0.5 * (1.0 + 0.5);
    const double q_right_expected = 0.5 * (0.5 + 0.25);
    const double q_left = 1.0 / (path.image(1).positions.segment<3>(3) -
                                 path.image(1).positions.segment<3>(0))
                                    .norm();
    const double q_right = 1.0 / (path.image(3).positions.segment<3>(3) -
                                  path.image(3).positions.segment<3>(0))
                                     .norm();
    const double q_tol =
        std::numeric_limits<double>::epsilon() *
        static_cast<double>(image_positions.cols() + path.numImages());
    EXPECT_NEAR(q_left, q_left_expected, q_tol);
    EXPECT_NEAR(q_right, q_right_expected, q_tol);
    EXPECT_FALSE(path.image(1).evaluated);
    EXPECT_FALSE(path.image(3).evaluated);
}

TEST(NEBPathTest, InverseDistanceGeodesicReparametrizationLeavesUniformBand)
{
    gpr::EigenMatrix image_positions(5, 6);
    image_positions << 0.0, 0.0, 0.0, 1.0 / 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        1.0 / 0.8125, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 0.625, 0.0, 0.0, 0.0, 0.0,
        0.0, 1.0 / 0.4375, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 0.25, 0.0, 0.0;
    gpr::neb::NEBPath path(image_positions, 0.1);
    path.image(2).energy = 1.25;
    path.image(2).gradient.setConstant(0.5);
    path.image(2).evaluated = true;
    const Eigen::VectorXd before = path.image(2).positions;

    const double deviation =
        path.reparametrizeByInverseDistanceGeodesicArcLength(2);

    EXPECT_NEAR(deviation, 0.0,
                std::sqrt(std::numeric_limits<double>::epsilon()));
    EXPECT_TRUE(path.image(2).positions.isApprox(before));
    EXPECT_DOUBLE_EQ(path.image(2).energy, 1.25);
    EXPECT_DOUBLE_EQ(path.image(2).gradient(0), 0.5);
    EXPECT_TRUE(path.image(2).evaluated);
}

TEST(NEBPathTest, InverseDistanceGeodesicStepMatchesLinearizedInternalTarget)
{
    Eigen::VectorXd positions(9);
    positions << 0.0, 0.0, 0.0, 1.2, 0.1, 0.0, 0.2, 1.1, 0.3;
    Eigen::VectorXd step(9);
    step << 0.025, -0.010, 0.015, -0.018, 0.020, -0.012, 0.40, -0.30, 0.20;
    const std::vector<char> moving_atoms = {1, 1, 0};

    const Eigen::VectorXd moved =
        gpr::neb::NEBPath::inverseDistanceGeodesicStep(3, moving_atoms,
                                                       positions, step);

    EXPECT_TRUE(moved.segment<3>(6).isApprox(positions.segment<3>(6), 1.0e-14));
    for (int a = 0; a < 3; ++a) {
        for (int b = a + 1; b < 3; ++b) {
            const bool pair_active =
                moving_atoms[static_cast<std::size_t>(a)] ||
                moving_atoms[static_cast<std::size_t>(b)];
            if (!pair_active) continue;
            const Eigen::Vector3d Ra = positions.segment<3>(3 * a);
            const Eigen::Vector3d Rb = positions.segment<3>(3 * b);
            const Eigen::Vector3d d = Rb - Ra;
            const double r2 = d.squaredNorm();
            const double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
            const Eigen::Vector3d grad_a = inv_r3 * d;
            const Eigen::Vector3d grad_b = -grad_a;
            const double dq = (moving_atoms[static_cast<std::size_t>(a)]
                                   ? grad_a.dot(step.segment<3>(3 * a))
                                   : 0.0) +
                              (moving_atoms[static_cast<std::size_t>(b)]
                                   ? grad_b.dot(step.segment<3>(3 * b))
                                   : 0.0);
            const double q_target = 1.0 / std::sqrt(r2) + dq;
            const double q_moved =
                1.0 /
                (moved.segment<3>(3 * b) - moved.segment<3>(3 * a)).norm();
            const double q_tol =
                std::sqrt(std::numeric_limits<double>::epsilon()) *
                std::max(1.0, std::abs(q_target));
            EXPECT_NEAR(q_moved, q_target, q_tol);
        }
    }
}

TEST(NEBPathTest, InverseDistanceGeodesicInterpolationAveragesInternalDistance)
{
    Eigen::VectorXd left(6);
    left << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd right(6);
    right << 0.0, 0.0, 0.0, 4.0, 0.0, 0.0;

    const double alpha = 0.25;
    const Eigen::VectorXd middle =
        gpr::neb::NEBPath::inverseDistanceGeodesicInterpolate(2, {}, left,
                                                              right, alpha);

    const double q_left = 1.0;
    const double q_right = 0.25;
    const double q_expected = (1.0 - alpha) * q_left + alpha * q_right;
    const double q_middle =
        1.0 / (middle.segment<3>(3) - middle.segment<3>(0)).norm();

    EXPECT_NEAR(q_middle, q_expected, 1.0e-12);
    EXPECT_TRUE(gpr::neb::NEBPath::inverseDistanceGeodesicInterpolate(
                    2, {}, left, right, 0.0)
                    .isApprox(left, 1.0e-15));
    EXPECT_TRUE(gpr::neb::NEBPath::inverseDistanceGeodesicInterpolate(
                    2, {}, left, right, 1.0)
                    .isApprox(right, 1.0e-15));
}

TEST(NEBPathTest, MullerBrownPath)
{
    // Create a path between two Muller-Brown minima
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
        gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
        gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    gpr::neb::NEBPath path(min1, min2, 7, 0.1);
    ASSERT_EQ(path.numImages(), 9);

    // Evaluate energies on the Muller-Brown surface
    for (int i = 0; i < path.numImages(); ++i) {
        std::vector<double> xy = {path.image(i).positions(0),
                                  path.image(i).positions(1)};
        auto [e, g] = gpr::potentials::muller_brown_energy_gradient(xy);
        path.image(i).energy = e;
        path.image(i).gradient = Eigen::Map<Eigen::VectorXd>(g.data(), 2);
    }

    path.computeNEBForces();

    // Highest energy image should be between the two minima
    int hi = path.highestEnergyImageIndex();
    EXPECT_GT(path.image(hi).energy, path.image(0).energy)
        << "Barrier should be higher than endpoint";
}

// --- UA-NEB: anisotropic tangent projection (DOI 10.48550/arxiv.2605.24401) --
// These go through NEBPath::computeNEBForces, so they test the band force the
// optimizer actually uses rather than the projection helper in isolation.

namespace {

/// A three-image band with a definite gradient at the interior image.
gpr::neb::NEBPath makeBandWithGradients()
{
    Eigen::VectorXd a(3), b(3);
    a << 0.0, 0.0, 0.0;
    b << 1.0, 0.5, -0.25;
    gpr::neb::NEBPath path(a, b, 1);
    for (int i = 0; i < path.numImages(); ++i) {
        Eigen::VectorXd g(3);
        g << 0.3 * (i + 1), -0.7, 0.45 * (i + 1);
        path.image(i).gradient = g;
        path.image(i).energy = 0.1 * i * i;
        path.image(i).evaluated = true;
    }
    return path;
}

}  // namespace

TEST(NEBPathTest, ForceVarianceIsOffByDefault)
{
    gpr::neb::NEBPath path = makeBandWithGradients();
    EXPECT_FALSE(path.hasForceVariance(1));
    path.computeNEBForces();
    const Eigen::VectorXd baseline = path.nebForce(1);

    // An empty variance must not switch anything on.
    path.setForceVariance(1, Eigen::VectorXd());
    EXPECT_FALSE(path.hasForceVariance(1));
    path.computeNEBForces();
    EXPECT_EQ(path.nebForce(1), baseline) << "default band force must not move";
}

TEST(NEBPathTest, UniformForceVarianceReproducesTheClassicalBandForce)
{
    // A uniform Sigma is isotropic, so the anisotropic branch must agree with
    // the classical one; this is what makes the feature a generalisation
    // rather than a different method.
    gpr::neb::NEBPath path = makeBandWithGradients();
    path.computeNEBForces();
    const Eigen::VectorXd classical = path.nebForce(1);

    path.setForceVariance(1, Eigen::VectorXd::Constant(3, 0.037));
    ASSERT_TRUE(path.hasForceVariance(1));
    path.computeNEBForces();
    EXPECT_LT((path.nebForce(1) - classical).norm() /
                  std::max(1e-30, classical.norm()),
              1e-12);
}

TEST(NEBPathTest, AnisotropicForceVarianceChangesTheBandForce)
{
    gpr::neb::NEBPath path = makeBandWithGradients();
    path.computeNEBForces();
    const Eigen::VectorXd classical = path.nebForce(1);

    Eigen::VectorXd variance(3);
    variance << 1.0, 1e-3, 1e3;  // one well resolved direction, one not
    path.setForceVariance(1, variance);
    path.computeNEBForces();
    const Eigen::VectorXd ua = path.nebForce(1);

    EXPECT_GT((ua - classical).norm() / classical.norm(), 1e-3)
        << "anisotropy must actually steer the band";

    // The perpendicular part carries no tangent component in the Sigma^{-1}
    // metric. The spring acts along tau, so it has to be removed in that same
    // metric: stripping it with a Euclidean projection would also take a piece
    // of F_perp, which is Sigma^{-1}-orthogonal rather than Euclidean-
    // orthogonal to tau.
    const Eigen::VectorXd tau = path.tangentAt(1);
    Eigen::VectorXd w(3);
    for (Eigen::Index k = 0; k < 3; ++k)
        w(k) = tau(k) / variance(k);
    const Eigen::VectorXd perp = ua - tau * (w.dot(ua) / tau.dot(w));
    EXPECT_LT(std::fabs(w.dot(perp)) / (w.norm() * perp.norm()), 1e-10);
}

TEST(NEBPathTest, ClearingForceVarianceRestoresTheClassicalForce)
{
    gpr::neb::NEBPath path = makeBandWithGradients();
    path.computeNEBForces();
    const Eigen::VectorXd classical = path.nebForce(1);

    Eigen::VectorXd variance(3);
    variance << 1.0, 1e-4, 5.0;
    path.setForceVariance(1, variance);
    path.computeNEBForces();
    ASSERT_GT((path.nebForce(1) - classical).norm(), 1e-8);

    path.clearForceVariance();
    EXPECT_FALSE(path.hasForceVariance(1));
    path.computeNEBForces();
    EXPECT_EQ(path.nebForce(1), classical) << "must return bit-for-bit";
}

TEST(NEBPathTest, AnisotropicProjectionAppliesToTheClimbingImage)
{
    gpr::neb::NEBPath path = makeBandWithGradients();
    // The fixture energy rises along the band, so the interior image is not
    // a barrier. Climbing requires an energy strictly above the higher
    // endpoint.
    path.image(1).energy = 1.0;
    path.enableClimbingImage();
    ASSERT_TRUE(path.image(1).is_climbing);
    path.computeNEBForces();
    const Eigen::VectorXd classical = path.nebForce(1);

    // Uniform variance leaves the climbing force where it was.
    path.setForceVariance(1, Eigen::VectorXd::Constant(3, 2.0));
    path.computeNEBForces();
    EXPECT_LT((path.nebForce(1) - classical).norm() /
                  std::max(1e-30, classical.norm()),
              1e-12);

    Eigen::VectorXd variance(3);
    variance << 1.0, 1e-3, 1e2;
    path.setForceVariance(1, variance);
    path.computeNEBForces();
    EXPECT_GT((path.nebForce(1) - classical).norm() / classical.norm(), 1e-3);
}

TEST(NEBPathTest, ForceVarianceIgnoresOutOfRangeAndMismatchedSizes)
{
    gpr::neb::NEBPath path = makeBandWithGradients();
    path.computeNEBForces();
    const Eigen::VectorXd classical = path.nebForce(1);

    path.setForceVariance(-1, Eigen::VectorXd::Constant(3, 1.0));
    path.setForceVariance(99, Eigen::VectorXd::Constant(3, 1.0));
    // Wrong length for this image: the band force must not change.
    path.setForceVariance(1, Eigen::VectorXd::Constant(7, 1.0));
    path.computeNEBForces();
    EXPECT_EQ(path.nebForce(1), classical);
}

gpr::neb::NEBPath pathWithEnergies(const std::vector<double>& energies)
{
    const int n = static_cast<int>(energies.size());
    Eigen::VectorXd initial(1);
    Eigen::VectorXd final_state(1);
    initial << 0.0;
    final_state << static_cast<double>(n - 1);
    gpr::neb::NEBPath path(initial, final_state, n - 2, 1.0);
    for (int i = 0; i < n; ++i) {
        path.image(i).energy = energies[static_cast<std::size_t>(i)];
    }
    return path;
}

void stampSurrogateState(gpr::neb::NEBPath& path, double variance)
{
    const Eigen::Index dof = path.image(0).positions.size();
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = 1.0 + static_cast<double>(i);
        path.image(i).gradient = Eigen::VectorXd::Constant(dof, 0.25);
        path.image(i).evaluated = true;
        path.image(i).posterior_variance = variance;
        path.setForceVariance(i, Eigen::VectorXd::Constant(dof, variance));
    }
    path.computeNEBForces();
}

void expectClearedSurrogateState(const gpr::neb::NEBPath& path, int image)
{
    EXPECT_FALSE(path.image(image).evaluated) << image;
    EXPECT_DOUBLE_EQ(path.image(image).energy, 0.0) << image;
    EXPECT_TRUE(std::isinf(path.image(image).posterior_variance)) << image;
    EXPECT_GT(path.image(image).posterior_variance, 0.0) << image;
    EXPECT_FALSE(path.hasForceVariance(image)) << image;
    EXPECT_DOUBLE_EQ(path.nebForce(image).norm(), 0.0) << image;
}

double bondInverseDistance(const gpr::neb::NEBPath& path, int image)
{
    return 1.0 / (path.image(image).positions.segment<3>(3) -
                  path.image(image).positions.segment<3>(0))
                     .norm();
}

gpr::neb::NEBPath uniformInverseDistanceBand()
{
    gpr::EigenMatrix image_positions(5, 6);
    image_positions << 0.0, 0.0, 0.0, 1.0 / 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        1.0 / 0.8125, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 0.625, 0.0, 0.0, 0.0, 0.0,
        0.0, 1.0 / 0.4375, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 0.25, 0.0, 0.0;
    return gpr::neb::NEBPath(image_positions, 0.1);
}

std::vector<double> cumulativeRestFractions(const std::vector<double>& rest)
{
    std::vector<double> fraction(rest.size() + 1, 0.0);
    double total = 0.0;
    for (double length: rest)
        total += length;
    for (std::size_t i = 0; i < rest.size(); ++i) {
        fraction[i + 1] = fraction[i] + rest[i] / total;
    }
    fraction.back() = 1.0;
    return fraction;
}

TEST(NEBPathTest, HighestEnergyImageSkipsNanAndKeepsTheHigherFiniteImage)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // A NaN seed is not a candidate, so the later finite plateau is visible
    // even though no image is a strict local maximum.
    {
        const gpr::neb::NEBPath path =
            pathWithEnergies({0.0, nan, 1.0, 3.0, 3.0, 0.0});
        std::feclearexcept(FE_INVALID);
        EXPECT_EQ(path.highestEnergyImageIndex(), 3);
        EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
    }

    // The strict local maximum at image 3 is below the plateau at image 5.
    {
        gpr::neb::NEBPath path =
            pathWithEnergies({0.0, nan, 0.0, 2.0, 0.0, 5.0, 5.0, 0.0});
        EXPECT_EQ(path.highestEnergyImageIndex(), 5);
        EXPECT_EQ(path.highestEnergyImageIndexPreferring(3), 5);
        EXPECT_EQ(path.highestLocalMaximumImageIndex(), 3);
        EXPECT_EQ(path.highestLocalMaximumImageIndexPreferring(3), 3);
        path.image(3).is_climbing = true;
        path.enableClimbingImage();
        EXPECT_TRUE(path.image(5).is_climbing);
        EXPECT_FALSE(path.image(3).is_climbing);
        EXPECT_FALSE(path.image(1).is_climbing);
    }

    // No finite interior energy. +infinity is not a candidate either, so a
    // finite image past it still wins.
    {
        gpr::neb::NEBPath path = pathWithEnergies({1.0, nan, nan, 0.0});
        EXPECT_EQ(path.highestEnergyImageIndex(), -1);
        EXPECT_EQ(path.highestEnergyImageIndexPreferring(1), -1);
        path.image(1).is_climbing = true;
        path.enableClimbingImage();
        EXPECT_FALSE(path.image(1).is_climbing);
        EXPECT_FALSE(path.image(2).is_climbing);
    }
    {
        const double inf = std::numeric_limits<double>::infinity();
        gpr::neb::NEBPath path = pathWithEnergies({0.0, inf, 1.5, 0.0});
        std::feclearexcept(FE_INVALID);
        EXPECT_EQ(path.highestEnergyImageIndex(), 2);
        EXPECT_EQ(path.highestEnergyImageIndexPreferring(1), 2);
        EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
    }

    // A strict local maximum that is the unique highest energy still wins,
    // including when another interior energy is NaN.
    {
        const gpr::neb::NEBPath path =
            pathWithEnergies({0.0, nan, 1.0, 4.0, 1.0, 0.0});
        EXPECT_EQ(path.highestEnergyImageIndex(), 3);
    }

    // At a tie the strict local maximum wins over an earlier plateau, and
    // the lowest index wins between two strict maxima.
    {
        const gpr::neb::NEBPath plateau_then_peak =
            pathWithEnergies({0.0, 5.0, 5.0, 1.0, 5.0, 1.0, 0.0});
        EXPECT_EQ(plateau_then_peak.highestEnergyImageIndex(), 4);
        const gpr::neb::NEBPath two_peaks =
            pathWithEnergies({0.0, 1.0, 3.0, 1.0, 3.0, 1.0, 0.0});
        EXPECT_EQ(two_peaks.highestEnergyImageIndex(), 2);
    }

    // Negative energies are candidates. The highest interior value wins
    // when the top of the band is a plateau rather than a strict maximum.
    {
        const gpr::neb::NEBPath path =
            pathWithEnergies({0.0, -1.0, -0.2, -0.2, 0.0});
        EXPECT_EQ(path.highestEnergyImageIndex(), 2);
    }
}

TEST(NEBPathTest, ReparametrizationDropsVarianceOfMovedImages)
{
    const double variance = 0.25;
    gpr::EigenMatrix image_positions(5, 1);
    image_positions << 0.0, 0.1, 1.0, 1.2, 4.0;

    {
        gpr::neb::NEBPath path(image_positions, 0.1);
        stampSurrogateState(path, variance);
        ASSERT_GT(path.nebForce(1).norm(), 0.0);
        ASSERT_GT(path.reparametrizeByArcLength(), 0.0);
        EXPECT_NEAR(path.image(1).positions(0), 1.0, 1.0e-12);
        EXPECT_NEAR(path.image(2).positions(0), 2.0, 1.0e-12);
        EXPECT_NEAR(path.image(3).positions(0), 3.0, 1.0e-12);
        for (const int image: {1, 2, 3}) {
            expectClearedSurrogateState(path, image);
        }
        EXPECT_DOUBLE_EQ(path.image(0).posterior_variance, variance);
        EXPECT_DOUBLE_EQ(path.image(4).posterior_variance, variance);
        EXPECT_TRUE(path.hasForceVariance(0));
        EXPECT_TRUE(path.hasForceVariance(4));
    }

    {
        gpr::neb::NEBPath path(image_positions, 0.1);
        stampSurrogateState(path, variance);
        path.image(2).energy = 3.5;
        path.image(2).gradient(0) = -0.25;
        ASSERT_GT(path.reparametrizeByArcLengthKeepingImage(2), 0.0);
        EXPECT_NEAR(path.image(1).positions(0), 0.5, 1.0e-12);
        EXPECT_NEAR(path.image(2).positions(0), 1.0, 1.0e-15);
        EXPECT_NEAR(path.image(3).positions(0), 2.5, 1.0e-12);
        EXPECT_DOUBLE_EQ(path.image(2).energy, 3.5);
        EXPECT_DOUBLE_EQ(path.image(2).gradient(0), -0.25);
        EXPECT_TRUE(path.image(2).evaluated);
        EXPECT_DOUBLE_EQ(path.image(2).posterior_variance, variance);
        EXPECT_TRUE(path.hasForceVariance(2));
        expectClearedSurrogateState(path, 1);
        expectClearedSurrogateState(path, 3);
    }

    {
        gpr::neb::NEBPath path = uniformInverseDistanceBand();
        stampSurrogateState(path, variance);
        const double force = path.nebForce(1).norm();
        const Eigen::VectorXd position = path.image(1).positions;
        EXPECT_NEAR(path.reparametrizeByInverseDistanceGeodesicArcLength(2),
                    0.0, std::sqrt(std::numeric_limits<double>::epsilon()));
        EXPECT_TRUE(path.image(1).positions.isApprox(position, 0.0));
        EXPECT_TRUE(path.image(1).evaluated);
        EXPECT_DOUBLE_EQ(path.image(1).posterior_variance, variance);
        EXPECT_TRUE(path.hasForceVariance(1));
        EXPECT_DOUBLE_EQ(path.nebForce(1).norm(), force);
    }

    {
        gpr::EigenMatrix moving(5, 6);
        moving << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 3.5, 0.0, 0.0, 0.0,
            0.0, 0.0, 4.0, 0.0, 0.0;
        gpr::neb::NEBPath path(moving, 0.1);
        stampSurrogateState(path, variance);
        ASSERT_GT(path.reparametrizeByInverseDistanceGeodesicArcLength(2), 0.0);
        for (const int image: {1, 2, 3}) {
            expectClearedSurrogateState(path, image);
        }
        EXPECT_DOUBLE_EQ(path.image(0).posterior_variance, variance);
        EXPECT_TRUE(path.hasForceVariance(0));
        EXPECT_DOUBLE_EQ(path.image(4).posterior_variance, variance);
        EXPECT_TRUE(path.hasForceVariance(4));
    }
}

TEST(NEBPathTest,
     InverseDistanceGeodesicReparametrizationHonorsSpringRestLengths)
{
    const std::vector<double> rest = {1.0, 3.0, 1.0, 1.0};
    const std::vector<double> fraction = cumulativeRestFractions(rest);
    const double q_tol = 1.0e-12;

    {
        gpr::neb::NEBPath path = uniformInverseDistanceBand();
        const double q0 = bondInverseDistance(path, 0);
        const double q_end = bondInverseDistance(path, path.numImages() - 1);
        path.setSpringRestLengths(rest);
        ASSERT_GT(path.reparametrizeByInverseDistanceGeodesicArcLength(2), 0.0);
        for (int i = 1; i <= 3; ++i) {
            const double q_expected =
                q0 + fraction[static_cast<std::size_t>(i)] * (q_end - q0);
            EXPECT_NEAR(bondInverseDistance(path, i), q_expected, q_tol) << i;
        }
        const double q_equal = q0 + 0.5 * (q_end - q0);
        EXPECT_GT(std::abs(bondInverseDistance(path, 2) - q_equal), 1.0e-3);
    }

    {
        gpr::neb::NEBPath path = uniformInverseDistanceBand();
        const double q0 = bondInverseDistance(path, 0);
        const double q_anchor = bondInverseDistance(path, 2);
        const double q_end = bondInverseDistance(path, path.numImages() - 1);
        path.setSpringRestLengths(rest);
        const double variance = 0.25;
        stampSurrogateState(path, variance);
        const Eigen::VectorXd anchor = path.image(2).positions;
        ASSERT_GT(
            path.reparametrizeByInverseDistanceGeodesicArcLengthKeepingImage(
                2, {}, 2),
            0.0);
        EXPECT_TRUE(path.image(2).positions.isApprox(anchor, 0.0));
        EXPECT_DOUBLE_EQ(path.image(2).posterior_variance, variance);
        EXPECT_TRUE(path.hasForceVariance(2));
        EXPECT_TRUE(path.image(2).evaluated);

        const double left = q0 - q_anchor;
        const double c_anchor = fraction[2];
        const double q_left = q0 - (fraction[1] / c_anchor) * left;
        EXPECT_NEAR(bondInverseDistance(path, 1), q_left, q_tol);
        EXPECT_GT(std::abs(q_left - 0.8125), 1.0e-3);

        const double right = q_anchor - q_end;
        const double q_right =
            q_anchor - ((fraction[3] - fraction[2]) / (1.0 - c_anchor)) * right;
        EXPECT_NEAR(bondInverseDistance(path, 3), q_right, q_tol);
        expectClearedSurrogateState(path, 1);
        expectClearedSurrogateState(path, 3);
    }

    // Equal rest lengths are equal q-spacing, so a band that already has
    // that spacing is left where it is, variance included.
    {
        gpr::neb::NEBPath path = uniformInverseDistanceBand();
        path.setSpringRestLengths({1.0, 1.0, 1.0, 1.0});
        const double variance = 0.125;
        stampSurrogateState(path, variance);
        const Eigen::VectorXd position = path.image(2).positions;
        EXPECT_NEAR(path.reparametrizeByInverseDistanceGeodesicArcLength(2),
                    0.0, std::sqrt(std::numeric_limits<double>::epsilon()));
        EXPECT_TRUE(path.image(2).positions.isApprox(position, 0.0));
        EXPECT_DOUBLE_EQ(path.image(2).posterior_variance, variance);
        EXPECT_TRUE(path.hasForceVariance(2));
        EXPECT_TRUE(path.image(2).evaluated);
    }
}

TEST(NEBPathTest, PeriodicChordTakesTheShortImageAndHoldsFixedAtoms)
{
    Eigen::VectorXd reactant(6), product(6);
    reactant << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    product << 4.0, 0.0, 0.0, -1.2, 0.0, 0.0;
    std::array<double, 9> cell{};
    cell[0] = 4.0;

    gpr::neb::NEBPath path(reactant, product, 1, 1.0);
    path.setPeriodicCell(cell);
    path.setMovingAtoms({0, 1});
    path.interpolateFromEndpoints();

    EXPECT_NEAR(path.image(1).positions(0), 0.0, 1.0e-12);
    EXPECT_NEAR(path.image(1).positions(3), 2.0, 1.0e-12);
    EXPECT_GT(std::abs(0.5 * (reactant(3) + product(3)) - 2.0), 1.0);
}

TEST(NEBPathTest, PeriodicProductSitsOnTheReactantMinimumImage)
{
    Eigen::VectorXd reactant(3), product(3);
    reactant << 0.2, 1.0, 2.0;
    product << 9.7, 1.0, 2.0;
    std::array<double, 9> cell{};
    cell[0] = cell[4] = cell[8] = 10.0;
    gpr::neb::NEBPath path(reactant, product, 3, 1.0);
    path.setPeriodicCell(cell);
    path.interpolateFromEndpoints();

    // 9.7 - 0.2 = 9.5 A across the cell, 0.5 A the other way. The product
    // stored for the Cartesian residual is the short image, 0.2 - 0.5.
    EXPECT_NEAR(path.image(path.numImages() - 1).positions(0), -0.3, 1.0e-12);
    EXPECT_NEAR(path.image(path.numImages() - 1).positions(1), 1.0, 1.0e-12);
    EXPECT_NEAR(path.image(1).positions(0), 0.075, 1.0e-12);
    // An endpoint that is already the minimum image is left unchanged.
    Eigen::VectorXd near(3);
    near << 0.7, 1.0, 2.0;
    gpr::neb::NEBPath open(reactant, near, 1, 1.0);
    open.setPeriodicCell(cell);
    open.interpolateFromEndpoints();
    EXPECT_NEAR(open.image(open.numImages() - 1).positions(0), 0.7, 0.0);
}

TEST(NEBPathTest, PeriodicTangentAndSpringUseTheMinimumImage)
{
    gpr::EigenMatrix images(3, 6);
    images.row(0) << 0.0, 0.0, 0.0, 3.6, 0.0, 0.0;
    images.row(1) << 0.0, 0.0, 0.0, 0.2, 0.0, 0.0;
    images.row(2) << 0.0, 0.0, 0.0, 0.8, 0.0, 0.0;
    gpr::neb::NEBPath path(images, 1.0);
    std::array<double, 9> cell{};
    cell[0] = 4.0;
    path.setPeriodicCell(cell);
    path.setMovingAtoms({0, 1});
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = static_cast<double>(2 - i);
        path.image(i).gradient = Eigen::VectorXd::Zero(6);
        path.image(i).gradient(0) = 5.0;
        path.image(i).evaluated = true;
    }
    path.computeNEBForces();

    const Eigen::VectorXd tau = path.tangentAt(1);
    EXPECT_NEAR(tau(3), 1.0, 1.0e-12);
    EXPECT_NEAR(tau(0), 0.0, 1.0e-12);
    // Both legs are 0.6 A on the minimum image. The Cartesian leg from 3.6
    // to 0.2 is 3.4 A, and that spring would exceed 2 eV/A.
    EXPECT_LT(path.nebForce(1).norm(), 0.5);
    EXPECT_NEAR(path.nebForce(1)(0), 0.0, 1.0e-12);
    EXPECT_NEAR(path.image(1).positions(0), 0.0, 1.0e-15);
}

TEST(NEBPathTest, FreeCrystalTangentDropsANetTranslation)
{
    gpr::EigenMatrix images(3, 6);
    images.row(0) << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    images.row(1) << 0.4, 0.0, 0.0, 1.6, 0.0, 0.0;
    images.row(2) << 0.8, 0.0, 0.0, 2.0, 0.0, 0.0;
    gpr::neb::NEBPath path(images, 1.0);
    std::array<double, 9> cell{};
    cell[0] = 6.0;
    cell[4] = 6.0;
    cell[8] = 6.0;
    path.setPeriodicCell(cell);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = static_cast<double>(i);
        path.image(i).gradient = Eigen::VectorXd::Zero(6);
        path.image(i).evaluated = true;
    }
    EXPECT_LT(path.tangentAt(1).norm(), 1.0e-12);
    path.computeNEBForces();
    EXPECT_LT(path.nebForce(1).norm(), 1.0e-12);
}

Eigen::VectorXd asymmetricMolecule()
{
    Eigen::VectorXd geometry(12);
    geometry << 0.0, 0.0, 0.0, 1.2, 0.1, 0.0, -0.2, 1.7, 0.1, 0.3, -0.4, 2.1;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (int atom = 0; atom < 4; ++atom)
        center += geometry.segment<3>(3 * atom) / 4.0;
    for (int atom = 0; atom < 4; ++atom)
        geometry.segment<3>(3 * atom) -= center;
    return geometry;
}

Eigen::VectorXd transformMolecularVector(const Eigen::VectorXd& vector,
                                         const Eigen::Matrix3d& rotation,
                                         const Eigen::Vector3d& translation)
{
    Eigen::VectorXd transformed(vector.size());
    for (Eigen::Index atom = 0; atom < vector.size() / 3; ++atom)
        transformed.segment<3>(3 * atom) =
            rotation * vector.segment<3>(3 * atom) + translation;
    return transformed;
}

double orientedTetrahedronVolume(const Eigen::VectorXd& geometry)
{
    const Eigen::Vector3d a = geometry.segment<3>(3) - geometry.head<3>();
    const Eigen::Vector3d b = geometry.segment<3>(6) - geometry.head<3>();
    const Eigen::Vector3d c = geometry.segment<3>(9) - geometry.head<3>();
    return a.dot(b.cross(c)) / 6.0;
}

TEST(NEBPathTest, MolecularRigidPolicyRequiresExplicitEligiblePath)
{
    const Eigen::VectorXd seed = asymmetricMolecule();
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::VectorXd transformed = transformMolecularVector(
        seed, rotation, Eigen::Vector3d(2.0, -1.0, 3.0));
    gpr::neb::NEBPath path(seed, transformed, 1);
    const Eigen::VectorXd before = path.image(1).positions;
    EXPECT_FALSE(path.molecularRigidMotion());
    path.alignMolecularFrames();
    EXPECT_TRUE((path.image(1).positions.array() == before.array()).all());
    EXPECT_TRUE((path.alignMolecularGeometry(seed, transformed).array() ==
                 transformed.array())
                    .all());
    Eigen::VectorXd step = Eigen::VectorXd::Ones(seed.size());
    path.projectPhysicalVector(seed, step);
    EXPECT_TRUE((step.array() == 1.0).all());

    path.setMolecularRigidMotion(true);
    EXPECT_TRUE(path.molecularRigidMotion());
    path.setMovingAtoms({1, 0, 1, 1});
    EXPECT_FALSE(path.molecularRigidMotion());
    path.projectPhysicalVector(seed, step);
    EXPECT_TRUE((step.array() == 1.0).all());
    EXPECT_TRUE((path.alignMolecularGeometry(seed, transformed).array() ==
                 transformed.array())
                    .all());
    path.setMovingAtoms({1, 1, 1, 1});
    EXPECT_TRUE(path.molecularRigidMotion());
    std::array<double, 9> cell{};
    cell[0] = cell[4] = cell[8] = 12.0;
    path.setPeriodicCell(cell);
    EXPECT_FALSE(path.molecularRigidMotion());
    path.projectPhysicalVector(seed, step);
    EXPECT_TRUE((step.array() == 1.0).all());
    EXPECT_TRUE((path.alignMolecularGeometry(seed, transformed).array() ==
                 transformed.array())
                    .all());
}

TEST(NEBPathTest, MolecularAlignmentPreservesCorrespondenceAndChirality)
{
    const Eigen::VectorXd seed = asymmetricMolecule();
    gpr::neb::NEBPath path(seed, seed, 1);
    path.setMolecularRigidMotion(true);
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(1.1, Eigen::Vector3d(1.0, 2.0, -3.0).normalized())
            .toRotationMatrix();
    const Eigen::VectorXd transformed = transformMolecularVector(
        seed, rotation, Eigen::Vector3d(-3.0, 2.0, 1.0));
    EXPECT_NEAR((path.alignMolecularGeometry(seed, transformed) - seed).norm(),
                0.0, 1e-12);

    Eigen::VectorXd reflected = seed;
    for (int atom = 0; atom < 4; ++atom)
        reflected(3 * atom) *= -1.0;
    const Eigen::VectorXd aligned =
        path.alignMolecularGeometry(seed, reflected);
    EXPECT_NEAR(orientedTetrahedronVolume(aligned),
                -orientedTetrahedronVolume(seed), 1e-12);
    EXPECT_GT((aligned - seed).norm(), 0.1);
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            EXPECT_NEAR(
                (aligned.segment<3>(3 * i) - aligned.segment<3>(3 * j)).norm(),
                (seed.segment<3>(3 * i) - seed.segment<3>(3 * j)).norm(),
                1e-12);
        }
    }
    Eigen::VectorXd swapped = seed;
    swapped.head<3>() = seed.segment<3>(3);
    swapped.segment<3>(3) = seed.head<3>();
    EXPECT_GT((path.alignMolecularGeometry(seed, swapped) - seed).norm(), 0.1);
}

TEST(NEBPathTest, RigidOnlyMolecularSeedsCollapseAndInvalidateChangedFrames)
{
    const Eigen::VectorXd seed = asymmetricMolecule();
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(0.9, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Eigen::VectorXd transformed = transformMolecularVector(
        seed, rotation, Eigen::Vector3d(3.0, -4.0, 2.0));
    gpr::EigenMatrix images(4, seed.size());
    images.row(0) = seed.transpose();
    images.row(1) = seed.transpose();
    images.row(2) = transformed.transpose();
    // The final frame is a proper rotation of the same geometry.
    images.row(3) = transformMolecularVector(seed, rotation.transpose(),
                                             Eigen::Vector3d(-2.0, 1.0, 0.5))
                        .transpose();
    gpr::neb::NEBPath path(images, 1.0);
    stampSurrogateState(path, 0.125);
    path.setMolecularRigidMotion(true);
    path.alignMolecularFrames();
    EXPECT_TRUE(path.image(0).evaluated);
    EXPECT_TRUE(path.image(1).evaluated);
    EXPECT_DOUBLE_EQ(path.image(1).energy, 2.0);
    EXPECT_DOUBLE_EQ(path.image(1).posterior_variance, 0.125);
    EXPECT_TRUE(path.hasForceVariance(1));
    expectClearedSurrogateState(path, 2);
    expectClearedSurrogateState(path, 3);
    EXPECT_DOUBLE_EQ(path.image(2).gradient.norm(), 0.0);
    for (int i = 0; i < path.numImages(); ++i) {
        EXPECT_TRUE((path.image(i).positions.array() == seed.array()).all());
        path.image(i).gradient.setZero();
        path.image(i).energy = 0.0;
    }
    EXPECT_DOUBLE_EQ(path.maxSpacingDeviation(), 0.0);
    path.computeNEBForces();
    EXPECT_DOUBLE_EQ(path.nebForce(1).norm(), 0.0);
    EXPECT_DOUBLE_EQ(path.nebForce(2).norm(), 0.0);
}

TEST(NEBPathTest, MolecularTangentsForcesAndSpacingAreFrameCovariant)
{
    const Eigen::VectorXd seed = asymmetricMolecule();
    const std::array<double, 4> scales{1.0, 1.1, 1.4, 1.6};
    const std::array<double, 4> energies{0.0, 2.0, 1.0, 0.0};
    std::array<Eigen::Matrix3d, 4> rotations;
    gpr::EigenMatrix original(4, seed.size()), transformed(4, seed.size());
    for (int i = 0; i < 4; ++i) {
        rotations[i] = Eigen::AngleAxisd(
                           0.4 * i, Eigen::Vector3d(1.0, 2.0, 3.0).normalized())
                           .toRotationMatrix();
        original.row(i) = scales[i] * seed.transpose();
        transformed.row(i) = transformMolecularVector(
                                 scales[i] * seed, rotations[i],
                                 Eigen::Vector3d(2.0 * i, -0.3 * i, 1.0 + i))
                                 .transpose();
    }
    gpr::neb::NEBPath reference(original, 0.7), path(transformed, 0.7);
    reference.setMolecularRigidMotion(true);
    path.setMolecularRigidMotion(true);
    for (int i = 0; i < 4; ++i) {
        Eigen::VectorXd gradient = 0.2 * seed;
        const Eigen::Vector3d pair = seed.head<3>() - seed.segment<3>(3);
        gradient.head<3>() += 0.3 * pair;
        gradient.segment<3>(3) -= 0.3 * pair;
        reference.image(i).gradient = gradient;
        path.image(i).gradient = transformMolecularVector(
            gradient, rotations[i], Eigen::Vector3d::Zero());
        reference.image(i).energy = path.image(i).energy = energies[i];
    }
    reference.computeNEBForces();
    path.computeNEBForces();
    EXPECT_GT(reference.nebForce(1).norm(), 0.1);
    EXPECT_NEAR(path.maxSpacingDeviation(), reference.maxSpacingDeviation(),
                1e-12);
    for (int i = 1; i < 3; ++i) {
        EXPECT_NEAR(
            (path.tangentAt(i) -
             transformMolecularVector(reference.tangentAt(i), rotations[i],
                                      Eigen::Vector3d::Zero()))
                .norm(),
            0.0, 1e-12);
        EXPECT_NEAR((path.nebForce(i) - transformMolecularVector(
                                            reference.nebForce(i), rotations[i],
                                            Eigen::Vector3d::Zero()))
                        .norm(),
                    0.0, 1e-12);
    }
    ASSERT_GT(path.reparametrizeByArcLength(), 0.0);
    for (int i = 1; i < 3; ++i) {
        const Eigen::VectorXd expected = (1.0 + 0.2 * i) * seed;
        EXPECT_NEAR(
            (path.alignMolecularGeometry(expected, path.image(i).positions) -
             expected)
                .norm(),
            0.0, 1e-12);
    }
    EXPECT_NEAR(path.maxSpacingDeviation(), 0.0, 1e-12);
}

namespace {

// Four images in the plane: coordinate 0 carries the reaction, coordinate 1
// is a spectator. The energies rise along the band, so every interior
// tangent is the forward chord and no image climbs.
gpr::neb::NEBPath spectatorBand(double spring_constant)
{
    Eigen::VectorXd initial(2), final_state(2);
    initial << 0.0, 0.0;
    final_state << 3.0, 0.0;
    gpr::neb::NEBPath path(initial, final_state, 2, spring_constant);
    path.setSpringBounds(spring_constant, spring_constant);
    path.setEnergyWeightedSprings(false);
    path.image(1).positions << 0.8, 0.3;
    path.image(2).positions << 2.0, -0.2;
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = static_cast<double>(i);
        path.image(i).gradient = Eigen::VectorXd::Zero(2);
    }
    path.image(1).gradient << 0.7, -0.4;
    path.image(2).gradient << -0.2, 0.9;
    return path;
}

}  // namespace

TEST(NEBPathTest, SpringCoordinatesCarryTheSpringAndSpectatorsTheTrueForce)
{
    const double k = 2.0;
    auto path = spectatorBand(k);
    path.setSpringCoordinates({0});
    path.computeNEBForces();

    // Image 1: the tangent is the whole forward chord, the spring reads
    // the reaction coordinate alone and pushes along it alone.
    Eigen::Vector2d chord(2.0 - 0.8, -0.2 - 0.3);
    const Eigen::Vector2d tau = chord.normalized();
    const Eigen::Vector2d gradient(0.7, -0.4);
    const Eigen::Vector2d perpendicular = -gradient + gradient.dot(tau) * tau;
    const double spring = k * ((2.0 - 0.8) - (0.8 - 0.0));
    EXPECT_NEAR(path.nebForce(1)(0), perpendicular(0) + spring, 1e-14);
    EXPECT_NEAR(path.nebForce(1)(1), perpendicular(1), 1e-14);

    // The default spring reads the whole chord and pushes the spectator.
    auto whole = spectatorBand(k);
    whole.computeNEBForces();
    const double whole_spring =
        k * (chord.norm() - Eigen::Vector2d(0.8, 0.3).norm());
    EXPECT_NEAR(whole.nebForce(1)(1), perpendicular(1) + whole_spring * tau(1),
                1e-14);
    EXPECT_GT(std::abs(whole.nebForce(1)(1) - path.nebForce(1)(1)), 1e-2);
}

TEST(NEBPathTest, SpringCoordinatesBalanceOnTheirOwnDisplacement)
{
    auto path = spectatorBand(2.0);
    // Equal steps of the reaction coordinate, unequal whole chords, and a
    // gradient along the tangent: the band is stationary on the spring
    // coordinates and is not on the whole chord.
    path.image(1).positions << 1.0, 0.3;
    path.image(2).positions << 2.0, -0.2;
    const Eigen::Vector2d tau =
        Eigen::Vector2d(2.0 - 1.0, -0.2 - 0.3).normalized();
    path.image(1).gradient = 0.6 * tau;
    path.setSpringCoordinates({0});
    path.computeNEBForces();
    EXPECT_NEAR(path.nebForce(1).norm(), 0.0, 1e-14);

    path.setSpringCoordinates({});
    path.computeNEBForces();
    EXPECT_GT(path.nebForce(1).norm(), 1e-2);
}

TEST(NEBPathTest, EverySpringCoordinateReproducesTheWholeChord)
{
    auto restricted = spectatorBand(2.0);
    auto whole = spectatorBand(2.0);
    restricted.setSpringCoordinates({1, 0});
    restricted.computeNEBForces();
    whole.computeNEBForces();
    for (int i = 1; i <= 2; ++i)
        EXPECT_NEAR((restricted.nebForce(i) - whole.nebForce(i)).norm(), 0.0,
                    1e-14);
    EXPECT_EQ(restricted.springCoordinates(),
              (std::vector<Eigen::Index>{0, 1}));
}

TEST(NEBPathTest, SpringWeightScalesTheForceAndDropsOutAtZero)
{
    const double k = 2.0;
    auto full = spectatorBand(k);
    full.setSpringCoordinates({0, 1}, {1.0, 1.0});
    full.computeNEBForces();
    auto plain = spectatorBand(k);
    plain.computeNEBForces();
    EXPECT_NEAR((full.nebForce(1) - plain.nebForce(1)).norm(), 0.0, 1e-14);
    EXPECT_TRUE(full.springWeights().empty());

    // Weight 0 on the spectator is the spring on the reaction coordinate.
    auto dropped = spectatorBand(k);
    dropped.setSpringCoordinates({1, 0}, {0.0, 1.0});
    dropped.computeNEBForces();
    auto reaction = spectatorBand(k);
    reaction.setSpringCoordinates({0});
    reaction.computeNEBForces();
    EXPECT_NEAR((dropped.nebForce(1) - reaction.nebForce(1)).norm(), 0.0,
                1e-14);
    EXPECT_EQ(dropped.springCoordinates(), (std::vector<Eigen::Index>{0, 1}));
    ASSERT_EQ(dropped.springWeights().size(), 2u);
    EXPECT_DOUBLE_EQ(dropped.springWeights()[0], 1.0);
    EXPECT_DOUBLE_EQ(dropped.springWeights()[1], 0.0);

    // A fractional spectator weight sits between those two forces.
    const double w = 0.25;
    auto scaled = spectatorBand(k);
    scaled.setSpringCoordinates({0, 1}, {1.0, w});
    scaled.computeNEBForces();
    Eigen::Vector2d chord(2.0 - 0.8, -0.2 - 0.3);
    const Eigen::Vector2d tau = chord.normalized();
    const Eigen::Vector2d gradient(0.7, -0.4);
    const Eigen::Vector2d perpendicular = -gradient + gradient.dot(tau) * tau;
    const double d_plus = std::sqrt(1.2 * 1.2 + w * 0.5 * 0.5);
    const double d_minus = std::sqrt(0.8 * 0.8 + w * 0.3 * 0.3);
    const double spring = k * (d_plus - d_minus);
    const double restricted = std::sqrt(tau(0) * tau(0) + w * tau(1) * tau(1));
    EXPECT_NEAR(scaled.nebForce(1)(0),
                perpendicular(0) + spring * tau(0) / restricted, 1e-12);
    EXPECT_NEAR(scaled.nebForce(1)(1),
                perpendicular(1) + spring * w * tau(1) / restricted, 1e-12);
    EXPECT_GT(std::abs(scaled.nebForce(1)(1) - reaction.nebForce(1)(1)), 1e-6);
    EXPECT_GT(std::abs(plain.nebForce(1)(1) - scaled.nebForce(1)(1)), 1e-6);
    EXPECT_THROW(scaled.setSpringCoordinates({0, 1}, {1.0}),
                 std::invalid_argument);
    EXPECT_THROW(scaled.setSpringCoordinates({0}, {-1.0}),
                 std::invalid_argument);
}

TEST(NEBPathTest, SpringCoordinatesWithoutTangentComponentCarryNoSpring)
{
    auto path = spectatorBand(2.0);
    // The forward chord of image 1 has no component on coordinate 1.
    path.image(1).positions << 0.8, 0.3;
    path.image(2).positions << 2.0, 0.3;
    path.setSpringCoordinates({1});
    path.computeNEBForces();
    const Eigen::Vector2d gradient(0.7, -0.4);
    EXPECT_NEAR(path.nebForce(1)(0), 0.0, 1e-14);
    EXPECT_NEAR(path.nebForce(1)(1), -gradient(1), 1e-14);
}

namespace {

// Three interior images on the x axis of E = slope x + k y^2 / 2, with
// image 1 moved off the axis by `offset`. No springs act.
gpr::neb::NEBPath slopedBand(double slope, double curvature, double spacing,
                             double offset)
{
    Eigen::VectorXd initial(2), final_state(2);
    initial << 0.0, 0.0;
    final_state << 4.0 * spacing, 0.0;
    gpr::neb::NEBPath path(initial, final_state, 3, 0.0);
    path.setSpringBounds(0.0, 0.0);
    path.setEnergyWeightedSprings(false);
    path.image(1).positions(1) = offset;
    for (int i = 0; i < path.numImages(); ++i) {
        const double x = path.image(i).positions(0);
        const double y = path.image(i).positions(1);
        path.image(i).energy = slope * x + 0.5 * curvature * y * y;
        path.image(i).gradient.resize(2);
        path.image(i).gradient << slope, curvature * y;
    }
    return path;
}

}  // namespace

TEST(NEBPathTest, TangentStiffnessIsTheParallelGradientOverTheChord)
{
    const double slope = 0.6, curvature = 0.25, spacing = 0.35;
    auto rising = slopedBand(slope, curvature, spacing, 0.0);
    EXPECT_NEAR(rising.tangentStiffness(1), slope / spacing, 1e-14);
    EXPECT_NEAR(rising.tangentStiffness(2), slope / spacing, 1e-14);
    // A falling profile takes the backward chord and gives the same sign.
    auto falling = slopedBand(-slope, curvature, spacing, 0.0);
    EXPECT_NEAR(falling.tangentStiffness(1), slope / spacing, 1e-14);
    // A climbing image reflects the parallel force and carries it twice.
    rising.image(2).is_climbing = true;
    EXPECT_NEAR(rising.tangentStiffness(2), 2.0 * slope / spacing, 1e-14);
    EXPECT_DOUBLE_EQ(rising.tangentStiffness(0), 0.0);
    EXPECT_DOUBLE_EQ(rising.tangentStiffness(4), 0.0);
}

TEST(NEBPathTest, TangentStiffnessAddsToTheCurvatureAcrossThePath)
{
    // The force of image 1 across the path falls with its own offset at
    // the rate curvature + slope / spacing: three times the curvature of
    // the surface here, which is what a Newton step on the surface alone
    // would miss.
    const double slope = 0.6, curvature = 0.25, spacing = 0.35;
    const double offset = 1e-5;
    auto up = slopedBand(slope, curvature, spacing, offset);
    auto down = slopedBand(slope, curvature, spacing, -offset);
    up.computeNEBForces();
    down.computeNEBForces();
    const double rate =
        (up.nebForce(1)(1) - down.nebForce(1)(1)) / (2.0 * offset);
    auto on_axis = slopedBand(slope, curvature, spacing, 0.0);
    EXPECT_NEAR(-rate, curvature + on_axis.tangentStiffness(1), 1e-8);
    EXPECT_GT(on_axis.tangentStiffness(1), 2.0 * curvature);
}

TEST(NEBPathTest, SpringCoordinatesRejectRepeatedAndForeignIndices)
{
    auto path = spectatorBand(2.0);
    EXPECT_THROW(path.setSpringCoordinates({0, 0}), std::invalid_argument);
    EXPECT_THROW(path.setSpringCoordinates({2}), std::invalid_argument);
    EXPECT_THROW(path.setSpringCoordinates({-1}), std::invalid_argument);
    EXPECT_TRUE(path.springCoordinates().empty());
}

// Three images. Coordinate 0 moves only on the last segment; coordinate 1
// jumps on the first. The full chord is 10 then 2, so equal arc length
// parks the interior at (0, 6). The spring on coordinate 0 measures 0 then
// 2 and parks it at (1, 10), where that spring is balanced.
gpr::neb::NEBPath spectatorArcBand()
{
    Eigen::VectorXd initial(2), final_state(2);
    initial << 0.0, 0.0;
    final_state << 2.0, 10.0;
    gpr::neb::NEBPath path(initial, final_state, 1, 1.0);
    path.setSpringBounds(1.0, 1.0);
    path.setEnergyWeightedSprings(false);
    path.image(1).positions << 0.0, 10.0;
    return path;
}

void stampRisingProfile(gpr::neb::NEBPath& path)
{
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = static_cast<double>(i);
        path.image(i).gradient =
            Eigen::VectorXd::Zero(path.image(0).positions.size());
        path.image(i).evaluated = false;
    }
}

TEST(NEBPathTest, AnchorNormalizesRestLengthsOnEachSide)
{
    using gpr::neb::NEBPath;
    gpr::EigenMatrix rows = gpr::EigenMatrix::Zero(5, 3);
    rows.col(0) << 0.0, 0.25, 3.0, 5.0, 7.0;
    const double large = std::numeric_limits<double>::max();
    const std::vector<double> rest{large, large / 2, 1e-240, 3e-240};
    const std::vector<Eigen::MatrixXd> metric(4, Eigen::Matrix3d::Identity());
    for (const bool pullback: {false, true}) {
        NEBPath path(rows, 0.1);
        stampSurrogateState(path, 0.25);
        path.setSpringRestLengths(rest);
        const double deviation =
            pullback ? path.reparametrizeByMetricArcLengthKeepingImage(metric, 2)
                     : path.reparametrizeByArcLengthKeepingImage(2);
        EXPECT_NEAR(deviation, 1.75, 1e-14);
        EXPECT_NEAR(path.image(1).positions(0), 2.0, 1e-14);
        EXPECT_NEAR(path.image(3).positions(0), 4.0, 1e-14);
        EXPECT_DOUBLE_EQ(path.image(2).positions(0), 3.0);
        EXPECT_TRUE(path.image(2).evaluated);
        expectClearedSurrogateState(path, 1);
        expectClearedSurrogateState(path, 3);
    }

    auto q = uniformInverseDistanceBand();
    q.setSpringRestLengths(rest);
    const double start = bondInverseDistance(q, 0);
    const double anchor = bondInverseDistance(q, 2);
    const double end = bondInverseDistance(q, 4);
    EXPECT_GT(q.reparametrizeByInverseDistanceGeodesicArcLengthKeepingImage(
                  2, {}, 2),
              0.0);
    EXPECT_NEAR(bondInverseDistance(q, 1), std::lerp(start, anchor, 2.0 / 3),
                1e-12);
    EXPECT_NEAR(bondInverseDistance(q, 3), std::lerp(anchor, end, 0.25), 1e-12);
}

TEST(NEBPathTest, CartesianResamplingPreservesPinnedAndCoincidentImages)
{
    gpr::EigenMatrix rows = gpr::EigenMatrix::Zero(6, 3);
    rows.col(0) << 0.0, 0.0, 0.0, 1.0, 1.0, 6.0;
    gpr::neb::NEBPath path(rows, 0.1);
    stampSurrogateState(path, 0.25);
    EXPECT_NEAR(path.reparametrizeByArcLengthKeepingImage(2), 1.5, 1e-14);
    for (int i: {0, 1, 2, 5}) {
        EXPECT_DOUBLE_EQ(path.image(i).positions(0), rows(i, 0));
        EXPECT_TRUE(path.image(i).evaluated);
    }
    EXPECT_NEAR(path.image(3).positions(0), 2.0, 1e-14);
    EXPECT_NEAR(path.image(4).positions(0), 4.0, 1e-14);
    expectClearedSurrogateState(path, 3);
    expectClearedSurrogateState(path, 4);
}

TEST(NEBPathTest, ArcLengthReparametrizationUsesSpringCoordinates)
{
    {
        auto open = spectatorArcBand();
        EXPECT_GT(open.reparametrizeByArcLength(), 0.0);
        EXPECT_NEAR(open.image(1).positions(0), 0.0, 1e-12);
        EXPECT_NEAR(open.image(1).positions(1), 6.0, 1e-12);
        EXPECT_NEAR(open.image(0).positions(0), 0.0, 0.0);
        EXPECT_NEAR(open.image(2).positions(0), 2.0, 0.0);
        EXPECT_NEAR(open.image(2).positions(1), 10.0, 0.0);
    }

    auto path = spectatorArcBand();
    path.setSpringCoordinates({0});
    EXPECT_GT(path.maxSpacingDeviation(), 0.5);
    EXPECT_GT(path.reparametrizeByArcLength(), 0.0);
    EXPECT_NEAR(path.image(0).positions(0), 0.0, 0.0);
    EXPECT_NEAR(path.image(0).positions(1), 0.0, 0.0);
    EXPECT_NEAR(path.image(1).positions(0), 1.0, 1e-12);
    EXPECT_NEAR(path.image(1).positions(1), 10.0, 1e-12);
    EXPECT_NEAR(path.image(2).positions(0), 2.0, 0.0);
    EXPECT_NEAR(path.image(2).positions(1), 10.0, 0.0);
    EXPECT_NEAR(path.maxSpacingDeviation(), 0.0, 1e-12);
    stampRisingProfile(path);
    path.computeNEBForces();
    EXPECT_NEAR(path.nebForce(1).norm(), 0.0, 1e-12);

    // A zero weight on the spectator is the same spring.
    auto weighted = spectatorArcBand();
    weighted.setSpringCoordinates({0, 1}, {1.0, 0.0});
    weighted.reparametrizeByArcLength();
    EXPECT_NEAR(weighted.image(1).positions(0), 1.0, 1e-12);
    EXPECT_NEAR(weighted.image(1).positions(1), 10.0, 1e-12);

    // Rest lengths are lengths in that same measure: fraction 1/4 of the
    // spring arc (length 2) sits a quarter of the way along the last chord.
    auto rested = spectatorArcBand();
    rested.setSpringCoordinates({0});
    rested.setSpringRestLengths({1.0, 3.0});
    rested.reparametrizeByArcLength();
    EXPECT_NEAR(rested.image(1).positions(0), 0.5, 1e-12);
    EXPECT_NEAR(rested.image(1).positions(1), 10.0, 1e-12);

    // The anchor stays put. The free interior is spaced on the spring arc
    // of its own side, not on the spectator jump.
    Eigen::VectorXd chain_initial(2), chain_final(2);
    chain_initial << 0.0, 0.0;
    chain_final << 4.0, 20.0;
    gpr::neb::NEBPath chain(chain_initial, chain_final, 2, 1.0);
    chain.image(1).positions << 0.0, 10.0;
    chain.image(2).positions << 0.0, 20.0;
    chain.setSpringCoordinates({0});
    chain.reparametrizeByArcLengthKeepingImage(1);
    EXPECT_NEAR(chain.image(1).positions(0), 0.0, 0.0);
    EXPECT_NEAR(chain.image(1).positions(1), 10.0, 0.0);
    EXPECT_NEAR(chain.image(2).positions(0), 2.0, 1e-12);
    EXPECT_NEAR(chain.image(2).positions(1), 20.0, 1e-12);
    EXPECT_NEAR(chain.image(0).positions(0), 0.0, 0.0);
    EXPECT_NEAR(chain.image(3).positions(0), 4.0, 0.0);

    // A free periodic crystal drops a net slide before the spring length,
    // the same removal the spring force uses. The pure translation of the
    // first segment has spring length 0; half of the remaining spring arc
    // lands the moving atom at x = 3.
    gpr::EigenMatrix crystal(3, 6);
    crystal.row(0) << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    crystal.row(1) << 2.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    crystal.row(2) << 4.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    gpr::neb::NEBPath periodic(crystal, 1.0);
    std::array<double, 9> cell{};
    cell[0] = cell[4] = cell[8] = 20.0;
    periodic.setPeriodicCell(cell);
    periodic.setEnergyWeightedSprings(false);
    periodic.setSpringCoordinates({0});
    periodic.reparametrizeByArcLength();
    EXPECT_NEAR(periodic.image(1).positions(0), 3.0, 1e-12);
    EXPECT_NEAR(periodic.image(1).positions(3), 2.0, 1e-12);
    EXPECT_NEAR(periodic.image(0).positions(0), 0.0, 0.0);
    EXPECT_NEAR(periodic.image(2).positions(0), 4.0, 0.0);
}

TEST(NEBPathTest, AnchoredSpringArcLengthPreservesZeroSpringSubchain)
{
    // Left subchain has zero spring arc length (only spectator coordinate 1
    // moves on [0, 2]); right subchain moves on spring coordinate 0.
    // Image 1 must stay at (0, 5) rather than collapsing onto endpoint 0.
    {
        Eigen::VectorXd initial(2), final_state(2);
        initial << 0.0, 0.0;
        final_state << 4.0, 20.0;
        gpr::neb::NEBPath path(initial, final_state, 3, 1.0);
        path.image(1).positions << 0.0, 5.0;
        path.image(2).positions << 0.0, 10.0;
        path.image(3).positions << 0.0, 20.0;
        path.image(1).evaluated = true;
        path.setSpringCoordinates({0});
        path.reparametrizeByArcLengthKeepingImage(2);
        EXPECT_DOUBLE_EQ(path.image(1).positions(0), 0.0);
        EXPECT_DOUBLE_EQ(path.image(1).positions(1), 5.0);
        EXPECT_TRUE(path.image(1).evaluated);
        EXPECT_DOUBLE_EQ(path.image(2).positions(0), 0.0);
        EXPECT_DOUBLE_EQ(path.image(2).positions(1), 10.0);
        EXPECT_NEAR(path.image(3).positions(0), 2.0, 1e-12);
        EXPECT_NEAR(path.image(3).positions(1), 20.0, 1e-12);
    }

    // Right subchain has zero spring arc length while the left side moves
    // on spring coordinate 0. Image 3 must stay at (4, 15) rather than
    // jumping across the anchor onto image 1 or the anchor.
    {
        Eigen::VectorXd initial(2), final_state(2);
        initial << 0.0, 0.0;
        final_state << 4.0, 20.0;
        gpr::neb::NEBPath path(initial, final_state, 3, 1.0);
        path.image(1).positions << 4.0, 0.0;
        path.image(2).positions << 4.0, 10.0;
        path.image(3).positions << 4.0, 15.0;
        path.image(3).evaluated = true;
        path.setSpringCoordinates({0});
        path.reparametrizeByArcLengthKeepingImage(2);
        EXPECT_NEAR(path.image(1).positions(0), 2.0, 1e-12);
        EXPECT_NEAR(path.image(1).positions(1), 0.0, 1e-12);
        EXPECT_DOUBLE_EQ(path.image(2).positions(0), 4.0);
        EXPECT_DOUBLE_EQ(path.image(2).positions(1), 10.0);
        EXPECT_DOUBLE_EQ(path.image(3).positions(0), 4.0);
        EXPECT_DOUBLE_EQ(path.image(3).positions(1), 15.0);
        EXPECT_TRUE(path.image(3).evaluated);
    }
}

TEST(NEBPathTest, SpringArcLengthHandlesZeroWeightsAndNonFinitePositions)
{
    // All-zero spring weights yield zero total spring length and leave
    // the chain untouched without dividing by zero.
    {
        auto path = spectatorArcBand();
        path.setSpringCoordinates({0, 1}, {0.0, 0.0});
        EXPECT_DOUBLE_EQ(path.maxSpacingDeviation(), 0.0);
        EXPECT_DOUBLE_EQ(path.reparametrizeByArcLength(), 0.0);
        EXPECT_DOUBLE_EQ(path.image(1).positions(0), 0.0);
        EXPECT_DOUBLE_EQ(path.image(1).positions(1), 10.0);
    }

    // Non-finite spring coordinate: maxSpacingDeviation reports NaN and
    // reparametrization throws instead of corrupting the band.
    {
        auto path = spectatorArcBand();
        path.setSpringCoordinates({0});
        path.image(1).positions(0) = std::numeric_limits<double>::quiet_NaN();
        EXPECT_TRUE(std::isnan(path.maxSpacingDeviation()));
        EXPECT_THROW(path.reparametrizeByArcLength(), std::invalid_argument);
    }

    // Non-finite non-spring coordinate: reparametrization still throws
    // instead of propagating NaN across resampled images.
    {
        auto path = spectatorArcBand();
        path.setSpringCoordinates({0});
        path.image(1).positions(1) = std::numeric_limits<double>::quiet_NaN();
        EXPECT_THROW(path.reparametrizeByArcLength(), std::invalid_argument);
    }
}

TEST(NEBPathTest, FixedAtomJumpIsLeftOutOfChordLengthTangentAndSpring)
{
    // The moving atom is already spaced by 1 A. The fixed atom jumps, so a
    // chord that still contains it is longer than the free path.
    gpr::EigenMatrix images(3, 6);
    images.row(0) << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    images.row(1) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    images.row(2) << 3.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    gpr::neb::NEBPath path(images, 1.0);
    path.setMovingAtoms({0, 1});
    path.setEnergyWeightedSprings(false);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = static_cast<double>(i);
        path.image(i).gradient = Eigen::VectorXd::Zero(6);
        path.image(i).evaluated = true;
    }

    EXPECT_NEAR(path.maxSpacingDeviation(), 0.0, 1.0e-12);
    const double moving = path.image(1).positions(3);
    EXPECT_NEAR(path.reparametrizeByArcLength(), 0.0, 1.0e-12);
    EXPECT_NEAR(path.image(1).positions(3), moving, 1.0e-12);
    EXPECT_NEAR(path.image(1).positions(0), 0.0, 1.0e-15);

    path.image(1).positions(3) = moving;
    path.image(1).positions(0) = 0.0;
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = static_cast<double>(i);
        path.image(i).gradient = Eigen::VectorXd::Zero(6);
        path.image(i).evaluated = true;
    }
    const Eigen::VectorXd tau = path.tangentAt(1);
    EXPECT_NEAR(tau(3), 1.0, 1.0e-12);
    EXPECT_NEAR(tau(0), 0.0, 1.0e-12);
    path.computeNEBForces();
    EXPECT_NEAR(path.nebForce(1).norm(), 0.0, 1.0e-12);

    // The product's fixed atom sits across the cell. Its minimum-image
    // chord is not a degree of freedom. The moving atom is already uniform.
    gpr::EigenMatrix wrapped(3, 6);
    wrapped.row(0) << 0.0, 0.0, 0.0, 0.2, 0.0, 0.0;
    wrapped.row(1) << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    wrapped.row(2) << 9.9, 0.0, 0.0, 2.2, 0.0, 0.0;
    gpr::neb::NEBPath periodic(wrapped, 1.0);
    std::array<double, 9> cell{};
    cell[0] = cell[4] = cell[8] = 10.0;
    periodic.setPeriodicCell(cell);
    periodic.setMovingAtoms({0, 1});
    EXPECT_NEAR(periodic.maxSpacingDeviation(), 0.0, 1.0e-12);
}

TEST(NEBPathTest, FixedAtomJumpIsLeftOutOfInverseDistanceArc)
{
    // Stored pair distances 1, 2, 1 look equally spaced in 1/r. Holding the
    // fixed atom at the reactant makes the product distance 4, so the
    // interior bond is the midpoint 1.6 A, not the stored 2 A.
    gpr::EigenMatrix images(3, 6);
    images.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    images.row(1) << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    images.row(2) << 5.0, 0.0, 0.0, 4.0, 0.0, 0.0;
    gpr::neb::NEBPath path(images, 0.1);
    const std::vector<char> moving = {0, 1};
    path.setMovingAtoms(moving);

    const double deviation =
        path.reparametrizeByInverseDistanceGeodesicArcLength(2, moving);

    EXPECT_GT(deviation, 0.0);
    EXPECT_NEAR(path.image(1).positions(3), 1.6, 1.0e-8);
    EXPECT_NEAR(path.image(1).positions(0), 0.0, 1.0e-12);
    EXPECT_DOUBLE_EQ(path.image(2).positions(0), 5.0);
    EXPECT_DOUBLE_EQ(path.image(2).positions(3), 4.0);
}

TEST(NEBPathTest, FixedAtomJumpIsLeftOutOfInverseDistanceMetricMidpoint)
{
    // Free coordinates 0, 1, 2. A 0.2 A fixed jump moves the Jacobian
    // midpoint, and the metric resample then places the free atom at
    // 0.56377551020408168 instead of the free-chord value 5/9.
    gpr::EigenMatrix images(3, 6);
    images.row(0) << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    images.row(1) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    images.row(2) << 0.2, 0.0, 0.0, 2.0, 0.0, 0.0;
    gpr::neb::NEBPath path(images, 1.0);
    path.setMovingAtoms({0, 1});

    const auto factors = path.inverseDistanceSegmentMetricFactors(2);
    const double before = path.reparametrizeByMetricArcLength(factors);

    EXPECT_NEAR(before, 0.8, 1.0e-12);
    EXPECT_NEAR(path.image(1).positions(3), 5.0 / 9.0, 1.0e-12);
    EXPECT_NEAR(path.image(1).positions(0), 0.0, 1.0e-15);
    EXPECT_DOUBLE_EQ(path.image(2).positions(0), 0.2);
    EXPECT_DOUBLE_EQ(path.image(2).positions(3), 2.0);
}

TEST(NEBPathTest, ExplicitMaskHoldsFixedAtomAtInverseDistanceMetricMidpoint)
{
    gpr::EigenMatrix images(3, 6);
    images.row(0) << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    images.row(1) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    images.row(2) << 0.2, 0.0, 0.0, 2.0, 0.0, 0.0;
    gpr::neb::NEBPath path(images, 1.0);

    const auto factors = path.inverseDistanceSegmentMetricFactors(2, {0, 1});
    ASSERT_EQ(factors.size(), 2u);
    EXPECT_NEAR(factors[1](0, 3), -4.0 / 9.0, 1.0e-12);
}

TEST(NEBPathTest, SetMovingAtomsHoldsFixedAtomInOneArgInverseDistanceArc)
{
    gpr::EigenMatrix images(3, 6);
    images.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    images.row(1) << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    images.row(2) << 5.0, 0.0, 0.0, 4.0, 0.0, 0.0;
    gpr::neb::NEBPath path(images, 0.1);
    path.setMovingAtoms({0, 1});

    const double deviation =
        path.reparametrizeByInverseDistanceGeodesicArcLength(2);

    EXPECT_GT(deviation, 0.0);
    EXPECT_NEAR(path.image(1).positions(3), 1.6, 1.0e-8);
    EXPECT_NEAR(path.image(1).positions(0), 0.0, 1.0e-12);
    EXPECT_DOUBLE_EQ(path.image(2).positions(0), 5.0);
    EXPECT_DOUBLE_EQ(path.image(2).positions(3), 4.0);
}

}  // namespace
