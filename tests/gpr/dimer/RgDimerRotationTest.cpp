// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "../../../gpr/dimer/Dimer.h"
#include "../../../gpr/optimization/PhysicalCurvatureBasis.h"
#include "../../../gpr/optimization/RgminStep.h"
#include "../../../structures/Structures.h"

namespace {

constexpr double kSep = 0.01;
// Matlab rotateForce table from the original DimerTest fixture
// (sep = 0.01, 6-D G01/orient).
constexpr double kMatlabFRot[6] = {
    -1.0732676278061717, 0.5286706052417522,  -0.5347551668163790,
    -1.4747003484244667, -0.0266229840558352, 0.8465087539411261,
};

gpr::LBFGSInfo emptyRotInfo()
{
    gpr::LBFGSInfo info;
    info.num_lbfgs_iter = 5;
    return info;
}

void fillQuadraticG(gpr::Observation& cand)
{
    const double x = cand.R(0, 0);
    const double y = cand.R(0, 1);
    cand.G.resize(1, 2);
    cand.G(0, 0) = -x;
    cand.G(0, 1) = y;
    cand.E.resize(1, 1);
    cand.E(0, 0) = -0.5 * x * x + 0.5 * y * y;
}

void fillGapped3dG(gpr::Observation& cand)
{
    const double x = cand.R(0, 0);
    const double y = cand.R(0, 1);
    const double z = cand.R(0, 2);
    cand.G.resize(1, 3);
    cand.G(0, 0) = -2.0 * x;
    cand.G(0, 1) = 0.5 * y;
    cand.G(0, 2) = 3.0 * z;
    cand.E.resize(1, 1);
    cand.E(0, 0) = -x * x + 0.25 * y * y + 1.5 * z * z;
}

gpr::Coord mixedSeed2()
{
    gpr::Coord o(1, 2);
    o << 0.2, 0.7;
    o /= o.norm();
    return o;
}

void quadraticFixture(gpr::Coord& R, gpr::Coord& orient, gpr::Coord& G01)
{
    R.resize(1, 2);
    R << 0.0, 0.0;
    orient = mixedSeed2();
    G01.resize(2, 2);
    G01.row(0) << 0.0, 0.0;
    G01.row(1) << -kSep * orient(0, 0), kSep * orient(0, 1);
}

void runQuadraticRotate(dimer::Dimer& dimer, gpr::Coord& orient_new,
                        double& curv, gpr::Coord& f_rot)
{
    gpr::Coord R, orient, G01;
    quadraticFixture(R, orient, G01);
    dimer.rotateForce(G01, orient, f_rot);
    gpr::LBFGSInfo rot = emptyRotInfo();
    gpr::Observation image1;
    auto eval = [](gpr::Observation& cand) {
        if (cand.R.rows() != 1 || cand.R.cols() != 2) return false;
        fillQuadraticG(cand);
        return true;
    };
    const auto rc = dimer.rotateWithImage1Evaluator(
        R, orient, G01, 1e-8, true, eval, rot, orient_new, curv, image1);
    ASSERT_EQ(rc, dimer::Dimer::RotationStepResult::Updated);
}

}  // namespace

TEST(RgDimerRotationTest, RotateForceMatchesMatlabReference)
{
    dimer::Dimer dimer(kSep, true);
    gpr::Coord G01(2, 6);
    G01 << 0.0222174753484639, -0.0222402530044595, 0.0185353722102027,
        -0.0173837548235882, 0.0219137885404279, -0.0258161071576406,
        0.0214452456338877, -0.0331231900862804, 0.0283157675762483,
        -0.0158030003032378, 0.0208628464314946, -0.0383251019392285;
    gpr::Coord orient(1, 6);
    orient << -0.3810391799989235, -0.5114555099749947, 0.4411290293765586,
        -0.3595730639399913, -0.0734979445112717, -0.5137439516964519;
    gpr::Coord F_rot;
    dimer.rotateForce(G01, orient, F_rot);
    ASSERT_EQ(F_rot.cols(), 6);
    const double tol = 1e3 * std::numeric_limits<double>::epsilon();
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(F_rot(0, i), kMatlabFRot[i], tol) << "component " << i;
    }
}

TEST(RgDimerRotationTest, RgGoldenQuadraticEigenpair)
{
    dimer::Dimer dimer(kSep, true);
    gpr::Coord orient_new;
    gpr::Coord f_rot;
    double curv = 0.0;
    runQuadraticRotate(dimer, orient_new, curv, f_rot);
    ASSERT_EQ(orient_new.cols(), 2);
    EXPECT_NEAR(std::abs(orient_new(0, 0)), 1.0, 1e-12);
    EXPECT_NEAR(orient_new(0, 1), 0.0, 1e-12);
    EXPECT_NEAR(curv, -1.0, 1e-10);
}

TEST(RgDimerRotationTest, RotatedImageUsesTheQueriedSurfaceEnergyAndGradient)
{
    dimer::Dimer dimer(kSep, true);
    gpr::Coord R, orient, G01;
    quadraticFixture(R, orient, G01);
    const auto fill = [](gpr::Observation& image) {
        fillQuadraticG(image);
        const double x = image.R(0, 0);
        image.E(0, 0) += 17.0 + 1000.0 * x * x * x * x;
        image.G(0, 0) += 4000.0 * x * x * x;
    };
    gpr::Observation seed;
    seed.R = R + kSep * orient;
    fill(seed);
    G01.row(1) = seed.G.row(0);
    gpr::Coord last_query;
    auto evaluate = [&](gpr::Observation& image) {
        last_query = image.R;
        fill(image);
        return true;
    };
    auto rotation = emptyRotInfo();
    gpr::Coord rotated;
    double curvature = 0.0;
    gpr::Observation image;
    const auto status =
        dimer.rotateWithImage1Evaluator(R, orient, G01, 1e-8, true, evaluate,
                                        rotation, rotated, curvature, image);
    ASSERT_EQ(status, dimer::Dimer::RotationStepResult::Updated);
    gpr::Observation expected;
    expected.R = image.R;
    fill(expected);
    EXPECT_NEAR((last_query - image.R).norm(), 0.0, 1e-14);
    EXPECT_NEAR((image.G - expected.G).norm(), 0.0, 1e-12);
    EXPECT_NEAR(image.E(0, 0), expected.E(0, 0), 1e-12);
    EXPECT_NEAR(curvature,
                (image.G.row(0) - G01.row(0)).dot(rotated.row(0)) / kSep,
                1e-12);
}

TEST(RgDimerRotationTest, AnalyticHessianRotationQueriesOnlyItsEndpoint)
{
    dimer::Dimer dimer(kSep, true);
    gpr::Coord R, orient, G01;
    quadraticFixture(R, orient, G01);
    int surface_calls = 0;
    auto evaluate = [&](gpr::Observation& image) {
        ++surface_calls;
        fillQuadraticG(image);
        const double x = image.R(0, 0);
        image.E(0, 0) += 17.0 + 1000.0 * x * x * x * x;
        image.G(0, 0) += 4000.0 * x * x * x;
        return true;
    };
    gpr::Observation seed;
    seed.R = R + kSep * orient;
    ASSERT_TRUE(evaluate(seed));
    G01.row(1) = seed.G.row(0);
    surface_calls = 0;
    int hessian_calls = 0;
    auto hessian = [&](const Eigen::VectorXd& direction,
                       Eigen::VectorXd& value) {
        ++hessian_calls;
        value = direction;
        value(0) *= -1.0;
        return true;
    };
    gpr::Coord rotated;
    gpr::Observation endpoint;
    double curvature = 0.0;
    ASSERT_EQ(dimer.rotateWithRgminDimer(R, orient, G01, true, evaluate,
                                         rotated, curvature, endpoint, hessian),
              dimer::Dimer::RotationStepResult::Updated);
    EXPECT_EQ(hessian_calls, 2);
    EXPECT_EQ(surface_calls, 1);
    EXPECT_NEAR(std::abs(rotated(0, 0)), 1.0, 1e-12);
    EXPECT_NEAR(rotated(0, 1), 0.0, 1e-12);
    EXPECT_NEAR(curvature, -1.0, 1e-12);
    EXPECT_NEAR(endpoint.E(0, 0),
                17.0 - 0.5 * kSep * kSep + 1000.0 * std::pow(kSep, 4), 1e-12);
    EXPECT_NEAR(std::abs(endpoint.G(0, 0)), kSep - 4000.0 * std::pow(kSep, 3),
                1e-12);
}

TEST(RgDimerRotationTest, RgGoldenGapped3dEigenpair)
{
    dimer::Dimer dimer(kSep, true);
    gpr::Coord R(1, 3);
    R << 0.0, 0.0, 0.0;
    gpr::Coord orient(1, 3);
    orient << 0.3, 0.7, 0.2;
    orient /= orient.norm();
    gpr::Coord G01(2, 3);
    G01.row(0) << 0.0, 0.0, 0.0;
    G01.row(1) << -2.0 * kSep * orient(0, 0), 0.5 * kSep * orient(0, 1),
        3.0 * kSep * orient(0, 2);
    gpr::LBFGSInfo rot = emptyRotInfo();
    gpr::Coord orient_new;
    double curv = 0.0;
    gpr::Observation image1;
    auto eval = [](gpr::Observation& cand) {
        if (cand.R.rows() != 1 || cand.R.cols() != 3) return false;
        fillGapped3dG(cand);
        return true;
    };
    gpr::Coord o = orient;
    gpr::Coord g01 = G01;
    for (int k = 0; k < 8; ++k) {
        const auto rc = dimer.rotateWithImage1Evaluator(
            R, o, g01, 1e-8, true, eval, rot, orient_new, curv, image1);
        ASSERT_EQ(rc, dimer::Dimer::RotationStepResult::Updated);
        o = orient_new;
        g01.row(0) << 0.0, 0.0, 0.0;
        g01.row(1) << -2.0 * kSep * o(0, 0), 0.5 * kSep * o(0, 1),
            3.0 * kSep * o(0, 2);
    }
    EXPECT_NEAR(std::abs(orient_new(0, 0)), 1.0, 1e-3);
    EXPECT_NEAR(orient_new(0, 1), 0.0, 1e-3);
    EXPECT_NEAR(orient_new(0, 2), 0.0, 1e-3);
    EXPECT_NEAR(curv, -2.0, 1e-6);
}

TEST(RgDimerRotationTest, RetainedHistoryResolvesStiffModesWithFewerQueries)
{
    const Eigen::VectorXd diagonal =
        (Eigen::VectorXd(6) << -0.02, 0.03, 0.4, 3.0, 30.0, 100.0).finished();
    struct Result {
        int queries = 0;
        double residual = std::numeric_limits<double>::infinity();
        double curvature = std::numeric_limits<double>::quiet_NaN();
    };
    const auto solve = [&](bool retain_history) {
        Result result;
        dimer::Dimer dimer(kSep, true);
        const gpr::Coord center = gpr::Coord::Zero(1, diagonal.size());
        gpr::Coord orientation = gpr::Coord::Ones(1, diagonal.size());
        orientation /= orientation.norm();
        auto history = emptyRotInfo();
        history.num_lbfgs_iter = diagonal.size();
        const auto evaluate = [&](gpr::Observation& image) {
            ++result.queries;
            image.G = image.R.array().rowwise() * diagonal.transpose().array();
            image.E.resize(1, 1);
            image.E(0, 0) = 0.5 * image.R.row(0).dot(image.G.row(0));
            return true;
        };
        for (Eigen::Index iteration = 0;
             iteration < diagonal.size() * diagonal.size(); ++iteration) {
            if (!retain_history) history.clear();
            gpr::Coord gradients = gpr::Coord::Zero(2, diagonal.size());
            gradients.row(1) =
                kSep * diagonal.cwiseProduct(orientation.row(0).transpose());
            gpr::Coord rotated;
            gpr::Observation endpoint;
            const auto status = dimer.rotateWithImage1Evaluator(
                center, orientation, gradients, 0.0, true, evaluate, history,
                rotated, result.curvature, endpoint);
            EXPECT_NE(status,
                      dimer::Dimer::RotationStepResult::EvaluationFailed);
            if (status == dimer::Dimer::RotationStepResult::EvaluationFailed)
                break;
            orientation = rotated;
            const Eigen::VectorXd axis = orientation.row(0).transpose();
            const Eigen::VectorXd action = diagonal.cwiseProduct(axis);
            result.curvature = axis.dot(action);
            result.residual = (action - result.curvature * axis).norm();
            if (result.residual < 1e-6) break;
        }
        return result;
    };
    const auto warm = solve(true);
    const auto cold = solve(false);
    RecordProperty("retained_history_endpoint_calls", warm.queries);
    RecordProperty("reset_history_endpoint_calls", cold.queries);
    EXPECT_LT(warm.residual, 1e-6);
    EXPECT_NEAR(warm.curvature, diagonal.minCoeff(), 1e-8);
    EXPECT_LT(warm.queries, cold.queries)
        << "warm " << warm.queries << " cold " << cold.queries;
}

TEST(RgDimerRotationTest, SphereRotationHonorsThePhysicalSubspace)
{
    dimer::Dimer dimer(kSep, true);
    const Eigen::MatrixXd basis = Eigen::Matrix3d::Identity().rightCols(2);
    dimer.setRotationBasis(basis);
    const gpr::Coord center = gpr::Coord::Zero(1, 3);
    gpr::Coord orientation(1, 3);
    orientation << 0.0, 0.6, 0.8;
    const Eigen::Vector3d diagonal(-2.0, 0.5, 3.0);
    const Eigen::Vector3d linear(5.0, -2.0, 1.0);
    auto history = emptyRotInfo();
    double curvature = 0.0;
    const auto evaluate = [&](gpr::Observation& image) {
        EXPECT_NEAR(image.R(0, 0), 0.0, 1e-14);
        EXPECT_NEAR((image.R - center).norm(), kSep, 1e-14);
        image.G = linear.transpose() +
                  diagonal.cwiseProduct(image.R.row(0).transpose()).transpose();
        image.E.resize(1, 1);
        image.E(0, 0) =
            linear.dot(image.R.row(0)) +
            0.5 * image.R.row(0).dot(image.G.row(0) - linear.transpose());
        return true;
    };
    for (int step = 0; step < 8; ++step) {
        gpr::Observation seed;
        seed.R = center + kSep * orientation;
        ASSERT_TRUE(evaluate(seed));
        gpr::Coord gradients(2, 3);
        gradients.row(0) = linear;
        gradients.row(1) = seed.G;
        dimer.setRotationObservation(&seed);
        gpr::Coord rotated;
        gpr::Observation endpoint;
        ASSERT_EQ(dimer.rotateWithImage1Evaluator(
                      center, orientation, gradients, 0.0, true, evaluate,
                      history, rotated, curvature, endpoint),
                  dimer::Dimer::RotationStepResult::Updated);
        orientation = rotated;
    }
    EXPECT_NEAR(orientation(0, 0), 0.0, 1e-14);
    EXPECT_NEAR(std::abs(orientation(0, 1)), 1.0, 1e-6);
    EXPECT_NEAR(curvature, 0.5, 1e-6);
}

TEST(RgDimerRotationTest, RigidZeroModesPreserveTheMinimumWithEitherSpace)
{
    gpr::Coord center(1, 9);
    center << 0, 0, 0, 1, 0, 0, 0, 1, 0;
    gpr::AtomsConfiguration configuration;
    std::fill_n(configuration.cell, 9, 0.0);
    configuration.is_frozen.setZero(1, 3);
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(center, configuration);
    const Eigen::MatrixXd rotations =
        dimer::rigid_motion_basis(center).rightCols(3);
    const Eigen::MatrixXd translations =
        dimer::rigid_motion_basis(center, false);
    const Eigen::Vector3d spectrum(-0.2, 2.0, 20.0);
    const Eigen::MatrixXd hessian =
        physical * spectrum.asDiagonal() * physical.transpose();
    EXPECT_LT((hessian * rotations).norm(), 1e-12);
    configuration.atomic_masses = Eigen::Vector3d(1.0, 12.0, 16.0);
    for (bool exclude_rotations: {false, true}) {
        const Eigen::MatrixXd space = gpr::optim::physicalCurvatureBasis(
            center, configuration, exclude_rotations,
            gpr::optim::RigidMotionMetric::Cartesian);
        ASSERT_EQ(space.cols(), exclude_rotations ? 3 : 6);
        EXPECT_LT((translations.transpose() * space).norm(), 1e-12);
        dimer::Dimer dimer(kSep, true);
        dimer.setRotationBasis(space);
        gpr::Coord orientation =
            (physical.rowwise().sum() + rotations.rowwise().sum()).transpose();
        orientation.normalize();
        auto history = emptyRotInfo();
        history.num_lbfgs_iter = space.cols();
        double curvature = 0.0;
        const auto evaluate = [&](gpr::Observation& image) {
            const Eigen::VectorXd displacement =
                (image.R - center).row(0).transpose();
            image.G = (hessian * displacement).transpose();
            image.E = gpr::FieldMatrixd::Constant(
                1, 1, 0.5 * displacement.dot(hessian * displacement));
            return true;
        };
        double residual = std::numeric_limits<double>::infinity();
        for (Eigen::Index step = 0; step < center.cols() * center.cols();
             ++step) {
            gpr::Observation seed;
            seed.R = center + kSep * orientation;
            ASSERT_TRUE(evaluate(seed));
            gpr::Coord gradients = gpr::Coord::Zero(2, center.cols());
            gradients.row(1) = seed.G;
            dimer.setRotationObservation(&seed);
            gpr::Coord rotated;
            gpr::Observation endpoint;
            ASSERT_EQ(dimer.rotateWithImage1Evaluator(
                          center, orientation, gradients, 0.0, true, evaluate,
                          history, rotated, curvature, endpoint),
                      dimer::Dimer::RotationStepResult::Updated);
            orientation = rotated;
            residual = (hessian * orientation.transpose() -
                        curvature * orientation.transpose())
                           .norm();
            if (residual < 1e-6) break;
        }
        EXPECT_NEAR(curvature, spectrum.minCoeff(), 1e-8);
        EXPECT_LT(residual, 1e-6);
    }
}

namespace {

// E = -x^2/2 + x^4/4 + y^2 + z^2 + 0.3 y z. The origin is the only saddle:
// the gradient vanishes there and the Hessian diag(-1) (+) [[2, 0.3], [0.3,
// 2]] has eigenvalues -1, 1.7 and 2.3. The minima sit at x = +-1.
void fillQuarticSaddle(gpr::Observation& image)
{
    const double x = image.R(0, 0);
    const double y = image.R(0, 1);
    const double z = image.R(0, 2);
    image.E.resize(1, 1);
    image.E(0, 0) =
        -0.5 * x * x + 0.25 * x * x * x * x + y * y + z * z + 0.3 * y * z;
    image.G.resize(1, 3);
    image.G(0, 0) = -x + x * x * x;
    image.G(0, 1) = 2.0 * y + 0.3 * z;
    image.G(0, 2) = 2.0 * z + 0.3 * y;
}

}  // namespace

// The rgmin rotation and translation are the only dimer path. Walked from
// a displaced start they must reach the analytic saddle, and the converged
// curvature must be the lowest eigenvalue of a Hessian built independently
// by central differences of the gradient. The third derivatives vanish at
// the saddle, so the forward dimer difference is second order in the
// separation: |c - lambda_min| is O(kSep^2) = 1e-4, checked at 1e-3.
TEST(RgDimerRotationTest, RgminWalkConvergesToTheAnalyticSaddle)
{
    dimer::Dimer dimer(kSep, true);
    gpr::optim::RgminStep session;
    dimer.bindRgminTranslation(&session);
    gpr::TransitionParameters translation{0.05, 0.1, 0.0};
    gpr::Observation midpoint;
    midpoint.R.resize(1, 3);
    midpoint.R << 0.2, 0.15, -0.1;
    gpr::Coord orient(1, 3);
    orient << 1.0, 0.4, 0.3;
    orient /= orient.norm();
    const auto evaluate = [](gpr::Observation& image) {
        if (image.R.rows() != 1 || image.R.cols() != 3) return false;
        fillQuarticSaddle(image);
        return true;
    };
    double curvature = 0.0;
    bool converged = false;
    for (int outer = 0; outer < 200 && !converged; ++outer) {
        ASSERT_TRUE(evaluate(midpoint));
        if (midpoint.G.norm() < 1e-9) {
            converged = true;
            break;
        }
        gpr::LBFGSInfo history = emptyRotInfo();
        for (int inner = 0; inner < 10; ++inner) {
            gpr::Observation image;
            image.R = midpoint.R + kSep * orient;
            ASSERT_TRUE(evaluate(image));
            gpr::Coord gradients = midpoint.G;
            gpr::field::appendRows(gradients, image.G);
            gpr::Coord rotated;
            gpr::Observation endpoint;
            ASSERT_EQ(dimer.rotateWithImage1Evaluator(
                          midpoint.R, orient, gradients, 0.0, true, evaluate,
                          history, rotated, curvature, endpoint),
                      dimer::Dimer::RotationStepResult::Updated);
            const double turned =
                1.0 - std::abs(gpr::field::flatDot(rotated, orient));
            orient = rotated;
            if (turned < 1e-12) break;
        }
        gpr::Coord moved;
        gpr::LBFGSInfo unused;
        dimer.translate(midpoint.R, orient, -midpoint.G, curvature, translation,
                        unused, moved);
        ASSERT_TRUE(moved.allFinite());
        midpoint.R = moved;
    }
    ASSERT_TRUE(converged) << "gradient " << midpoint.G.norm();
    EXPECT_LT(midpoint.R.norm(), 1e-8);

    Eigen::Matrix3d hessian;
    const double step = 1e-5;
    for (int column = 0; column < 3; ++column) {
        gpr::Observation plus;
        gpr::Observation minus;
        plus.R = midpoint.R;
        minus.R = midpoint.R;
        plus.R(0, column) += step;
        minus.R(0, column) -= step;
        fillQuarticSaddle(plus);
        fillQuarticSaddle(minus);
        hessian.col(column) =
            (plus.G.row(0) - minus.G.row(0)).transpose() / (2.0 * step);
    }
    hessian = (0.5 * (hessian + hessian.transpose())).eval();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(hessian);
    const double lowest = spectrum.eigenvalues()(0);
    EXPECT_NEAR(lowest, -1.0, 1e-8);
    EXPECT_LT(curvature, 0.0);
    EXPECT_NEAR(curvature, lowest, 1e-3);
    EXPECT_NEAR(
        std::abs(gpr::field::flatDot(
            orient, gpr::Coord(spectrum.eigenvectors().col(0).transpose()))),
        1.0, 1e-3);
}

TEST(RgDimerRotationTest, NonFiniteCurvatureAndZeroTorqueFailSafely)
{
    dimer::Dimer dimer(kSep, true);
    gpr::Coord R(1, 3);
    R << 0.2, 0.15, -0.1;
    gpr::Coord orient(1, 3);
    orient << 1.0, 0.0, 0.0;
    gpr::Coord force(1, 3);
    force << 1.0, -0.5, 0.25;
    gpr::TransitionParameters translation{0.05, 0.1, 0.0};
    gpr::LBFGSInfo unused;
    gpr::Coord moved;

    // NaN curvature must not fall through to the positive-curvature walk.
    dimer.translate(R, orient, force, std::numeric_limits<double>::quiet_NaN(),
                    translation, unused, moved);
    EXPECT_TRUE(moved.isApprox(R));

    // Zero torque and zero curvature yields angle 0 rather than 0/0 NaN.
    const gpr::Coord zero_g = gpr::Coord::Zero(2, 3);
    const gpr::Coord zero_f = gpr::Coord::Zero(1, 3);
    EXPECT_EQ(dimer.estimateRotationalAngle(orient, zero_g, zero_f), 0.0);

    // Positive torque with zero curvature still saturates at pi/4.
    gpr::Coord unit_f(1, 3);
    unit_f << 0.0, 1.0, 0.0;
    EXPECT_NEAR(dimer.estimateRotationalAngle(orient, zero_g, unit_f),
                0.25 * std::acos(-1.0), 1e-12);
}

TEST(RgDimerRotationTest, TrialAngleIsInvariantUnderForceRescaling)
{
    dimer::Dimer dimer(1.0);
    gpr::Coord axis(1, 3);
    axis << 1, 0, 0;
    for (const double scale: {0x1p-600, 1.0, 0x1p600}) {
        SCOPED_TRACE(scale);
        gpr::Coord gradients = gpr::Coord::Zero(2, 3);
        gradients.row(1) << -5 * scale, 3 * scale, 4 * scale;
        gpr::Coord torque;
        dimer.rotateForce(gradients, axis, torque);
        ASSERT_EQ(torque.size(), 3);
        EXPECT_DOUBLE_EQ(dimer.estimateRotationalAngle(axis, gradients, torque),
                         std::acos(-1.0) / 8);
    }
}

TEST(RgDimerRotationTest, RotationalForceRespectsThePhysicalSubspace)
{
    dimer::Dimer dimer(0.5);
    gpr::Coord axis(1, 3), gradients(2, 3), force;
    axis << 1, 0, 0;
    gradients << 3, 4, 5, 2, 7, 1;
    Eigen::MatrixXd basis(3, 2);
    basis << 1, 0, 0, 1, 0, 0;
    dimer.setRotationBasis(basis);
    dimer.rotateForce(gradients, axis, force);
    ASSERT_EQ(force.size(), 3);
    EXPECT_EQ(force(0, 0), 0);
    EXPECT_EQ(force(0, 1), -12);
    EXPECT_EQ(force(0, 2), 0);
    dimer.setRotationBasis(Eigen::MatrixXd(3, 0));
    dimer.rotateForce(gradients, axis, force);
    ASSERT_EQ(force.size(), 3);
    EXPECT_TRUE(force.isZero(0));
}

TEST(RgDimerRotationTest, ReflectedForceMayOverwriteTheInput)
{
    dimer::Dimer dimer(kSep);
    gpr::Coord axis(1, 3), force(1, 3);
    axis << 0, 1, 0;
    force << -3, 2, 4;
    dimer.translateForce(force, axis, force);
    ASSERT_EQ(force.size(), 3);
    EXPECT_EQ(force(0, 0), -3);
    EXPECT_EQ(force(0, 1), -2);
    EXPECT_EQ(force(0, 2), 4);
}

TEST(RgDimerRotationTest, InvalidTorqueCannotCertifyRotation)
{
    dimer::Dimer dimer(1.0);
    gpr::Coord axis(1, 3), gradients = gpr::Coord::Zero(2, 3);
    axis << 1, 0, 0;
    gpr::Coord torque = gpr::Coord::Zero(1, 3);
    dimer.rotateForce(gradients.topRows(1), axis, torque);
    EXPECT_EQ(torque.size(), 0);
    EXPECT_TRUE(
        std::isnan(dimer.estimateRotationalAngle(axis, gradients, torque)));

    gradients(1, 1) = std::numeric_limits<double>::max();
    dimer.rotateForce(gradients, axis, torque);
    EXPECT_FALSE(torque.allFinite());
    EXPECT_TRUE(
        std::isnan(dimer.estimateRotationalAngle(axis, gradients, torque)));
}

TEST(RgDimerRotationTest, FailedSphereReseedDoesNotReuseStaleSolver)
{
    dimer::Dimer dimer(kSep, true);
    auto history = emptyRotInfo();
    gpr::Coord center1 = gpr::Coord::Zero(1, 2);
    gpr::Coord orient = mixedSeed2();
    gpr::Coord g1(2, 2);
    g1.row(0) << 0.0, 0.0;
    g1.row(1) << -kSep * orient(0, 0), kSep * orient(0, 1);

    auto eval_ok = [](gpr::Observation& cand) {
        fillQuadraticG(cand);
        return true;
    };
    gpr::Coord rotated;
    gpr::Observation endpoint;
    double curv = 0.0;
    ASSERT_EQ(
        dimer.rotateWithImage1Evaluator(center1, orient, g1, 0.0, true, eval_ok,
                                        history, rotated, curv, endpoint),
        dimer::Dimer::RotationStepResult::Updated);

    // Move to a new center where the first seed evaluation fails.
    gpr::Coord center2(1, 2);
    center2 << 1.0, -0.5;
    gpr::Coord g2(2, 2);
    g2.row(0) << -center2(0, 0), center2(0, 1);
    g2.row(1) << -(center2(0, 0) + kSep * orient(0, 0)),
        (center2(0, 1) + kSep * orient(0, 1));
    auto eval_fail = [](gpr::Observation&) { return false; };
    EXPECT_EQ(dimer.rotateWithImage1Evaluator(center2, orient, g2, 0.0, true,
                                              eval_fail, history, rotated, curv,
                                              endpoint),
              dimer::Dimer::RotationStepResult::EvaluationFailed);

    // A subsequent valid evaluation at center2 must initialize cleanly instead
    // of treating center2 as already initialized with center1's solver.
    ASSERT_EQ(
        dimer.rotateWithImage1Evaluator(center2, orient, g2, 0.0, true, eval_ok,
                                        history, rotated, curv, endpoint),
        dimer::Dimer::RotationStepResult::Updated);
    EXPECT_NEAR((endpoint.R - center2).norm(), kSep, 1e-12);
    EXPECT_TRUE(rotated.allFinite());
}

TEST(RgDimerRotationTest, OtgpdPolicyForgetsHistoryOnAClippedStep)
{
    dimer::Dimer dimer(0.01, true);
    gpr::optim::RgminStep session;
    EXPECT_FALSE(session.otgpdPolicy());
    session.setOtgpdPolicy(3);
    EXPECT_TRUE(session.otgpdPolicy());
    dimer.bindRgminTranslation(&session);
    gpr::TransitionParameters translation{0.1, 0.05, 50000.0};
    gpr::LBFGSInfo history = emptyRotInfo();
    gpr::Coord position = gpr::Coord::Zero(1, 3);
    gpr::Coord force(1, 3);
    gpr::Coord next;
    force << 1.0, 0.0, 0.0;
    dimer.translateWithForce(position, force, translation, history, next);
    EXPECT_NEAR(next(0, 0), 0.01, 1e-12);

    position = next;
    force << 0.5, 0.0, 0.0;
    dimer.translateWithForce(position, force, translation, history, next);
    EXPECT_EQ(session.pairCount(), 1u);
    EXPECT_NEAR(next(0, 0) - position(0, 0), 0.01, 1e-6);

    session.setOtgpdPolicy(3);
    force << 10.0, 0.0, 0.0;
    dimer.translateWithForce(position, force, translation, history, next);
    EXPECT_NEAR((next - position).norm(), 0.05, 1e-12);
    position = next;
    force << 1.0, 0.0, 0.0;
    dimer.translateWithForce(position, force, translation, history, next);
    EXPECT_EQ(session.pairCount(), 0u);
    EXPECT_NEAR(next(0, 0) - position(0, 0), 0.01, 1e-12);

    session.setOtgpdPolicy(0);
    EXPECT_FALSE(session.otgpdPolicy());
}

TEST(RgDimerRotationTest, OtgpdPolicyKeepsLargeRigidComponents)
{
    dimer::Dimer dimer(0.01, false);
    gpr::optim::RgminStep session;
    session.setOtgpdPolicy(9);
    dimer.bindRgminTranslation(&session);
    gpr::LBFGSInfo history = emptyRotInfo();
    gpr::Coord position(1, 9);
    position << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0;
    gpr::Coord force(1, 9);
    force << 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    gpr::Coord next;

    gpr::TransitionParameters open{0.1, 0.05, 50000.0};
    dimer.translateWithForce(position, force, open, history, next);
    EXPECT_NEAR((next - position).norm(), 0.0, 1e-12);

    session.forget();
    gpr::TransitionParameters tight{0.1, 0.05, 0.001};
    dimer.translateWithForce(position, force, tight, history, next);
    EXPECT_NEAR((next - position - 0.01 * force).norm(), 0.0, 1e-12);
}
