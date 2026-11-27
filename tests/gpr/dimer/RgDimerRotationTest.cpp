// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "../../../gpr/dimer/Dimer.h"
#include "../../../gpr/dimer/SphereRotation.h"
#include "../../../gpr/optimization/LBFGS.h"
#include "../../../gpr/optimization/PhysicalCurvatureBasis.h"
#include "../../../structures/Structures.h"

namespace {

constexpr double kSep = 0.01;
// In-tree Fourier one-step on E = -1/2 x^2 + 1/2 y^2, seed (0.2, 0.7)
// unit, empty L-BFGS (H0 = 0.01). Independent replica of
// rotateForce / estimateRotationalAngle / calculateRotationAngle.
constexpr double kInTreeFRotX = 1.0159498314695494;
constexpr double kInTreeFRotY = -0.29027138041987055;
// Fourier one-step on this well already lands on the downhill axis.
// Measured on the rg-enabled terra binary via optimizeRotationAngle.
constexpr double kInTreeOrientX = 1.0;
constexpr double kInTreeOrientY = 0.0;
constexpr double kInTreeCurv = -1.0;
constexpr double kInTreeTol = 1e-12;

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
    info.deltaOrient.resize(0, 0);
    info.deltaF.resize(0, 0);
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

void runQuadraticRotate(dimer::Dimer& dimer, bool dest, gpr::Coord& orient_new,
                        double& curv, gpr::Coord& f_rot)
{
    gpr::Coord R, orient, G01;
    quadraticFixture(R, orient, G01);
    dimer.rotateForce(G01, orient, f_rot);
#ifdef USE_RGMIN
    dimer.setUseRgminRotation(dest);
    ASSERT_EQ(dimer.usesRgminRotation(), dest);
#else
    (void)dest;
#endif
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

TEST(RgDimerRotationTest, ParallelRotationStepHasNoOrientedForce)
{
    dimer::Dimer dimer(kSep, true);
    gpr::Coord orient(1, 3);
    orient << 1.0, 0.0, 0.0;
    Eigen::VectorXd along(3);
    along << 2.0, 0.0, 0.0;
    Eigen::VectorXd across(3);
    across << 0.0, 1.0, 0.0;
    gpr::Coord F_rot(1, 3);
    F_rot << 0.0, 2.0, 0.0;
    gpr::Coord G01 = gpr::Coord::Zero(2, 3);
    gpr::Coord oriented;

    dimer.calculateOrientedRotationalForce(orient, along, F_rot, G01, oriented);
    ASSERT_EQ(oriented.rows(), 1);
    ASSERT_EQ(oriented.cols(), 3);
    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(std::isfinite(oriented(0, i))) << i;
        EXPECT_EQ(oriented(0, i), 0.0) << i;
    }

    dimer.calculateOrientedRotationalForce(orient, across, F_rot, G01,
                                           oriented);
    ASSERT_EQ(oriented.cols(), 3);
    EXPECT_NEAR(oriented(0, 0), 0.0, 1e-15);
    EXPECT_NEAR(oriented(0, 1), 2.0, 1e-15);
    EXPECT_NEAR(oriented(0, 2), 0.0, 1e-15);
}

TEST(RgDimerRotationTest, InTreeGoldenRotateForceMatlab)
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

TEST(RgDimerRotationTest, InTreeGoldenQuadraticOneStep)
{
    dimer::Dimer dimer(kSep, true);
#ifdef USE_RGMIN
    dimer.setUseRgminRotation(false);
    ASSERT_FALSE(dimer.usesRgminRotation());
#endif
    gpr::Coord R, orient, G01, f_rot, orient_new;
    quadraticFixture(R, orient, G01);
    dimer.rotateForce(G01, orient, f_rot);
    EXPECT_NEAR(f_rot(0, 0), kInTreeFRotX, kInTreeTol);
    EXPECT_NEAR(f_rot(0, 1), kInTreeFRotY, kInTreeTol);
    gpr::optim::LBFGS lbfgs;
    gpr::LBFGSInfo rot = emptyRotInfo();
    Eigen::VectorXd r;
    lbfgs.execute(f_rot, rot, r);
    gpr::Observation image1;
    auto eval = [](gpr::Observation& cand) {
        if (cand.R.rows() != 1 || cand.R.cols() != 2) return false;
        fillQuadraticG(cand);
        return true;
    };
    double curv = 0.0;
    const auto rc = dimer.optimizeRotationAngle(
        R, orient, G01, 1e-8, true, r, f_rot, eval, orient_new, curv, image1);
    ASSERT_EQ(rc, dimer::Dimer::RotationStepResult::Updated);
    ASSERT_EQ(orient_new.cols(), 2);
    EXPECT_NEAR(orient_new(0, 0), kInTreeOrientX, kInTreeTol);
    EXPECT_NEAR(orient_new(0, 1), kInTreeOrientY, kInTreeTol);
    EXPECT_NEAR(curv, kInTreeCurv, kInTreeTol);
}

#ifdef USE_RGMIN

TEST(RgDimerRotationTest, RgGoldenQuadraticEigenpair)
{
    dimer::Dimer dimer(kSep, true);
    gpr::Coord orient_new;
    gpr::Coord f_rot;
    double curv = 0.0;
    runQuadraticRotate(dimer, true, orient_new, curv, f_rot);
    ASSERT_EQ(orient_new.cols(), 2);
    EXPECT_NEAR(std::abs(orient_new(0, 0)), 1.0, 1e-12);
    EXPECT_NEAR(orient_new(0, 1), 0.0, 1e-12);
    EXPECT_NEAR(curv, -1.0, 1e-10);
}

TEST(RgDimerRotationTest, RotatedImageUsesTheQueriedSurfaceEnergyAndGradient)
{
    dimer::Dimer dimer(kSep, true);
    dimer.setUseRgminRotation(true);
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
    dimer.setUseRgminRotation(true);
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
        dimer.setUseRgminRotation(true);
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

TEST(RgDimerRotationTest, AfterRgInTreeGoldenStillHolds)
{
    dimer::Dimer dimer(kSep, true);
    gpr::Coord in_tree;
    gpr::Coord dest;
    gpr::Coord f_rot;
    double curv_in = 0.0;
    double curv_dest = 0.0;
    runQuadraticRotate(dimer, false, in_tree, curv_in, f_rot);
    runQuadraticRotate(dimer, true, dest, curv_dest, f_rot);
    EXPECT_NEAR(std::abs(in_tree(0, 0)), 1.0, kInTreeTol);
    EXPECT_NEAR(in_tree(0, 1), 0.0, kInTreeTol);
    EXPECT_NEAR(curv_in, -1.0, kInTreeTol);
    EXPECT_NEAR(std::abs(dest(0, 0)), 1.0, 1e-12);
    EXPECT_NEAR(dest(0, 1), 0.0, 1e-12);
    EXPECT_NEAR(curv_dest, -1.0, 1e-10);
    EXPECT_NEAR(std::abs(in_tree(0, 0) * dest(0, 0)), 1.0, 1e-12);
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

// A refused seed at a new center must not keep the previous sphere solver.
// The retry builds a fresh solver, so it matches a cold start at that center.
TEST(RgDimerRotationTest, RefusedSeedRetriesWithAFreshSolver)
{
    constexpr double kSeparation = 0.2;
    const auto fill = [](gpr::Observation& image) {
        const double x = image.R(0, 0);
        const double y = image.R(0, 1);
        const double z = image.R(0, 2);
        image.G.resize(1, 3);
        image.G(0, 0) = x;
        image.G(0, 1) = y * y * y;
        image.G(0, 2) = 20.0 * z;
        image.E.resize(1, 1);
        image.E(0, 0) = 0.5 * x * x + 0.25 * y * y * y * y + 10.0 * z * z;
        return true;
    };
    const auto gradient_at = [&](const gpr::Coord& center) {
        gpr::Observation image;
        image.R = center;
        EXPECT_TRUE(fill(image));
        return Eigen::VectorXd(image.G.row(0).transpose());
    };
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(3, 3);
    gpr::Coord orient(1, 3);
    orient << 0.4, 0.5, 0.3;
    orient /= orient.norm();
    gpr::Coord center_a(1, 3);
    center_a.setZero();

    dimer::SphereRotation warm;
    const auto accept = [&](gpr::Observation& image) { return fill(image); };
    for (int step = 0; step < 3; ++step) {
        gpr::Coord rotated;
        gpr::Observation endpoint;
        ASSERT_TRUE(warm.step(center_a, orient, gradient_at(center_a),
                              kSeparation, physical, 8, accept, nullptr,
                              rotated, endpoint));
        orient = rotated;
    }

    gpr::Coord center_b(1, 3);
    center_b << 0.4, 1.2, -0.3;
    const gpr::Coord orient_b = orient;
    const Eigen::VectorXd gradient_b = gradient_at(center_b);
    bool refuse_seed = true;
    gpr::Coord ignored;
    gpr::Observation ignored_endpoint;
    EXPECT_FALSE(warm.step(
        center_b, orient_b, gradient_b, kSeparation, physical, 8,
        [&](gpr::Observation& image) {
            if (refuse_seed) {
                refuse_seed = false;
                return false;
            }
            return fill(image);
        },
        nullptr, ignored, ignored_endpoint));

    gpr::Coord retried;
    gpr::Observation retried_endpoint;
    ASSERT_TRUE(warm.step(center_b, orient_b, gradient_b, kSeparation, physical,
                          8, accept, nullptr, retried, retried_endpoint));

    dimer::SphereRotation cold;
    gpr::Coord cold_orient;
    gpr::Observation cold_endpoint;
    ASSERT_TRUE(cold.step(center_b, orient_b, gradient_b, kSeparation, physical,
                          8, accept, nullptr, cold_orient, cold_endpoint));
    EXPECT_NEAR((retried - cold_orient).norm(), 0.0, 1e-10);
    EXPECT_NEAR((retried_endpoint.R - cold_endpoint.R).norm(), 0.0, 1e-10);
    EXPECT_NEAR(retried_endpoint.E(0, 0), cold_endpoint.E(0, 0), 1e-10);
}

// A start that refuses the measured endpoint must not publish a sphere
// session. The retry therefore repeats Rayleigh-Ritz and matches a start
// that never failed.
TEST(RgDimerRotationTest, FailedStartRetriesRayleighRitz)
{
    dimer::Dimer dimer(kSep, true);
    dimer.setUseRgminRotation(true);
    gpr::Coord center(1, 3);
    center.setZero();
    gpr::Coord orient(1, 3);
    orient << 0.3, 0.7, 0.2;
    orient /= orient.norm();
    gpr::Observation seed;
    seed.R = center + kSep * orient;
    fillGapped3dG(seed);
    gpr::Coord gradients(2, 3);
    gradients.row(0).setZero();
    gradients.row(1) = seed.G;

    bool shift_endpoint = true;
    const auto evaluate = [&](gpr::Observation& image) {
        fillGapped3dG(image);
        if (shift_endpoint) image.R(0, 0) += 1.0;
        return true;
    };
    gpr::LBFGSInfo history = emptyRotInfo();
    gpr::Coord orient_new(1, 3);
    orient_new << 0.2, 0.1, 0.4;
    const gpr::Coord orient_before = orient_new;
    double curvature = 42.0;
    gpr::Observation image1;
    image1.E.resize(1, 1);
    image1.E(0, 0) = 7.0;
    EXPECT_EQ(dimer.rotateWithImage1Evaluator(center, orient, gradients, 1e-8,
                                              true, evaluate, history,
                                              orient_new, curvature, image1),
              dimer::Dimer::RotationStepResult::EvaluationFailed);
    EXPECT_FALSE(history.sphere_rotation);
    EXPECT_NEAR((orient_new - orient_before).norm(), 0.0, 0.0);

    shift_endpoint = false;
    gpr::Coord retried;
    double retried_curvature = 0.0;
    gpr::Observation retried_image;
    ASSERT_EQ(dimer.rotateWithImage1Evaluator(center, orient, gradients, 1e-8,
                                              true, evaluate, history, retried,
                                              retried_curvature, retried_image),
              dimer::Dimer::RotationStepResult::Updated);

    dimer::Dimer cold(kSep, true);
    cold.setUseRgminRotation(true);
    gpr::LBFGSInfo cold_history = emptyRotInfo();
    gpr::Coord cold_orient;
    double cold_curvature = 0.0;
    gpr::Observation cold_image;
    ASSERT_EQ(cold.rotateWithImage1Evaluator(
                  center, orient, gradients, 1e-8, true, evaluate, cold_history,
                  cold_orient, cold_curvature, cold_image),
              dimer::Dimer::RotationStepResult::Updated);
    EXPECT_NEAR((retried - cold_orient).norm(), 0.0, 1e-12);
    EXPECT_NEAR(retried_curvature, cold_curvature, 1e-12);
    EXPECT_NEAR((retried_image.R - cold_image.R).norm(), 0.0, 1e-12);
}

// The published rgmin session is the curvature history Dimer::rotate keeps
// when an image is refused. The next accepted step is that history's
// observable, so it has to match a session that never refused.
bool fillAnharmonic(gpr::Observation& image)
{
    const double x = image.R(0, 0);
    const double y = image.R(0, 1);
    const double z = image.R(0, 2);
    image.G.resize(1, 3);
    image.G(0, 0) = x;
    image.G(0, 1) = y * y * y;
    image.G(0, 2) = 20.0 * z;
    image.E.resize(1, 1);
    image.E(0, 0) = 0.5 * x * x + 0.25 * y * y * y * y + 10.0 * z * z;
    return true;
}

Eigen::VectorXd anharmonicGradient(const gpr::Coord& center)
{
    gpr::Observation image;
    image.R = center;
    EXPECT_TRUE(fillAnharmonic(image));
    return image.G.row(0).transpose();
}

void expectSameStep(const gpr::Coord& left, const gpr::Observation& left_image,
                    const gpr::Coord& right,
                    const gpr::Observation& right_image)
{
    ASSERT_EQ(left.rows(), right.rows());
    ASSERT_EQ(left.cols(), right.cols());
    EXPECT_EQ((left - right).norm(), 0.0);
    ASSERT_EQ(left_image.R.rows(), right_image.R.rows());
    ASSERT_EQ(left_image.R.cols(), right_image.R.cols());
    ASSERT_EQ(left_image.E.rows(), right_image.E.rows());
    ASSERT_EQ(left_image.E.cols(), right_image.E.cols());
    ASSERT_EQ(left_image.G.rows(), right_image.G.rows());
    ASSERT_EQ(left_image.G.cols(), right_image.G.cols());
    EXPECT_EQ((left_image.R - right_image.R).norm(), 0.0);
    EXPECT_EQ((left_image.E - right_image.E).norm(), 0.0);
    EXPECT_EQ((left_image.G - right_image.G).norm(), 0.0);
}

bool takeAcceptedSteps(dimer::SphereRotation& session, const gpr::Coord& center,
                       const Eigen::VectorXd& gradient,
                       const Eigen::MatrixXd& physical, gpr::Coord& orient,
                       int count)
{
    constexpr double kSeparation = 0.2;
    for (int step = 0; step < count; ++step) {
        gpr::Coord rotated;
        gpr::Observation endpoint;
        if (!session.step(center, orient, gradient, kSeparation, physical, 8,
                          fillAnharmonic, nullptr, rotated, endpoint))
            return false;
        orient = rotated;
    }
    return true;
}

// Three accepted steps, then the first line-search image is refused. The
// following accepted step matches a twin that never refused.
TEST(RgDimerRotationTest, RefusedFirstLineSearchImageMatchesUntouchedTwin)
{
    constexpr double kSeparation = 0.2;
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(3, 3);
    gpr::Coord center(1, 3);
    center.setZero();
    const Eigen::VectorXd gradient = anharmonicGradient(center);
    gpr::Coord seed(1, 3);
    seed << 0.4, 0.5, 0.3;
    seed /= seed.norm();

    dimer::SphereRotation warm;
    dimer::SphereRotation twin;
    gpr::Coord warm_orient = seed;
    gpr::Coord twin_orient = seed;
    ASSERT_TRUE(
        takeAcceptedSteps(warm, center, gradient, physical, warm_orient, 3));
    ASSERT_TRUE(
        takeAcceptedSteps(twin, center, gradient, physical, twin_orient, 3));
    ASSERT_EQ((warm_orient - twin_orient).norm(), 0.0);

    int calls = 0;
    gpr::Coord ignored = warm_orient;
    gpr::Observation ignored_endpoint;
    EXPECT_FALSE(warm.step(
        center, warm_orient, gradient, kSeparation, physical, 8,
        [&](gpr::Observation& image) {
            ++calls;
            if (calls == 1) return false;
            return fillAnharmonic(image);
        },
        nullptr, ignored, ignored_endpoint));
    EXPECT_EQ((ignored - warm_orient).norm(), 0.0);

    gpr::Coord retried;
    gpr::Observation retried_endpoint;
    ASSERT_TRUE(warm.step(center, warm_orient, gradient, kSeparation, physical,
                          8, fillAnharmonic, nullptr, retried,
                          retried_endpoint));
    gpr::Coord twin_next;
    gpr::Observation twin_endpoint;
    ASSERT_TRUE(twin.step(center, twin_orient, gradient, kSeparation, physical,
                          8, fillAnharmonic, nullptr, twin_next,
                          twin_endpoint));
    expectSameStep(retried, retried_endpoint, twin_next, twin_endpoint);
}

// The seed at a new center is accepted and the second image is refused.
// The retry matches a cold start, including when a published session
// already exists at the previous center.
TEST(RgDimerRotationTest, RefusedSecondImageAtNewCenterMatchesColdStart)
{
    constexpr double kSeparation = 0.2;
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(3, 3);
    gpr::Coord center_a(1, 3);
    center_a.setZero();
    const Eigen::VectorXd gradient_a = anharmonicGradient(center_a);
    gpr::Coord orient(1, 3);
    orient << 0.4, 0.5, 0.3;
    orient /= orient.norm();

    dimer::SphereRotation warm;
    ASSERT_TRUE(
        takeAcceptedSteps(warm, center_a, gradient_a, physical, orient, 3));

    gpr::Coord center_b(1, 3);
    center_b << 0.4, 1.2, -0.3;
    const Eigen::VectorXd gradient_b = anharmonicGradient(center_b);
    const gpr::Coord orient_b = orient;
    int calls = 0;
    gpr::Coord ignored = orient_b;
    gpr::Observation ignored_endpoint;
    EXPECT_FALSE(warm.step(
        center_b, orient_b, gradient_b, kSeparation, physical, 8,
        [&](gpr::Observation& image) {
            ++calls;
            if (calls == 2) return false;
            return fillAnharmonic(image);
        },
        nullptr, ignored, ignored_endpoint));
    EXPECT_EQ((ignored - orient_b).norm(), 0.0);

    gpr::Coord retried;
    gpr::Observation retried_endpoint;
    ASSERT_TRUE(warm.step(center_b, orient_b, gradient_b, kSeparation, physical,
                          8, fillAnharmonic, nullptr, retried,
                          retried_endpoint));

    dimer::SphereRotation cold;
    gpr::Coord cold_orient;
    gpr::Observation cold_endpoint;
    ASSERT_TRUE(cold.step(center_b, orient_b, gradient_b, kSeparation, physical,
                          8, fillAnharmonic, nullptr, cold_orient,
                          cold_endpoint));
    expectSameStep(retried, retried_endpoint, cold_orient, cold_endpoint);
}

// Three accepted steps, one step whose evaluator always refuses, then one
// accepted step. The orientation matches the fourth step of a session
// that never refused.
TEST(RgDimerRotationTest, RefusedWarmStepKeepsPublishedCurvature)
{
    constexpr double kSeparation = 0.2;
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(3, 3);
    gpr::Coord center(1, 3);
    center.setZero();
    const Eigen::VectorXd gradient = anharmonicGradient(center);
    gpr::Coord seed(1, 3);
    seed << 0.4, 0.5, 0.3;
    seed /= seed.norm();

    dimer::SphereRotation warm;
    dimer::SphereRotation twin;
    gpr::Coord warm_orient = seed;
    gpr::Coord twin_orient = seed;
    ASSERT_TRUE(
        takeAcceptedSteps(warm, center, gradient, physical, warm_orient, 3));
    ASSERT_TRUE(
        takeAcceptedSteps(twin, center, gradient, physical, twin_orient, 3));
    ASSERT_EQ((warm_orient - twin_orient).norm(), 0.0);

    gpr::Coord ignored = warm_orient;
    gpr::Observation ignored_endpoint;
    EXPECT_FALSE(warm.step(
        center, warm_orient, gradient, kSeparation, physical, 8,
        [](gpr::Observation&) { return false; }, nullptr, ignored,
        ignored_endpoint));
    EXPECT_EQ((ignored - warm_orient).norm(), 0.0);

    gpr::Coord retried;
    gpr::Observation retried_endpoint;
    ASSERT_TRUE(warm.step(center, warm_orient, gradient, kSeparation, physical,
                          8, fillAnharmonic, nullptr, retried,
                          retried_endpoint));
    gpr::Coord twin_next;
    gpr::Observation twin_endpoint;
    ASSERT_TRUE(twin.step(center, twin_orient, gradient, kSeparation, physical,
                          8, fillAnharmonic, nullptr, twin_next,
                          twin_endpoint));
    expectSameStep(retried, retried_endpoint, twin_next, twin_endpoint);
}

// Dimer::rotate leaves the published sphere session in place on
// EvaluationFailed. That session's next accepted step matches a dimer
// that never refused.
TEST(RgDimerRotationTest, RefusedWarmRotationMatchesUntouchedDimer)
{
    gpr::Coord center(1, 3);
    center.setZero();
    gpr::Coord seed(1, 3);
    seed << 0.4, 0.5, 0.3;
    seed /= seed.norm();
    gpr::Observation image;
    image.R = center + kSep * seed;
    ASSERT_TRUE(fillAnharmonic(image));
    gpr::Coord gradients(2, 3);
    gradients.row(0).setZero();
    gradients.row(1) = image.G;

    const auto accept = [](gpr::Observation& candidate) {
        return fillAnharmonic(candidate);
    };
    const auto advance = [&](dimer::Dimer& dimer, gpr::LBFGSInfo& history,
                             gpr::Coord& orient) {
        gpr::Coord rotated;
        double curvature = 0.0;
        gpr::Observation endpoint;
        if (dimer.rotateWithImage1Evaluator(center, orient, gradients, 1e-8,
                                            true, accept, history, rotated,
                                            curvature, endpoint) !=
            dimer::Dimer::RotationStepResult::Updated)
            return false;
        orient = rotated;
        return true;
    };

    dimer::Dimer warm(kSep, true);
    warm.setUseRgminRotation(true);
    gpr::LBFGSInfo warm_history = emptyRotInfo();
    gpr::Coord warm_orient = seed;
    dimer::Dimer twin(kSep, true);
    twin.setUseRgminRotation(true);
    gpr::LBFGSInfo twin_history = emptyRotInfo();
    gpr::Coord twin_orient = seed;
    for (int step = 0; step < 3; ++step) {
        ASSERT_TRUE(advance(warm, warm_history, warm_orient));
        ASSERT_TRUE(advance(twin, twin_history, twin_orient));
    }
    ASSERT_EQ((warm_orient - twin_orient).norm(), 0.0);
    ASSERT_TRUE(warm_history.sphere_rotation);

    gpr::Coord orient_new = warm_orient;
    double curvature = 42.0;
    gpr::Observation endpoint;
    endpoint.E.resize(1, 1);
    endpoint.E(0, 0) = 7.0;
    EXPECT_EQ(warm.rotateWithImage1Evaluator(
                  center, warm_orient, gradients, 1e-8, true,
                  [](gpr::Observation&) { return false; }, warm_history,
                  orient_new, curvature, endpoint),
              dimer::Dimer::RotationStepResult::EvaluationFailed);
    EXPECT_TRUE(warm_history.sphere_rotation);
    EXPECT_EQ((orient_new - warm_orient).norm(), 0.0);
    EXPECT_EQ(curvature, 42.0);

    gpr::Coord retried;
    double retried_curvature = 0.0;
    gpr::Observation retried_image;
    ASSERT_EQ(warm.rotateWithImage1Evaluator(
                  center, warm_orient, gradients, 1e-8, true, accept,
                  warm_history, retried, retried_curvature, retried_image),
              dimer::Dimer::RotationStepResult::Updated);
    gpr::Coord twin_next;
    double twin_curvature = 0.0;
    gpr::Observation twin_image;
    ASSERT_EQ(twin.rotateWithImage1Evaluator(
                  center, twin_orient, gradients, 1e-8, true, accept,
                  twin_history, twin_next, twin_curvature, twin_image),
              dimer::Dimer::RotationStepResult::Updated);
    EXPECT_EQ((retried - twin_next).norm(), 0.0);
    EXPECT_EQ(retried_curvature, twin_curvature);
    expectSameStep(retried, retried_image, twin_next, twin_image);
}

#else

TEST(RgDimerRotationTest, RgRequiresRgmin)
{
    GTEST_SKIP();
}

#endif
