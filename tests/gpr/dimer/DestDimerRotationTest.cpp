// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <gtest/gtest.h>

#include "../../../gpr/dimer/Dimer.h"
#include "../../../structures/Structures.h"

#ifdef USE_RGMIN

namespace {

gpr::LBFGSInfo emptyRotInfo()
{
    gpr::LBFGSInfo info;
    info.num_lbfgs_iter = 5;
    info.deltaOrient.resize(0, 0);
    info.deltaF.resize(0, 0);
    return info;
}

// Quadratic index-1 surface: E = -1/2 x^2 + 1/2 y^2. Gradient is
// (-x, y). The downhill axis is e_x and C_N = -1.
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

}  // namespace

TEST(DestDimerRotationTest, QuadraticDoubleWellRecoversDownhillAxis)
{
    dimer::Dimer dimer(0.01, true);
    gpr::Coord R(1, 2);
    R << 0.0, 0.0;
    gpr::Coord orient(1, 2);
    orient << 0.2, 0.7;
    orient /= orient.norm();
    gpr::Coord G01(2, 2);
    G01.row(0) << 0.0, 0.0;
    G01.row(1) << -0.01 * orient(0, 0), 0.01 * orient(0, 1);
    gpr::LBFGSInfo rot = emptyRotInfo();
    gpr::Coord orient_new;
    double curv = 0.0;
    gpr::Observation image1;
    auto eval = [](gpr::Observation& cand) {
        if (cand.R.rows() != 1 || cand.R.cols() != 2) return false;
        fillQuadraticG(cand);
        return true;
    };
    const auto rc = dimer.rotateWithImage1Evaluator(
        R, orient, G01, 1e-8, true, eval, rot, orient_new, curv, image1);
    ASSERT_EQ(rc, dimer::Dimer::RotationStepResult::Updated);
    ASSERT_EQ(orient_new.cols(), 2);
    EXPECT_GT(std::abs(orient_new(0, 0)), 0.9);
    EXPECT_LT(curv, 0.0);
}

TEST(DestDimerRotationTest, Index1SaddleKeepsNegativeCurvature)
{
    dimer::Dimer dimer(0.01, true);
    gpr::Coord R(1, 2);
    R << 0.0, 0.0;
    gpr::Coord orient(1, 2);
    orient << 1.0, 0.0;
    gpr::Coord G01(2, 2);
    G01.row(0) << 0.0, 0.0;
    G01.row(1) << -0.01, 0.0;
    gpr::LBFGSInfo rot = emptyRotInfo();
    gpr::Coord orient_new;
    double curv = 0.0;
    gpr::Observation image1;
    auto eval = [](gpr::Observation& cand) {
        if (cand.R.rows() != 1 || cand.R.cols() != 2) return false;
        fillQuadraticG(cand);
        return true;
    };
    const auto rc = dimer.rotateWithImage1Evaluator(
        R, orient, G01, 1e-8, true, eval, rot, orient_new, curv, image1);
    ASSERT_EQ(rc, dimer::Dimer::RotationStepResult::Updated);
    EXPECT_LT(curv, 0.0);
    EXPECT_GT(std::abs(orient_new(0, 0)), 0.9);
}

#else

TEST(DestDimerRotationTest, SkipsWithoutRgmin) { GTEST_SKIP(); }

#endif
