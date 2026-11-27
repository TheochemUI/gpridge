// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

// The H2CO rotation-3 fixture is the training set whose unlimited SCG
// fit stayed on a plateau: the objective moved inside its tolerance, the
// step stayed larger than the solution tolerance, and the gradient did
// not fall. Unlimited SCG used to repeat that step until the run was
// killed. This test hands SCG that parameter vector and a plateau with
// the same shape, and cuts the objective off once the old loop is still
// walking. The fit has to return before that cut.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "../../../gpr/ml/SCG.h"

namespace {

struct Fixture {
    Eigen::VectorXd theta;
    double energy = 0.0;
    int rows = 0;
    bool have_energy = false;
};

Fixture readFixture(const std::string& path)
{
    Fixture fixture;
    std::ifstream in(path);
    EXPECT_TRUE(in.good()) << path;
    std::string tag;
    while (in >> tag) {
        if (tag == "theta") {
            std::string line;
            std::getline(in, line);
            std::istringstream values(line);
            std::vector<double> theta;
            double value = 0.0;
            while (values >> value)
                theta.push_back(value);
            fixture.theta =
                Eigen::VectorXd(static_cast<Eigen::Index>(theta.size()));
            for (std::size_t i = 0; i < theta.size(); ++i)
                fixture.theta(static_cast<Eigen::Index>(i)) = theta[i];
        } else if (tag == "rows") {
            in >> fixture.rows;
        } else if (tag == "row" && !fixture.have_energy) {
            std::string line;
            std::getline(in, line);
            std::istringstream values(line);
            double value = 0.0;
            for (int i = 0; i < 13 && values >> value; ++i) {
                if (i == 12) {
                    fixture.energy = value;
                    fixture.have_energy = true;
                }
            }
        } else if (!tag.empty() && tag[0] != '#') {
            std::string rest;
            std::getline(in, rest);
        }
    }
    return fixture;
}

// Constant reported gradient, so a successful step does not reduce it.
// The value falls by much less than tolerance_func, and the step stays
// above tolerance_sol until damping has climbed for more successes than
// the parameter count. After the old loop is still iterating, the value
// becomes non-finite and that loop has to stop as a failure.
//
// Finite-difference SCG spends a curvature probe and a trial on each
// accepted step, after the opening evaluation. The stop's period is
// max(n, 2). For this fixture n is 5, so the period is 5 and the return
// is 1 + 2*5 evaluations. The objective is cut n evaluations later, one
// per parameter, so the cut is past that return and still inside the
// walk. The cut is 16.
struct Plateau {
    Eigen::VectorXd origin;
    double energy0 = 0.0;
    int calls = 0;
    int cutoff = 0;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++calls;
        if (calls > cutoff) {
            eg.energy = std::numeric_limits<double>::quiet_NaN();
            eg.gradient = Eigen::VectorXd::Constant(
                w.size(), std::numeric_limits<double>::quiet_NaN());
            return;
        }
        eg.energy = energy0 + 1.0e-6 * (w(0) - origin(0));
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        eg.gradient(0) = 1.0;
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double&)
    {
        return false;
    }
};

}  // namespace

TEST(H2coRotationFit, unlimitedScgReturnsBeforeThePlateauRepeats)
{
    const Fixture fixture = readFixture("tests/gpr/ml/h2co_rotation3_fit.txt");
    ASSERT_EQ(fixture.theta.size(), 5);
    ASSERT_EQ(fixture.rows, 5);
    ASSERT_TRUE(std::isfinite(fixture.energy));

    Plateau plateau;
    plateau.origin = fixture.theta;
    plateau.energy0 = fixture.energy;
    const int n = static_cast<int>(fixture.theta.size());
    const int period = std::max(n, 2);
    const int period_evaluations = 1 + 2 * period;
    plateau.cutoff = period_evaluations + n;

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 0;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1.0e-2;
    settings.common.tolerance_sol = 1.0e-8;
    settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;

    funcmin::SCG scg;
    scg.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = fixture.theta;
    const gpr::EigenMatrix inputs(0, 0);
    const Eigen::VectorXd empty(0);
    scg.optimize(inputs, empty, empty, theta,
                 &Plateau::evaluateEnergyAndGradient, plateau, 0.0);

    EXPECT_FALSE(scg.failedOptim);
    EXPECT_LT(plateau.calls, plateau.cutoff);
    EXPECT_GT(plateau.calls, 1);
}

// One equal-value step of a one-parameter fit is the overshoot, not a
// repeated period. The objective stays finite through that step (the
// opening evaluation, its curvature probe, and its trial) and is cut on
// the next evaluation. A period of n = 1 returns inside the finite
// region. A period of max(n, 2) is still walking when the value becomes
// non-finite.
TEST(H2coRotationFit, oneFlatStepDoesNotStopAOneParameterFit)
{
    Plateau plateau;
    plateau.origin = Eigen::VectorXd::Zero(1);
    plateau.energy0 = 0.0;
    const int one_step_evaluations = 1 + 2 * 1;
    plateau.cutoff = one_step_evaluations;

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 0;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1.0e-2;
    settings.common.tolerance_sol = 1.0e-8;
    settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;

    funcmin::SCG scg;
    scg.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = plateau.origin;
    const gpr::EigenMatrix inputs(0, 0);
    const Eigen::VectorXd empty(0);
    scg.optimize(inputs, empty, empty, theta,
                 &Plateau::evaluateEnergyAndGradient, plateau, 0.0);

    EXPECT_TRUE(scg.failedOptim);
    EXPECT_GT(plateau.calls, one_step_evaluations);
}
