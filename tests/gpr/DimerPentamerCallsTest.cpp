// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// The python TestDimer LJ pentamer, pinned at the same oracle counts as
// python/tests/test_dimer_pentamer_calls.py. The parameter block is the
// one GPDimer.run builds: canonical readcon dimer defaults, then the
// python GP defaults (lambda 10, lambda_limit 1e20, noise 1e-4), fmax
// 0.05 and 200 outer steps. The orientation is numpy
// Generator(PCG64, seed 42).standard_normal((5, 3)), normalized and
// scaled by 0.01 (numpy 2.5.5). Masses are ASE's Ne mass, 20.1797.

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "AseOracle.h"
#include "gpr/AtomicDimer.h"
#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/ForceNorm.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/potentials/PotentialWrapper.h"

namespace {

using ase_oracle::AseLennardJones;
using ase_oracle::kAtoms;

constexpr double kFmax = 0.05;
constexpr double kSaddleEnergy = -8.480628;
constexpr double kNeonMass = 20.1797;

// numpy 2.5.5: Generator(42).standard_normal((5, 3)), normalized, times 0.01.
constexpr double kOrientation[15] = {
    0.0008855403779416295, -0.003022304884372348,  0.0021808913241645545,
    0.0027333815193518844, -0.005669916631290541,  -0.003784272721384704,
    0.0003715178651232852, -0.0009190347484652404, -4.8825958092650634e-05,
    -0.002479036759715254, 0.002555624435783889,   0.0022603464335335995,
    0.0001918922592761502, 0.003275883338256932,   0.001358632079182291};

AseLennardJones& aseOracle()
{
    static AseLennardJones oracle;
    return oracle;
}

struct Pin {
    ConvergenceNormType norm;
    gpr::GPModelProfile profile;
    int lower;
    const char* name;
};

std::vector<double> componentPositions(const std::string& path)
{
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string line;
    while (std::getline(in, line)) {
        if (line == "Coordinates of Component 1") break;
    }
    std::vector<double> coords;
    for (int atom = 0; atom < kAtoms; ++atom) {
        if (!std::getline(in, line))
            throw std::runtime_error("short coordinate block in " + path);
        std::istringstream row(line);
        double x = 0.0, y = 0.0, z = 0.0;
        row >> x >> y >> z;
        coords.push_back(x);
        coords.push_back(y);
        coords.push_back(z);
    }
    return coords;
}

gpr::Coord startGeometry()
{
    const std::vector<double> reactant =
        componentPositions("examples/lj-pentamer/reactant.con");
    const std::vector<double> product =
        componentPositions("examples/lj-pentamer/product.con");
    gpr::Coord positions(1, 3 * kAtoms);
    for (int i = 0; i < 3 * kAtoms; ++i)
        positions(0, i) = 0.6 * reactant[i] + 0.4 * product[i];
    return positions;
}

gpr::AtomsConfiguration pentamerConfig(const gpr::Coord& positions)
{
    gpr::AtomsConfiguration cfg;
    cfg.positions = positions;
    cfg.is_frozen.resize(1, kAtoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, kAtoms);
    for (int atom = 0; atom < kAtoms; ++atom)
        cfg.id(0, atom) = atom;
    cfg.atomicNrs.resize(1, kAtoms);
    cfg.atomicNrs.setConstant(10);
    cfg.atomic_masses = Eigen::VectorXd::Constant(kAtoms, kNeonMass);
    cfg.type.resize(1, kAtoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(kAtoms);
    cfg.atoms_mov.type.setZero();
    cfg.atoms_mov.positions = positions;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype.setConstant(EMPTY);
    cfg.n_pt = 0;
    aux::ProblemSetUp setup;
    setup.setPairtypeForMovingAtoms(cfg.atoms_mov.type, cfg.n_pt, cfg.pairtype);
    return cfg;
}

gpr::InputParameters pythonDimerParameters(ConvergenceNormType norm)
{
    gpr::InputParameters params;
    gpr::CanonicalDimerDefaultOptions options;
    options.report_level = 0;
    gpr::applyCanonicalReadconDimerDefaults(params, options);
    params.gp_sigma2.value = 1e-4;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-4;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 400;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.lambda_limit.value = 1e20;
    params.lambda.value = 10.0;
    params.check_derivative.value = "false";
    params.T_dimer.value = kFmax;
    params.num_bigiter.value = 200;
    params.convergence_force_norm.value = static_cast<int>(norm);
    return params;
}

class PentamerPinTest : public ::testing::TestWithParam<Pin> { };

TEST_P(PentamerPinTest, CertifiedSaddleAtThePinnedCallCount)
{
    const Pin pin = GetParam();
    const gpr::Coord positions = startGeometry();
    const gpr::AtomsConfiguration cfg = pentamerConfig(positions);
    const gpr::InputParameters params = pythonDimerParameters(pin.norm);
    EXPECT_DOUBLE_EQ(params.prior_nu.value, 20.0);
    EXPECT_DOUBLE_EQ(params.prior_s2.value, 1.0);

    gpr::Observation initial;
    initial.R.resize(0, 3 * kAtoms);
    initial.E.resize(0, 1);
    initial.G.resize(0, 3 * kAtoms);
    gpr::Observation middle;
    middle.R = positions;
    middle.E.resize(0, 1);
    middle.G.resize(0, 3 * kAtoms);
    gpr::Coord orientation(1, 3 * kAtoms);
    for (int i = 0; i < 3 * kAtoms; ++i)
        orientation(0, i) = kOrientation[i];

    atmd::AtomicDimer dimer;
    dimer.initialize(params, initial, middle, orientation, cfg);
    ASSERT_NE(dimer.getGPRModel(), nullptr);
    // GPDimer applies Surrogate.map() before the profile. The C++ model
    // default leaves the HS-SVD backend on and the PSIS grid off.
    auto* model = dimer.getGPRModel();
    model->setUncertaintyMode(gpr::UncertaintyMode::MAP);
    model->setUsePsisLaplace(false);
    model->setUsePsisDeterministicGrid(true);
    model->setUseDeltaMethod(false);
    model->setRFFFeaturesRequested(0);
    model->setHssvdBackend(false);
    model->setDisableOutputNormalization(false);
    model->setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::SCG);
    model->setModelProfile(pin.profile);
    // Start the ASE worker before the search so the fork happens outside
    // the dimer's evaluation.
    (void)aseOracle();

    pot::PotentialWrapper lj([](long n, const double* r, const int*,
                                double* force, double* energy, double*,
                                const double*) {
        if (n != kAtoms)
            throw std::runtime_error("pentamer oracle expects 5 atoms");
        aseOracle().evaluate(r, force, energy);
    });
    dimer.execute(lj);

    const auto calls = dimer.getTotalForceCalls();
    EXPECT_TRUE(dimer.getConverged()) << pin.name << " calls=" << calls;
    EXPECT_TRUE(dimer.getForceStopCertified()) << pin.name;
    EXPECT_EQ(dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::ForceConverged)
        << pin.name;
#ifdef USE_RGMIN
    // Rgmin's L-BFGS meets the gradient tolerance inside this window.
    // Builtin SCG does not, so the window is not built when USE_RGMIN
    // is off.
    EXPECT_GE(calls, pin.lower) << pin.name;
    EXPECT_LE(calls, pin.lower + 3) << pin.name;
#else
    // Builtin SCG (-Duse_rgmin=disabled). These oracle counts are
    // deterministic. The window above belongs to the rgmin stepper.
    const std::string pin_name(pin.name);
    int disabled_calls = -1;
    if (pin_name == "l2+extended")
        disabled_calls = 48;
    else if (pin_name == "l2+gprd_zbl")
        disabled_calls = 69;
    else if (pin_name == "max_force_on_atom+extended")
        disabled_calls = 48;
    else if (pin_name == "max_force_on_atom+gprd_zbl")
        disabled_calls = 59;
    else
        ADD_FAILURE() << "no disabled pin for " << pin.name;
    EXPECT_EQ(calls, disabled_calls) << pin.name;
#endif

    const Eigen::VectorXd final_coord = dimer.getFinalCoordOfMidPoint();
    ASSERT_EQ(final_coord.size(), 3 * kAtoms);
    std::vector<double> final_forces(static_cast<std::size_t>(3 * kAtoms));
    double final_energy = 0.0;
    aseOracle().evaluate(final_coord.data(), final_forces.data(),
                         &final_energy);
    EXPECT_NEAR(final_energy, kSaddleEnergy, 1e-3) << pin.name;
    const double force =
        gpr::forceNorm(Eigen::Map<const Eigen::VectorXd>(final_forces.data(),
                                                         final_coord.size()),
                       pin.norm);
    EXPECT_LT(force, kFmax) << pin.name;
}

INSTANTIATE_TEST_SUITE_P(
    LjPentamer, PentamerPinTest,
    ::testing::Values(Pin{ConvergenceNormType::L2_NORM,
                          gpr::GPModelProfile::EXTENDED, 49, "l2+extended"},
                      Pin{ConvergenceNormType::L2_NORM,
                          gpr::GPModelProfile::GPRD_ZBL, 56, "l2+gprd_zbl"},
                      Pin{ConvergenceNormType::MAX_FORCE_ON_ATOM,
                          gpr::GPModelProfile::EXTENDED, 52,
                          "max_force_on_atom+extended"},
                      Pin{ConvergenceNormType::MAX_FORCE_ON_ATOM,
                          gpr::GPModelProfile::GPRD_ZBL, 56,
                          "max_force_on_atom+gprd_zbl"}));

}  // namespace
