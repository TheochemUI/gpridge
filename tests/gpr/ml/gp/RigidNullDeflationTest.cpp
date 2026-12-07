// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/PhaseTimers.h"
#include "gpr/ml/gp/RigidNullDeflation.h"
#include "gpr/potentials/AnalyticalPotentials.h"

namespace {

gpr::AtomsConfiguration freeFourAtomConfig()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 4;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 1.15, 0.0, 0.0, 0.25, 1.05, 0.0, 0.35, 0.30,
        0.95;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1, 2, 3;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    cfg.atoms_mov.positions = cfg.positions;
    cfg.atoms_froz_active.positions.resize(0, 0);
    cfg.atoms_froz_active.type.resize(0, 0);
    cfg.atoms_froz_inactive.positions.resize(0, 0);
    cfg.atoms_froz_inactive.type.resize(0, 0);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    std::fill_n(cfg.cell, 9, 0.0);
    return cfg;
}

gpr::AtomsConfiguration linearFourAtomConfig()
{
    gpr::AtomsConfiguration cfg = freeFourAtomConfig();
    cfg.positions << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 2.2, 0.0, 0.0, 3.3, 0.0, 0.0;
    cfg.atoms_mov.positions = cfg.positions;
    return cfg;
}

gpr::AtomsConfiguration periodicFourAtomConfig()
{
    gpr::AtomsConfiguration cfg = freeFourAtomConfig();
    std::fill_n(cfg.cell, 9, 0.0);
    cfg.cell[0] = 15.0;
    cfg.cell[4] = 15.0;
    cfg.cell[8] = 15.0;
    return cfg;
}

gpr::AtomsConfiguration frozenActiveFourAtomConfig()
{
    gpr::AtomsConfiguration cfg = freeFourAtomConfig();
    cfg.atoms_froz_active.resize(1);
    cfg.atoms_froz_active.type.resize(1, 1);
    cfg.atoms_froz_active.type(0, 0) = 0;
    cfg.atoms_froz_active.positions.resize(1, 3);
    cfg.atoms_froz_active.positions << -1.5, -1.2, -0.8;
    return cfg;
}

std::pair<double, Eigen::RowVectorXd> smoothPairPotential(
    const Eigen::RowVectorXd& r)
{
    const Eigen::Index n_atoms = r.size() / 3;
    double energy = 0.0;
    Eigen::RowVectorXd grad = Eigen::RowVectorXd::Zero(r.size());
    constexpr double r0 = 1.1;
    for (Eigen::Index a = 0; a < n_atoms; ++a) {
        for (Eigen::Index b = a + 1; b < n_atoms; ++b) {
            const Eigen::Vector3d d = r.segment<3>(3 * a).transpose() -
                                      r.segment<3>(3 * b).transpose();
            const double dist = d.norm();
            const double diff = dist - r0;
            energy += 0.5 * diff * diff;
            const Eigen::Vector3d g = (diff / dist) * d;
            grad.segment<3>(3 * a) += g.transpose();
            grad.segment<3>(3 * b) -= g.transpose();
        }
    }
    return {energy, grad};
}

gpr::Observation makeThreeGeometryTrainingSet()
{
    gpr::Observation obs;
    const int M = 3;
    const int D = 12;
    obs.R.resize(M, D);
    obs.E.resize(1, M);
    obs.G.resize(M, D);

    Eigen::RowVectorXd base(D);
    base << 0.0, 0.0, 0.0, 1.15, 0.0, 0.0, 0.25, 1.05, 0.0, 0.35, 0.30, 0.95;

    obs.R.row(0) = base;
    obs.R.row(1) = base;
    obs.R(1, 3) += 0.08;
    obs.R(1, 7) -= 0.06;
    obs.R(1, 11) += 0.05;
    obs.R.row(2) = base;
    obs.R(2, 4) += 0.07;
    obs.R(2, 8) += 0.09;
    obs.R(2, 9) -= 0.05;

    for (int i = 0; i < M; ++i) {
        const auto [e, g] = smoothPairPotential(obs.R.row(i));
        obs.E(0, i) = e;
        obs.G.row(i) = g;
    }
    return obs;
}

gpr::Observation makeLinearThreeGeometryTrainingSet()
{
    gpr::Observation obs;
    const int M = 3;
    const int D = 12;
    obs.R.resize(M, D);
    obs.E.resize(1, M);
    obs.G.resize(M, D);

    Eigen::RowVectorXd base(D);
    base << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 2.2, 0.0, 0.0, 3.3, 0.0, 0.0;

    obs.R.row(0) = base;
    obs.R.row(1) = base;
    obs.R(1, 3) += 0.05;
    obs.R(1, 9) -= 0.04;
    obs.R.row(2) = base;
    obs.R(2, 6) += 0.06;
    obs.R(2, 9) += 0.03;

    for (int i = 0; i < M; ++i) {
        const auto [e, g] = smoothPairPotential(obs.R.row(i));
        obs.E(0, i) = e;
        obs.G.row(i) = g;
    }
    return obs;
}

gpr::Observation makeTwoTestPoints()
{
    gpr::Observation test_obs;
    const int D = 12;
    test_obs.R.resize(2, D);
    Eigen::RowVectorXd base(D);
    base << 0.0, 0.0, 0.0, 1.15, 0.0, 0.0, 0.25, 1.05, 0.0, 0.35, 0.30, 0.95;

    test_obs.R.row(0) = base;
    test_obs.R(0, 3) += 0.03;
    test_obs.R(0, 7) += 0.04;
    test_obs.R(0, 10) -= 0.02;

    test_obs.R.row(1) = base;
    test_obs.R(1, 4) -= 0.04;
    test_obs.R(1, 8) += 0.03;
    test_obs.R(1, 11) += 0.06;
    return test_obs;
}

class TestGP : public gpr::GaussianProcessRegression {
public:
    using gpr::GaussianProcessRegression::decomposeCovarianceMatrix;
    using gpr::GaussianProcessRegression::evaluateEnergy;
    using gpr::GaussianProcessRegression::evaluateEnergyAndGradientLocal;
    using gpr::GaussianProcessRegression::evaluateGradient;

    const Eigen::VectorXd& getTargets() const
    {
        return energy_and_gradient;
    }

    Eigen::VectorXd getKernelParameters() const
    {
        return sexpat_cov_func->combineParameters();
    }

    bool hasActiveDenseDeflationState() const noexcept
    {
        return rigid_deflation_.active;
    }

    bool hasValidHssvdBasis() const noexcept
    {
        return hasReusableHssvdPosterior();
    }

    const gpr::detail::RigidDeflationState& deflationState() const noexcept
    {
        return rigid_deflation_;
    }

    Eigen::VectorXd targetsInFactorLayout() const
    {
        return permuteTrainingVector(energy_and_gradient);
    }
};

void configureFixedModel(TestGP& gp, const gpr::Observation& obs,
                         gpr::AtomsConfiguration& cfg, bool hssvd,
                         bool enable_deflation = true,
                         bool set_via_params = false)
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-4;
    params.sigma2.value = 1e-4;
    params.jitter_sigma2.value = 1e-8;
    params.magnSigma2.value = 1.25;
    params.constSigma2.value = 0.8;
    params.report_level.value = 0;
    if (set_via_params) {
        params.use_rigid_null_deflation.value = enable_deflation;
    }
    gp.initialize(params, cfg);
    if (!set_via_params) {
        gp.setRigidNullDeflation(enable_deflation);
    }
    gp.setHssvdBackend(hssvd);
    if (hssvd) gp.setHssvdDualLapackRrr(true);
    gp.setDisableOutputNormalization(true);
    gp.setUseZBLPriorMean(false);
    gp.setHyperparameters(obs, cfg, false, false, false);
    gpr::GPRSetup setup;
    setup.sigma2 = 1e-4;
    setup.jitter_sigma2 = 1e-8;
    gp.setParameters(setup);
    gp.getLikGaussian().setSigma2(1e-4);
    gp.getConstantCovarianceFunction().setConstSigma2(0.8);
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, cfg.n_pt);
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.1);
    gp.getSexpAtCovarianceFunction().setMagnSigma2(1.25);
    gp.getSexpAtCovarianceFunction().setConfInfo(cfg);
    gp.updateModelWithFullData(const_cast<gpr::Observation&>(obs));
}

void expectRelativeClose(double actual, double expected, double rel_tol,
                         const char* label)
{
    const double scale = std::max(1.0, std::abs(expected));
    EXPECT_LE(std::abs(actual - expected) / scale, rel_tol)
        << label << ": actual=" << actual << " expected=" << expected;
}

#ifndef GPR_LINALG_SCALAPACK
TEST(RigidNullDeflationTest,
     FreeNonplanarDenseMatchesUndeflatedReferenceAndObjective)
{
    auto cfg = freeFourAtomConfig();
    const auto obs = makeThreeGeometryTrainingSet();

    TestGP gp_ref;
    configureFixedModel(gp_ref, obs, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/false);
    ASSERT_TRUE(gp_ref.isDecomposedSuccessfully());
    EXPECT_EQ(gp_ref.getL().rows(), 39);
    EXPECT_EQ(gp_ref.getL().cols(), 39);
    EXPECT_FALSE(gp_ref.rigidDeflationDiagnostic().applied);
    EXPECT_EQ(gp_ref.rigidDeflationDiagnostic().reason, "disabled_by_config");

    TestGP gp_def;
    configureFixedModel(gp_def, obs, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/true);
    ASSERT_TRUE(gp_def.isDecomposedSuccessfully());
    EXPECT_EQ(gp_def.getL().rows(), 21);
    EXPECT_EQ(gp_def.getL().cols(), 21);

    const auto& diag = gp_def.rigidDeflationDiagnostic();
    EXPECT_TRUE(diag.requested);
    EXPECT_TRUE(diag.applied);
    EXPECT_EQ(diag.reason, "deflated_exact");
    EXPECT_EQ(diag.full_rows, 39);
    EXPECT_EQ(diag.deflated_rows, 21);
    EXPECT_EQ(diag.rigid_modes, 18);
    EXPECT_EQ(diag.geometries, 3);
    EXPECT_LT(diag.kernel_relative_null_norm, 1e-12);

    gpr::Observation mean_ref = makeTwoTestPoints();
    gpr::Observation mean_def = makeTwoTestPoints();
    gp_ref.calculatePotential(mean_ref);
    gp_def.calculatePotential(mean_def);
    for (Eigen::Index i = 0; i < mean_ref.E.size(); ++i) {
        expectRelativeClose(mean_def.E(0, i), mean_ref.E(0, i), 1e-10,
                            "dense mean E");
    }
    for (Eigen::Index r = 0; r < mean_ref.G.rows(); ++r) {
        for (Eigen::Index c = 0; c < mean_ref.G.cols(); ++c) {
            expectRelativeClose(mean_def.G(r, c), mean_ref.G(r, c), 1e-10,
                                "dense mean G");
        }
    }

    gpr::Observation var_ref = makeTwoTestPoints();
    gpr::Observation var_def = makeTwoTestPoints();
    gp_ref.calculateVariance(var_ref);
    gp_def.calculateVariance(var_def);
    for (Eigen::Index i = 0; i < var_ref.E.size(); ++i) {
        expectRelativeClose(var_def.E(0, i), var_ref.E(0, i), 1e-10,
                            "dense var E");
    }
    for (Eigen::Index r = 0; r < var_ref.G.rows(); ++r) {
        for (Eigen::Index c = 0; c < var_ref.G.cols(); ++c) {
            expectRelativeClose(var_def.G(r, c), var_ref.G(r, c), 1e-10,
                                "dense var G");
        }
    }

    const gpr::EigenMatrix x = gp_ref.getRMatrix();
    const Eigen::VectorXd x_ind = gp_ref.getRIndices();
    const Eigen::VectorXd& y = gp_ref.getTargets();
    const double nlml_ref = gp_ref.evaluateEnergy(x, x_ind, y);
    const double nlml_def = gp_def.evaluateEnergy(x, x_ind, y);
    expectRelativeClose(nlml_def, nlml_ref, 1e-10, "dense evaluateEnergy");

    Eigen::VectorXd grad_ref(2);
    Eigen::VectorXd grad_def(2);
    gp_ref.evaluateGradient(x, x_ind, y, grad_ref);
    gp_def.evaluateGradient(x, x_ind, y, grad_def);
    ASSERT_EQ(grad_def.size(), grad_ref.size());
    for (Eigen::Index i = 0; i < grad_ref.size(); ++i) {
        expectRelativeClose(grad_def(i), grad_ref(i), 1e-10,
                            "dense evaluateGradient");
    }

    const Eigen::VectorXd w = gp_ref.getKernelParameters();
    double eg_e_ref = 0.0, eg_e_def = 0.0;
    Eigen::VectorXd eg_g_ref, eg_g_def;
    gpr::EnergyAndGradient eg_ref(eg_e_ref, eg_g_ref);
    gpr::EnergyAndGradient eg_def(eg_e_def, eg_g_def);
    gp_ref.evaluateEnergyAndGradient(w, x, x_ind, y, eg_ref);
    gp_def.evaluateEnergyAndGradient(w, x, x_ind, y, eg_def);
    expectRelativeClose(eg_e_def, eg_e_ref, 1e-10,
                        "dense evaluateEnergyAndGradient energy");
    ASSERT_EQ(eg_g_def.size(), eg_g_ref.size());
    for (Eigen::Index i = 0; i < eg_g_ref.size(); ++i) {
        expectRelativeClose(eg_g_def(i), eg_g_ref(i), 1e-10,
                            "dense evaluateEnergyAndGradient grad");
    }
}

TEST(RigidNullDeflationTest,
     FreeNonplanarHssvdMatchesUndeflatedAndDenseReference)
{
    auto cfg = freeFourAtomConfig();
    const auto obs = makeThreeGeometryTrainingSet();

    TestGP gp_dense_ref;
    configureFixedModel(gp_dense_ref, obs, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/false);
    ASSERT_TRUE(gp_dense_ref.isDecomposedSuccessfully());

    gpr::PhaseTimers::reset();
    TestGP gp_hssvd_ref;
    configureFixedModel(gp_hssvd_ref, obs, cfg, /*hssvd=*/true,
                        /*enable_deflation=*/false);
    ASSERT_TRUE(gp_hssvd_ref.isDecomposedSuccessfully());
    EXPECT_EQ(gpr::PhaseTimers::factorization_rows, 39L);
    EXPECT_FALSE(gp_hssvd_ref.rigidDeflationDiagnostic().applied);
    EXPECT_EQ(gp_hssvd_ref.rigidDeflationDiagnostic().reason,
              "disabled_by_config");

    gpr::PhaseTimers::reset();
    TestGP gp_hssvd_def;
    configureFixedModel(gp_hssvd_def, obs, cfg, /*hssvd=*/true,
                        /*enable_deflation=*/true);
    ASSERT_TRUE(gp_hssvd_def.isDecomposedSuccessfully());
    EXPECT_EQ(gpr::PhaseTimers::factorization_rows, 21L);
    std::fprintf(
        stderr,
        "[sanity] hssvd 4-atom 3-geom deflated factorization_seconds=%.6g\n",
        gpr::PhaseTimers::factorization_seconds);

    const auto& diag = gp_hssvd_def.rigidDeflationDiagnostic();
    EXPECT_TRUE(diag.applied);
    EXPECT_EQ(diag.reason, "deflated_exact");
    EXPECT_EQ(diag.full_rows, 39);
    EXPECT_EQ(diag.deflated_rows, 21);
    EXPECT_EQ(diag.rigid_modes, 18);

    gpr::Observation mean_dense = makeTwoTestPoints();
    gpr::Observation mean_hssvd_ref = makeTwoTestPoints();
    gpr::Observation mean_hssvd_def = makeTwoTestPoints();
    gp_dense_ref.calculatePotential(mean_dense);
    gp_hssvd_ref.calculatePotential(mean_hssvd_ref);
    gp_hssvd_def.calculatePotential(mean_hssvd_def);
    for (Eigen::Index i = 0; i < mean_dense.E.size(); ++i) {
        expectRelativeClose(mean_hssvd_def.E(0, i), mean_hssvd_ref.E(0, i),
                            1e-10, "hssvd vs hssvd_ref mean E");
        expectRelativeClose(mean_hssvd_def.E(0, i), mean_dense.E(0, i), 1e-10,
                            "hssvd vs dense_ref mean E");
    }
    for (Eigen::Index r = 0; r < mean_dense.G.rows(); ++r) {
        for (Eigen::Index c = 0; c < mean_dense.G.cols(); ++c) {
            expectRelativeClose(mean_hssvd_def.G(r, c), mean_hssvd_ref.G(r, c),
                                1e-10, "hssvd vs hssvd_ref mean G");
            expectRelativeClose(mean_hssvd_def.G(r, c), mean_dense.G(r, c),
                                1e-10, "hssvd vs dense_ref mean G");
        }
    }

    gpr::Observation var_dense = makeTwoTestPoints();
    gpr::Observation var_hssvd_ref = makeTwoTestPoints();
    gpr::Observation var_hssvd_def = makeTwoTestPoints();
    gp_dense_ref.calculateVariance(var_dense);
    gp_hssvd_ref.calculateVariance(var_hssvd_ref);
    gp_hssvd_def.calculateVariance(var_hssvd_def);
    for (Eigen::Index i = 0; i < var_dense.E.size(); ++i) {
        expectRelativeClose(var_hssvd_def.E(0, i), var_hssvd_ref.E(0, i), 1e-10,
                            "hssvd vs hssvd_ref var E");
        expectRelativeClose(var_hssvd_def.E(0, i), var_dense.E(0, i), 1e-10,
                            "hssvd vs dense_ref var E");
    }
    for (Eigen::Index r = 0; r < var_dense.G.rows(); ++r) {
        for (Eigen::Index c = 0; c < var_dense.G.cols(); ++c) {
            expectRelativeClose(var_hssvd_def.G(r, c), var_hssvd_ref.G(r, c),
                                1e-10, "hssvd vs hssvd_ref var G");
            expectRelativeClose(var_hssvd_def.G(r, c), var_dense.G(r, c), 1e-10,
                                "hssvd vs dense_ref var G");
        }
    }

    const gpr::EigenMatrix x = gp_dense_ref.getRMatrix();
    const Eigen::VectorXd x_ind = gp_dense_ref.getRIndices();
    const Eigen::VectorXd& y = gp_dense_ref.getTargets();
    const auto* geom = gp_dense_ref.fitGeometryFor(x, x_ind);
    ASSERT_NE(geom, nullptr);
    const Eigen::VectorXd w = gp_dense_ref.getKernelParameters();

    double e_dense = 0.0, e_hssvd_ref = 0.0, e_hssvd_def = 0.0;
    Eigen::VectorXd g_dense, g_hssvd_ref, g_hssvd_def;
    gpr::EnergyAndGradient eg_dense(e_dense, g_dense);
    gpr::EnergyAndGradient eg_hssvd_ref(e_hssvd_ref, g_hssvd_ref);
    gpr::EnergyAndGradient eg_hssvd_def(e_hssvd_def, g_hssvd_def);
    gp_dense_ref.evaluateEnergyAndGradientFromGeometry(w, *geom, x, x_ind, y,
                                                       eg_dense);
    gp_hssvd_ref.evaluateEnergyAndGradientFromGeometry(w, *geom, x, x_ind, y,
                                                       eg_hssvd_ref);
    gp_hssvd_def.evaluateEnergyAndGradientFromGeometry(w, *geom, x, x_ind, y,
                                                       eg_hssvd_def);

    expectRelativeClose(e_hssvd_def, e_hssvd_ref, 1e-10,
                        "hssvd vs hssvd_ref NLML");
    expectRelativeClose(e_hssvd_def, e_dense, 1e-10, "hssvd vs dense_ref NLML");
    ASSERT_EQ(g_hssvd_def.size(), g_dense.size());
    for (Eigen::Index i = 0; i < g_dense.size(); ++i) {
        expectRelativeClose(g_hssvd_def(i), g_hssvd_ref(i), 1e-10,
                            "hssvd vs hssvd_ref grad");
        expectRelativeClose(g_hssvd_def(i), g_dense(i), 1e-10,
                            "hssvd vs dense_ref grad");
    }
}

TEST(RigidNullDeflationTest,
     FrozenAtomsAndInputParametersKnobDisableDeflationCleanly)
{
    {
        auto cfg_frozen = frozenActiveFourAtomConfig();
        const auto obs = makeThreeGeometryTrainingSet();

        TestGP gp_dense;
        configureFixedModel(gp_dense, obs, cfg_frozen, /*hssvd=*/false,
                            /*enable_deflation=*/true);
        ASSERT_TRUE(gp_dense.isDecomposedSuccessfully());
        EXPECT_EQ(gp_dense.getL().rows(), 39);
        EXPECT_EQ(gp_dense.getL().cols(), 39);
        EXPECT_FALSE(gp_dense.rigidDeflationDiagnostic().applied);
        EXPECT_EQ(gp_dense.rigidDeflationDiagnostic().reason,
                  "frozen_atoms_in_kernel_frame");

        gpr::PhaseTimers::reset();
        TestGP gp_hssvd;
        configureFixedModel(gp_hssvd, obs, cfg_frozen, /*hssvd=*/true,
                            /*enable_deflation=*/true);
        ASSERT_TRUE(gp_hssvd.isDecomposedSuccessfully());
        EXPECT_EQ(gpr::PhaseTimers::factorization_rows, 39L);
        EXPECT_FALSE(gp_hssvd.rigidDeflationDiagnostic().applied);
        EXPECT_EQ(gp_hssvd.rigidDeflationDiagnostic().reason,
                  "frozen_atoms_in_kernel_frame");
    }

    {
        auto cfg = freeFourAtomConfig();
        const auto obs = makeThreeGeometryTrainingSet();
        gpr::InputParameters default_params;
        EXPECT_FALSE(default_params.use_rigid_null_deflation.value);
        TestGP gp_default;
        gp_default.initialize(default_params, cfg);
        EXPECT_FALSE(gp_default.rigidNullDeflationEnabled());

        TestGP gp_param_off;
        configureFixedModel(gp_param_off, obs, cfg, /*hssvd=*/false,
                            /*enable_deflation=*/false,
                            /*set_via_params=*/true);
        ASSERT_TRUE(gp_param_off.isDecomposedSuccessfully());
        EXPECT_FALSE(gp_param_off.rigidNullDeflationEnabled());
        EXPECT_EQ(gp_param_off.getL().rows(), 39);
        EXPECT_FALSE(gp_param_off.rigidDeflationDiagnostic().applied);
        EXPECT_EQ(gp_param_off.rigidDeflationDiagnostic().reason,
                  "disabled_by_config");
    }
}

TEST(RigidNullDeflationTest, LinearMoleculeAndPeriodicMicReduceCorrectModeCount)
{
    {
        auto cfg = linearFourAtomConfig();
        const auto obs = makeLinearThreeGeometryTrainingSet();
        TestGP gp_lin;
        configureFixedModel(gp_lin, obs, cfg, /*hssvd=*/false,
                            /*enable_deflation=*/true);
        ASSERT_TRUE(gp_lin.isDecomposedSuccessfully());
        // Linear 4-atom molecule: 5 rigid modes per geometry -> 3 + 3*(12-5)
        // = 24.
        EXPECT_EQ(gp_lin.getL().rows(), 24);
        EXPECT_TRUE(gp_lin.rigidDeflationDiagnostic().applied);
        EXPECT_EQ(gp_lin.rigidDeflationDiagnostic().rigid_modes, 15);
    }

    {
        auto cfg = periodicFourAtomConfig();
        const auto obs = makeThreeGeometryTrainingSet();
        TestGP gp_mic;
        configureFixedModel(gp_mic, obs, cfg, /*hssvd=*/false,
                            /*enable_deflation=*/true);
        ASSERT_TRUE(gp_mic.isDecomposedSuccessfully());
        // Periodic 3D MIC: 3 translational rigid modes per geometry -> 3 +
        // 3*(12-3) = 30.
        EXPECT_EQ(gp_mic.getL().rows(), 30);
        EXPECT_TRUE(gp_mic.rigidDeflationDiagnostic().applied);
        EXPECT_EQ(gp_mic.rigidDeflationDiagnostic().rigid_modes, 9);

        TestGP gp_mic_ref;
        configureFixedModel(gp_mic_ref, obs, cfg, /*hssvd=*/false,
                            /*enable_deflation=*/false);
        gpr::Observation mean_ref = makeTwoTestPoints();
        gpr::Observation mean_def = makeTwoTestPoints();
        gp_mic_ref.calculatePotential(mean_ref);
        gp_mic.calculatePotential(mean_def);
        for (Eigen::Index i = 0; i < mean_ref.E.size(); ++i) {
            expectRelativeClose(mean_def.E(0, i), mean_ref.E(0, i), 1e-10,
                                "periodic mean E");
        }
    }
}

TEST(RigidNullDeflationTest,
     GuardChecksRejectIneligibleInputsWithExplicitReasons)
{
    auto cfg = freeFourAtomConfig();
    const auto obs = makeThreeGeometryTrainingSet();
    TestGP gp;
    configureFixedModel(gp, obs, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/true);
    const gpr::EigenMatrix x = gp.getRMatrix();
    const Eigen::VectorXd x_ind = gp.getRIndices();
    const Eigen::VectorXd uniform_noise = Eigen::VectorXd::Constant(39, 1e-4);

    // Non-uniform per-row noise within a gradient block (row 3 is geometry 0,
    // first gradient component in channel-major order).
    {
        Eigen::VectorXd bad_noise = uniform_noise;
        bad_noise(3) = 2e-4;
        gpr::detail::RigidDeflationState state;
        gpr::RigidDeflationDiagnostic diag;
        EXPECT_FALSE(gpr::detail::prepareRigidDeflationState(
            true, /*factor_order=*/false, cfg, x, x_ind, bad_noise, 0.0, false,
            state, diag));
        EXPECT_FALSE(diag.applied);
        EXPECT_EQ(diag.reason, "nonuniform_gradient_noise");
    }

    // Incomplete channel layout.
    {
        Eigen::VectorXd bad_ind = x_ind;
        bad_ind(x_ind.size() - 1) = 0.0;
        gpr::detail::RigidDeflationState state;
        gpr::RigidDeflationDiagnostic diag;
        EXPECT_FALSE(gpr::detail::prepareRigidDeflationState(
            true, /*factor_order=*/false, cfg, x, bad_ind, uniform_noise, 0.0,
            false, state, diag));
        EXPECT_FALSE(diag.applied);
        EXPECT_EQ(diag.reason, "non_cartesian_channel_layout");
    }

    // Signal kernel failing ||K R|| ~ 0 check.
    {
        gpr::detail::RigidDeflationState state;
        gpr::RigidDeflationDiagnostic diag;
        ASSERT_TRUE(gpr::detail::prepareRigidDeflationState(
            true, /*factor_order=*/false, cfg, x, x_ind, uniform_noise, 0.0,
            false, state, diag));
        const gpr::EigenMatrix bad_kernel = gpr::EigenMatrix::Identity(39, 39);
        EXPECT_FALSE(gpr::detail::verifySignalKernelRigidNullspace(
            bad_kernel, state, diag));
        EXPECT_FALSE(diag.applied);
        EXPECT_EQ(diag.reason, "kernel_nullspace_check_failed");
        EXPECT_EQ(diag.deflated_rows, 39);
        EXPECT_EQ(diag.rigid_modes, 0);
    }
}

// Verifies the mechanism-driven bordered-variance certification difference on
// a free 2-atom Lennard-Jones system at identical fixed hyperparameters across
// a sweep of sub-floor noise variances (jitter = 0.0):
//   - Without deflation, the 28x28 signal kernel retains 20 rigid-motion null
//     modes, so lambda_min_cert == 0 and certificate_gap = eps_k > 0. Whenever
//     the condition-floored noise sits below certificate_gap, certification
//     fails.
//   - With deflation, the 8x8 deflated kernel K_r = T^T K T removes the 20
//     rigid null modes and is strictly positive definite (rk == 8,
//     lambda_min_cert >> eps_k), so certificate_gap < 0 < floored and the
//     energy-variance interval certifies with a wide margin across the entire
//     sub-floor sweep.
TEST(RigidNullDeflationTest, FreeTwoAtomLjSubFloorCertifiesOnlyWhenDeflated)
{
    gpr::AtomsConfiguration cfg;
    cfg.is_frozen.resize(1, 2);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, 2);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs.setOnes();
    cfg.type.resize(1, 2);
    cfg.type.setZero();
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type.setZero();
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    std::fill_n(cfg.cell, 9, 0.0);

    constexpr int n_obs = 4;
    gpr::Observation obs;
    obs.R.resize(n_obs, 6);
    obs.E.resize(n_obs, 1);
    obs.G.resize(n_obs, 6);
    for (int i = 0; i < n_obs; ++i) {
        std::vector<double> x(6, 0.0);
        x[3] = 1.0 + 0.15 * i;
        x[4] = 0.05 * i;
        const auto [e, g] = gpr::potentials::lj_energy_gradient(x, 1.0, 1.0);
        for (int j = 0; j < 6; ++j) {
            obs.R(i, j) = x[j];
            obs.G(i, j) = g[j];
        }
        obs.E(i, 0) = e;
    }

    gpr::Observation query;
    query.R.resize(2, 6);
    query.R.setZero();
    query.R(0, 3) = 1.12;
    query.R(0, 4) = 0.03;
    query.R(1, 3) = 1.28;
    query.R(1, 4) = 0.02;

    auto configure_fixed_subfloor = [&](double sigma2_val,
                                        bool enable_deflation, TestGP& gp) {
        gpr::InputParameters params;
        params.gp_sigma2.value = sigma2_val;
        params.sigma2.value = sigma2_val;
        params.jitter_sigma2.value = 0.0;
        params.magnSigma2.value = 1.0;
        params.constSigma2.value = 0.0;
        params.report_level.value = 0;
        params.use_rigid_null_deflation.value = enable_deflation;

        gp.initialize(params, cfg);
        gp.setHssvdBackend(true);
        gp.setHssvdDualLapackRrr(false);
        gp.setDisableOutputNormalization(true);
        gp.setUseZBLPriorMean(false);
        gp.setUseFFPriorMean(false);
        gp.setHyperparameters(obs, cfg, false, false, false);
        gpr::GPRSetup setup;
        setup.sigma2 = sigma2_val;
        setup.jitter_sigma2 = 0.0;
        gp.setParameters(setup);
        gp.getLikGaussian().setSigma2(sigma2_val);
        gp.getConstantCovarianceFunction().setConstSigma2(0.0);
        gp.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 1);
        gp.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(0.2);
        gp.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
        gp.getSexpAtCovarianceFunction().setConfInfo(cfg);
        gp.updateModelWithFullData(const_cast<gpr::Observation&>(obs));
    };

    for (double sigma2_val: {1e-28, 1e-26, 1e-24, 1e-20, 1e-18, 1e-16}) {
        SCOPED_TRACE(sigma2_val);
        TestGP gp_undef;
        configure_fixed_subfloor(sigma2_val, /*enable_deflation=*/false,
                                 gp_undef);
        gpr::BorderedNoiseReport report_undef{};
        ASSERT_TRUE(gp_undef.tryBorderedNoiseReport(report_undef));

        TestGP gp_def;
        configure_fixed_subfloor(sigma2_val, /*enable_deflation=*/true, gp_def);
        gpr::BorderedNoiseReport report_def{};
        ASSERT_TRUE(gp_def.tryBorderedNoiseReport(report_def));

        EXPECT_FALSE(report_undef.certified);
        EXPECT_LT(report_undef.floored * 1.25, report_undef.certificate_gap);
        Eigen::RowVectorXd lo_undef, hi_undef;
        EXPECT_THROW((void)gp_undef.tryGateEnergyVarianceInterval(
                         query, lo_undef, hi_undef),
                     std::domain_error);

        const auto& diag = gp_def.rigidDeflationDiagnostic();
        EXPECT_TRUE(diag.applied);
        EXPECT_EQ(diag.full_rows, 28);
        EXPECT_EQ(diag.deflated_rows, 8);
        if (sigma2_val <= 1e-20) {
            EXPECT_EQ(diag.reason, "deflated_projected");
            EXPECT_GT(diag.kernel_relative_schur_null_error, 1e-10);
        } else {
            EXPECT_EQ(diag.reason, "deflated_exact");
            EXPECT_LE(diag.kernel_relative_schur_null_error, 1e-10);
        }
        EXPECT_TRUE(report_def.certified);
        EXPECT_LT(report_def.certificate_gap, -1e-6);
        EXPECT_GT(report_def.floored, report_def.certificate_gap);
        Eigen::RowVectorXd lo_def, hi_def;
        ASSERT_TRUE(
            gp_def.tryGateEnergyVarianceInterval(query, lo_def, hi_def));
        ASSERT_EQ(lo_def.size(), 2);
        ASSERT_EQ(hi_def.size(), 2);
        for (Eigen::Index i = 0; i < 2; ++i) {
            EXPECT_TRUE(std::isfinite(lo_def(i)));
            EXPECT_TRUE(std::isfinite(hi_def(i)));
            EXPECT_GE(hi_def(i), lo_def(i));
            EXPECT_GE(lo_def(i), 0.0);
        }
    }
}

TEST(RigidNullDeflationTest, VerifySignalKernelTiesExactStatusToNoiseScale)
{
    auto cfg = freeFourAtomConfig();
    const auto obs = makeThreeGeometryTrainingSet();
    TestGP gp;
    configureFixedModel(gp, obs, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/true);
    const gpr::EigenMatrix x = gp.getRMatrix();
    const Eigen::VectorXd x_ind = gp.getRIndices();

    // Build an invariant synthetic kernel with a controlled float64-sized rigid
    // perturbation (~1e-13): at sigma2=1e-4, ||KR||^2/sigma2 is tiny
    // ("deflated_exact"); at sigma2=1e-28, ||KR||^2/sigma2 >> 1e-10*||K||
    // ("deflated_projected").
    gpr::detail::RigidDeflationState basis_state;
    gpr::RigidDeflationDiagnostic basis_diag;
    ASSERT_TRUE(gpr::detail::prepareRigidDeflationState(
        true, /*factor_order=*/false, cfg, x, x_ind,
        Eigen::VectorXd::Constant(39, 1e-4), 0.0, false, basis_state,
        basis_diag));

    const gpr::EigenMatrix K_r = gpr::EigenMatrix::Identity(21, 21);
    gpr::EigenMatrix K_sig =
        basis_state
            .liftRowsZeroRigid(basis_state.liftRowsZeroRigid(K_r).transpose())
            .transpose();
    // Inject a 1e-13 rigid-space perturbation (well below 1e-10 relative norm).
    const auto& blk0 = basis_state.blocks[0];
    Eigen::VectorXd r0 = Eigen::VectorXd::Zero(39);
    for (Eigen::Index c = 0; c < basis_state.grad_dim; ++c) {
        r0((c + 1) * basis_state.num_geometries + 0) = blk0.R(c, 0);
    }
    K_sig += 1e-13 * (r0 * r0.transpose());

    {
        gpr::detail::RigidDeflationState state;
        gpr::RigidDeflationDiagnostic diag;
        ASSERT_TRUE(gpr::detail::prepareRigidDeflationState(
            true, /*factor_order=*/false, cfg, x, x_ind,
            Eigen::VectorXd::Constant(39, 1e-4), 0.0, false, state, diag));
        ASSERT_TRUE(
            gpr::detail::verifySignalKernelRigidNullspace(K_sig, state, diag));
        EXPECT_TRUE(diag.applied);
        EXPECT_EQ(diag.reason, "deflated_exact");
        EXPECT_LE(diag.kernel_relative_schur_null_error, 1e-10);
    }
    {
        gpr::detail::RigidDeflationState state;
        gpr::RigidDeflationDiagnostic diag;
        ASSERT_TRUE(gpr::detail::prepareRigidDeflationState(
            true, /*factor_order=*/false, cfg, x, x_ind,
            Eigen::VectorXd::Constant(39, 1e-28), 0.0, false, state, diag));
        ASSERT_TRUE(
            gpr::detail::verifySignalKernelRigidNullspace(K_sig, state, diag));
        EXPECT_TRUE(diag.applied);
        EXPECT_EQ(diag.reason, "deflated_projected");
        EXPECT_GT(diag.kernel_schur_null_error, 1.0);
        EXPECT_GT(diag.kernel_relative_schur_null_error, 1e-10);
    }
}

TEST(RigidNullDeflationTest, VerifyCrossBlockRigidNullspaceAndIncrementalAppend)
{
    auto cfg = freeFourAtomConfig();
    const auto obs3 = makeThreeGeometryTrainingSet();

    // Prepare a 2-geometry old_state and 1-geometry tail_state in factor order.
    gpr::Observation obs2;
    obs2.R = obs3.R.topRows(2);
    obs2.E = obs3.E.leftCols(2);
    obs2.G = obs3.G.topRows(2);

    gpr::Observation obs1;
    obs1.R = obs3.R.bottomRows(1);
    obs1.E = obs3.E.rightCols(1);
    obs1.G = obs3.G.bottomRows(1);

    TestGP gp2;
    configureFixedModel(gp2, obs2, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/true);
    ASSERT_TRUE(gp2.isDecomposedSuccessfully());
    ASSERT_EQ(gp2.getL().rows(), 14);
    const std::size_t appends_before =
        gp2.incrementalCholeskyUpdatesForTesting();

    // Direct unit check of verifyCrossBlockRigidNullspace: valid vs corrupted.
    {
        const Eigen::Index D = 12;
        gpr::EigenMatrix x_old(2 * (1 + D), D + 1);
        Eigen::VectorXd ind_old(2 * (1 + D));
        for (int i = 0; i < 2; ++i) {
            for (int c = 0; c <= D; ++c) {
                x_old.row(i * (1 + D) + c).head(D) = obs2.R.row(i);
                x_old(i * (1 + D) + c, D) = static_cast<double>(c);
                ind_old(i * (1 + D) + c) = static_cast<double>(c);
            }
        }
        gpr::EigenMatrix x_tail(1 + D, D + 1);
        Eigen::VectorXd ind_tail(1 + D);
        for (int c = 0; c <= D; ++c) {
            x_tail.row(c).head(D) = obs1.R.row(0);
            x_tail(c, D) = static_cast<double>(c);
            ind_tail(c) = static_cast<double>(c);
        }

        gpr::detail::RigidDeflationState old_state, tail_state;
        gpr::RigidDeflationDiagnostic old_diag, tail_diag;
        ASSERT_TRUE(gpr::detail::prepareRigidDeflationState(
            true, /*factor_order=*/true, cfg, x_old, ind_old,
            Eigen::VectorXd::Constant(x_old.rows(), 1e-4), 0.0, false,
            old_state, old_diag));
        ASSERT_TRUE(gpr::detail::prepareRigidDeflationState(
            true, /*factor_order=*/true, cfg, x_tail, ind_tail,
            Eigen::VectorXd::Constant(x_tail.rows(), 1e-4), 0.0, false,
            tail_state, tail_diag));

        // Invariant cross block T_tail * M * T_old^T passes.
        const gpr::EigenMatrix M_r = gpr::EigenMatrix::Constant(
            tail_state.deflated_rows, old_state.deflated_rows, 0.25);
        const gpr::EigenMatrix valid_cross =
            old_state
                .liftRowsZeroRigid(
                    tail_state.liftRowsZeroRigid(M_r).transpose())
                .transpose();
        tail_diag.applied = true;
        tail_diag.reason = "deflated_exact";
        EXPECT_TRUE(gpr::detail::verifyCrossBlockRigidNullspace(
            valid_cross, tail_state, old_state, tail_diag));
        EXPECT_EQ(tail_diag.reason, "deflated_exact");

        // Left rigid-null leakage (tail block R) must be rejected.
        gpr::EigenMatrix bad_left = valid_cross;
        bad_left.middleRows(1, D).col(0) += 0.1 * tail_state.blocks[0].R.col(0);
        gpr::RigidDeflationDiagnostic bad_left_diag = tail_diag;
        EXPECT_FALSE(gpr::detail::verifyCrossBlockRigidNullspace(
            bad_left, tail_state, old_state, bad_left_diag));
        EXPECT_FALSE(bad_left_diag.applied);
        EXPECT_EQ(bad_left_diag.reason, "kernel_nullspace_check_failed");

        // Right rigid-null leakage (old block R) must be rejected.
        gpr::EigenMatrix bad_right = valid_cross;
        bad_right.row(0).segment(1, D) +=
            0.1 * old_state.blocks[0].R.col(0).transpose();
        gpr::RigidDeflationDiagnostic bad_right_diag = tail_diag;
        EXPECT_FALSE(gpr::detail::verifyCrossBlockRigidNullspace(
            bad_right, tail_state, old_state, bad_right_diag));
        EXPECT_FALSE(bad_right_diag.applied);
        EXPECT_EQ(bad_right_diag.reason, "kernel_nullspace_check_failed");
    }

    // End-to-end incremental Cholesky append on a deflated model vs undeflated
    // incremental append from the same initial 2-geometry state.
    TestGP gp2_ref;
    configureFixedModel(gp2_ref, obs2, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/false);
    gp2_ref.updateModelWithFullData(const_cast<gpr::Observation&>(obs3));

    gp2.updateModelWithFullData(const_cast<gpr::Observation&>(obs3));
    EXPECT_GT(gp2.incrementalCholeskyUpdatesForTesting(), appends_before);
    EXPECT_EQ(gp2.getL().rows(), 21);
    EXPECT_TRUE(gp2.rigidDeflationDiagnostic().applied);
    EXPECT_EQ(gp2.rigidDeflationDiagnostic().reason, "deflated_exact");

    gpr::Observation pred_append = makeTwoTestPoints();
    gpr::Observation pred_ref = makeTwoTestPoints();
    gp2.calculatePotential(pred_append);
    gp2_ref.calculatePotential(pred_ref);
    for (Eigen::Index i = 0; i < pred_ref.E.size(); ++i) {
        expectRelativeClose(pred_append.E(0, i), pred_ref.E(0, i), 1e-10,
                            "deflated append mean E");
    }
    for (Eigen::Index i = 0; i < pred_ref.G.size(); ++i) {
        expectRelativeClose(pred_append.G.data()[i], pred_ref.G.data()[i],
                            1e-10, "deflated append mean G");
    }
}

TEST(RigidNullDeflationTest,
     EvaluateEnergyAndGradientLocalPreservesDeflationState)
{
    auto cfg = freeFourAtomConfig();
    const auto obs = makeThreeGeometryTrainingSet();

    TestGP gp_ref;
    configureFixedModel(gp_ref, obs, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/false);
    TestGP gp_def;
    configureFixedModel(gp_def, obs, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/true);
    ASSERT_TRUE(gp_def.hasActiveDenseDeflationState());

    const Eigen::VectorXd w = gp_def.getKernelParameters();
    double e_ref = 0.0;
    double e_def = 0.0;
    Eigen::VectorXd g_ref;
    Eigen::VectorXd g_def;
    gpr::EnergyAndGradient eg_ref(e_ref, g_ref);
    gpr::EnergyAndGradient eg_def(e_def, g_def);
    gp_ref.evaluateEnergyAndGradientLocal(w, gp_ref.getRMatrix(),
                                          gp_ref.getRIndices(),
                                          gp_ref.getTargets(), eg_ref);
    gp_def.evaluateEnergyAndGradientLocal(w, gp_def.getRMatrix(),
                                          gp_def.getRIndices(),
                                          gp_def.getTargets(), eg_def);

    EXPECT_TRUE(gp_def.hasActiveDenseDeflationState());
    EXPECT_EQ(gp_def.getL().rows(), 21);
    expectRelativeClose(e_def, e_ref, 1e-10, "local NLML energy");
    ASSERT_EQ(g_def.size(), g_ref.size());
    for (Eigen::Index i = 0; i < g_ref.size(); ++i) {
        expectRelativeClose(g_def(i), g_ref(i), 1e-9, "local NLML gradient");
    }
}

TEST(RigidNullDeflationTest, UniformNoiseGuardIsRelativeAtSmallVariance)
{
    auto cfg = freeFourAtomConfig();
    const auto obs = makeThreeGeometryTrainingSet();
    TestGP gp;
    configureFixedModel(gp, obs, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/true);
    const gpr::EigenMatrix x = gp.getRMatrix();
    const Eigen::VectorXd x_ind = gp.getRIndices();

    // Small uniform variance (1e-14) must be accepted.
    {
        const Eigen::VectorXd small_uniform =
            Eigen::VectorXd::Constant(39, 1e-14);
        gpr::detail::RigidDeflationState state;
        gpr::RigidDeflationDiagnostic diag;
        EXPECT_TRUE(gpr::detail::prepareRigidDeflationState(
            true, /*factor_order=*/false, cfg, x, x_ind, small_uniform, 0.0,
            false, state, diag));
    }

    // 2x disparity at 1e-14 (difference 1e-14 << 1e-12 absolute, but 50%
    // relative) must be rejected.
    {
        Eigen::VectorXd small_nonuniform = Eigen::VectorXd::Constant(39, 1e-14);
        small_nonuniform(3) = 2e-14;
        gpr::detail::RigidDeflationState state;
        gpr::RigidDeflationDiagnostic diag;
        EXPECT_FALSE(gpr::detail::prepareRigidDeflationState(
            true, /*factor_order=*/false, cfg, x, x_ind, small_nonuniform, 0.0,
            false, state, diag));
        EXPECT_FALSE(diag.applied);
        EXPECT_EQ(diag.reason, "nonuniform_gradient_noise");
    }
}

TEST(RigidNullDeflationTest,
     RuntimeSetterInvalidatesFactoredPosteriorAndRefactorsOnNextUse)
{
    auto cfg = freeFourAtomConfig();
    const auto obs = makeThreeGeometryTrainingSet();

    // Dense path: factor undeflated, toggle on -> invalidated, next factor is
    // deflated; toggle off -> invalidated, next factor is undeflated.
    {
        TestGP gp;
        configureFixedModel(gp, obs, cfg, /*hssvd=*/false,
                            /*enable_deflation=*/false);
        ASSERT_TRUE(gp.isDecomposedSuccessfully());
        ASSERT_EQ(gp.getL().rows(), 39);

        gp.setRigidNullDeflation(true);
        EXPECT_FALSE(gp.isDecomposedSuccessfully());
        EXPECT_EQ(gp.getL().rows(), 0);
        EXPECT_FALSE(gp.hasActiveDenseDeflationState());

        ASSERT_TRUE(
            gp.decomposeCovarianceMatrix(gp.getRMatrix(), gp.getRIndices()));
        EXPECT_EQ(gp.getL().rows(), 21);
        EXPECT_TRUE(gp.rigidDeflationDiagnostic().applied);

        gp.setRigidNullDeflation(false);
        EXPECT_FALSE(gp.isDecomposedSuccessfully());
        EXPECT_EQ(gp.getL().rows(), 0);
        EXPECT_FALSE(gp.hasActiveDenseDeflationState());

        ASSERT_TRUE(
            gp.decomposeCovarianceMatrix(gp.getRMatrix(), gp.getRIndices()));
        EXPECT_EQ(gp.getL().rows(), 39);
        EXPECT_FALSE(gp.rigidDeflationDiagnostic().applied);
    }

    // HS-SVD path: factor deflated, toggle off -> invalidated.
    {
        TestGP gp;
        configureFixedModel(gp, obs, cfg, /*hssvd=*/true,
                            /*enable_deflation=*/true);
        ASSERT_TRUE(gp.hasValidHssvdBasis());
        ASSERT_TRUE(gp.rigidDeflationDiagnostic().applied);

        gp.setRigidNullDeflation(false);
        EXPECT_FALSE(gp.hasValidHssvdBasis());
        EXPECT_FALSE(gp.rigidDeflationDiagnostic().applied);
    }
}

#endif  // !GPR_LINALG_SCALAPACK

TEST(RigidNullDeflationTest,
     DispatchedVarianceDropsTheSolveDiscardedByTheSetter)
{
    auto cfg = freeFourAtomConfig();
    const auto obs = makeThreeGeometryTrainingSet();
    TestGP gp;
    configureFixedModel(gp, obs, cfg, /*hssvd=*/false,
                        /*enable_deflation=*/false);
    ASSERT_TRUE(gp.isDecomposedSuccessfully());
    ASSERT_FALSE(gp.getHssvdBackend());
    ASSERT_EQ(gp.outputScale(), 1.0);

    gpr::Observation query;
    query.R = obs.R.topRows(1);
    gp.calculateVarianceDispatched(query);
    ASSERT_EQ(query.E.cols(), 1);
    ASSERT_TRUE(std::isfinite(query.E(0, 0)));
    const double conditioned = query.E(0, 0);
    const auto hits = gp.varianceSolveCacheHitsForTesting();

    gp.setRigidNullDeflation(true);
    ASSERT_FALSE(gp.isDecomposedSuccessfully());
    ASSERT_EQ(gp.getL().rows(), 0);

    gpr::Observation mean;
    mean.R = query.R;
    gp.calculatePotentialDispatched(mean);
    ASSERT_EQ(mean.E.cols(), 1);
    EXPECT_FALSE(std::isfinite(mean.E(0, 0)));

    gpr::Observation raw;
    raw.R = query.R;
    gp.calculateVariance(raw);
    gpr::Observation again;
    again.R = query.R;
    gp.calculateVarianceDispatched(again);
    EXPECT_EQ(gp.varianceSolveCacheHitsForTesting(), hits);
    ASSERT_EQ(again.E.cols(), 1);
    ASSERT_EQ(raw.E.cols(), 1);
    EXPECT_DOUBLE_EQ(again.E(0, 0), raw.E(0, 0));
    EXPECT_GT(std::abs(again.E(0, 0) - conditioned), 1e-3);

    ASSERT_TRUE(
        gp.decomposeCovarianceMatrix(gp.getRMatrix(), gp.getRIndices()));
    EXPECT_EQ(gp.getL().rows(), 21);
    gpr::Observation refactored;
    refactored.R = query.R;
    gp.calculateVariance(refactored);
    gpr::Observation dispatched;
    dispatched.R = query.R;
    gp.calculateVarianceDispatched(dispatched);
    EXPECT_EQ(gp.varianceSolveCacheHitsForTesting(), hits);
    ASSERT_EQ(dispatched.E.cols(), 1);
    ASSERT_EQ(refactored.E.cols(), 1);
    EXPECT_DOUBLE_EQ(dispatched.E(0, 0), refactored.E(0, 0));
    EXPECT_GT(std::abs(dispatched.E(0, 0) - again.E(0, 0)), 1e-3);
}

TEST(RigidNullDeflationTest, RejectsPrincipledNuggetCombination)
{
    const gpr::AtomsConfiguration cfg = freeFourAtomConfig();
    gpr::InputParameters params;
    params.use_rigid_null_deflation.value = true;

    // Setting principled_nugget first, then rigid-null deflation must throw.
    TestGP gp_a;
    gp_a.setPrincipledNugget(true);
    EXPECT_THROW(gp_a.setRigidNullDeflation(true), std::invalid_argument);
    EXPECT_FALSE(gp_a.rigidNullDeflationEnabled());
    EXPECT_THROW(gp_a.initialize(params, cfg), std::invalid_argument);

    // Setting rigid-null deflation first, then principled_nugget must throw.
    TestGP gp_b;
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_THROW(gp_b.setRigidNullDeflation(true), std::invalid_argument);
    EXPECT_FALSE(gp_b.rigidNullDeflationEnabled());
#else
    gp_b.setRigidNullDeflation(true);
    EXPECT_THROW(gp_b.setPrincipledNugget(true), std::invalid_argument);
    EXPECT_FALSE(gp_b.getPrincipledNugget());

    gpr::GPRSetup setup;
    setup.principled_nugget = true;
    EXPECT_THROW(gp_b.setParameters(setup), std::invalid_argument);
#endif

    // Direct validation covers both principled_nugget and ScaLAPACK rejection.
    EXPECT_NO_THROW(gpr::detail::validateRigidNullDeflationConfiguration(
        /*use_rigid_null_deflation=*/false, /*principled_nugget=*/true,
        /*scalapack_backend=*/true));
    EXPECT_NO_THROW(gpr::detail::validateRigidNullDeflationConfiguration(
        /*use_rigid_null_deflation=*/true, /*principled_nugget=*/false,
        /*scalapack_backend=*/false));
    try {
        gpr::detail::validateRigidNullDeflationConfiguration(
            /*use_rigid_null_deflation=*/true, /*principled_nugget=*/true,
            /*scalapack_backend=*/false);
        FAIL() << "expected invalid_argument for principled_nugget";
    } catch (const std::invalid_argument& ex) {
        EXPECT_NE(std::string(ex.what()).find("principled_nugget"),
                  std::string::npos);
    }
    try {
        gpr::detail::validateRigidNullDeflationConfiguration(
            /*use_rigid_null_deflation=*/true, /*principled_nugget=*/false,
            /*scalapack_backend=*/true);
        FAIL() << "expected invalid_argument for ScaLAPACK";
    } catch (const std::invalid_argument& ex) {
        EXPECT_NE(std::string(ex.what()).find("ScaLAPACK"), std::string::npos);
    }
}

#ifndef GPR_LINALG_SCALAPACK
TEST(RigidNullDeflationTest,
     FreeMoleculeHessianWithNonzeroNoiseMatchesUndeflated)
{
    auto cfg = freeFourAtomConfig();
    gpr::Observation obs = makeThreeGeometryTrainingSet();
    // Perturb gradients with non-conservative rigid-motion noise so a_rigid !=
    // 0.
    for (Eigen::Index i = 0; i < obs.G.rows(); ++i) {
        for (Eigen::Index a = 0; a < 4; ++a) {
            obs.G(i, 3 * a + 0) += 0.15 * (1.0 + 0.3 * static_cast<double>(i));
            obs.G(i, 3 * a + 1) -= 0.10 * (1.0 + 0.2 * static_cast<double>(i));
            obs.G(i, 3 * a + 2) += 0.08 * (1.0 - 0.1 * static_cast<double>(i));
        }
    }

    auto setup_noisy_gp = [&](bool enable_deflation, TestGP& gp) {
        gpr::InputParameters params;
        params.gp_sigma2.value = 1e-2;
        params.sigma2.value = 1e-2;
        params.jitter_sigma2.value = 1e-5;
        params.magnSigma2.value = 1.25;
        params.constSigma2.value = 0.8;
        params.report_level.value = 0;
        params.use_rigid_null_deflation.value = enable_deflation;
        gp.initialize(params, cfg);
        gp.setHssvdBackend(false);
        gp.setDisableOutputNormalization(true);
        gp.setUseZBLPriorMean(false);
        gp.setHyperparameters(obs, cfg, false, false, false);
        gpr::GPRSetup setup;
        setup.sigma2 = 1e-2;
        setup.jitter_sigma2 = 1e-5;
        gp.setParameters(setup);
        gp.getLikGaussian().setSigma2(1e-2);
        gp.getLikGaussian().setOptimizeSigma2(true);
        gp.getConstantCovarianceFunction().setConstSigma2(0.8);
        gp.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1,
                                                                    cfg.n_pt);
        gp.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.1);
        gp.getSexpAtCovarianceFunction().setMagnSigma2(1.25);
        gp.getSexpAtCovarianceFunction().setConfInfo(cfg);
        gp.updateModelWithFullData(const_cast<gpr::Observation&>(obs));
    };

    TestGP gp_ref;
    setup_noisy_gp(/*enable_deflation=*/false, gp_ref);
    ASSERT_TRUE(gp_ref.isDecomposedSuccessfully());
    ASSERT_FALSE(gp_ref.rigidDeflationDiagnostic().applied);

    TestGP gp_def;
    setup_noisy_gp(/*enable_deflation=*/true, gp_def);
    ASSERT_TRUE(gp_def.isDecomposedSuccessfully());
    ASSERT_TRUE(gp_def.rigidDeflationDiagnostic().applied);

    const gpr::EigenMatrix x = gp_ref.getRMatrix();
    const Eigen::VectorXd x_ind = gp_ref.getRIndices();
    const Eigen::VectorXd& y = gp_ref.getTargets();

    // 3 hyperparameters: magn_sigma2, lengthscale, noise sigma2.
    constexpr int p = 3;
    Eigen::MatrixXd H_ref, H_def;
    ASSERT_TRUE(gp_ref.assembleExactHessian(x_ind, x, y, p, H_ref));
    ASSERT_TRUE(gp_def.assembleExactHessian(x_ind, x, y, p, H_def));
    ASSERT_EQ(H_def.rows(), p);
    ASSERT_EQ(H_def.cols(), p);
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) {
            expectRelativeClose(H_def(i, j), H_ref(i, j), 1e-10,
                                "assembleExactHessian");
        }
    }

    Eigen::VectorXd dir(p);
    dir << 0.4, -0.7, 0.55;
    double curv_ref = 0.0;
    double curv_def = 0.0;
    ASSERT_TRUE(
        gp_ref.evaluateDirectionalCurvature(x_ind, x, y, dir, curv_ref));
    ASSERT_TRUE(
        gp_def.evaluateDirectionalCurvature(x_ind, x, y, dir, curv_def));
    expectRelativeClose(curv_def, curv_ref, 1e-10,
                        "evaluateDirectionalCurvature");

    Eigen::VectorXd hvp_ref, hvp_def;
    ASSERT_TRUE(gp_ref.evaluateNlmlHessianVector(x_ind, x, y, dir, hvp_ref));
    ASSERT_TRUE(gp_def.evaluateNlmlHessianVector(x_ind, x, y, dir, hvp_def));
    ASSERT_EQ(hvp_def.size(), p);
    for (int i = 0; i < p; ++i) {
        expectRelativeClose(hvp_def(i), hvp_ref(i), 1e-10,
                            "evaluateNlmlHessianVector");
    }
}

// A free diatomic is linear (five rigid modes) with no bending modes, so its
// deflated kernel stays positive definite. A generic rotation keeps it off the
// Cartesian axes, so its kernel rigid coupling is rounding-sized rather than
// exactly zero.
Eigen::RowVectorXd rotatedDimer(double bond, double angle)
{
    const Eigen::Matrix3d Q =
        Eigen::AngleAxisd(angle, Eigen::Vector3d(1.0, 2.0, 3.0).normalized())
            .toRotationMatrix();
    Eigen::RowVectorXd out(6);
    out.head<3>() = Eigen::RowVector3d(0.1, -0.2, 0.3);
    out.tail<3>() =
        out.head<3>() + (Q * Eigen::Vector3d(bond, 0.0, 0.0)).transpose();
    return out;
}

gpr::AtomsConfiguration freeDimerConfig()
{
    gpr::AtomsConfiguration cfg = freeFourAtomConfig();
    const gpr::Index_t n_atoms = 2;
    cfg.positions = rotatedDimer(1.1, 0.7);
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    cfg.atoms_mov.positions = cfg.positions;
    return cfg;
}

gpr::Observation dimerTrainingSet()
{
    gpr::Observation obs;
    const double bonds[] = {0.95, 1.1, 1.3};
    const double angles[] = {0.7, 0.75, 0.62};
    obs.R.resize(3, 6);
    obs.E.resize(1, 3);
    obs.G.resize(3, 6);
    for (int i = 0; i < 3; ++i) {
        obs.R.row(i) = rotatedDimer(bonds[i], angles[i]);
        const auto [e, g] = smoothPairPotential(obs.R.row(i));
        obs.E(0, i) = e;
        obs.G.row(i) = g;
    }
    return obs;
}

// Fixed-hyperparameter dense model at a sub-floor noise variance with no
// jitter, so the rounding-level rigid coupling of the invariant kernel lands
// in the "deflated_projected" regime.
void configureSubFloorDenseModel(TestGP& gp, const gpr::Observation& obs,
                                 gpr::AtomsConfiguration& cfg, double sigma2,
                                 bool learn_noise)
{
    gpr::InputParameters params;
    params.gp_sigma2.value = sigma2;
    params.sigma2.value = sigma2;
    params.jitter_sigma2.value = 0.0;
    params.magnSigma2.value = 1.25;
    params.constSigma2.value = 0.8;
    params.report_level.value = 0;
    params.use_rigid_null_deflation.value = true;
    gp.initialize(params, cfg);
    gp.setHssvdBackend(false);
    gp.setDisableOutputNormalization(true);
    gp.setUseZBLPriorMean(false);
    gp.setHyperparameters(obs, cfg, false, false, false);
    gpr::GPRSetup setup;
    setup.sigma2 = sigma2;
    setup.jitter_sigma2 = 0.0;
    gp.setParameters(setup);
    gp.getLikGaussian().setSigma2(sigma2);
    gp.getLikGaussian().setOptimizeSigma2(learn_noise);
    gp.getConstantCovarianceFunction().setConstSigma2(0.8);
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, cfg.n_pt);
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.1);
    gp.getSexpAtCovarianceFunction().setMagnSigma2(1.25);
    gp.getSexpAtCovarianceFunction().setConfInfo(cfg);
    gp.updateModelWithFullData(const_cast<gpr::Observation&>(obs));
}

// Dense factor-order T (N x N_r) and U (N x r) built directly from the
// per-geometry R_i and B_i, with the rigid noise variances Sigma_R.
struct ExplicitRigidProjector {
    gpr::EigenMatrix T;
    gpr::EigenMatrix U;
    Eigen::VectorXd rigid_variance;
};

ExplicitRigidProjector explicitRigidProjector(
    const gpr::detail::RigidDeflationState& state)
{
    EXPECT_TRUE(state.factor_order);
    Eigen::Index total_rigid = 0;
    for (const auto& blk: state.blocks)
        total_rigid += blk.rigid_modes;
    ExplicitRigidProjector out;
    out.T = gpr::EigenMatrix::Zero(state.full_rows, state.deflated_rows);
    out.U = gpr::EigenMatrix::Zero(state.full_rows, total_rigid);
    out.rigid_variance.resize(total_rigid);
    Eigen::Index col = 0;
    for (const auto& blk: state.blocks) {
        out.T(blk.full_row_offset, blk.deflated_row_offset) = 1.0;
        out.T.block(blk.full_row_offset + 1, blk.deflated_row_offset + 1,
                    blk.full_grad_dim, blk.deflated_grad_dim) = blk.B;
        out.U.block(blk.full_row_offset + 1, col, blk.full_grad_dim,
                    blk.rigid_modes) = blk.R;
        out.rigid_variance.segment(col, blk.rigid_modes)
            .setConstant(blk.grad_noise_variance);
        col += blk.rigid_modes;
    }
    return out;
}

// The deflated objective is the NLML of C_P = T C_r T^T + U Sigma_R U^T,
// block diagonal in [T, U]. Its curvature along a direction is the deflated
// contraction of T^T dC T and T^T d2C T against C_r plus the rigid block,
// whose only derivative is the learned noise. The rigid block is summed here
// directly from each geometry's R_i, Sigma_i and gradient targets.
struct DeflatedCurvatureReference {
    TestGP* gp = nullptr;
    ExplicitRigidProjector P;
    gpr::EigenMatrix inverse_r;  // C_r^{-1}
    Eigen::VectorXd alpha_r;     // C_r^{-1} T^T y
    gpr::EigenMatrix inverse;    // C_P^{-1} in the full factor space
    Eigen::VectorXd alpha;       // C_P^{-1} y in the full factor space
    double rigid_inv = 0.0;      // sum_i r_i / s_i
    double rigid_inv_sq = 0.0;   // sum_i r_i / s_i^2
    double rigid_q2 = 0.0;       // sum_i ||R_i^T g_i||^2 / s_i^2
    double rigid_q3 = 0.0;       // sum_i ||R_i^T g_i||^2 / s_i^3
    Eigen::VectorXd uDdim;
    Eigen::Index covariance_parameters = 0;
    double condition = 0.0;  // kappa_2(C_r)
    Eigen::Index deflated_rows = 0;

    struct Probe {
        double value = 0.0;
        double scale = 0.0;
    };

    static Probe combine(double t_adad, double t_ae, double quad, double a_e_a,
                         double prior)
    {
        Probe out;
        out.value = 0.5 * (-t_adad + t_ae + 2.0 * quad - a_e_a) - prior;
        out.scale = 0.5 * (std::abs(t_adad) + std::abs(t_ae) +
                           2.0 * std::abs(quad) + std::abs(a_e_a)) +
                    std::abs(prior);
        return out;
    }

    void derivatives(const Eigen::VectorXd& dir, gpr::EigenMatrix& first,
                     gpr::EigenMatrix& second) const
    {
        gp->assembleDirectionalCovarianceDerivatives(
            gp->getRMatrix(), gp->getRIndices(), uDdim, dir, first, second);
        first = gp->symmetricMatrixInTrainingFactorLayout(first);
        second = gp->symmetricMatrixInTrainingFactorLayout(second);
    }

    double prior(const Eigen::VectorXd& dir) const
    {
        return gp->getSexpAtCovarianceFunction()
            .calculateDirectionalLogPriorCurvature(dir);
    }

    Probe curvature(const Eigen::VectorXd& dir) const
    {
        gpr::EigenMatrix first, second;
        derivatives(dir, first, second);
        const gpr::EigenMatrix D = P.T.transpose() * first * P.T;
        const gpr::EigenMatrix E = P.T.transpose() * second * P.T;
        const gpr::EigenMatrix AD = inverse_r * D;
        const Eigen::VectorXd Da = D * alpha_r;
        const double noise = gp->likelihoodNoiseVariance();
        const double v =
            dir.size() > covariance_parameters ? dir(dir.size() - 1) : 0.0;
        const double c1 = noise * v;
        const double c2 = noise * v * v;
        return combine(
            AD.cwiseProduct(AD.transpose()).sum() + c1 * c1 * rigid_inv_sq,
            inverse_r.cwiseProduct(E).sum() + c2 * rigid_inv,
            Da.dot(inverse_r * Da) + c1 * c1 * rigid_q3,
            alpha_r.dot(E * alpha_r) + c2 * rigid_q2, prior(dir));
    }

    // What the lifted full-space contraction returns: dC unprojected against
    // C_P^{-1} = T C_r^{-1} T^T + U Sigma_R^{-1} U^T.
    double liftedCurvature(const Eigen::VectorXd& dir) const
    {
        gpr::EigenMatrix first, second;
        derivatives(dir, first, second);
        const gpr::EigenMatrix AD = inverse * first;
        const Eigen::VectorXd Da = first * alpha;
        return combine(AD.cwiseProduct(AD.transpose()).sum(),
                       inverse.cwiseProduct(second).sum(), Da.dot(inverse * Da),
                       alpha.dot(second * alpha), prior(dir))
            .value;
    }

    double tolerance(const Probe& probe) const
    {
        return static_cast<double>(deflated_rows) *
               std::numeric_limits<double>::epsilon() * condition * probe.scale;
    }

    // Polarised bilinear form H(a, b) and its conditioning tolerance.
    std::pair<double, double> bilinear(const Eigen::VectorXd& a,
                                       const Eigen::VectorXd& b) const
    {
        const Probe ab = curvature(a + b);
        const Probe aa = curvature(a);
        const Probe bb = curvature(b);
        return {0.5 * (ab.value - aa.value - bb.value),
                0.5 * (tolerance(ab) + tolerance(aa) + tolerance(bb))};
    }
};

DeflatedCurvatureReference deflatedCurvatureReference(
    TestGP& gp, Eigen::Index covariance_parameters)
{
    DeflatedCurvatureReference ref;
    ref.gp = &gp;
    ref.covariance_parameters = covariance_parameters;
    const auto& state = gp.deflationState();
    ref.P = explicitRigidProjector(state);
    ref.deflated_rows = state.deflated_rows;
    const gpr::EigenMatrix L = gp.getL().triangularView<Eigen::Lower>();
    EXPECT_EQ(L.rows(), state.deflated_rows);
    const Eigen::JacobiSVD<gpr::EigenMatrix> svd(L);
    const double l_cond =
        svd.singularValues().maxCoeff() / svd.singularValues().minCoeff();
    ref.condition = l_cond * l_cond;
    const gpr::EigenMatrix L_inv = L.triangularView<Eigen::Lower>().solve(
        gpr::EigenMatrix::Identity(L.rows(), L.cols()));
    ref.inverse_r = L_inv.transpose() * L_inv;
    const Eigen::VectorXd y = gp.targetsInFactorLayout();
    ref.alpha_r = ref.inverse_r * (ref.P.T.transpose() * y);
    for (const auto& blk: state.blocks) {
        const double s = blk.grad_noise_variance;
        const double r = static_cast<double>(blk.rigid_modes);
        const double q = (blk.R.transpose() *
                          y.segment(blk.full_row_offset + 1, blk.full_grad_dim))
                             .squaredNorm();
        ref.rigid_inv += r / s;
        ref.rigid_inv_sq += r / (s * s);
        ref.rigid_q2 += q / (s * s);
        ref.rigid_q3 += q / (s * s * s);
    }
    const Eigen::VectorXd inv_var = ref.P.rigid_variance.cwiseInverse();
    ref.inverse = ref.P.T * ref.inverse_r * ref.P.T.transpose() +
                  ref.P.U * inv_var.asDiagonal() * ref.P.U.transpose();
    ref.alpha = ref.inverse * y;
    gp.extractUniqueIndices(gp.getRIndices(), ref.uDdim);
    return ref;
}

void expectDeflatedProjectedCurvatureHasNoRigidModes(
    const gpr::AtomsConfiguration& cfg_in, const gpr::Observation& obs,
    Eigen::Index modes_per_geometry)
{
    auto cfg = cfg_in;
    TestGP gp;
    configureSubFloorDenseModel(gp, obs, cfg, /*sigma2=*/1e-28,
                                /*learn_noise=*/true);
    ASSERT_TRUE(gp.isDecomposedSuccessfully());
    const auto& diag = gp.rigidDeflationDiagnostic();
    ASSERT_TRUE(diag.applied);
    ASSERT_EQ(diag.reason, "deflated_projected")
        << "relative Schur coupling " << diag.kernel_relative_schur_null_error
        << " relative null norm " << diag.kernel_relative_null_norm;
    ASSERT_TRUE(gp.hasActiveDenseDeflationState());
    for (const auto& blk: gp.deflationState().blocks) {
        ASSERT_EQ(blk.rigid_modes, modes_per_geometry);
    }
    EXPECT_EQ(diag.rigid_modes, obs.R.rows() * modes_per_geometry);

    const gpr::EigenMatrix x = gp.getRMatrix();
    const Eigen::VectorXd x_ind = gp.getRIndices();
    const Eigen::VectorXd y = gp.getTargets();
    // magn_sigma2, one length scale, learned noise.
    constexpr int p = 3;
    const auto ref = deflatedCurvatureReference(gp, /*covariance=*/2);
    ASSERT_TRUE(std::isfinite(ref.condition));

    Eigen::VectorXd dir(p);
    dir << 0.4, -0.7, 0.55;
    const auto probe = ref.curvature(dir);
    const double leaked = ref.liftedCurvature(dir);
    // The lifted contraction carries a rigid-mode contribution far above the
    // conditioning tolerance, so the assertions below are not vacuous.
    ASSERT_GT(std::abs(leaked - probe.value), 1e3 * ref.tolerance(probe));

    double curvature = 0.0;
    ASSERT_TRUE(gp.evaluateDirectionalCurvature(x_ind, x, y, dir, curvature));
    EXPECT_LE(std::abs(curvature - probe.value), ref.tolerance(probe))
        << "directional curvature rigid-mode residual; reference="
        << probe.value << " lifted=" << leaked;

    Eigen::MatrixXd H;
    ASSERT_TRUE(gp.assembleExactHessian(x_ind, x, y, p, H));
    ASSERT_EQ(H.rows(), p);
    ASSERT_EQ(H.cols(), p);
    for (int i = 0; i < p; ++i) {
        for (int j = i; j < p; ++j) {
            const Eigen::VectorXd ei = Eigen::VectorXd::Unit(p, i);
            const Eigen::VectorXd ej = Eigen::VectorXd::Unit(p, j);
            double expected = 0.0;
            double tol = 0.0;
            if (i == j) {
                const auto diag_probe = ref.curvature(ei);
                expected = diag_probe.value;
                tol = ref.tolerance(diag_probe);
            } else {
                std::tie(expected, tol) = ref.bilinear(ei, ej);
            }
            EXPECT_LE(std::abs(H(i, j) - expected), tol)
                << "Hessian rigid-mode residual at (" << i << "," << j
                << ") H=" << H(i, j) << " reference=" << expected;
        }
    }

    Eigen::VectorXd hvp;
    ASSERT_TRUE(gp.evaluateNlmlHessianVector(x_ind, x, y, dir, hvp));
    ASSERT_EQ(hvp.size(), p);
    for (int i = 0; i < p; ++i) {
        const auto [expected, tol] =
            ref.bilinear(dir, Eigen::VectorXd::Unit(p, i));
        EXPECT_LE(std::abs(hvp(i) - expected), tol)
            << "HVP rigid-mode residual at " << i << " hvp=" << hvp(i)
            << " reference=" << expected;
    }
}

TEST(RigidNullDeflationTest,
     DeflatedProjectedHessianAndHvpCarryNoRigidModesNonlinear)
{
    expectDeflatedProjectedCurvatureHasNoRigidModes(
        freeFourAtomConfig(), makeThreeGeometryTrainingSet(),
        /*modes_per_geometry=*/6);
}

TEST(RigidNullDeflationTest,
     DeflatedProjectedHessianAndHvpCarryNoRigidModesLinear)
{
    expectDeflatedProjectedCurvatureHasNoRigidModes(
        freeDimerConfig(), dimerTrainingSet(), /*modes_per_geometry=*/5);
}

void expectContractedCrossCovarianceHasNoRigidModes(
    const gpr::AtomsConfiguration& cfg_in, const gpr::Observation& obs,
    const gpr::Observation& queries, Eigen::Index modes_per_geometry)
{
    auto cfg = cfg_in;
    TestGP gp;
    configureSubFloorDenseModel(gp, obs, cfg, /*sigma2=*/1e-40,
                                /*learn_noise=*/false);
    ASSERT_TRUE(gp.isDecomposedSuccessfully());
    ASSERT_TRUE(gp.rigidDeflationDiagnostic().applied);
    ASSERT_EQ(gp.rigidDeflationDiagnostic().reason, "deflated_projected");
    ASSERT_TRUE(gp.hasActiveDenseDeflationState());

    const gpr::EigenMatrix left = queries.R.topRows(1);
    const gpr::EigenMatrix right = queries.R.bottomRows(1);
    const Eigen::Index D = left.cols();
    const Eigen::Index channels = D + 1;
    Eigen::VectorXd weights(channels);
    for (Eigen::Index k = 0; k < channels; ++k) {
        weights(k) = std::sin(0.7 * static_cast<double>(k) + 0.3) +
                     0.1 * static_cast<double>(k % 3);
    }

    gpr::EigenMatrix sigma;
    gp.calculateBackgroundObservationPosteriorCrossCovariance(left, right,
                                                              sigma);
    gpr::EigenMatrix contracted;
    gp.calculateBackgroundObservationPosteriorCrossCovariance(
        left, right, contracted, &weights);
    ASSERT_EQ(sigma.rows(), channels);
    ASSERT_EQ(sigma.cols(), channels);
    ASSERT_EQ(contracted.rows(), channels);
    ASSERT_EQ(contracted.cols(), 1);

    // Query-side projectors P = blockdiag(1, B B^T) remove each query
    // geometry's rigid gradient modes.
    const auto query_projector = [&](const gpr::EigenMatrix& positions,
                                     gpr::EigenMatrix& R) {
        gpr::EigenMatrix B;
        EXPECT_TRUE(gpr::detail::buildRigidMotionBasisForGeometry(
            positions.row(0), cfg.cell, R, B));
        EXPECT_EQ(R.cols(), modes_per_geometry);
        gpr::EigenMatrix P = gpr::EigenMatrix::Zero(channels, channels);
        P(0, 0) = 1.0;
        P.bottomRightCorner(D, D) = B * B.transpose();
        return P;
    };
    gpr::EigenMatrix R_left, R_right;
    const gpr::EigenMatrix P_left = query_projector(left, R_left);
    const gpr::EigenMatrix P_right = query_projector(right, R_right);
    const Eigen::VectorXd explicit_contracted =
        P_left * sigma * P_right * weights;

    const auto& state = gp.deflationState();
    const ExplicitRigidProjector T = explicitRigidProjector(state);
    aux::AuxiliaryFunctionality layout;
    gpr::EigenMatrix left_rows, right_rows;
    Eigen::VectorXd left_indices, right_indices;
    layout.assembleMatrixOfRepetitiveCoordinates(left, left_rows, left_indices);
    layout.assembleMatrixOfRepetitiveCoordinates(right, right_rows,
                                                 right_indices);
    gpr::EigenMatrix prior, left_cross, right_cross;
    gp.evaluateCovarianceMatrix(left_rows, right_rows, left_indices,
                                right_indices, prior,
                                /*serial_per_rank=*/true);
    gp.evaluateCovarianceMatrix(gp.getRMatrix(), left_rows, gp.getRIndices(),
                                left_indices, left_cross,
                                /*serial_per_rank=*/true);
    gp.evaluateCovarianceMatrix(gp.getRMatrix(), right_rows, gp.getRIndices(),
                                right_indices, right_cross,
                                /*serial_per_rank=*/true);
    left_cross = gp.rowsInTrainingFactorLayout(left_cross);
    right_cross = gp.rowsInTrainingFactorLayout(right_cross);

    // Forward-error bound of K(l,r) w - K(l,X) T x with the Cholesky solve
    // x = C_r^{-1} T^T K(X,r) w: (N_r + channels) * u times the prior term
    // plus kappa_2(C_r) times the correction term, both before they cancel.
    const gpr::EigenMatrix L = gp.getL().triangularView<Eigen::Lower>();
    const Eigen::JacobiSVD<gpr::EigenMatrix> svd(L);
    const double l_cond =
        svd.singularValues().maxCoeff() / svd.singularValues().minCoeff();
    const double condition = l_cond * l_cond;
    ASSERT_TRUE(std::isfinite(condition));
    const gpr::EigenMatrix left_r = T.T.transpose() * left_cross;
    const Eigen::VectorXd solved =
        L.transpose().triangularView<Eigen::Upper>().solve(
            L.triangularView<Eigen::Lower>().solve(T.T.transpose() *
                                                   (right_cross * weights)));
    const double magnitude =
        (prior.cwiseAbs() * weights.cwiseAbs()).maxCoeff() +
        condition *
            (left_r.cwiseAbs().transpose() * solved.cwiseAbs()).maxCoeff();
    const double tol = static_cast<double>(state.deflated_rows + channels) *
                       std::numeric_limits<double>::epsilon() * magnitude;

    // The rigid lift U Sigma_R^{-1} U^T of the training solve is the leak this
    // guards against; it is far above the tolerance here.
    const Eigen::VectorXd inv_var = T.rigid_variance.cwiseInverse();
    const Eigen::VectorXd leak =
        left_cross.transpose() *
        (T.U *
         (inv_var.asDiagonal() * (T.U.transpose() * (right_cross * weights))));
    ASSERT_GT(leak.cwiseAbs().maxCoeff(), 1e3 * tol);

    const Eigen::VectorXd rigid_left =
        R_left.transpose() * contracted.col(0).tail(D);
    EXPECT_LE(rigid_left.cwiseAbs().maxCoeff(), tol)
        << "contracted covariance along query rigid modes";
    const Eigen::VectorXd explicit_rigid_left =
        R_left.transpose() * explicit_contracted.tail(D);
    EXPECT_LE(explicit_rigid_left.cwiseAbs().maxCoeff(), tol);
    for (Eigen::Index k = 0; k < channels; ++k) {
        EXPECT_LE(std::abs(contracted(k, 0) - explicit_contracted(k)), tol)
            << "contracted vs P*Sigma*P*w at channel " << k
            << " contracted=" << contracted(k, 0)
            << " explicit=" << explicit_contracted(k);
    }
}

TEST(RigidNullDeflationTest,
     DeflatedProjectedContractedCrossCovarianceVanishesOnRigidModesNonlinear)
{
    expectContractedCrossCovarianceHasNoRigidModes(
        freeFourAtomConfig(), makeThreeGeometryTrainingSet(),
        makeTwoTestPoints(), /*modes_per_geometry=*/6);
}

TEST(RigidNullDeflationTest,
     DeflatedProjectedContractedCrossCovarianceVanishesOnRigidModesLinear)
{
    gpr::Observation queries;
    queries.R.resize(2, 6);
    queries.R.row(0) = rotatedDimer(1.05, 0.68);
    queries.R.row(1) = rotatedDimer(1.2, 0.73);
    expectContractedCrossCovarianceHasNoRigidModes(freeDimerConfig(),
                                                   dimerTrainingSet(), queries,
                                                   /*modes_per_geometry=*/5);
}

gpr::AtomsConfiguration freeOneAtomConfig()
{
    gpr::AtomsConfiguration cfg = freeFourAtomConfig();
    const gpr::Index_t n_atoms = 1;
    cfg.positions.resize(1, 3);
    cfg.positions << 0.20, -0.40, 0.70;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    cfg.atoms_mov.positions = cfg.positions;
    cfg.atoms_froz_active.positions.resize(0, 0);
    cfg.atoms_froz_active.type.resize(0, 0);
    cfg.atoms_froz_inactive.positions.resize(0, 0);
    cfg.atoms_froz_inactive.type.resize(0, 0);
    std::fill_n(cfg.cell, 9, 0.0);
    return cfg;
}

gpr::Observation makeOneAtomTrainingSet()
{
    gpr::Observation obs;
    obs.R.resize(3, 3);
    obs.E.resize(1, 3);
    obs.G.resize(3, 3);
    obs.R.row(0) << 0.20, -0.40, 0.70;
    obs.R.row(1) << 0.55, 0.10, -0.25;
    obs.R.row(2) << -0.60, 0.80, 0.15;
    // No pair exists, so the Cartesian gradient is identically zero. The
    // energies are not, which keeps the energy posterior observable.
    obs.E << 0.40, -0.20, 0.70;
    obs.G.setZero();
    return obs;
}

gpr::Observation makeOneAtomQueries()
{
    gpr::Observation queries;
    queries.R.resize(2, 3);
    queries.R.row(0) << 0.0, 0.0, 0.0;
    queries.R.row(1) << 1.10, -0.50, 0.30;
    return queries;
}

// One free atom has D = 3. The rotation generator is dx = 0, so the block at
// the G_rot norm check is dropped and r_i = 3 fills the whole coordinate
// space. The complement B is empty. The energy-only factor plus the
// closed-form rigid noise must reproduce the undeflated predictions.
TEST(RigidNullDeflationTest, SingleAtomDropsRotationAndEmptyComplement)
{
    const auto cfg_basis = freeOneAtomConfig();
    gpr::EigenMatrix R, B;
    ASSERT_TRUE(gpr::detail::buildRigidMotionBasisForGeometry(
        cfg_basis.positions.row(0), cfg_basis.cell, R, B));
    ASSERT_EQ(R.rows(), 3);
    ASSERT_EQ(R.cols(), 3);
    ASSERT_EQ(B.rows(), 3);
    ASSERT_EQ(B.cols(), 0);
    const gpr::EigenMatrix gram = R.transpose() * R;
    for (Eigen::Index i = 0; i < 3; ++i) {
        for (Eigen::Index j = 0; j < 3; ++j) {
            EXPECT_NEAR(gram(i, j), i == j ? 1.0 : 0.0, 1e-12);
        }
        EXPECT_NEAR(std::abs(R(i, i)), 1.0, 1e-12);
        EXPECT_NEAR(R.col(i).cwiseAbs().sum(), 1.0, 1e-12);
    }

    const auto obs = makeOneAtomTrainingSet();
    auto cfg_ref = freeOneAtomConfig();
    auto cfg_def = freeOneAtomConfig();

    TestGP gp_ref;
    configureFixedModel(gp_ref, obs, cfg_ref, /*hssvd=*/false,
                        /*enable_deflation=*/false);
    ASSERT_TRUE(gp_ref.isDecomposedSuccessfully());
    EXPECT_FALSE(gp_ref.rigidDeflationDiagnostic().applied);
    EXPECT_EQ(gp_ref.rigidDeflationDiagnostic().reason, "disabled_by_config");
    EXPECT_EQ(gp_ref.getL().rows(), 12);
    EXPECT_EQ(gp_ref.getL().cols(), 12);

    TestGP gp_def;
    configureFixedModel(gp_def, obs, cfg_def, /*hssvd=*/false,
                        /*enable_deflation=*/true);
    ASSERT_TRUE(gp_def.isDecomposedSuccessfully());
    const auto& diag = gp_def.rigidDeflationDiagnostic();
    EXPECT_TRUE(diag.requested);
    EXPECT_TRUE(diag.applied);
    EXPECT_EQ(diag.reason, "deflated_exact");
    EXPECT_EQ(diag.full_rows, 12);
    EXPECT_EQ(diag.deflated_rows, 3);
    EXPECT_EQ(diag.rigid_modes, 9);
    EXPECT_EQ(diag.geometries, 3);
    EXPECT_EQ(gp_def.getL().rows(), 3);
    EXPECT_EQ(gp_def.getL().cols(), 3);
    ASSERT_EQ(gp_def.deflationState().blocks.size(), 3u);
    for (const auto& blk: gp_def.deflationState().blocks) {
        EXPECT_EQ(blk.full_grad_dim, 3);
        EXPECT_EQ(blk.rigid_modes, 3);
        EXPECT_EQ(blk.deflated_grad_dim, 0);
        EXPECT_EQ(blk.R.rows(), 3);
        EXPECT_EQ(blk.R.cols(), 3);
        EXPECT_EQ(blk.B.rows(), 3);
        EXPECT_EQ(blk.B.cols(), 0);
    }

    gpr::Observation mean_ref = makeOneAtomQueries();
    gpr::Observation mean_def = makeOneAtomQueries();
    gp_ref.calculatePotential(mean_ref);
    gp_def.calculatePotential(mean_def);
    ASSERT_EQ(mean_def.E.size(), mean_ref.E.size());
    ASSERT_EQ(mean_def.G.rows(), mean_ref.G.rows());
    ASSERT_EQ(mean_def.G.cols(), mean_ref.G.cols());
    for (Eigen::Index i = 0; i < mean_ref.E.size(); ++i) {
        expectRelativeClose(mean_def.E(0, i), mean_ref.E(0, i), 1e-10,
                            "single-atom mean E");
    }
    for (Eigen::Index r = 0; r < mean_ref.G.rows(); ++r) {
        for (Eigen::Index c = 0; c < mean_ref.G.cols(); ++c) {
            expectRelativeClose(mean_def.G(r, c), mean_ref.G(r, c), 1e-10,
                                "single-atom mean G");
        }
    }

    gpr::Observation var_ref = makeOneAtomQueries();
    gpr::Observation var_def = makeOneAtomQueries();
    gp_ref.calculateVariance(var_ref);
    gp_def.calculateVariance(var_def);
    ASSERT_EQ(var_def.E.size(), var_ref.E.size());
    ASSERT_EQ(var_def.G.rows(), var_ref.G.rows());
    ASSERT_EQ(var_def.G.cols(), var_ref.G.cols());
    for (Eigen::Index i = 0; i < var_ref.E.size(); ++i) {
        expectRelativeClose(var_def.E(0, i), var_ref.E(0, i), 1e-10,
                            "single-atom var E");
    }
    for (Eigen::Index r = 0; r < var_ref.G.rows(); ++r) {
        for (Eigen::Index c = 0; c < var_ref.G.cols(); ++c) {
            expectRelativeClose(var_def.G(r, c), var_ref.G(r, c), 1e-10,
                                "single-atom var G");
        }
    }
}

TEST(RigidNullDeflationTest, PeriodicMicModeCountsFor1D2DAnd3D)
{
    struct PeriodicCase {
        int dims;
        int expected_modes_per_geom;
    };
    const PeriodicCase cases[] = {
        {1, 4},
        {2, 3},
        {3, 3},
    };
    const gpr::Observation obs = makeThreeGeometryTrainingSet();

    for (const auto& c: cases) {
        auto cfg = freeFourAtomConfig();
        std::fill_n(cfg.cell, 9, 0.0);
        if (c.dims >= 1) cfg.cell[0] = 15.0;
        if (c.dims >= 2) cfg.cell[4] = 15.0;
        if (c.dims >= 3) cfg.cell[8] = 15.0;

        gpr::EigenMatrix R, B;
        ASSERT_TRUE(gpr::detail::buildRigidMotionBasisForGeometry(
            obs.R.row(0), cfg.cell, R, B));
        EXPECT_EQ(R.cols(), c.expected_modes_per_geom) << "dims=" << c.dims;
        EXPECT_EQ(B.cols(), 12 - c.expected_modes_per_geom)
            << "dims=" << c.dims;

        TestGP gp_def;
        configureFixedModel(gp_def, obs, cfg, /*hssvd=*/false,
                            /*enable_deflation=*/true);
        ASSERT_TRUE(gp_def.isDecomposedSuccessfully()) << "dims=" << c.dims;
        EXPECT_TRUE(gp_def.rigidDeflationDiagnostic().applied)
            << "dims=" << c.dims;
        EXPECT_EQ(gp_def.rigidDeflationDiagnostic().rigid_modes,
                  3 * c.expected_modes_per_geom)
            << "dims=" << c.dims;
        EXPECT_EQ(gp_def.getL().rows(),
                  3 + 3 * (12 - c.expected_modes_per_geom))
            << "dims=" << c.dims;

        TestGP gp_ref;
        configureFixedModel(gp_ref, obs, cfg, /*hssvd=*/false,
                            /*enable_deflation=*/false);
        gpr::Observation mean_ref = makeTwoTestPoints();
        gpr::Observation mean_def = makeTwoTestPoints();
        gp_ref.calculatePotential(mean_ref);
        gp_def.calculatePotential(mean_def);
        for (Eigen::Index i = 0; i < mean_ref.E.size(); ++i) {
            const std::string label = "periodic dims=" + std::to_string(c.dims);
            expectRelativeClose(mean_def.E(0, i), mean_ref.E(0, i), 1e-10,
                                label.c_str());
        }
    }
}
#endif  // !GPR_LINALG_SCALAPACK

}  // namespace
