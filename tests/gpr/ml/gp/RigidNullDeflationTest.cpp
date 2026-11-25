// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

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
    using gpr::GaussianProcessRegression::evaluateEnergy;
    using gpr::GaussianProcessRegression::evaluateGradient;

    const Eigen::VectorXd& getTargets() const
    {
        return energy_and_gradient;
    }

    Eigen::VectorXd getKernelParameters() const
    {
        return sexpat_cov_func->combineParameters();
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

// Captures the IntervalFloor conditioning difference on a free 2-atom
// Lennard-Jones system at sub-floor noise (sigma2 = 1e-28, jitter = 0.0):
//   - With use_rigid_null_deflation = false (default), the 28x28 covariance
//     retains 20 rigid-motion null modes; Cholesky fails on the full frame, so
//     optimize() keeps initial lengthscale = 1.0, the floored noise sits below
//     the certificate gap (certified = false), and interval certification
//     fails.
//   - With use_rigid_null_deflation = true, projecting out the 20 null modes
//     yields a strictly positive-definite 8x8 factor (K_r + 1e-28 I), so
//     optimize() converges and the energy-variance interval certifies.
// Note on marginal-likelihood optimization trajectories: on a 5-observation
// free 2-atom LJ marginal-likelihood fit, removing the zero rigid modes
// eliminates ~4e-11 rounding drift at step 0, shifting rgmin SCG+L-BFGS
// iteration counts from 28 to 33 (and from 38 to 49 across a max_iter = 15
// restart). Keeping use_rigid_null_deflation opt-in (default false) preserves
// all existing pins.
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

    auto run_subfloor = [&](bool enable_deflation, TestGP& gp) {
        gpr::InputParameters params;
        params.gp_sigma2.value = 1e-28;
        params.sigma2.value = 1e-28;
        params.jitter_sigma2.value = 0.0;
        params.magnSigma2.value = 0.0;
        params.constSigma2.value = 0.0;
        params.prior_mu.value = 0.0;
        params.prior_nu.value = 20.0;
        params.prior_s2.value = 1.0;
        params.max_iter.value = 40;
        params.tolerance_func.value = 1e-3;
        params.tolerance_sol.value = 1e-3;
        params.report_level.value = 0;
        params.optimization_alg.value = "SCG_opt";
        params.use_rigid_null_deflation.value = enable_deflation;

        gp.initialize(params, cfg);
        gp.setUseZBLPriorMean(false);
        gp.setUseFFPriorMean(false);
        gp.setHyperparameters(obs, cfg);
        gp.optimize(obs);
    };

    TestGP gp_undef;
    run_subfloor(/*enable_deflation=*/false, gp_undef);
    EXPECT_FALSE(gp_undef.rigidNullDeflationEnabled());
    EXPECT_FALSE(gp_undef.rigidDeflationDiagnostic().applied);
    gpr::BorderedNoiseReport report_undef{};
    ASSERT_TRUE(gp_undef.tryBorderedNoiseReport(report_undef));
    EXPECT_FALSE(report_undef.certified);
    EXPECT_LT(report_undef.floored, report_undef.certificate_gap);
    Eigen::RowVectorXd lo_undef, hi_undef;
    EXPECT_THROW(
        (void)gp_undef.tryGateEnergyVarianceInterval(query, lo_undef, hi_undef),
        std::domain_error);

    TestGP gp_def;
    run_subfloor(/*enable_deflation=*/true, gp_def);
    EXPECT_TRUE(gp_def.rigidNullDeflationEnabled());
    EXPECT_TRUE(gp_def.rigidDeflationDiagnostic().applied);
    EXPECT_EQ(gp_def.rigidDeflationDiagnostic().reason, "deflated_exact");
    EXPECT_EQ(gp_def.rigidDeflationDiagnostic().full_rows, 28);
    EXPECT_EQ(gp_def.rigidDeflationDiagnostic().deflated_rows, 8);
    gpr::BorderedNoiseReport report_def{};
    ASSERT_TRUE(gp_def.tryBorderedNoiseReport(report_def));
    EXPECT_TRUE(report_def.certified);
    EXPECT_GT(report_def.floored, report_def.certificate_gap);
    Eigen::RowVectorXd lo_def, hi_def;
    ASSERT_TRUE(gp_def.tryGateEnergyVarianceInterval(query, lo_def, hi_def));
    ASSERT_EQ(lo_def.size(), 2);
    ASSERT_EQ(hi_def.size(), 2);
    for (Eigen::Index i = 0; i < 2; ++i) {
        EXPECT_TRUE(std::isfinite(lo_def(i)));
        EXPECT_TRUE(std::isfinite(hi_def(i)));
        EXPECT_GE(hi_def(i), lo_def(i));
        EXPECT_GE(lo_def(i), 0.0);
    }
}

}  // namespace
