// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "../../../backend/Macros.h"
#include "../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../gpr/ml/FactorizedLikelihood.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/ml/NoiseGridSearch.h"

namespace gpr {
namespace tests {

class FactorizedLikelihoodTest : public ::testing::Test {
protected:
    gpr::FactorizedLikelihood likelihood;
    Eigen::Matrix3d K;
    Eigen::Vector3d y;

    void SetUp() override
    {
        // Symmetric positive definite matrix
        K << 4, 2, 1, 2, 5, 3, 1, 3, 6;

        y << 1.0, -0.5, 0.3;

        // Eigendecompose
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(K);
        gpr::EigenMatrix eigvecs = solver.eigenvectors();
        Eigen::VectorXd eigvals = solver.eigenvalues();

        likelihood.setEigendecomposition(eigvals, eigvecs, y);
    }
};

TEST_F(FactorizedLikelihoodTest, GPLikelihoodFinite)
{
    double result = likelihood.evaluateGP(0.1);
    EXPECT_TRUE(std::isfinite(result))
        << "GP NLML at noise=0.1 should be finite, got " << result;
}

TEST_F(FactorizedLikelihoodTest, TPLikelihoodFinite)
{
    double result = likelihood.evaluateTP(0.1, 1e-20, 1e-20);
    EXPECT_TRUE(std::isfinite(result))
        << "TP NLML at noise=0.1 should be finite, got " << result;
}

TEST_F(FactorizedLikelihoodTest, AnalyticalPrefactorPositive)
{
    double pf = likelihood.analyticalPrefactor(0.1);
    EXPECT_GT(pf, 0.0) << "Analytical prefactor should be positive, got " << pf;
}

TEST_F(FactorizedLikelihoodTest, TPPrefactorPositive)
{
    double pf = likelihood.tpPrefactor(0.1, 1e-20, 1e-20);
    EXPECT_GT(pf, 0.0) << "TP prefactor should be positive, got " << pf;
}

TEST_F(FactorizedLikelihoodTest, GPLikelihoodVariesWithNoise)
{
    double nlml_a = likelihood.evaluateGP(0.1);
    double nlml_b = likelihood.evaluateGP(10.0);

    // The NLML should differ at different noise levels (not exactly the same)
    EXPECT_NE(nlml_a, nlml_b)
        << "NLML should differ at noise=0.1 vs noise=10.0.";

    // Both should be finite
    EXPECT_TRUE(std::isfinite(nlml_a));
    EXPECT_TRUE(std::isfinite(nlml_b));

    // The grid search optimum should be better (lower) than both extremes
    gpr::NoiseGridSearch searcher(40, 2);
    gpr::NoiseSearchResult result = searcher.searchGP(likelihood);
    EXPECT_LE(result.best_likelihood, nlml_a)
        << "Grid search optimum should be <= NLML at noise=0.1.";
    EXPECT_LE(result.best_likelihood, nlml_b)
        << "Grid search optimum should be <= NLML at noise=10.0.";
}

TEST_F(FactorizedLikelihoodTest, NoiseGridSearchGPConverges)
{
    gpr::NoiseGridSearch searcher(40, 2);
    gpr::NoiseSearchResult result = searcher.searchGP(likelihood);

    EXPECT_GT(result.best_noise, 0.0) << "Best noise should be positive.";
    EXPECT_TRUE(std::isfinite(result.best_likelihood))
        << "Best likelihood should be finite.";
    EXPECT_GT(result.total_evaluations, 0)
        << "Should have performed at least one evaluation.";
}

TEST_F(FactorizedLikelihoodTest, NoiseGridSearchTPConverges)
{
    gpr::NoiseGridSearch searcher(40, 2);
    gpr::NoiseSearchResult result = searcher.searchTP(likelihood, 1e-20, 1e-20);

    EXPECT_GT(result.best_noise, 0.0) << "Best noise should be positive.";
    EXPECT_TRUE(std::isfinite(result.best_likelihood))
        << "Best likelihood should be finite.";
    EXPECT_GT(result.total_evaluations, 0)
        << "Should have performed at least one evaluation.";
}

TEST_F(FactorizedLikelihoodTest, SelfDistanceZeroNoise)
{
    double result = likelihood.evaluateGP(1e-15);
    EXPECT_TRUE(std::isfinite(result))
        << "GP NLML at near-zero noise should be finite for SPD K, got "
        << result;
}

TEST(FactorizedSpectrum, TargetProjectionKeepsCancellationResidual)
{
    EigenMatrix u(4, 4);
    u << 1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, 1;
    u *= 0.5;
    Eigen::Vector4d y(0x1p54, 1.0, -0x1p54, 1.0);
    Eigen::Vector4d d(1.0, 0x1p1023, 0x1p1023, 0x1p1023);
    FactorizedLikelihood fit;
    fit.setEigendecomposition(d, u, y);
    EXPECT_EQ(fit.analyticalPrefactor(0.0), 0.25);
    fit.setEigendecomposition(d, u.colwise().reverse(), y.reverse());
    EXPECT_EQ(fit.analyticalPrefactor(0.0), 0.25);
}

TEST(FactorizedSpectrum, ChecksTargetAndModeSizesBeforeProjection)
{
    FactorizedLikelihood fit;
    const Eigen::VectorXd v = Eigen::VectorXd::Ones(3);
    EXPECT_THROW(fit.setEigendecomposition(v, EigenMatrix::Ones(3, 2), v),
                 std::invalid_argument);
    EXPECT_THROW(fit.setEigendecomposition(v, EigenMatrix::Ones(2, 3), v),
                 std::invalid_argument);
}

TEST(FactorizedSpectrum, ReorderingModesPreservesThePrefactor)
{
    const Eigen::VectorXd d = Eigen::VectorXd::Ones(5);
    const EigenMatrix u = EigenMatrix::Identity(5, 5);
    Eigen::VectorXd y = Eigen::VectorXd::Constant(5, 0x1p-27);
    y(0) = 1.0;

    FactorizedLikelihood fit;
    fit.setEigendecomposition(d, u, y);
    const double expected = std::nextafter(1.0, 2.0) / 5.0;
    EXPECT_EQ(fit.analyticalPrefactor(0.0), expected);
    const double gp = fit.evaluateGP(0.0);
    const double tp = fit.evaluateTP(0.0, 0.5, 0.5);

    fit.setEigendecomposition(d, u.rowwise().reverse(), y);
    EXPECT_EQ(fit.analyticalPrefactor(0.0), expected);
    EXPECT_EQ(fit.evaluateGP(0.0), gp);
    EXPECT_EQ(fit.evaluateTP(0.0, 0.5, 0.5), tp);
}

TEST(FactorizedSpectrum, StudentLikelihoodRetainsSubUlpCorrection)
{
    FactorizedLikelihood fit;
    fit.setEigendecomposition(Eigen::VectorXd::Ones(1),
                              EigenMatrix::Identity(1, 1),
                              Eigen::VectorXd::Constant(1, 0x1p-27));
    EXPECT_EQ(fit.evaluateTP(0.0, 0.5, 0.5), 0x1p-54);
}

TEST(FactorizedSpectrum, FiniteQuotientsSurviveExtremeProjections)
{
    FactorizedLikelihood fit;
    for (int sign : {-1, 1}) {
        fit.setEigendecomposition(
            Eigen::VectorXd::Constant(1, std::ldexp(1.0, sign * 1000)),
            EigenMatrix::Identity(1, 1),
            Eigen::VectorXd::Constant(1, std::ldexp(1.0, sign * 600)));
        EXPECT_EQ(fit.analyticalPrefactor(0.0), std::ldexp(1.0, sign * 200));
        EXPECT_TRUE(std::isfinite(fit.evaluateGP(0.0)));
        EXPECT_TRUE(std::isfinite(fit.evaluateTP(0.0, 0.5, 0.5)));
    }
}

namespace {

AtomsConfiguration twoAtomConfiguration()
{
    AtomsConfiguration cfg;
    cfg.positions.resize(1, 6);
    cfg.positions << 0, 0, 0, 1.2, 0, 0;
    cfg.atomicNrs = FieldMatrixi::Constant(1, 2, 1);
    cfg.type.setZero(1, 2);
    cfg.atoms_mov.positions = cfg.positions;
    cfg.atoms_mov.type = cfg.type;
    cfg.pairtype = FieldMatrixi::Zero(1, 1);
    cfg.n_pt = 1;
    return cfg;
}

Observation stretchedDimer()
{
    Observation data;
    data.R.resize(4, 6);
    data.E.resize(4, 1);
    data.G = Coord::Zero(4, 6);
    for (Eigen::Index row = 0; row < data.R.rows(); ++row) {
        const double bond = 1.05 + 0.18 * static_cast<double>(row);
        data.R.row(row) << 0, 0, 0, bond, 0, 0;
        const double stretch = bond - 1.35;
        data.E(row, 0) = 8.0 * stretch * stretch;
        const double force = 16.0 * stretch;
        data.G(row, 0) = -force;
        data.G(row, 3) = force;
    }
    return data;
}

std::unique_ptr<GaussianProcessRegression> biasedFactorizedModel()
{
    auto model = std::make_unique<GaussianProcessRegression>();
    InputParameters parameters;
    parameters.actdist_fro.value = 4.0;
    parameters.magnSigma2.value = 4.0;
    parameters.sigma2.value = 0.3;
    parameters.gp_sigma2.value = 0.3;
    parameters.constSigma2.value = 0.0;
    parameters.jitter_sigma2.value = 0.0;
    parameters.report_level.value = 0;
    model->initialize(parameters, twoAtomConfiguration());
    model->setUseZBLPriorMean(false);
    model->setUseFFPriorMean(false);
    model->sexpat_cov_func->setLengthScale(1.5);
    model->sexpat_cov_func->setMagnSigma2(4.0);
    return model;
}

struct UnitKernelProfile {
    double signal = 0.0;
    double noise = 0.0;
    double nlml = 0.0;
    Eigen::VectorXd targets;
    EigenMatrix rows;
    Eigen::VectorXd indices;
};

void expectInstalledProfile(GaussianProcessRegression& model,
                            const Observation& data)
{
    const double saved_signal = model.sexpat_cov_func->getMagnSigma2();
    model.sexpat_cov_func->setMagnSigma2(1.0);
    UnitKernelProfile profile;
    aux::AuxiliaryFunctionality aux;
    aux.assembleMatrixOfRepetitiveCoordinates(data.R, profile.rows,
                                              profile.indices);
    aux.assembleVectorFromEnergyAndGradient(data, profile.targets);
    EigenMatrix unit_kernel;
    model.evaluateTrainingCovarianceMatrix(profile.rows, profile.indices,
                                           unit_kernel, false, false, false);
    model.sexpat_cov_func->setMagnSigma2(saved_signal);
    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(unit_kernel);
    ASSERT_EQ(solver.info(), Eigen::Success);
    FactorizedLikelihood likelihood;
    likelihood.setEigendecomposition(solver.eigenvalues(),
                                     solver.eigenvectors(), profile.targets);
    const NoiseSearchResult result = NoiseGridSearch().searchGP(likelihood);
    profile.signal = result.best_prefactor;
    profile.noise = result.best_prefactor * result.best_noise;
    profile.nlml = result.best_likelihood;
    ASSERT_TRUE(std::isfinite(profile.nlml));
    ASSERT_GT(profile.signal, 0.0);
    ASSERT_GT(profile.noise, 0.0);
    // The profiled signal is not one, so storing the noise to signal ratio
    // in place of sf2 * rho is a different observation noise.
    const double ratio = profile.noise / profile.signal;
    ASSERT_GT(std::abs(profile.noise - ratio) / profile.noise, 0.2)
        << "signal " << profile.signal << " noise " << profile.noise;

    EXPECT_NEAR(model.sexpat_cov_func->getMagnSigma2(), profile.signal,
                1e-8 * std::max(1.0, std::abs(profile.signal)));
    EXPECT_NEAR(model.getSigma2(), profile.noise,
                1e-8 * std::max(1.0, std::abs(profile.noise)));
    EXPECT_NEAR(model.getPhysicalTotalDiagonalRegularization(), profile.noise,
                1e-8 * std::max(1.0, std::abs(profile.noise)));

    EigenMatrix fitted;
    model.evaluateTrainingCovarianceMatrix(profile.rows, profile.indices,
                                           fitted, false, false, true);
    const EigenMatrix expected =
        profile.signal * unit_kernel +
        profile.noise *
            EigenMatrix::Identity(unit_kernel.rows(), unit_kernel.cols());
    const double scale = std::max(1.0, expected.cwiseAbs().maxCoeff());
    EXPECT_NEAR((fitted - expected).cwiseAbs().maxCoeff(), 0.0, 1e-8 * scale);
}

}  // namespace

TEST(FactorizedNoiseInstallTest,
     OptimizeFactorizedInstallsScaledObservationNoise)
{
    auto model = biasedFactorizedModel();
    const Observation data = stretchedDimer();
    model->optimizeFactorized(data);
    ASSERT_FALSE(model->failedOptim());
    expectInstalledProfile(*model, data);
}

TEST(FactorizedNoiseInstallTest,
     ChemistryFactorizedInstallsScaledObservationNoise)
{
    auto model = biasedFactorizedModel();
    const Observation data = stretchedDimer();
    model->setChemFactorizedHyperparameters(true);
    model->optimize(data);
    ASSERT_FALSE(model->failedOptim());
    expectInstalledProfile(*model, data);
}

}  // namespace tests
}  // namespace gpr
