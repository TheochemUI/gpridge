// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../gpr/covariance_functions/KernelOperator.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/potentials/GprMeanPotential.h"
#include "../support/CuH2TwoPoint.h"
#include "gpr/neb/Session.h"

namespace {

gpr::Observation twoPoint()
{
    return gpr::tests::twoPointCuH2();
}

void fitCholesky(gpr::GaussianProcessRegression& model,
                 const gpr::Observation& train)
{
    gpr::tests::fitCuH2Cholesky(model, train);
}

// The preparation exists, so the kernel is exact, and every action returns
// false. That is a refusal, not a request for the gradient stencil.
class RefusingMapHessian final : public gpr::Sexpat {
public:
    using gpr::Sexpat::Sexpat;

    [[nodiscard]] gpr::KernelOperator::MeanHessianPreparation
    prepareMeanHessian(const Eigen::MatrixXd&,
                       const Eigen::VectorXd&) const override
    {
        return
            [](const Eigen::VectorXd&) -> gpr::KernelOperator::HessianAction {
                return [](const Eigen::VectorXd&, Eigen::VectorXd&) {
                    return false;
                };
            };
    }
};

}  // namespace

TEST(GprMeanPotentialTest, ForceReproducesTrainingEnergies)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);
    const long N = 2;
    std::vector<double> R(6), F(6), U(1);
    for (int row = 0; row < 2; ++row) {
        for (int i = 0; i < 6; ++i)
            R[static_cast<std::size_t>(i)] = train.R(row, i);
        surface.force(N, R.data(), nullptr, F.data(), U.data(), nullptr,
                      nullptr);
        EXPECT_NEAR(U[0], train.E(0, row), 1e-6) << "training row " << row;
    }
}

TEST(GprMeanPotentialTest, ForceMatchesDispatchedPotential)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    ASSERT_GE(model.factorEpoch(), 1u);

    gpr::Observation probe;
    probe.R = train.R.row(0);
    model.calculatePotentialDispatched(probe);

    pot::GprMeanPotential surface(model);
    EXPECT_GE(surface.surfaceEpoch(), 1u);

    const long N = 2;
    std::vector<double> R(6), F(6), U(1), var(1);
    for (int i = 0; i < 6; ++i)
        R[i] = train.R(0, i);
    surface.force(N, R.data(), nullptr, F.data(), U.data(), var.data(),
                  nullptr);
    ASSERT_EQ(probe.E.cols(), 1);
    EXPECT_NEAR(U[0], probe.E(0, 0), 1e-9);
    ASSERT_EQ(probe.G.cols(), 6);
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(F[i], -probe.G(0, i), 1e-9);

    Eigen::RowVectorXd gate;
    ASSERT_TRUE(model.tryGateEnergyVariance(probe, gate));
    EXPECT_NEAR(var[0], gate(0), 1e-9);
}

// An owned surface is the object a host keeps across retrains. surfaceEpoch
// is the cache key, so an in-place factor rebuild has to move it even when
// the shared model object is the same one the host already holds.
TEST(GprMeanPotentialTest, OwnedSurfaceEpochTracksInPlaceRefit)
{
    auto model = std::make_shared<gpr::GaussianProcessRegression>();
    const gpr::Observation train = twoPoint();
    fitCholesky(*model, train);
    pot::GprMeanPotential surface(model);

    const long N = 2;
    std::vector<double> R(6), forces(6);
    double energy = 0.0;
    for (int i = 0; i < 6; ++i)
        R[static_cast<std::size_t>(i)] = train.R(0, i);
    surface.force(N, R.data(), nullptr, forces.data(), &energy, nullptr,
                  nullptr);
    const auto epoch = surface.surfaceEpoch();
    const auto factor = model->factorEpoch();

    gpr::Observation shifted = train;
    shifted.E.array() += 0.25;
    model->updateModelWithFullData(shifted);
    ASSERT_GT(model->factorEpoch(), factor);

    double energy_after = 0.0;
    surface.force(N, R.data(), nullptr, forces.data(), &energy_after, nullptr,
                  nullptr);
    EXPECT_GT(std::abs(energy_after - energy), 1e-3);
    EXPECT_NE(surface.surfaceEpoch(), epoch);
}

TEST(GprMeanPotentialTest, ImplementsRgpotPotentialBase)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);
    rgpot::PotentialBase& rgpot_surface = surface;

    rgpot::types::AtomMatrix positions(2, 3);
    for (int i = 0; i < 6; ++i)
        positions.data()[i] = train.R(0, i);
    const std::vector<int> atomic_numbers{29, 1};
    const std::array<std::array<double, 3>, 3> box{};
    const std::array<double, 9> box_flat{};
    const auto [energy, forces, variance] =
        rgpot_surface(positions, atomic_numbers, box);

    std::vector<double> direct_forces(6);
    double direct_energy = 0.0;
    double direct_variance = 0.0;
    surface.force(2, train.R.row(0).data(), atomic_numbers.data(),
                  direct_forces.data(), &direct_energy, &direct_variance,
                  box_flat.data());
    EXPECT_DOUBLE_EQ(energy, direct_energy);
    EXPECT_DOUBLE_EQ(variance, direct_variance);
    for (int i = 0; i < 6; ++i)
        EXPECT_DOUBLE_EQ(forces.data()[i], direct_forces[i]);
}

TEST(GprMeanPotentialTest, ExposesRgpotAnalyticHessianAction)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);
    const std::vector<int> atomic_numbers{29, 1};
    const std::array<double, 9> box{};
    const std::array<double, 6> direction{1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
    std::array<double, 6> action{};
    const Eigen::RowVectorXd positions = train.R.row(0);
    const rgpot::ForceInput input{.nAtoms = 2,
                                  .pos = positions.data(),
                                  .atmnrs = atomic_numbers.data(),
                                  .box = box.data()};

    surface.hessianVectorImpl(input, direction.data(), action.data());
    const auto apply = model.prepareMeanHessian(positions);
    ASSERT_TRUE(apply);
    Eigen::VectorXd expected;
    ASSERT_TRUE(apply(Eigen::Map<const Eigen::VectorXd>(direction.data(), 6),
                      expected));
    ASSERT_EQ(expected.size(), 6);
    for (int i = 0; i < 6; ++i)
        EXPECT_DOUBLE_EQ(action[static_cast<std::size_t>(i)], expected(i));
}

TEST(GprMeanPotentialTest,
     MapHessianVectorRefusesExactKernelInsteadOfStenciling)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    model.setMapMeanKernelForTesting(std::make_shared<RefusingMapHessian>(
        model.getSexpAtCovarianceFunction()));
    model.setMapMeanKernelOverridesHssvdForTesting(true);
    const Eigen::RowVectorXd positions = train.R.row(0);
    Eigen::VectorXd direction(6);
    direction << 1.0, -2.0, 3.0, -4.0, 5.0, -6.0;

    const auto prepared = model.prepareMeanHessian(positions);
    ASSERT_TRUE(prepared);
    Eigen::VectorXd refused;
    EXPECT_FALSE(prepared(direction, refused));
    EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(
        positions, direction, refused));

    gpr::Observation plus, minus;
    const double step = 1e-5;
    plus.R = positions + step * direction.transpose();
    minus.R = positions - step * direction.transpose();
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    const Eigen::VectorXd stencil =
        (plus.G - minus.G).transpose() / (2.0 * step);
    ASSERT_TRUE(stencil.allFinite());
    ASSERT_GT(stencil.norm(), 0.0);

    pot::GprMeanPotential surface(model);
    const std::vector<int> atomic_numbers{29, 1};
    const std::array<double, 9> box{};
    std::array<double, 6> action{};
    const rgpot::ForceInput input{.nAtoms = 2,
                                  .pos = positions.data(),
                                  .atmnrs = atomic_numbers.data(),
                                  .box = box.data()};
    bool refused_by_surface = false;
    try {
        surface.hessianVectorImpl(input, direction.data(), action.data());
    } catch (const std::runtime_error& error) {
        refused_by_surface = true;
        EXPECT_NE(std::string(error.what()).find("unavailable"),
                  std::string::npos);
    }
    if (!refused_by_surface) {
        const Eigen::Map<const Eigen::VectorXd> got(action.data(), 6);
        EXPECT_DOUBLE_EQ((got - stencil).norm(), 0.0);
        ADD_FAILURE() << "MAP HVP returned the dispatched finite-difference "
                         "stencil after an exact refusal; ||Hv - stencil|| = "
                      << (got - stencil).norm();
    }
    EXPECT_TRUE(refused_by_surface);
}

TEST(GprMeanPotentialTest, ForceBatchMatchesTwoSequentialForces)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);

    pot::GprMeanPotential surface(model);
    const long N = 2;
    std::vector<double> R(12), F(12), U(2);
    for (int i = 0; i < 6; ++i) {
        R[i] = train.R(0, i);
        R[6 + i] = train.R(1, i);
    }
    surface.forceBatch(N, 2, R.data(), nullptr, F.data(), U.data(), nullptr);

    std::vector<double> F0(6), F1(6), U0(1), U1(1);
    surface.force(N, R.data(), nullptr, F0.data(), U0.data(), nullptr, nullptr);
    surface.force(N, R.data() + 6, nullptr, F1.data(), U1.data(), nullptr,
                  nullptr);
    EXPECT_NEAR(U[0], U0[0], 1e-9);
    EXPECT_NEAR(U[1], U1[0], 1e-9);
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(F[i], F0[i], 1e-9);
        EXPECT_NEAR(F[6 + i], F1[i], 1e-9);
    }
}

TEST(GprMeanPotentialTest, WrapperExposesBatchSurface)
{
    gpr::GaussianProcessRegression model;
    fitCholesky(model, twoPoint());
    pot::GprMeanPotential surface(model);
    pot::PotentialWrapper wrapper = surface.asWrapper();
    EXPECT_TRUE(wrapper.hasForceBatch());
}

TEST(GprMeanPotentialTest, SessionEpochFollowsFactorEpoch)
{
    gpr::neb::ActiveLearningSession session;
    EXPECT_EQ(session.surfaceEpoch(), 0u);
    session.setRefitTrainingRevisions(2);
    EXPECT_EQ(session.refitTrainingRevisions(), 2u);
}

// An appended row leaves the fitted factor where it was. Energy and
// gradient acquire the global model and condition on every retained row.
// The Hessian action has to do the same: the factor still sitting on
// session.gp is the posterior of the rows that were fit, not of the row
// that arrived afterwards.
TEST(GprMeanPotentialTest, ParkedGlobalModelHessianUsesTheAcquiredPosterior)
{
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [](gpr::InputParameters& params,
                          gpr::AtomsConfiguration& atoms) {
        params.gp_sigma2.value = 1e-5;
        params.jitter_sigma2.value = 1e-4;
        params.sigma2.value = 1e-7;
        params.magnSigma2.value = 0.0;
        params.constSigma2.value = 0.0;
        params.prior_mu.value = 0;
        params.prior_nu.value = 20;
        params.prior_s2.value = 1;
        params.optimization_alg.value = "SCG_opt";
        params.max_iter.value = 1;
        params.tolerance_func.value = 1e-3;
        params.tolerance_sol.value = 1e-3;
        params.lambda_limit.value = 1e16;
        params.lambda.value = 100.0;
        params.check_derivative.value = "false";
        params.report_level.value = 0;
        const gpr::Index_t n_atoms = 2;
        atoms.positions.resize(1, 3 * n_atoms);
        atoms.positions << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0;
        atoms.is_frozen.resize(1, n_atoms);
        atoms.is_frozen.setConstant(MOVING_ATOM);
        atoms.id.resize(1, n_atoms);
        atoms.id << 0, 1;
        atoms.atomicNrs.resize(1, n_atoms);
        atoms.atomicNrs.setConstant(1);
        atoms.type.resize(1, n_atoms);
        atoms.type.setZero();
        atoms.atoms_mov.resize(n_atoms);
        atoms.atoms_mov.type.resize(1, n_atoms);
        atoms.atoms_mov.type.setZero();
        atoms.atoms_mov.positions = atoms.positions;
        atoms.pairtype.resize(1, 1);
        atoms.pairtype(0, 0) = 0;
        atoms.n_pt = 1;
    };
    session.initialise();
    session.gp.setHssvdBackend(false);
    session.gp.setDisableOutputNormalization(true);
    for (int i = 0; i < 4; ++i) {
        const double bond = 0.70 + 0.15 * i;
        Eigen::VectorXd position(6);
        position << 0.0, 0.0, 0.0, bond, 0.0, 0.0;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(6);
        gradient(3) = bond - 1.10;
        session.appendObservation(position, 0.5 * gradient(3) * gradient(3),
                                  gradient);
    }
    ASSERT_TRUE(session.refitGP(true));
    ASSERT_TRUE(session.gp.hasBeenOptimized());
    ASSERT_TRUE(session.gp.activateMaterializedPosterior());

    Eigen::VectorXd extra(6);
    extra << 0.05, -0.02, 0.01, 1.65, 0.04, -0.03;
    Eigen::VectorXd extra_gradient(6);
    extra_gradient << 0.2, -0.4, 0.1, -1.5, 0.3, 0.6;
    session.appendObservation(extra, 1.7, extra_gradient);
    ASSERT_TRUE(session.hyperparametersNeedRefit());
    ASSERT_TRUE(session.gp.activateMaterializedPosterior());

    const Eigen::RowVectorXd query = session.training_obs.R.row(0);
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.1, 0.3, -0.4, 0.5, -0.2;
    const auto stale_apply = session.gp.prepareMeanHessian(query);
    ASSERT_TRUE(stale_apply);
    Eigen::VectorXd stale;
    ASSERT_TRUE(stale_apply(direction, stale));

    gpr::GaussianProcessRegression reference;
    reference.initialize(session.input_parameters, session.atoms_config);
    reference.setHssvdBackend(false);
    reference.setDisableOutputNormalization(true);
    reference.setHyperparameters(session.training_obs, session.atoms_config,
                                 true, true, true);
    reference.restoreLengthScaleFitState(session.gp.lengthScaleFitState());
    reference.synchronizeOutputTransformFrom(session.gp);
    reference.setParameters(session.gp.packInlaHyperparameters());
    reference.getConstantCovarianceFunction().setConstSigma2(
        session.gp.getConstantCovarianceFunction().getConstSigma2());
    (void)reference.setLikelihoodNoiseVariance(
        session.gp.outputScale() * session.gp.outputScale() *
        session.gp.likelihoodNoiseVariance());
    reference.updateModelWithFullData(session.training_obs);
    ASSERT_TRUE(reference.activateMaterializedPosterior());
    const auto expected_apply = reference.prepareMeanHessian(query);
    ASSERT_TRUE(expected_apply);
    Eigen::VectorXd expected;
    ASSERT_TRUE(expected_apply(direction, expected));
    ASSERT_GT((expected - stale).norm(), 1e-4);

    pot::GprMeanPotential surface(session);
    const std::vector<int> atomic_numbers{1, 1};
    const std::array<double, 9> box{};
    std::array<double, 6> action{};
    const rgpot::ForceInput input{.nAtoms = 2,
                                  .pos = query.data(),
                                  .atmnrs = atomic_numbers.data(),
                                  .box = box.data()};
    surface.hessianVectorImpl(input, direction.data(), action.data());
    const Eigen::Map<const Eigen::VectorXd> got(action.data(), 6);
    const double scale = std::max(1.0, expected.norm());
    EXPECT_LT((got - expected).norm() / scale, 1e-8);
    EXPECT_GT((got - stale).norm(), 1e-4);
}
