// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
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

    [[nodiscard]] gpr::KernelOperator::MeanHessianMatrixFunction
    prepareMeanHessianMatrix(const Eigen::MatrixXd&,
                             const Eigen::VectorXd&) const override
    {
        return [](const Eigen::VectorXd&, Eigen::MatrixXd&) { return false; };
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
    const Eigen::RowVectorXd positions = train.R.row(0);
    Eigen::VectorXd direction(6);
    direction << 1.0, -2.0, 3.0, -4.0, 5.0, -6.0;

    const auto prepared = model.prepareMeanHessian(positions);
    ASSERT_TRUE(prepared);
    Eigen::VectorXd refused;
    EXPECT_FALSE(prepared(direction, refused));

    Eigen::VectorXd stencil;
    ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(positions, direction,
                                                           stencil));
    ASSERT_EQ(stencil.size(), 6);
    ASSERT_TRUE(stencil.allFinite());
    ASSERT_GT(stencil.norm(), 0.0);
    gpr::Observation plus, minus;
    const double step = 1e-5;
    plus.R = positions + step * direction.transpose();
    minus.R = positions - step * direction.transpose();
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    const Eigen::VectorXd finite_difference =
        (plus.G - minus.G).transpose() / (2.0 * step);
    const double scale = std::max(1.0, stencil.norm());
    EXPECT_LT((stencil - finite_difference).norm(), 1e-4 * scale);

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
