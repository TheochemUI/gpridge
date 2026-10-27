// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <random>

#include "../../../gpr/linalg/DistributedState.h"
#include "../../../gpr/neb/SaddlePolish.h"
#include "../../../gpr/optimization/SmoothedCurvatureSpectrum.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

namespace {

struct PairQuadratic {
    Eigen::VectorXd anchor;
    Eigen::Vector3d stiffness;

    std::pair<double, Eigen::VectorXd> operator()(
        const Eigen::VectorXd& x) const
    {
        double energy = 0.0;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(x.size());
        int pair = 0;
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b, ++pair) {
                const Eigen::Vector3d r =
                    x.segment<3>(3 * a) - x.segment<3>(3 * b);
                const Eigen::Vector3d r0 =
                    anchor.segment<3>(3 * a) - anchor.segment<3>(3 * b);
                const double d = 0.5 * (r.squaredNorm() - r0.squaredNorm());
                energy += 0.5 * stiffness(pair) * d * d;
                gradient.segment<3>(3 * a) += stiffness(pair) * d * r;
                gradient.segment<3>(3 * b) -= stiffness(pair) * d * r;
            }
        }
        return {energy, gradient};
    }

    Eigen::MatrixXd hessian() const
    {
        Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(3, anchor.size());
        int pair = 0;
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b, ++pair) {
                const Eigen::Vector3d r =
                    anchor.segment<3>(3 * a) - anchor.segment<3>(3 * b);
                jacobian.block<1, 3>(pair, 3 * a) = r.transpose();
                jacobian.block<1, 3>(pair, 3 * b) = -r.transpose();
            }
        }
        return jacobian.transpose() * stiffness.asDiagonal() * jacobian;
    }
};

class DistributedIndexCertificate : public ::testing::Test {
protected:
    int rank = 0;
    int ranks = 1;
    gpr::neb::ActiveLearningSession session;
    PairQuadratic reference;

    void SetUp() override
    {
#ifdef GPR_HAVE_MPI
        gpr::linalg::DistributedState::instance().initialize();
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
#endif
        reference.anchor.resize(9);
        reference.anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.25, 1.0, 0.0;
        reference.stiffness << -4.0, 2.0, 3.0;
        session.gp_setup = [this](gpr::InputParameters& params,
                                  gpr::AtomsConfiguration& cfg) {
            params.gp_sigma2.value = 1e-6;
            params.jitter_sigma2.value = 1e-6;
            params.sigma2.value = 1e-8;
            params.magnSigma2.value = 0.0;
            params.constSigma2.value = 0.0;
            params.prior_mu.value = 0;
            params.prior_nu.value = 20;
            params.prior_s2.value = 1;
            params.optimization_alg.value = "SCG_opt";
            params.max_iter.value = 0;
            params.tolerance_func.value = 1e-4;
            params.tolerance_sol.value = 1e-4;
            params.lambda_limit.value = 1e16;
            params.lambda.value = 100.0;
            params.check_derivative.value = "false";
            params.es_dist_metric.value = DistanceMetricType::EMD;
            params.fps_metric.value = DistanceMetricType::EMD;
            params.fps_history.value = 5;
            cfg.positions.resize(1, 9);
            cfg.positions.row(0) = reference.anchor.transpose();
            cfg.is_frozen.resize(1, 3);
            cfg.is_frozen.setConstant(MOVING_ATOM);
            cfg.id.resize(1, 3);
            cfg.id << 0, 1, 2;
            cfg.atomicNrs.resize(1, 3);
            cfg.atomicNrs.setConstant(1);
            cfg.type.resize(1, 3);
            cfg.type.setZero();
            cfg.atoms_mov.resize(3);
            cfg.atoms_mov.type.resize(1, 3);
            cfg.atoms_mov.type.setZero();
            for (gpr::Index_t a = 0; a < 3; ++a)
                gpr::coord::set(cfg.atoms_mov.positions, 0, a,
                                gpr::coord::at(cfg.positions, a));
            cfg.pairtype.resize(1, 1);
            cfg.pairtype(0, 0) = 0;
            cfg.n_pt = 1;
        };
        session.initialise();
        std::mt19937 random(7);
        std::normal_distribution<double> displacement(0.0, 0.08);
        for (int row = 0; row < 14; ++row) {
            Eigen::VectorXd x = reference.anchor;
            if (row != 0)
                for (Eigen::Index i = 0; i < x.size(); ++i)
                    x(i) += displacement(random);
            const auto [energy, gradient] = reference(x);
            session.appendObservation(x, energy, gradient);
        }
        session.refitGP(true);
    }

    int sumCalls(int local) const
    {
        int total = local;
#ifdef GPR_HAVE_MPI
        MPI_Allreduce(&local, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
        return total;
    }
};

TEST_F(DistributedIndexCertificate, EvaluatesEachCartesianProbeOnce)
{
    int local_calls = 0;
    const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        ++local_calls;
        return reference(x);
    };
    const auto [energy, gradient] = reference(reference.anchor);
    const auto certificate = gpr::neb::certifyClimbingImageIndex(
        oracle, session, reference.anchor, energy, gradient, 1e-4, 0.0, 0.05);

    EXPECT_EQ(sumCalls(local_calls), 6);
    EXPECT_EQ(certificate.oracle_calls, 6);
    EXPECT_LE(local_calls, (6 + ranks - 1) / ranks);
    EXPECT_TRUE(certificate.evaluated) << certificate.reason;
    EXPECT_TRUE(certificate.verified) << certificate.reason;
    EXPECT_TRUE(certificate.certified) << certificate.reason;
    EXPECT_EQ(certificate.rounds, 3);
    EXPECT_EQ(
        certificate.local_spectrum_samples,
        (gpr::optim::detail::kSpectrumSamples + ranks - 1 - rank) / ranks);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> exact(
        reference.hessian());
    ASSERT_EQ(exact.info(), Eigen::Success);
    EXPECT_NEAR(certificate.oracle_curvature1, exact.eigenvalues()(0), 1e-6);
    EXPECT_NEAR(certificate.oracle_curvature2, exact.eigenvalues()(7), 1e-6);
    EXPECT_EQ(session.training_obs.R.rows(), 20);
    Eigen::VectorXd state(session.training_obs.R.size() + 2);
    state.head(session.training_obs.R.size()) =
        Eigen::Map<const Eigen::VectorXd>(session.training_obs.R.data(),
                                          session.training_obs.R.size());
    state.tail<2>() << certificate.oracle_curvature1,
        certificate.oracle_curvature2;
    const Eigen::VectorXd root = gpr::neb::detail::broadcastRootVector(state);
    EXPECT_EQ((state - root).norm(), 0.0);
}

TEST_F(DistributedIndexCertificate, RejectsNonfiniteOwnerGradientCollectively)
{
    const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        auto result = reference(x);
        if (rank == (ranks > 1 ? 1 : 0))
            result.second(0) = std::numeric_limits<double>::quiet_NaN();
        return result;
    };
    const auto [energy, gradient] = reference(reference.anchor);
    const auto certificate = gpr::neb::certifyClimbingImageIndex(
        oracle, session, reference.anchor, energy, gradient, 1e-4, 0.0, 0.05);
    EXPECT_FALSE(certificate.verified);
    EXPECT_FALSE(certificate.certified);
    EXPECT_EQ(certificate.reason, "oracle probe failed");
    EXPECT_TRUE(session.training_obs.G.allFinite());
}

TEST_F(DistributedIndexCertificate, ConditionsCertifiedRowsAtFittedParameters)
{
    const Eigen::VectorXd fitted =
        session.gp.getSexpAtCovarianceFunction().combineParameters();
    const auto [energy, gradient] = reference(reference.anchor);
    const auto certificate = gpr::neb::certifyClimbingImageIndex(
        reference, session, reference.anchor, energy, gradient, 1e-4, 0.0,
        0.05);
    ASSERT_TRUE(certificate.certified) << certificate.reason;
    const Eigen::VectorXd conditioned =
        session.gp.getSexpAtCovarianceFunction().combineParameters();
    EXPECT_TRUE(conditioned.isApprox(fitted, 1e-12));
    EXPECT_TRUE(session.hyperparametersNeedRefit());
    EXPECT_EQ(session.training_obs.R.rows(), 20);
    // A certified index ends the search at this point, so the stencil rows
    // join the training set without a refit: the GP still holds the 14
    // rows it was fitted on until the next query conditions or refits.
    EXPECT_EQ(session.gp.getRMatrix().rows(), 140);
    gpr::Observation query;
    query.R = session.training_obs.R.bottomRows(1);
    session.gp.calculatePotentialDispatched(query);
    ASSERT_EQ(query.G.rows(), 1);
    ASSERT_EQ(query.G.cols(), 9);
    EXPECT_LT((query.G - session.training_obs.G.bottomRows(1)).norm(), 0.01);
}

void verifySpectrumSampling(const gpr::linalg::MpiContext& context,
                            Eigen::Index dimension)
{
    Eigen::MatrixXd prior = Eigen::MatrixXd::Identity(dimension, dimension);
    prior(0, 0) = -2.0;
    prior(0, 1) = prior(1, 0) = 0.3;
    Eigen::MatrixXd measured = prior;
    measured(0, 0) -= 0.7;
    measured(1, 1) += 0.4;
    measured(0, 2) = measured(2, 0) = 0.2;
    std::vector<gpr::optim::MeasuredHessianColumn> columns;
    for (Eigen::Index k = 0; k < 3; ++k)
        columns.push_back({Eigen::VectorXd::Unit(dimension, k), measured.col(k),
                           Eigen::VectorXd::Constant(dimension, 1e-4), false});
    const auto serial = gpr::optim::smoothMeasuredCurvature(prior, columns);
    const auto distributed =
        gpr::optim::smoothMeasuredCurvature(prior, columns, nullptr, context);
    ASSERT_TRUE(serial.valid);
    ASSERT_TRUE(distributed.valid);
    EXPECT_EQ(serial.local_samples, gpr::optim::detail::kSpectrumSamples);
    EXPECT_EQ(distributed.local_samples, (gpr::optim::detail::kSpectrumSamples +
                                          context.nprocs - 1 - context.rank) /
                                             context.nprocs);
    EXPECT_EQ((serial.curvatures - distributed.curvatures).norm(), 0.0);
    EXPECT_EQ((serial.spreads - distributed.spreads).norm(), 0.0);
    EXPECT_EQ((serial.floors - distributed.floors).norm(), 0.0);
    EXPECT_EQ((serial.measured_spreads - distributed.measured_spreads).norm(),
              0.0);
    EXPECT_EQ((serial.hessian - distributed.hessian).norm(), 0.0);

    // An invalid local preparation must end on every participating rank
    // before any rank starts the spectrum-sample collectives.
    if (context.rank == context.nprocs - 1)
        prior(0, 0) = std::numeric_limits<double>::quiet_NaN();
    const auto invalid =
        gpr::optim::smoothMeasuredCurvature(prior, columns, nullptr, context);
    EXPECT_FALSE(invalid.valid);
}

TEST(DistributedCurvatureSpectrum, PreservesSerialSamplesAndPartitionsWork)
{
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_HAVE_MPI
    gpr::linalg::DistributedState::instance().initialize();
    context = gpr::linalg::MpiContext::world();
#endif
    verifySpectrumSampling(context, 7);
}

#ifdef GPR_HAVE_MPI
TEST(DistributedCurvatureSpectrum, UsesOnlyTheSuppliedProcessGroup)
{
    gpr::linalg::DistributedState::instance().initialize();
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm group = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &group),
              MPI_SUCCESS);
    verifySpectrumSampling(gpr::linalg::MpiContext::fromCommunicator(group),
                           7 + color);
    EXPECT_EQ(MPI_Comm_free(&group), MPI_SUCCESS);
}
#endif

}  // namespace
