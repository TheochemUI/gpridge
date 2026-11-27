// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/auxiliary/InternalCoordinates.h"
#include "gpr/capi/gpr_optim_c.h"
#include "gpr/covariance_functions/KernelOperator.h"
#include "gpr/covariance_functions/SexpatCF.h"
#include "gpr/ml/CurvatureConditioning.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "structures/Structures.h"

// Same member order as gpr_model_s in gpr/capi/gpr_optim_c.cpp. The C entry
// points below are called on a live handle whose regression is this object.
struct gpr_model_s {
    gpr_model_type_t type;
    std::unique_ptr<gpr::GaussianProcessRegression> model;
    gpr::AtomsConfiguration atoms_config;
    gpr::Observation training_data;
    bool initialized = false;
    bool trained = false;
    int n_coords = 0;
    /// Last gpr_hssvd_backend_t stored by init or the setter.
    int hssvd_backend = GPR_HSSVD_BACKEND_DEFAULT;
    /// Serializes the Section 6c derivative calls on this model.
    std::mutex derivative_mutex;
};

namespace {

gpr::AtomsConfiguration makeSystemConfig(bool with_frozen, bool periodic)
{
    gpr::AtomsConfiguration conf;
    const int n_moving = with_frozen ? 3 : 4;
    conf.atoms_mov.type.resize(1, n_moving);
    conf.atoms_mov.positions.resize(1, 3 * n_moving);
    const double coords[12] = {0.0,  0.15, -0.05, 1.35,  -0.20, 0.25,
                               0.55, 1.40, 0.35,  -0.60, 0.75,  1.50};
    for (int i = 0; i < n_moving; ++i) {
        conf.atoms_mov.type(0, i) = (i < 2) ? 0 : 1;
        for (int c = 0; c < 3; ++c)
            conf.atoms_mov.positions(0, 3 * i + c) = coords[3 * i + c];
    }
    if (with_frozen) {
        conf.atoms_froz_active.positions.resize(1, 6);
        conf.atoms_froz_active.positions << 1.75, -1.25, 0.90, -1.85, 0.85,
            -1.10;
        conf.atoms_froz_active.type.resize(1, 2);
        conf.atoms_froz_active.type << 1, 0;
    } else {
        conf.atoms_froz_active.positions.resize(0, 0);
        conf.atoms_froz_active.type.resize(0, 0);
    }
    conf.pairtype.resize(2, 2);
    conf.pairtype << 0, 1, 1, 2;
    conf.n_pt = 3;
    if (periodic) {
        conf.cell[0] = 8.0;
        conf.cell[4] = 8.0;
        conf.cell[8] = 8.0;
    }
    return conf;
}

Eigen::MatrixXd evaluateSexpatJointEgCross(
    const std::shared_ptr<gpr::SexpatCF>& cf, const gpr::Coord& x,
    const gpr::Coord& y)
{
    gpr::Sexpat op(cf);
    return op.jointEnergyGradientCrossCovariance(x, y);
}

template <typename Fn>
auto fd4(const gpr::Coord& base, const Eigen::VectorXd& dir, double h, Fn&& fn)
{
    gpr::Coord p1 = base;
    gpr::Coord m1 = base;
    gpr::Coord p2 = base;
    gpr::Coord m2 = base;
    p1.row(0) += h * dir.transpose();
    m1.row(0) -= h * dir.transpose();
    p2.row(0) += 2.0 * h * dir.transpose();
    m2.row(0) -= 2.0 * h * dir.transpose();
    return ((-fn(p2) + 8.0 * fn(p1) - 8.0 * fn(m1) + fn(m2)) / (12.0 * h))
        .eval();
}

void evaluateSyntheticPES(const gpr::Coord& R, double& E, Eigen::VectorXd& G,
                          Eigen::MatrixXd& H)
{
    const Eigen::Index dof = R.cols();
    const Eigen::Index n_atoms = dof / 3;
    E = 0.0;
    G = Eigen::VectorXd::Zero(dof);
    H = Eigen::MatrixXd::Zero(dof, dof);
    for (Eigen::Index i = 0; i < n_atoms; ++i) {
        for (Eigen::Index j = i + 1; j < n_atoms; ++j) {
            const Eigen::Vector3d d = R.row(0).segment<3>(3 * i).transpose() -
                                      R.row(0).segment<3>(3 * j).transpose();
            const double r2 = d.squaredNorm();
            const double r = std::sqrt(r2);
            const double r0 = 1.6;
            const double dr = r - r0;
            const double k = 2.4;
            E += 0.5 * k * dr * dr;
            const double fp = k * dr;
            const double fpp = k;
            const Eigen::Vector3d g = (fp / r) * d;
            G.segment<3>(3 * i) += g;
            G.segment<3>(3 * j) -= g;
            const Eigen::Matrix3d block =
                (fp / r) * Eigen::Matrix3d::Identity() +
                ((fpp - fp / r) / r2) * (d * d.transpose());
            H.block<3, 3>(3 * i, 3 * i) += block;
            H.block<3, 3>(3 * j, 3 * j) += block;
            H.block<3, 3>(3 * i, 3 * j) -= block;
            H.block<3, 3>(3 * j, 3 * i) -= block;
        }
    }
    for (Eigen::Index d = 0; d < dof; ++d) {
        const double x = R(0, d);
        E += 0.15 * x * x + 0.04 * x * x * x;
        G(d) += 0.30 * x + 0.12 * x * x;
        H(d, d) += 0.30 + 0.24 * x;
    }
}

void setupFittedGP(gpr::GaussianProcessRegression& gp,
                   const gpr::AtomsConfiguration& conf,
                   const gpr::Observation& train, bool use_hssvd)
{
    gpr::InputParameters p;
    p.sigma2.value = 1e-4;
    p.jitter_sigma2.value = 1e-8;
    p.magnSigma2.value = 1.7;
    p.max_iter.value = 0;
    p.report_level.value = 0;
    p.optimization_alg.value = "SCG_opt";
    gp.initialize(p, conf);
    gp.setHssvdBackend(use_hssvd);
    gp.setHyperparameters(train, conf);
    gp.optimize(train);
}

gpr::Observation makeSyntheticTraining(const gpr::AtomsConfiguration& conf,
                                       int n_train)
{
    const int dof = static_cast<int>(conf.atoms_mov.positions.cols());
    gpr::Observation train;
    train.R.resize(n_train, dof);
    train.E.resize(1, n_train);
    train.G.resize(n_train, dof);
    const gpr::Coord R0 = conf.atoms_mov.positions;
    for (int i = 0; i < n_train; ++i) {
        gpr::Coord Ri = R0;
        for (int d = 0; d < dof; ++d)
            Ri(0, d) += 0.12 * i * std::cos(0.7 * d + 0.5 * i);
        double E = 0.0;
        Eigen::VectorXd G;
        Eigen::MatrixXd H;
        evaluateSyntheticPES(Ri, E, G, H);
        train.R.row(i) = Ri.row(0);
        train.E(0, i) = E;
        train.G.row(i) = G.transpose();
    }
    return train;
}

gpr::Coord curvatureQuery(const gpr::AtomsConfiguration& conf)
{
    gpr::Coord Rq = conf.atoms_mov.positions;
    for (Eigen::Index d = 0; d < Rq.cols(); ++d)
        Rq(0, d) += 0.09 * std::sin(0.9 * static_cast<double>(d) - 0.4);
    return Rq;
}

Eigen::VectorXd curvatureDirection(Eigen::Index dof)
{
    Eigen::VectorXd v(dof);
    for (Eigen::Index d = 0; d < dof; ++d)
        v(d) = std::cos(1.4 * static_cast<double>(d) + 0.2);
    return v.normalized();
}

// Directional curvature of the predicted potential, from a fourth-order
// stencil on the predicted gradient.
double fdPotentialCurvature(gpr::GaussianProcessRegression& gp,
                            const gpr::Coord& R, const Eigen::VectorXd& v)
{
    const double h = 1e-4;
    gpr::Observation stencil;
    stencil.R.resize(4, R.cols());
    constexpr double shifts[] = {-2.0, -1.0, 1.0, 2.0};
    for (int s = 0; s < 4; ++s)
        stencil.R.row(s) = R.row(0) + shifts[s] * h * v.transpose();
    gp.calculatePotentialDispatched(stencil);
    const Eigen::VectorXd dg = (8.0 * (stencil.G.row(2) - stencil.G.row(1)) -
                                (stencil.G.row(3) - stencil.G.row(0)))
                                   .transpose() /
                               (12.0 * h);
    return v.dot(dg);
}

// Every public mean-Hessian path at R along v, against the stencil
// curvature of the predicted potential.
void expectHessianPathsMatchPotential(gpr::GaussianProcessRegression& gp,
                                      const gpr::Coord& R,
                                      const Eigen::VectorXd& v)
{
    const Eigen::Index dof = R.cols();
    const double fd = fdPotentialCurvature(gp, R, v);
    const double tol = 1e-6 * std::max(1.0, std::abs(fd));

    Eigen::VectorXd hv;
    auto action = gp.prepareMeanHessian(R);
    ASSERT_TRUE(static_cast<bool>(action));
    ASSERT_TRUE(action(v, hv));
    EXPECT_NEAR(v.dot(hv), fd, tol) << "prepareMeanHessian";

    Eigen::MatrixXd V(dof, 2);
    V.col(0) = v;
    V.col(1) = curvatureDirection(dof).reverse();
    Eigen::MatrixXd HV;
    auto block = gp.prepareMeanHessianBlock(R);
    ASSERT_TRUE(static_cast<bool>(block));
    ASSERT_TRUE(block(V, HV));
    EXPECT_NEAR(v.dot(HV.col(0)), fd, tol) << "prepareMeanHessianBlock";

    Eigen::MatrixXd H;
    ASSERT_TRUE(gp.predictMeanHessian(R, H));
    EXPECT_NEAR(v.dot(H * v), fd, tol) << "predictMeanHessian";
    EXPECT_LT((H * V - HV).norm(), 1e-8 * std::max(1.0, HV.norm()));

    Eigen::VectorXd hv_dispatched;
    ASSERT_TRUE(gp.calculateMeanHessianVectorDispatched(R, v, hv_dispatched));
    EXPECT_NEAR(v.dot(hv_dispatched), fd, tol)
        << "calculateMeanHessianVectorDispatched";

    // The prepared HS-SVD operator differentiates the unconditioned mean, so
    // it must refuse a conditioned model rather than drop the update.
    gpr::GaussianProcessRegression::PreparedHssvdHessianVector prepared;
    const bool have_hssvd = gp.prepareMeanHessianVectorHssvd(R, prepared);
    if (gp.hasCurvatureObservations()) {
        EXPECT_FALSE(have_hssvd) << "prepareMeanHessianVectorHssvd";
    }
    if (have_hssvd) {
        Eigen::VectorXd hv_hssvd;
        ASSERT_TRUE(gp.applyMeanHessianVectorHssvd(prepared, v, hv_hssvd));
        EXPECT_NEAR(v.dot(hv_hssvd), fd, tol) << "applyMeanHessianVectorHssvd";
        Eigen::MatrixXd HV_hssvd;
        ASSERT_TRUE(gp.applyMeanHessianBlockHssvd(prepared, V, HV_hssvd));
        EXPECT_LT((HV_hssvd - HV).norm(), 1e-8 * std::max(1.0, HV.norm()))
            << "applyMeanHessianBlockHssvd";
    }
}

// Every curvature-conditioning entry point refuses a model it cannot
// condition exactly.
void expectCurvatureEntryPointsRefuse(gpr::GaussianProcessRegression& gp,
                                      const gpr::Coord& R,
                                      const Eigen::VectorXd& v, double observed)
{
    EXPECT_FALSE(gp.conditionOnCurvatureObservations(
        {gpr::CurvatureObservation::fromDirectionalCurvature(R, v, observed,
                                                             1e-10)}));
    EXPECT_FALSE(gp.hasCurvatureObservations());
    EXPECT_TRUE(std::isnan(gp.calculateDirectionalCurvatureVariance(R, v)));
    Eigen::MatrixXd covariance;
    EXPECT_FALSE(gp.calculateHvpPosteriorCovariance(R, v, covariance));
    gpr::Coord candidates = R;
    candidates.row(0) += 0.05 * v.transpose();
    std::vector<gpr::CurvatureAcquisitionScore> scores;
    EXPECT_FALSE(gp.scoreCurvatureLookaheadCandidates(
        R, v, gpr::CurvatureObservationKind::ScalarCurvature, candidates, 1e-6,
        scores));
}

void expectCurvatureEntryPointsAccept(gpr::GaussianProcessRegression& gp,
                                      const gpr::Coord& R,
                                      const Eigen::VectorXd& v)
{
    EXPECT_TRUE(std::isfinite(gp.calculateDirectionalCurvatureVariance(R, v)));
    Eigen::MatrixXd covariance;
    EXPECT_TRUE(gp.calculateHvpPosteriorCovariance(R, v, covariance));
    gpr::Coord candidates = R;
    candidates.row(0) += 0.05 * v.transpose();
    std::vector<gpr::CurvatureAcquisitionScore> scores;
    EXPECT_TRUE(gp.scoreCurvatureLookaheadCandidates(
        R, v, gpr::CurvatureObservationKind::ScalarCurvature, candidates, 1e-6,
        scores));
}

class ExposedGaussianProcess : public gpr::GaussianProcessRegression {
public:
    using gpr::GaussianProcessRegression::decomposeCovarianceMatrix;
};

}  // namespace

TEST(CurvatureConditioningTest, AllSevenHermiteBlocksMatchFourthOrderFD)
{
    const std::vector<std::pair<bool, bool>> modes = {
        {false, false},  // isolated 4 atoms
        {true, false},   // 3 moving + 1 frozen
        {false, true},   // periodic MIC
    };
    for (const auto& [with_frozen, periodic]: modes) {
        const auto conf = makeSystemConfig(with_frozen, periodic);
        const int dof = static_cast<int>(conf.atoms_mov.positions.cols());
        auto cf = std::make_shared<gpr::SexpatCF>();
        cf->setConfInfo(conf);
        cf->setMagnSigma2(1.9);
        cf->getLengthScaleRef().resize(1, conf.n_pt);
        for (gpr::Index_t i = 0; i < conf.n_pt; ++i)
            cf->getLengthScaleRef()(0, i) = 0.75 + 0.3 * static_cast<double>(i);

        gpr::Coord x = conf.atoms_mov.positions;
        gpr::Coord y = x;
        for (int i = 0; i < dof; ++i)
            y(0, i) += 0.14 * std::sin(1.3 * i + 0.4);

        Eigen::VectorXd vx(dof), vy(dof);
        for (int i = 0; i < dof; ++i) {
            vx(i) = std::cos(0.9 * i + 0.2);
            vy(i) = std::sin(1.1 * i - 0.3);
        }
        vx.normalize();
        vy.normalize();

        const double sf2 = cf->getMagnSigma2();
        const auto jx = gpr::evaluateSexpatDescriptorJet(x, &vx, *cf);
        const auto jy = gpr::evaluateSexpatDescriptorJet(y, &vy, *cf);

        const double h = 1e-3;
        // 1) K(E_x, H_y) and K(G_x, H_y) = D_w^y [K(E_x, G_y); K(G_x, G_y)]
        const Eigen::MatrixXd K_eg_H_fd =
            fd4(y, vy, h, [&](const gpr::Coord& yp) {
                return evaluateSexpatJointEgCross(cf, x, yp)
                    .rightCols(dof)
                    .eval();
            });
        const Eigen::RowVectorXd K_E_H_an = gpr::covEnergyHvp(jx, jy, sf2);
        const Eigen::MatrixXd K_G_H_an = gpr::covGradientHvp(jx, jy, sf2);
        EXPECT_LT((K_E_H_an - K_eg_H_fd.row(0)).cwiseAbs().maxCoeff(), 1e-8);
        EXPECT_LT((K_G_H_an - K_eg_H_fd.bottomRows(dof)).cwiseAbs().maxCoeff(),
                  1e-8);

        // 2) K(E_x, C_y) = K(E_x, H_y) * vy and K(G_x, C_y) = K(G_x, H_y) * vy
        const double K_E_C_an = gpr::covEnergyCurvature(jx, jy, sf2);
        const Eigen::VectorXd K_G_C_an = gpr::covGradientCurvature(jx, jy, sf2);
        EXPECT_NEAR(K_E_C_an, K_E_H_an.dot(vy), 1e-13);
        EXPECT_LT((K_G_C_an - K_G_H_an * vy).cwiseAbs().maxCoeff(), 1e-13);

        // 3) K(H_x, H_y) = D_v^x K(G_x, H_y)
        const Eigen::MatrixXd K_H_H_fd =
            fd4(x, vx, h, [&](const gpr::Coord& xp) {
                const auto jxp =
                    gpr::evaluateSexpatDescriptorJet(xp, nullptr, *cf);
                return gpr::covGradientHvp(jxp, jy, sf2);
            });
        const Eigen::MatrixXd K_H_H_an = gpr::covHvpHvp(jx, jy, sf2);
        EXPECT_LT((K_H_H_an - K_H_H_fd).cwiseAbs().maxCoeff(), 1e-7);

        // 4) Symmetry K(H_x, H_y) == K(H_y, H_x)^T
        const Eigen::MatrixXd K_Hy_Hx_an = gpr::covHvpHvp(jy, jx, sf2);
        EXPECT_LT((K_H_H_an - K_Hy_Hx_an.transpose()).cwiseAbs().maxCoeff(),
                  1e-12);

        // 5) K(C_x, H_y) == vx^T K(H_x, H_y) and K(C_x, C_y) == vx^T K(H_x,
        // H_y) vy
        const Eigen::RowVectorXd K_C_H_an = gpr::covCurvatureHvp(jx, jy, sf2);
        const double K_C_C_an = gpr::covCurvatureCurvature(jx, jy, sf2);
        EXPECT_LT((K_C_H_an - vx.transpose() * K_H_H_an).cwiseAbs().maxCoeff(),
                  1e-12);
        EXPECT_NEAR(K_C_C_an, vx.dot(K_H_H_an * vy), 1e-12);

        // 6) Self-covariance K(H_x, H_x) is symmetric positive semi-definite.
        const Eigen::MatrixXd K_Hx_Hx = gpr::covHvpHvp(jx, jx, sf2);
        EXPECT_LT((K_Hx_Hx - K_Hx_Hx.transpose()).cwiseAbs().maxCoeff(), 1e-13);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(K_Hx_Hx);
        EXPECT_GE(eig.eigenvalues().minCoeff(), -1e-11);
    }
}

TEST(CurvatureConditioningTest,
     SchurComplementMatchesBruteForceJointGramSolveCholeskyAndHssvd)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/false,
                                       /*periodic=*/false);
    const int dof = static_cast<int>(conf.atoms_mov.positions.cols());
    const int n_train = 3;

    gpr::Observation train;
    train.R.resize(n_train, dof);
    train.E.resize(1, n_train);
    train.G.resize(n_train, dof);
    const gpr::Coord R0 = conf.atoms_mov.positions;
    for (int i = 0; i < n_train; ++i) {
        gpr::Coord Ri = R0;
        for (int d = 0; d < dof; ++d)
            Ri(0, d) += 0.12 * i * std::cos(0.7 * d + 0.5 * i);
        double E = 0.0;
        Eigen::VectorXd G;
        Eigen::MatrixXd H;
        evaluateSyntheticPES(Ri, E, G, H);
        train.R.row(i) = Ri.row(0);
        train.E(0, i) = E;
        train.G.row(i) = G.transpose();
    }

    gpr::Coord Rc1 = R0;
    gpr::Coord Rc2 = R0;
    for (int d = 0; d < dof; ++d) {
        Rc1(0, d) += 0.06 * std::sin(0.8 * d + 0.1);
        Rc2(0, d) -= 0.07 * std::cos(0.5 * d - 0.2);
    }
    Eigen::VectorXd v1(dof), v2(dof);
    for (int d = 0; d < dof; ++d) {
        v1(d) = std::sin(1.2 * d + 0.3);
        v2(d) = std::cos(0.6 * d - 0.7);
    }
    v1.normalize();
    v2.normalize();

    double E1 = 0.0, E2 = 0.0;
    Eigen::VectorXd G1, G2;
    Eigen::MatrixXd H1, H2;
    evaluateSyntheticPES(Rc1, E1, G1, H1);
    evaluateSyntheticPES(Rc2, E2, G2, H2);

    const std::vector<gpr::CurvatureObservation> curv_obs = {
        gpr::CurvatureObservation::fromHvp(Rc1, v1, H1 * v1, 2e-3),
        gpr::CurvatureObservation::fromDirectionalCurvature(
            Rc2, v2, v2.dot(H2 * v2), 5e-3),
    };

    gpr::Coord Rq = R0;
    for (int d = 0; d < dof; ++d)
        Rq(0, d) += 0.09 * std::sin(0.9 * d - 0.4);
    Eigen::VectorXd uq(dof);
    for (int d = 0; d < dof; ++d)
        uq(d) = std::cos(1.4 * d + 0.2);
    uq.normalize();

    for (bool use_hssvd: {false, true}) {
        gpr::GaussianProcessRegression gp;
        setupFittedGP(gp, conf, train, use_hssvd);
        gp.setVarianceConvention(
            gpr::GaussianProcessRegression::VarianceConvention::Latent);

        gpr::Observation base_pred;
        base_pred.R = Rq;
        gp.calculatePotentialDispatched(base_pred);
        gpr::Observation base_var;
        base_var.R = Rq;
        gp.calculateVarianceDispatched(base_var);

        ASSERT_TRUE(gp.conditionOnCurvatureObservations(curv_obs));
        EXPECT_TRUE(gp.hasCurvatureObservations());
        EXPECT_GT(gp.curvatureConditioningConditionNumber(), 0.0);

        gpr::Observation cond_pred;
        cond_pred.R = Rq;
        gp.calculatePotentialDispatched(cond_pred);
        gpr::Observation cond_var;
        cond_var.R = Rq;
        gp.calculateVarianceDispatched(cond_var);

        Eigen::VectorXd cond_hvp_prepared, cond_hvp_dispatched;
        auto h_action = gp.prepareMeanHessian(Rq);
        ASSERT_TRUE(static_cast<bool>(h_action));
        ASSERT_TRUE(h_action(uq, cond_hvp_prepared));
        ASSERT_TRUE(gp.calculateMeanHessianVectorDispatched(
            Rq, uq, cond_hvp_dispatched));
        Eigen::MatrixXd cond_H;
        ASSERT_TRUE(gp.predictMeanHessian(Rq, cond_H));
        EXPECT_LT((cond_hvp_prepared - cond_hvp_dispatched).norm(), 1e-10);
        EXPECT_LT((cond_H * uq - cond_hvp_prepared).norm(), 1e-10);

        if (!use_hssvd) {
            aux::AuxiliaryFunctionality aux_fn;
            gpr::EigenMatrix R_rep, Rq_rep;
            Eigen::VectorXd R_ind, Rq_ind;
            aux_fn.assembleMatrixOfRepetitiveCoordinates(train.R, R_rep, R_ind);
            aux_fn.assembleMatrixOfRepetitiveCoordinates(Rq, Rq_rep, Rq_ind);
            gpr::EigenMatrix C_eg, K_eg_q, K_q_q;
            gp.evaluateTrainingCovarianceMatrix(R_rep, R_ind, C_eg, true);
            gp.evaluateCovarianceMatrix(R_rep, Rq_rep, R_ind, Rq_ind, K_eg_q,
                                        true);
            gp.evaluateCovarianceMatrix(Rq_rep, Rq_rep, Rq_ind, Rq_ind, K_q_q,
                                        true);

            const auto& cf = gp.getSexpAtCovarianceFunction();
            const double sf2 = cf.getMagnSigma2();

            std::vector<gpr::DescriptorJet> train_jets, obs_jets;
            std::vector<gpr::CurvatureObservationKind> obs_kinds;
            for (int i = 0; i < n_train; ++i)
                train_jets.push_back(gpr::evaluateSexpatDescriptorJet(
                    train.R.row(i), nullptr, cf));
            for (const auto& o: curv_obs) {
                obs_jets.push_back(
                    gpr::evaluateSexpatDescriptorJet(o.R, &o.direction, cf));
                obs_kinds.push_back(o.kind);
            }
            const auto q_jet_eg =
                gpr::evaluateSexpatDescriptorJet(Rq, nullptr, cf);
            const auto q_jet_hvp =
                gpr::evaluateSexpatDescriptorJet(Rq, &uq, cf);

            const Eigen::MatrixXd K_eg_c =
                gpr::assembleEgCurvatureCrossCovariance(train_jets, obs_jets,
                                                        obs_kinds, sf2);
            const Eigen::MatrixXd K_c_c = gpr::assembleCurvatureCovariance(
                obs_jets, obs_kinds, obs_jets, obs_kinds, sf2);
            const Eigen::MatrixXd K_q_c =
                gpr::assembleEgCurvatureCrossCovariance({q_jet_eg}, obs_jets,
                                                        obs_kinds, sf2);

            const Eigen::Index m_eg = C_eg.rows();
            const Eigen::Index m_c = K_c_c.rows();
            const double y_scale = gp.outputScale();
            const double y_mean = gp.outputMean();

            Eigen::MatrixXd C_joint(m_eg + m_c, m_eg + m_c);
            C_joint.topLeftCorner(m_eg, m_eg) = C_eg;
            C_joint.topRightCorner(m_eg, m_c) = K_eg_c;
            C_joint.bottomLeftCorner(m_c, m_eg) = K_eg_c.transpose();
            C_joint.bottomRightCorner(m_c, m_c) = K_c_c;
            Eigen::Index off = 0;
            for (const auto& o: curv_obs) {
                const double sn = o.noise_variance / (y_scale * y_scale);
                for (Eigen::Index c = 0; c < o.channelCount(); ++c)
                    C_joint(m_eg + off + c, m_eg + off + c) += sn;
                off += o.channelCount();
            }

            Eigen::VectorXd y_joint(m_eg + m_c);
            for (int i = 0; i < n_train; ++i)
                y_joint(i) = (train.E(0, i) - y_mean) / y_scale;
            for (int d = 0; d < dof; ++d)
                for (int i = 0; i < n_train; ++i)
                    y_joint((d + 1) * n_train + i) = train.G(i, d) / y_scale;
            off = 0;
            for (const auto& o: curv_obs) {
                y_joint.segment(m_eg + off, o.channelCount()) =
                    o.value / y_scale;
                off += o.channelCount();
            }

            Eigen::LLT<Eigen::MatrixXd> llt(C_joint);
            ASSERT_EQ(llt.info(), Eigen::Success);
            const Eigen::VectorXd alpha_joint = llt.solve(y_joint);

            Eigen::MatrixXd K_joint_q(m_eg + m_c, dof + 1);
            K_joint_q.topRows(m_eg) = K_eg_q;
            K_joint_q.bottomRows(m_c) = K_q_c.transpose();

            const Eigen::VectorXd mean_q_norm =
                K_joint_q.transpose() * alpha_joint;
            const double expected_E = y_scale * mean_q_norm(0) + y_mean;
            const Eigen::VectorXd expected_G = y_scale * mean_q_norm.tail(dof);
            EXPECT_NEAR(cond_pred.E(0, 0), expected_E, 1e-10);
            EXPECT_LT((cond_pred.G.row(0).transpose() - expected_G).norm(),
                      1e-10);

            const Eigen::MatrixXd V = llt.matrixL().solve(K_joint_q);
            const Eigen::VectorXd var_q =
                (y_scale * y_scale * gp.reportedVarianceCalibrationFactor()) *
                (K_q_q.diagonal() - V.colwise().squaredNorm().transpose());
            EXPECT_NEAR(cond_var.E(0, 0), var_q(0), 1e-8);
            EXPECT_LT((cond_var.G.row(0).transpose() - var_q.tail(dof)).norm(),
                      1e-8);

            const Eigen::MatrixXd K_eg_hq =
                gpr::assembleEgCurvatureCrossCovariance(
                    train_jets, {q_jet_hvp},
                    {gpr::CurvatureObservationKind::HvpVector}, sf2);
            const Eigen::MatrixXd K_hq_obs = gpr::assembleCurvatureCovariance(
                {q_jet_hvp}, {gpr::CurvatureObservationKind::HvpVector},
                obs_jets, obs_kinds, sf2);
            const Eigen::VectorXd expected_hvp =
                y_scale * (K_eg_hq.transpose() * alpha_joint.head(m_eg) +
                           K_hq_obs * alpha_joint.tail(m_c));
            EXPECT_LT((cond_hvp_prepared - expected_hvp).norm(), 1e-10);
        }

        // Conditioning must never increase posterior variance.
        EXPECT_LE(cond_var.E(0, 0), base_var.E(0, 0) + 1e-12);
        for (int d = 0; d < dof; ++d)
            EXPECT_LE(cond_var.G(0, d), base_var.G(0, d) + 1e-12);

        // Clearing restores base predictions and variances identically.
        gp.clearCurvatureObservations();
        EXPECT_FALSE(gp.hasCurvatureObservations());
        gpr::Observation restored_pred, restored_var;
        restored_pred.R = Rq;
        restored_var.R = Rq;
        gp.calculatePotentialDispatched(restored_pred);
        gp.calculateVarianceDispatched(restored_var);
        EXPECT_NEAR(restored_pred.E(0, 0), base_pred.E(0, 0), 1e-13);
        EXPECT_LT((restored_pred.G - base_pred.G).norm(), 1e-13);
        EXPECT_NEAR(restored_var.E(0, 0), base_var.E(0, 0), 1e-13);
        EXPECT_LT((restored_var.G - base_var.G).norm(), 1e-13);

        // Re-conditioning then refitting auto-invalidates via factor_epoch_.
        ASSERT_TRUE(gp.conditionOnCurvatureObservations(curv_obs));
        EXPECT_TRUE(gp.hasCurvatureObservations());
        gp.optimize(train);
        EXPECT_FALSE(gp.hasCurvatureObservations());
    }
}

TEST(
    CurvatureConditioningTest,
    DimerRotationHvpInterpolatesCurvatureWithBetterConditioningThanNearDuplicate)
{
    // Moving atoms coupled to a frozen substrate so all 3*N_mov Cartesian
    // modes are active (no rigid-body zero modes in the pair descriptor).
    const auto conf = makeSystemConfig(/*with_frozen=*/true,
                                       /*periodic=*/false);
    const int dof = static_cast<int>(conf.atoms_mov.positions.cols());
    const gpr::Coord R0 = conf.atoms_mov.positions;

    gpr::Observation train;
    train.R.resize(2, dof);
    train.E.resize(1, 2);
    train.G.resize(2, dof);
    for (int i = 0; i < 2; ++i) {
        gpr::Coord Ri = R0;
        if (i == 1) {
            for (int d = 0; d < dof; ++d)
                Ri(0, d) += 0.25 * std::sin(0.6 * d + 0.3);
        }
        double E = 0.0;
        Eigen::VectorXd G;
        Eigen::MatrixXd H;
        evaluateSyntheticPES(Ri, E, G, H);
        train.R.row(i) = Ri.row(0);
        train.E(0, i) = E;
        train.G.row(i) = G.transpose();
    }

    Eigen::VectorXd n_hat(dof);
    for (int d = 0; d < dof; ++d)
        n_hat(d) = std::cos(0.9 * d + 0.1);
    n_hat.normalize();
    const double delta = 1e-3;
    gpr::Coord R_plus = R0;
    gpr::Coord R_minus = R0;
    R_plus.row(0) += delta * n_hat.transpose();
    R_minus.row(0) -= delta * n_hat.transpose();

    double Ep = 0.0, Em = 0.0, E0 = 0.0;
    Eigen::VectorXd Gp, Gm, G0;
    Eigen::MatrixXd Hp, Hm, H0;
    evaluateSyntheticPES(R0, E0, G0, H0);
    evaluateSyntheticPES(R_plus, Ep, Gp, Hp);
    evaluateSyntheticPES(R_minus, Em, Gm, Hm);

    const auto dimer_obs = gpr::CurvatureObservation::fromDimerRotationHvp(
        R0, n_hat, Gm, Gp, 2.0 * delta, 1e-10);

    gpr::GaussianProcessRegression gp_hvp;
    setupFittedGP(gp_hvp, conf, train, /*use_hssvd=*/false);
    ASSERT_TRUE(gp_hvp.conditionOnCurvatureObservations({dimer_obs}));

    Eigen::VectorXd predicted_hvp;
    auto h_action = gp_hvp.prepareMeanHessian(R0);
    ASSERT_TRUE(static_cast<bool>(h_action));
    ASSERT_TRUE(h_action(n_hat, predicted_hvp));
    EXPECT_LT((predicted_hvp - dimer_obs.value).norm(), 1e-6);
    EXPECT_NEAR(n_hat.dot(predicted_hvp), n_hat.dot(H0 * n_hat), 1e-4);

    // Compare conditioning against appending the near-duplicate endpoint R_plus
    // directly into the [E; G] covariance matrix.
    gpr::Observation train_dup;
    train_dup.R.resize(3, dof);
    train_dup.E.resize(1, 3);
    train_dup.G.resize(3, dof);
    train_dup.R.topRows(2) = train.R;
    train_dup.E.leftCols(2) = train.E;
    train_dup.G.topRows(2) = train.G;
    train_dup.R.row(2) = R_plus.row(0);
    train_dup.E(0, 2) = Ep;
    train_dup.G.row(2) = Gp.transpose();

    auto cf =
        std::make_shared<gpr::SexpatCF>(gp_hvp.getSexpAtCovarianceFunction());
    const Eigen::MatrixXd K_dup_raw =
        evaluateSexpatJointEgCross(cf, train_dup.R, train_dup.R);
    Eigen::MatrixXd K_dup = 0.5 * (K_dup_raw + K_dup_raw.transpose());
    K_dup.diagonal().array() += 1e-10;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig_dup(
        K_dup, Eigen::EigenvaluesOnly);
    const double cond_dup =
        eig_dup.eigenvalues()(eig_dup.eigenvalues().size() - 1) /
        std::max(eig_dup.eigenvalues()(0), 1e-30);
    const double cond_schur = gp_hvp.curvatureConditioningConditionNumber();
    EXPECT_LT(cond_schur * 100.0, cond_dup);
}

TEST(CurvatureConditioningTest,
     ConditionedHessianPathsAgreeAndPreparedHssvdRefuses)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/false,
                                       /*periodic=*/false);
    const auto train = makeSyntheticTraining(conf, 3);
    const gpr::Coord Rq = curvatureQuery(conf);
    const Eigen::VectorXd v = curvatureDirection(Rq.cols());
    constexpr double observed = -25.0;
    const std::vector<gpr::CurvatureObservation> obs = {
        gpr::CurvatureObservation::fromDirectionalCurvature(Rq, v, observed,
                                                            1e-10)};

    for (bool use_hssvd: {false, true}) {
        SCOPED_TRACE(use_hssvd ? "hssvd" : "cholesky");
        gpr::GaussianProcessRegression gp;
        setupFittedGP(gp, conf, train, use_hssvd);
        ASSERT_TRUE(gp.conditionOnCurvatureObservations(obs));

        const double fd = fdPotentialCurvature(gp, Rq, v);
        EXPECT_NEAR(fd, observed, 1e-4 * std::abs(observed));
        expectHessianPathsMatchPotential(gp, Rq, v);

        // Away from the observation the operator still follows the
        // conditioned potential.
        gpr::Coord Rf = Rq;
        Rf(0, 1) += 0.05;
        Rf(0, 7) -= 0.04;
        expectHessianPathsMatchPotential(gp, Rf, v);
    }
}

TEST(CurvatureConditioningTest, EveryUncertaintyModeAgreesOrRejectsConditioning)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/false,
                                       /*periodic=*/false);
    const auto train = makeSyntheticTraining(conf, 3);
    const gpr::Coord Rq = curvatureQuery(conf);
    const Eigen::VectorXd v = curvatureDirection(Rq.cols());
    const std::vector<gpr::CurvatureObservation> obs = {
        gpr::CurvatureObservation::fromDirectionalCurvature(Rq, v, -25.0,
                                                            1e-10)};

    for (const auto mode:
         {gpr::UncertaintyMode::LAPLACE, gpr::UncertaintyMode::LAPLACE_SLICE,
          gpr::UncertaintyMode::EB, gpr::UncertaintyMode::SVGD,
          gpr::UncertaintyMode::BMA}) {
        SCOPED_TRACE(static_cast<int>(mode));
        gpr::GaussianProcessRegression gp;
        setupFittedGP(gp, conf, train, /*use_hssvd=*/false);
        expectCurvatureEntryPointsAccept(gp, Rq, v);
        gp.setUncertaintyMode(mode);
        expectCurvatureEntryPointsRefuse(gp, Rq, v, -25.0);
        gp.setUncertaintyMode(gpr::UncertaintyMode::MAP);
        EXPECT_TRUE(gp.conditionOnCurvatureObservations(obs));
        gp.setUncertaintyMode(mode);
        EXPECT_FALSE(gp.hasCurvatureObservations());
    }

    // Random features, layered beside the MAP posterior or carrying the
    // LAPLACE_SLICE mean, are refused, and every path differentiates the
    // one mean the potential uses.
    {
        gpr::GaussianProcessRegression gp;
        setupFittedGP(gp, conf, train, /*use_hssvd=*/false);
        gp.buildRFFModel(train, 64);
        expectCurvatureEntryPointsRefuse(gp, Rq, v, -25.0);
        expectHessianPathsMatchPotential(gp, Rq, v);
    }
    {
        gpr::GaussianProcessRegression gp;
        setupFittedGP(gp, conf, train, /*use_hssvd=*/false);
        gp.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE_SLICE);
        gp.buildRFFModel(train, 64);
        expectCurvatureEntryPointsRefuse(gp, Rq, v, -25.0);
        expectHessianPathsMatchPotential(gp, Rq, v);
    }

    // A conditioned MAP model switched to layered random features drops
    // the conditioning on every path, the potential included.
    {
        gpr::GaussianProcessRegression gp;
        setupFittedGP(gp, conf, train, /*use_hssvd=*/false);
        ASSERT_TRUE(gp.conditionOnCurvatureObservations(obs));
        gp.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE_SLICE);
        gp.buildRFFModel(train, 64);
        EXPECT_FALSE(gp.hasCurvatureObservations());
        expectHessianPathsMatchPotential(gp, Rq, v);
    }
}

TEST(CurvatureConditioningTest, AnyPosteriorChangeDropsCurvatureConditioning)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/false,
                                       /*periodic=*/false);
    const auto train = makeSyntheticTraining(conf, 3);
    const gpr::Coord Rq = curvatureQuery(conf);
    const Eigen::VectorXd v = curvatureDirection(Rq.cols());
    const std::vector<gpr::CurvatureObservation> obs = {
        gpr::CurvatureObservation::fromDirectionalCurvature(Rq, v, -25.0,
                                                            1e-10)};

    // A mutation that leaves no usable factor is followed by a refit of
    // both models before their predictions are compared. prepare runs on
    // both models, and refits them, before the conditioning.
    struct Mutation {
        const char* name;
        bool use_hssvd;
        bool refit;
        std::function<void(ExposedGaussianProcess&)> apply;
        std::function<void(ExposedGaussianProcess&)> prepare = {};
    };
    // Setting the chart switches the kernel to its exact execution config;
    // clearing it on the covariance leaves that config in place on a model
    // that can be conditioned again.
    auto enterExactKernelConfig = [&](ExposedGaussianProcess& gp) {
        auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
            4, std::vector<char>{},
            std::vector<gpr::geometry::PrimitiveInternal>{
                gpr::geometry::PrimitiveInternal::bond(0, 1)});
        auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
            internals, conf.atoms_mov.positions.row(0).transpose());
        ASSERT_TRUE(chart->valid());
        gp.setInternalCoordinateChart(chart, 0.7);
        gp.getSexpAtCovarianceFunction().clearManifoldChart();
    };
    const std::vector<Mutation> mutations = {
        {"setLikelihoodNoiseVariance", false, true,
         [&](ExposedGaussianProcess& gp) {
             ASSERT_EQ(gp.setLikelihoodNoiseVariance(3e-4),
                       gpr::GaussianProcessRegression::
                           LikelihoodNoiseVarianceUpdate::Updated);
         }},
        {"setParameters", false, false,
         [&](ExposedGaussianProcess& gp) {
             Eigen::VectorXd w = gp.packInlaHyperparameters();
             w.array() += 0.05;
             gp.setParameters(w);
         }},
        {"restoreOutputTransform", false, true,
         [&](ExposedGaussianProcess& gp) {
             gp.restoreOutputTransform(gp.outputMean() + 0.3,
                                       1.2 * gp.outputScale(), false);
         }},
        {"setHyperparameters", false, true,
         [&](ExposedGaussianProcess& gp) {
             gp.setHyperparameters(train, conf);
         }},
        {"buildRFFModel", false, false,
         [&](ExposedGaussianProcess& gp) { gp.buildRFFModel(train, 32); }},
        {"decomposeCovarianceMatrix", false, false,
         [&](ExposedGaussianProcess& gp) {
             ASSERT_TRUE(gp.decomposeCovarianceMatrix(gp.getRMatrix(),
                                                      gp.getRIndices()));
         }},
        {"setUncertaintyMode", false, false,
         [&](ExposedGaussianProcess& gp) {
             gp.setUncertaintyMode(gpr::UncertaintyMode::EB);
             gp.setUncertaintyMode(gpr::UncertaintyMode::MAP);
         }},
        {"setHssvdBackend", true, false,
         [&](ExposedGaussianProcess& gp) {
             gp.setHssvdBackend(false);
             gp.setHssvdBackend(true);
         }},
        {"setHssvdLocalActiveSetSize", true, false,
         [&](ExposedGaussianProcess& gp) {
             gp.setHssvdLocalActiveSetSize(2);
             gp.setHssvdLocalActiveSetSize(0);
         }},
        {"setJitterSigma2", false, true,
         [&](ExposedGaussianProcess& gp) { gp.setJitterSigma2(1e-6); }},
        {"setParameters(GPRSetup)", false, true,
         [&](ExposedGaussianProcess& gp) {
             gpr::GPRSetup setup;
             setup.sigma2 = 2e-4;
             setup.jitter_sigma2 = 1e-8;
             gp.setParameters(setup);
         }},
        {"configureExactCompositeKernel", true, true, enterExactKernelConfig},
        {"restoreBaseKernelExecutionConfig", true, true,
         [&](ExposedGaussianProcess& gp) { gp.clearGeodesicHeatPrior(); },
         enterExactKernelConfig},
    };

    for (const auto& mutation: mutations) {
        SCOPED_TRACE(mutation.name);
        ExposedGaussianProcess conditioned;
        ExposedGaussianProcess twin;
        setupFittedGP(conditioned, conf, train, mutation.use_hssvd);
        setupFittedGP(twin, conf, train, mutation.use_hssvd);
        if (mutation.prepare) {
            mutation.prepare(conditioned);
            mutation.prepare(twin);
            conditioned.updateModelWithFullData(train);
            twin.updateModelWithFullData(train);
        }
        ASSERT_TRUE(conditioned.conditionOnCurvatureObservations(obs));
        ASSERT_TRUE(conditioned.hasCurvatureObservations());
        mutation.apply(conditioned);
        mutation.apply(twin);
        EXPECT_FALSE(conditioned.hasCurvatureObservations());
        if (mutation.refit) {
            conditioned.updateModelWithFullData(train);
            twin.updateModelWithFullData(train);
        }

        gpr::Observation a, b;
        a.R = Rq;
        b.R = Rq;
        conditioned.calculatePotentialDispatched(a);
        twin.calculatePotentialDispatched(b);
        EXPECT_NEAR(a.E(0, 0), b.E(0, 0),
                    1e-12 * std::max(1.0, std::abs(b.E(0, 0))));
        EXPECT_LT((a.G - b.G).norm(), 1e-12 * std::max(1.0, b.G.norm()));

        Eigen::VectorXd hv_a, hv_b;
        auto action_a = conditioned.prepareMeanHessian(Rq);
        auto action_b = twin.prepareMeanHessian(Rq);
        ASSERT_TRUE(static_cast<bool>(action_a));
        ASSERT_TRUE(static_cast<bool>(action_b));
        ASSERT_TRUE(action_a(v, hv_a));
        ASSERT_TRUE(action_b(v, hv_b));
        EXPECT_LT((hv_a - hv_b).norm(), 1e-12 * std::max(1.0, hv_b.norm()));

        // The refitted posterior conditions afresh.
        if (mutation.refit) {
            ASSERT_TRUE(conditioned.conditionOnCurvatureObservations(obs));
            EXPECT_TRUE(conditioned.hasCurvatureObservations());
            EXPECT_NEAR(fdPotentialCurvature(conditioned, Rq, v), -25.0,
                        1e-4 * 25.0);
        }
    }
}

TEST(CurvatureConditioningTest, UnsupportedKernelReportsNoCurvatureObservations)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/false,
                                       /*periodic=*/false);
    const auto train = makeSyntheticTraining(conf, 3);
    const gpr::Coord Rq = curvatureQuery(conf);
    const Eigen::VectorXd v = curvatureDirection(Rq.cols());

    gpr::GaussianProcessRegression gp;
    setupFittedGP(gp, conf, train, /*use_hssvd=*/false);
    ASSERT_TRUE(gp.conditionOnCurvatureObservations(
        {gpr::CurvatureObservation::fromDirectionalCurvature(Rq, v, -25.0,
                                                             1e-10)}));
    ASSERT_TRUE(gp.hasCurvatureObservations());
    EXPECT_GT(gp.curvatureConditioningConditionNumber(), 0.0);

    // A chart set on the covariance itself, past the model's setters, makes
    // the kernel one the update cannot condition.
    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        4, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1)});
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        internals, conf.atoms_mov.positions.row(0).transpose());
    ASSERT_TRUE(chart->valid());
    gp.getSexpAtCovarianceFunction().setManifoldChart(chart, 0.7);
    EXPECT_FALSE(gp.hasCurvatureObservations());
    EXPECT_EQ(gp.curvatureConditioningConditionNumber(), 0.0);
}

TEST(CurvatureConditioningTest, HssvdLocalActiveSetRefusesConditioning)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/false,
                                       /*periodic=*/false);
    const auto train = makeSyntheticTraining(conf, 3);
    const gpr::Coord Rq = curvatureQuery(conf);
    const Eigen::VectorXd v = curvatureDirection(Rq.cols());
    constexpr double observed = -25.0;
    const std::vector<gpr::CurvatureObservation> obs = {
        gpr::CurvatureObservation::fromDirectionalCurvature(Rq, v, observed,
                                                            1e-10)};

    gpr::GaussianProcessRegression gp;
    setupFittedGP(gp, conf, train, /*use_hssvd=*/true);
    gp.setHssvdLocalActiveSetSize(2);
    expectCurvatureEntryPointsRefuse(gp, Rq, v, observed);

    // The global HS-SVD posterior the Schur update is taken against.
    gp.setHssvdLocalActiveSetSize(0);
    expectCurvatureEntryPointsAccept(gp, Rq, v);
    ASSERT_TRUE(gp.conditionOnCurvatureObservations(obs));
    EXPECT_NEAR(fdPotentialCurvature(gp, Rq, v), observed,
                1e-4 * std::abs(observed));
    expectHessianPathsMatchPotential(gp, Rq, v);

    gp.setHssvdLocalActiveSetSize(2);
    EXPECT_FALSE(gp.hasCurvatureObservations());
}

TEST(CurvatureConditioningTest, AssemblersRejectMismatchedJetKinds)
{
    const std::vector<gpr::DescriptorJet> jet(1);
    const std::vector<gpr::CurvatureObservationKind> scalar = {
        gpr::CurvatureObservationKind::ScalarCurvature};

    EXPECT_THROW(gpr::assembleEgCurvatureCrossCovariance(jet, jet, {}, 1.0),
                 std::invalid_argument);
    EXPECT_THROW(gpr::assembleCurvatureCovariance(jet, {}, jet, scalar, 1.0),
                 std::invalid_argument);
    EXPECT_THROW(gpr::assembleCurvatureCovariance(jet, scalar, jet, {}, 1.0),
                 std::invalid_argument);
}

TEST(CurvatureConditioningTest, RejectsNonzeroObservationAlongZeroDirection)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/false,
                                       /*periodic=*/false);
    const auto train = makeSyntheticTraining(conf, 3);
    const gpr::Coord query = curvatureQuery(conf);
    const Eigen::Index dof = query.cols();

    gpr::GaussianProcessRegression gp;
    setupFittedGP(gp, conf, train, /*use_hssvd=*/false);
    EXPECT_FALSE(
        gp.conditionOnCurvatureObservations({gpr::CurvatureObservation::fromHvp(
            query, Eigen::VectorXd::Zero(dof), Eigen::VectorXd::Ones(dof),
            1e-4)}));
    EXPECT_FALSE(gp.hasCurvatureObservations());
}

// Live C handle around one regression. Destroying the handle destroys it.
struct LiveCapiModel {
    gpr_atoms_t atoms = nullptr;
    gpr_model_t model = nullptr;
    ~LiveCapiModel()
    {
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }
};

// The dense assemblies and the action are one operator: the kernel
// contraction, the secant quadratic, and one Schur curvature update. They
// are not a finite-difference approximation. On this 3-point, 12-coordinate
// fit the rounding gap of that operator, including the symmetrized Schur
// update, stays under 1e-8 * max(1, ||H||_F). The secant block has norm
// greater than 5 and the curvature observation moves v^T H v to -25, so a
// missing term exceeds the tolerance.
//
// calculateMeanHessian is the matrix returned by Python predict_hessian.
// gpr_model_predict_hessian writes its symmetric part.
// gpr_model_predict_hessian_action and Python predict_hessian_action both
// apply prepareMeanHessian.
TEST(CurvatureConditioningTest,
     ConditionedSecantHessianAgreesOnEveryDenseAndActionPath)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/false,
                                       /*periodic=*/false);
    const auto train = makeSyntheticTraining(conf, 3);
    const gpr::Coord query = curvatureQuery(conf);
    const Eigen::Index dof = query.cols();
    const Eigen::VectorXd direction = curvatureDirection(dof);
    Eigen::VectorXd other = direction.reverse();
    other(0) += 0.3;
    other.normalize();
    const std::vector<gpr::CurvatureObservation> observations = {
        gpr::CurvatureObservation::fromDirectionalCurvature(query, direction,
                                                            -25.0, 1e-8)};
    Eigen::MatrixXd secant = Eigen::MatrixXd::Zero(dof, dof);
    secant.diagonal().setConstant(1.5);
    secant(0, 3) = secant(3, 0) = -0.4;
    ASSERT_GT(secant.norm(), 5.0);

    using RowMatrix =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    for (const bool use_hssvd: {false, true}) {
        SCOPED_TRACE(use_hssvd ? "hssvd" : "cholesky");
        auto owned = std::make_unique<gpr::GaussianProcessRegression>();
        setupFittedGP(*owned, conf, train, use_hssvd);
        ASSERT_TRUE(owned->conditionOnCurvatureObservations(observations));
        owned->setSecantQuadraticPrior(query.row(0).transpose(),
                                       Eigen::VectorXd::Zero(dof), secant, 0.0);
        ASSERT_TRUE(owned->hasCurvatureObservations());
        ASSERT_TRUE(owned->secantQuadraticPriorActive());

        gpr::GaussianProcessRegression::PreparedHssvdHessianVector fast_path;
        EXPECT_FALSE(owned->prepareMeanHessianVectorHssvd(query, fast_path));

        const auto action = owned->prepareMeanHessian(query);
        ASSERT_TRUE(static_cast<bool>(action));
        Eigen::MatrixXd from_action(dof, dof);
        for (Eigen::Index column = 0; column < dof; ++column) {
            Eigen::VectorXd entry;
            ASSERT_TRUE(action(Eigen::VectorXd::Unit(dof, column), entry));
            ASSERT_EQ(entry.size(), dof);
            from_action.col(column) = entry;
        }
        Eigen::VectorXd action_direction;
        Eigen::VectorXd action_other;
        ASSERT_TRUE(action(direction, action_direction));
        ASSERT_TRUE(action(other, action_other));

        Eigen::MatrixXd from_block;
        const auto block = owned->prepareMeanHessianBlock(query);
        ASSERT_TRUE(static_cast<bool>(block));
        ASSERT_TRUE(block(Eigen::MatrixXd::Identity(dof, dof), from_block));

        Eigen::MatrixXd from_predict;
        ASSERT_TRUE(owned->predictMeanHessian(query, from_predict));
        Eigen::MatrixXd from_calculate;
        ASSERT_TRUE(owned->calculateMeanHessian(query, from_calculate));
        Eigen::VectorXd from_dispatch;
        ASSERT_TRUE(owned->calculateMeanHessianVectorDispatched(
            query, direction, from_dispatch));

        const double scale = std::max(1.0, from_action.norm());
        const double tolerance = 1e-8 * scale;
        ASSERT_GT(from_action.norm(), 1.0);
        ASSERT_GT((secant * direction).norm(), 100.0 * tolerance);
        ASSERT_GT(std::abs(direction.dot(from_action * direction)), 1.0);

        const auto expect_matrix = [&](const char* name,
                                       const Eigen::MatrixXd& got) {
            ASSERT_EQ(got.rows(), dof);
            ASSERT_EQ(got.cols(), dof);
            EXPECT_LE((got - from_action).norm(), tolerance) << name;
        };
        expect_matrix("prepareMeanHessianBlock", from_block);
        expect_matrix("predictMeanHessian", from_predict);
        expect_matrix("calculateMeanHessian", from_calculate);
        expect_matrix("Python predict_hessian", from_calculate);
        const Eigen::MatrixXd symmetric =
            0.5 * (from_calculate + from_calculate.transpose());
        expect_matrix("symmetric calculateMeanHessian", symmetric);

        EXPECT_LE((action_direction - from_action * direction).norm(),
                  tolerance);
        EXPECT_LE((action_other - from_action * other).norm(), tolerance);
        EXPECT_LE((from_block * direction - action_direction).norm(),
                  tolerance);
        EXPECT_LE((from_predict * other - action_other).norm(), tolerance);
        EXPECT_LE((from_calculate * direction - action_direction).norm(),
                  tolerance);
        EXPECT_LE((from_dispatch - action_direction).norm(), tolerance);

        LiveCapiModel capi;
        capi.atoms = gpr_atoms_create_simple(static_cast<int>(dof / 3));
        ASSERT_NE(capi.atoms, nullptr);
        const gpr_model_config_t config = gpr_model_config_defaults();
        capi.model = gpr_model_create(GPR_MODEL_GP);
        ASSERT_NE(capi.model, nullptr);
        ASSERT_EQ(gpr_model_init(capi.model, &config, capi.atoms), GPR_SUCCESS)
            << gpr_last_error();
        capi.model->model = std::move(owned);
        capi.model->initialized = true;
        capi.model->trained = true;
        capi.model->n_coords = static_cast<int>(dof);
        ASSERT_TRUE(capi.model->model->hasCurvatureObservations());

        std::vector<double> positions(static_cast<std::size_t>(dof));
        std::vector<double> probe(static_cast<std::size_t>(dof));
        for (Eigen::Index i = 0; i < dof; ++i) {
            positions[static_cast<std::size_t>(i)] = query(0, i);
            probe[static_cast<std::size_t>(i)] = direction(i);
        }
        std::vector<double> hessian_out(static_cast<std::size_t>(dof * dof));
        std::vector<double> product_out(static_cast<std::size_t>(dof));
        ASSERT_EQ(gpr_model_predict_hessian(capi.model, positions.data(),
                                            hessian_out.data(),
                                            static_cast<int>(dof)),
                  GPR_SUCCESS)
            << gpr_last_error();
        ASSERT_EQ(gpr_model_predict_hessian_action(
                      capi.model, positions.data(), probe.data(),
                      product_out.data(), static_cast<int>(dof)),
                  GPR_SUCCESS)
            << gpr_last_error();
        const Eigen::MatrixXd from_capi =
            Eigen::Map<const RowMatrix>(hessian_out.data(), dof, dof);
        const Eigen::VectorXd from_capi_action =
            Eigen::Map<const Eigen::VectorXd>(product_out.data(), dof);
        expect_matrix("gpr_model_predict_hessian", from_capi);
        EXPECT_LE((from_capi_action - from_capi * direction).norm(), tolerance);
        EXPECT_LE((from_capi_action - action_direction).norm(), tolerance);
    }
}

// Cholesky with the descriptor predictor off has no spectral product. The
// directional curvature is still v^T H v of the dense matrix, which keeps
// the secant quadratic and the curvature Schur update.
TEST(CurvatureConditioningTest,
     ExactDirectionalCurvatureMatchesDenseHessianWithoutDescriptorPredictor)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/false,
                                       /*periodic=*/false);
    const auto train = makeSyntheticTraining(conf, 3);
    const gpr::Coord query = curvatureQuery(conf);
    const Eigen::Index dof = query.cols();
    const Eigen::VectorXd direction = curvatureDirection(dof);
    const std::vector<gpr::CurvatureObservation> observations = {
        gpr::CurvatureObservation::fromDirectionalCurvature(query, direction,
                                                            -25.0, 1e-8)};
    Eigen::MatrixXd secant = Eigen::MatrixXd::Zero(dof, dof);
    secant.diagonal().setConstant(1.5);
    secant(0, 3) = secant(3, 0) = -0.4;

    gpr::GaussianProcessRegression gp;
    gp.setDescriptorPredictor(false);
    setupFittedGP(gp, conf, train, /*use_hssvd=*/false);
    gpr::GaussianProcessRegression plain;
    plain.setDescriptorPredictor(false);
    setupFittedGP(plain, conf, train, /*use_hssvd=*/false);
    ASSERT_TRUE(gp.conditionOnCurvatureObservations(observations));
    gp.setSecantQuadraticPrior(query.row(0).transpose(),
                               Eigen::VectorXd::Zero(dof), secant, 0.0);
    plain.setSecantQuadraticPrior(query.row(0).transpose(),
                                  Eigen::VectorXd::Zero(dof), secant, 0.0);
    ASSERT_TRUE(gp.hasCurvatureObservations());
    ASSERT_TRUE(gp.secantQuadraticPriorActive());
    ASSERT_FALSE(plain.hasCurvatureObservations());

    Eigen::MatrixXd dense;
    Eigen::MatrixXd without_observations;
    ASSERT_TRUE(gp.calculateMeanHessian(query, dense));
    ASSERT_TRUE(plain.calculateMeanHessian(query, without_observations));
    const double dense_curvature = direction.dot(dense * direction);
    const double plain_curvature =
        direction.dot(without_observations * direction);
    const double tolerance = 1e-8 * std::max(1.0, dense.norm());
    // Either omitted term, the secant or the Schur update, exceeds the
    // tolerance on its own.
    ASSERT_GT(std::abs(direction.dot(secant * direction)), tolerance);
    ASSERT_GT(std::abs(dense_curvature - plain_curvature), tolerance);
    double curvature = 0.0;
    ASSERT_TRUE(
        gp.calculateExactDirectionalCurvature(query, direction, curvature));
    EXPECT_LE(std::abs(curvature - dense_curvature), tolerance);
}
