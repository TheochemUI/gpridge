// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// C++ validation of the gradient-enhanced, d-dimensional HS-SVD stable basis
// StableBasisND: mirrors scripts/hssvd_gradient_prototype.py. cond(K_full) of
// the direct gradient-enhanced kernel [[K_EE,K_Eg],[K_gE,K_gg]] collapses to
// O(1) under the stable basis, while the interpolant reproduces a smooth
// target's energy AND gradient off-node. Standalone (no gtest).

#include "gpr/ml/gp/StableBasis.h"

#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {
constexpr double EPS = 0.5;  // per-dim shape (flat -> ill-conditioned direct K)
constexpr double ALPHA = 1.0;
constexpr int DIM = 2;

// Smooth test energy f(x) and its gradient on points X (M x DIM).
void target(const Eigen::MatrixXd& X, Eigen::VectorXd& f, Eigen::MatrixXd& g)
{
    const Eigen::Index m = X.rows();
    f.resize(m);
    g.resize(m, DIM);
    for (Eigen::Index i = 0; i < m; ++i) {
        const double x1 = X(i, 0), x2 = X(i, 1);
        const double env = std::exp(-0.1 * (x1 * x1 + x2 * x2));
        f(i) = std::sin(2.0 * x1) * env + 0.5 * std::cos(x2);
        g(i, 0) = 2.0 * std::cos(2.0 * x1) * env +
                  std::sin(2.0 * x1) * env * (-0.2 * x1);
        g(i, 1) = std::sin(2.0 * x1) * env * (-0.2 * x2) - 0.5 * std::sin(x2);
    }
}

// Dense gradient-enhanced kernel K_full = [[K_EE,K_Eg],[K_gE,K_gg]] (closed
// form) for the conditioning headline / reference.
Eigen::MatrixXd directKernelFull(const Eigen::MatrixXd& X)
{
    const int n = static_cast<int>(X.rows());
    const int nobs = n * (1 + DIM);
    Eigen::MatrixXd K(nobs, nobs);
    auto block = [&](int i, int k) {
        const Eigen::RowVectorXd d = X.row(i) - X.row(k);
        const double kij = std::exp(-EPS * EPS * d.squaredNorm());
        K(i, k) = kij;  // EE
        for (int b = 0; b < DIM; ++b) {
            K(i, n + k * DIM + b) = 2.0 * EPS * EPS * d(b) * kij;       // Eg
            K(n + i * DIM + b, k) = -2.0 * EPS * EPS * d(b) * kij;      // gE
        }
        for (int a = 0; a < DIM; ++a)
            for (int b = 0; b < DIM; ++b)
                K(n + i * DIM + a, n + k * DIM + b) =
                    (2.0 * EPS * EPS * (a == b ? 1.0 : 0.0) -
                     4.0 * EPS * EPS * EPS * EPS * d(a) * d(b)) * kij;  // gg
    };
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) block(i, k);
    return K;
}

// Cross-covariance k*(x*, obs) for ENERGY prediction: energy-energy K(x*,x_k)
// and energy-grad d/dz_b K(x*,x_k), blocked [E | per-point grad] like y.
Eigen::MatrixXd kstarEnergy(const Eigen::MatrixXd& Xstar,
                            const Eigen::MatrixXd& X)
{
    const int ns = static_cast<int>(Xstar.rows());
    const int n = static_cast<int>(X.rows());
    Eigen::MatrixXd Ks(ns, n * (1 + DIM));
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < n; ++k) {
            const Eigen::RowVectorXd d = Xstar.row(i) - X.row(k);
            const double kij = std::exp(-EPS * EPS * d.squaredNorm());
            Ks(i, k) = kij;
            for (int b = 0; b < DIM; ++b)
                Ks(i, n + k * DIM + b) = 2.0 * EPS * EPS * d(b) * kij;
        }
    return Ks;
}

Eigen::MatrixXd jitteredGrid(int side, double lo, double hi, double jitter,
                             std::mt19937& rng)
{
    std::uniform_real_distribution<double> jd(-jitter, jitter);
    Eigen::MatrixXd X(side * side, DIM);
    int row = 0;
    for (int a = 0; a < side; ++a)
        for (int c = 0; c < side; ++c) {
            X(row, 0) = lo + (hi - lo) * a / (side - 1) + jd(rng);
            X(row, 1) = lo + (hi - lo) * c / (side - 1) + jd(rng);
            ++row;
        }
    return X;
}
}  // namespace

int main()
{
    std::mt19937 rng(0);
    const Eigen::MatrixXd X = jitteredGrid(6, -1.8, 1.8, 0.12, rng);  // M=36
    const int M = static_cast<int>(X.rows());
    Eigen::VectorXd f;
    Eigen::MatrixXd g;
    target(X, f, g);
    // y = [E ; per-point gradient components]
    Eigen::VectorXd y(M * (1 + DIM));
    y.head(M) = f;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < DIM; ++j) y(M + i * DIM + j) = g(i, j);

    // Direct gradient-enhanced kernel conditioning.
    const Eigen::MatrixXd K = directKernelFull(X);
    Eigen::JacobiSVD<Eigen::MatrixXd> ksvd(K);
    const double condK = ksvd.singularValues()(0) /
                         ksvd.singularValues()(ksvd.singularValues().size() - 1);

    // HS-SVD gradient-enhanced stable basis.
    gpr::StableBasisND sb;
    Eigen::VectorXd eps = Eigen::VectorXd::Constant(DIM, EPS);
    sb.factorize(X, eps, ALPHA, /*max_degree=*/22, /*gradient_enhanced=*/true);
    const double condPsi = sb.conditionNumber();
    const Eigen::VectorXd b = sb.solve(y);

    // Off-node accuracy vs the analytic target (energy and gradient).
    const Eigen::MatrixXd Xt = jitteredGrid(9, -1.6, 1.6, 0.0, rng);
    Eigen::VectorXd ft;
    Eigen::MatrixXd gt;
    target(Xt, ft, gt);
    const Eigen::VectorXd e_pred = sb.predictEnergy(Xt, b);
    const Eigen::MatrixXd g_pred = sb.predictGradient(Xt, b);
    const double e_err = (e_pred - ft).cwiseAbs().maxCoeff();
    const double g_err = (g_pred - gt).cwiseAbs().maxCoeff();

    // Training E+G consistency.
    const Eigen::VectorXd e_tr = sb.predictEnergy(X, b);
    const Eigen::MatrixXd g_tr = sb.predictGradient(X, b);
    const double train_rmse =
        std::sqrt(((e_tr - f).squaredNorm() + (g_tr - g).squaredNorm()) /
                  (M * (1 + DIM)));

    std::printf("dim=%d  M=%d  observations=%d  basis N=%d  rank=%d\n", DIM, M,
                M * (1 + DIM), sb.numBasis(), sb.rank());
    std::printf("cond(K_full)     = %.3e   (gradient-enhanced, direct)\n", condK);
    std::printf("cond(Psi)        = %.6f   (HS-SVD stable basis)\n", condPsi);
    std::printf("cond improvement = %.3e x\n", condK / condPsi);
    std::printf("max|E_pred  - f_true|  = %.3e   (off-node energy)\n", e_err);
    std::printf("max|grad_pred - g_true|= %.3e   (off-node gradient)\n", g_err);
    std::printf("gradient-enhanced train RMSE = %.3e\n", train_rmse);

    // --- Noisy GP API: validate the eigen-form solve/logdet/mean/var that
    // replaces Cholesky, against a direct (K + sigma2 I) reference. ---
    const double sigma2 = 1e-4;
    Eigen::MatrixXd Kreg = K;
    Kreg.diagonal().array() += sigma2;
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
    const Eigen::VectorXd alpha_ref = ldlt.solve(y);
    const Eigen::VectorXd alpha = sb.solveNoisy(y, sigma2);
    const double alpha_err = (alpha - alpha_ref).cwiseAbs().maxCoeff();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Kreg);
    const double logdet_ref = es.eigenvalues().array().log().sum();
    const double logdet_err = std::abs(sb.logDetNoisy(sigma2) - logdet_ref);

    const Eigen::MatrixXd Ks = kstarEnergy(Xt, X);            // m x nobs
    const Eigen::VectorXd mu_ref = Ks * alpha_ref;
    const Eigen::VectorXd mu = sb.posteriorMeanEnergy(Xt, alpha);
    const double mu_err = (mu - mu_ref).cwiseAbs().maxCoeff();

    const Eigen::MatrixXd KinvKs = ldlt.solve(Ks.transpose());  // nobs x m
    Eigen::VectorXd var_ref(Xt.rows());
    for (Eigen::Index i = 0; i < Xt.rows(); ++i)
        var_ref(i) = 1.0 - Ks.row(i).dot(KinvKs.col(i));        // k(x*,x*)=1
    const Eigen::VectorXd var = sb.posteriorVarianceEnergy(Xt, sigma2);
    const double var_err = (var - var_ref).cwiseAbs().maxCoeff();

    std::printf("--- noisy GP (sigma2=%.0e) vs direct (K+sigma2 I) ---\n",
                sigma2);
    std::printf("max|alpha - alpha_ref|     = %.3e\n", alpha_err);
    std::printf("|logDet - logDet_ref|      = %.3e\n", logdet_err);
    std::printf("max|mu - mu_ref|           = %.3e\n", mu_err);
    std::printf("max|var - var_ref|         = %.3e\n", var_err);

    const bool core_ok = (condPsi < condK / 1e6) && (e_err < 1e-4) &&
                         (g_err < 1e-4) && (train_rmse < 1e-7);
    const bool noisy_ok = (alpha_err < 1e-6) && (logdet_err < 1e-6) &&
                          (mu_err < 1e-7) && (var_err < 1e-7);

    // --- factorizeGPCartesian: with identity Jacobians per config the
    // Cartesian-force rows reduce to the descriptor-gradient rows, so this must
    // reproduce the gradient-enhanced kernel exactly (cond collapse + the same
    // noisy-GP solve). This exercises the production-GP design-matrix builder
    // (energy + Jacobian-contracted gradient rows, magnSigma2 scaling). ---
    std::vector<Eigen::MatrixXd> jac(M, Eigen::MatrixXd::Identity(DIM, DIM));
    gpr::StableBasisND sbc;
    sbc.factorizeGPCartesian(X, eps, ALPHA, /*overall_scale=*/1.0,
                             /*max_degree=*/22, jac);
    const double condPsiC = sbc.conditionNumber();
    const Eigen::VectorXd alphaC = sbc.solveNoisy(y, sigma2);
    const double alphaC_err = (alphaC - alpha_ref).cwiseAbs().maxCoeff();
    const double logdetC_err = std::abs(sbc.logDetNoisy(sigma2) - logdet_ref);
    std::printf("--- factorizeGPCartesian (identity Jacobians) ---\n");
    std::printf("cond(Psi_cart)             = %.6f\n", condPsiC);
    std::printf("max|alpha_cart - alpha_ref|= %.3e\n", alphaC_err);
    std::printf("|logDet_cart - logDet_ref| = %.3e\n", logdetC_err);
    const bool cart_ok =
        (condPsiC < 10.0) && (alphaC_err < 1e-6) && (logdetC_err < 1e-6);

    const bool ok = core_ok && noisy_ok && cart_ok;
    std::printf("\nSTABLE_BASIS_ND_PASS=%d\n", ok ? 1 : 0);
    return ok ? 0 : 1;
}
