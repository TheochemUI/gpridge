// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// C++ validation of the HS-SVD StableBasis1D port: mirrors
// scripts/hssvd_prototype.py -- cond(K_direct) ~ 1e18 collapses to cond(Psi)
// ~ 1 while the interpolant stays identical. Standalone (no gtest) so it can be
// compiled directly against Eigen for a fast gate.

#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

#include "gpr/ml/gp/StableBasis.h"

int main()
{
    const int M = 40;
    const double eps = 0.5, alpha = 1.0;

    std::mt19937 rng(0);
    std::uniform_real_distribution<double> ud(-3.0, 3.0);
    Eigen::VectorXd x(M);
    for (int i = 0; i < M; ++i)
        x(i) = ud(rng);
    std::sort(x.data(), x.data() + M);
    Eigen::VectorXd y(M);
    for (int i = 0; i < M; ++i)
        y(i) = std::sin(2.0 * x(i)) * std::exp(-0.1 * x(i) * x(i));

    // Direct (ill-conditioned) kernel.
    Eigen::MatrixXd K(M, M);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < M; ++j)
            K(i, j) = std::exp(-eps * eps * (x(i) - x(j)) * (x(i) - x(j)));
    Eigen::JacobiSVD<Eigen::MatrixXd> ksvd(K);
    const double condK =
        ksvd.singularValues()(0) /
        ksvd.singularValues()(ksvd.singularValues().size() - 1);
    const Eigen::VectorXd cD = K.ldlt().solve(y);

    // HS-SVD stable basis.
    gpr::StableBasis1D sb;
    sb.factorize(x, eps, alpha, /*n_extra=*/40);
    const double condPsi = sb.conditionNumber();
    const Eigen::VectorXd b = sb.solve(y);

    // Off-node accuracy. The kernel interpolant of the smooth target
    //   f(x) = sin(2x) exp(-0.1 x^2)
    // is evaluated on a test grid. The accuracy gate compares the HS-SVD
    // prediction against f(x) directly, NOT against the direct-solve surrogate
    // s_direct = Kt cD: at cond(K) ~ 4e18 no float64 direct solve of K is
    // accurate beyond ~1e-6 off-node (verified against a 60-digit mpmath
    // reference across LU / lstsq / pinv / SVD-truncated variants, all 1e-6 to
    // 1e-5), and Eigen's K.ldlt().solve loses even more (~1e-3). The HS-SVD
    // interpolant reproduces both the exact kernel interpolant and the smooth
    // target to ~2e-10. Gating on |s_direct - s_hssvd| would therefore measure
    // the ill-conditioned reference's error, not the method's; the whole point
    // of HS-SVD is to be MORE accurate than that reference. We keep s_direct as
    // a diagnostic print only.
    const int m = 200;
    Eigen::VectorXd xt(m), f_true(m);
    for (int i = 0; i < m; ++i) {
        xt(i) = -3.0 + 6.0 * i / (m - 1);
        f_true(i) = std::sin(2.0 * xt(i)) * std::exp(-0.1 * xt(i) * xt(i));
    }
    Eigen::MatrixXd Kt(m, M);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < M; ++j)
            Kt(i, j) = std::exp(-eps * eps * (xt(i) - x(j)) * (xt(i) - x(j)));
    const Eigen::VectorXd s_direct = Kt * cD;  // ill-conditioned surrogate
    const Eigen::VectorXd s_hssvd = sb.predict(xt, b);
    const double max_err_target = (s_hssvd - f_true).cwiseAbs().maxCoeff();
    const double max_err_direct_target =
        (s_direct - f_true).cwiseAbs().maxCoeff();
    const double max_pred_diff = (s_direct - s_hssvd).cwiseAbs().maxCoeff();
    const double train_rmse =
        std::sqrt((sb.predict(x, b) - y).squaredNorm() / M);

    std::printf("cond(K_direct)   = %.3e\n", condK);
    std::printf("cond(Psi_X)      = %.6f   (rank %d/%d)\n", condPsi, sb.rank(),
                M);
    std::printf("cond improvement = %.3e x\n", condK / condPsi);
    std::printf("max|s_hssvd - f_true|  = %.3e   (HS-SVD off-node accuracy)\n",
                max_err_target);
    std::printf(
        "max|s_direct - f_true| = %.3e   (direct-solve off-node accuracy,"
        " conditioning-limited)\n",
        max_err_direct_target);
    std::printf(
        "max|s_direct - s_hssvd|= %.3e   (diagnostic: measures the direct"
        " surrogate's error)\n",
        max_pred_diff);
    std::printf("HS-SVD train RMSE      = %.3e\n", train_rmse);
    // --- d phi/d eps and d sqrt(lambda)/d eps vs central finite difference
    //     (tensor-dA path; closed forms in
    //     scripts/derive_hssvd_eps_gradient.py).
    bool eps_ok = true;
    {
        const double he = 1e-6;
        gpr::StableBasis1D s0, sp, sm;
        s0.factorize(x, eps, alpha, /*n_extra=*/12);
        sp.factorize(x, eps + he, alpha, /*n_extra=*/12);
        sm.factorize(x, eps - he, alpha, /*n_extra=*/12);
        Eigen::MatrixXd Phi0, dPhi0, Phip, Phim, dtmp;
        s0.eigenfunctionsWithEpsDerivative(x, Phi0, dPhi0);
        sp.eigenfunctionsWithEpsDerivative(x, Phip, dtmp);
        sm.eigenfunctionsWithEpsDerivative(x, Phim, dtmp);
        const Eigen::MatrixXd dPhi_fd = (Phip - Phim) / (2.0 * he);
        const Eigen::VectorXd dsl = s0.sqrtLambdaEpsDerivative();
        const Eigen::VectorXd dsl_fd =
            (sp.sqrtLambda() - sm.sqrtLambda()) / (2.0 * he);
        const double phi_err = (dPhi0 - dPhi_fd).cwiseAbs().maxCoeff();
        const double sl_err = (dsl - dsl_fd).cwiseAbs().maxCoeff();
        std::printf("[eps_grad] max|dPhi-fd|=%.3e max|dsqrtlam-fd|=%.3e\n",
                    phi_err, sl_err);
        eps_ok = (phi_err < 1e-6) && (sl_err < 1e-6);
    }
    // An in-range query cancels. The squared norm of the basis column rounds
    // to within about n eps / 2 of one, here above it, which leaves a
    // negative diagonal within n ulps of the prior. Preserve that
    // floating-point result rather than snapping it to zero.
    bool cancel_ok = false;
    {
        Eigen::MatrixXd training(16, 1);
        for (int i = 0; i < training.rows(); ++i)
            training(i, 0) = -1.5 + 0.2 * i;
        gpr::StableBasisND basis;
        basis.factorize(training, Eigen::VectorXd::Constant(1, 0.8), 1.0,
                        /*max_degree=*/2, /*gradient_enhanced=*/false);
        const Eigen::MatrixXd& psi = basis.leftSingularVectors();
        const double sigma2 = 1e-8;
        const double noise = basis.conditionFlooredNoise(sigma2);
        const double singular = basis.singularValues()(0);
        Eigen::MatrixXd prior(1, 1);
        prior(0, 0) = 1.0 / (singular * singular + noise);
        const Eigen::MatrixXd cross = psi.col(0);
        const Eigen::MatrixXd projected = psi.transpose() * cross;
        Eigen::MatrixXd residual = cross - psi * projected;
        residual.noalias() -= psi * (psi.transpose() * residual);
        Eigen::MatrixXd legacy = prior;
        legacy.noalias() -= projected.transpose() *
                            (basis.singularValues().array().square() + noise)
                                .inverse()
                                .matrix()
                                .asDiagonal() *
                            projected;
        const double complement = basis.covarianceComplementWeight(noise);
        if (complement > 0.0)
            legacy.noalias() -= complement * (residual.transpose() * residual);
        Eigen::MatrixXd posterior;
        const bool ran = psi.cols() >= 1 && psi.cols() < psi.rows() &&
                         gpr::subtractStableBasisProjectedCrossCovariance(
                             basis, cross, cross, prior, sigma2, posterior);
        const double ulp =
            std::numeric_limits<double>::epsilon() * std::abs(prior(0, 0));
        // An in-range query cancels. The squared norm of a basis column
        // of n entries rounds to within about n eps / 2 of one, so the
        // diagonal stays within n ulps of the prior. Preserve that
        // negative result, and require it to match the legacy subtraction
        // bit for bit.
        const bool bitwise_legacy =
            ran &&
            std::memcmp(posterior.data(), legacy.data(), sizeof(double)) == 0;
        cancel_ok = bitwise_legacy && posterior(0, 0) < 0.0 &&
                    posterior(0, 0) >= -static_cast<double>(psi.rows()) * ulp;
        std::printf(
            "[cancel] posterior=%.3e legacy=%.3e bitwise=%d ulp=%.3e rank=%ld "
            "rows=%ld\n",
            ran ? posterior(0, 0) : -1.0, legacy(0, 0), bitwise_legacy ? 1 : 0,
            ulp, static_cast<long>(psi.cols()), static_cast<long>(psi.rows()));
    }
    const bool ok = (condPsi < condK / 1e3) && (max_err_target < 1e-6) &&
                    (train_rmse < 1e-8) && eps_ok && cancel_ok;
    std::printf("\nSTABLE_BASIS_CPP_PASS=%d\n", ok ? 1 : 0);
    return ok ? 0 : 1;
}
