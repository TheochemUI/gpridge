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
    // One product rounding, amplified by the complement weight, leaves a
    // tiny negative diagonal. Keep that sign (no zero-snapping), but bound
    // its magnitude by the local subtraction scale that produced it.
    bool cancel_ok = false;
    bool biased_cancel_ok = false;
    bool cross_unclamped_ok = false;
    bool contracted_unclamped_ok = false;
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
        const Eigen::MatrixXd column = psi.col(0);
        const Eigen::MatrixXd projected_coeffs = psi.transpose() * column;
        Eigen::MatrixXd residual = column - psi * projected_coeffs;
        residual.noalias() -= psi * (psi.transpose() * residual);
        Eigen::MatrixXd legacy = prior;
        legacy.noalias() -= projected_coeffs.transpose() *
                            (basis.singularValues().array().square() + noise)
                                .inverse()
                                .matrix()
                                .asDiagonal() *
                            projected_coeffs;
        const double complement = basis.covarianceComplementWeight(noise);
        if (complement > 0.0)
            legacy.noalias() -= complement * (residual.transpose() * residual);
        Eigen::MatrixXd posterior;
        const bool ran = psi.cols() >= 1 && psi.cols() < psi.rows() &&
                         gpr::subtractStableBasisProjectedCrossCovariance(
                             basis, column, column, prior, sigma2, posterior);
        const double ulp =
            std::numeric_limits<double>::epsilon() * std::abs(prior(0, 0));
        // An in-range query cancels. The squared norm of a basis column
        // of n entries rounds to within about n eps / 2 of one, so the
        // diagonal stays within n ulps of the prior. Preserve that
        // negative result, and require it to match the legacy subtraction
        // bit for bit. The same diagonal also stays inside the local
        // subtraction bound.
        const bool bitwise_legacy =
            ran &&
            std::memcmp(posterior.data(), legacy.data(), sizeof(double)) == 0;
        const double projected = prior(0, 0);
        const double local_scale = std::abs(prior(0, 0)) + std::abs(projected) +
                                   std::abs(ran ? posterior(0, 0) : 0.0);
        constexpr double kCancellationUlps = 2.0;
        const double cancellation_bound =
            kCancellationUlps * std::numeric_limits<double>::epsilon() *
            local_scale;
        // The polar factor can cancel an in-range query exactly. A negative
        // residue stays, and either result matches the legacy subtraction.
        cancel_ok = ran && bitwise_legacy && cancellation_bound > 0.0 &&
                    posterior(0, 0) <= 0.0 &&
                    posterior(0, 0) >= -static_cast<double>(psi.rows()) * ulp &&
                    posterior(0, 0) >= -cancellation_bound;
        const double ratio =
            cancellation_bound > 0.0
                ? std::abs(ran ? posterior(0, 0) : 0.0) / cancellation_bound
                : -1.0;
        std::printf(
            "[cancel] posterior=%.3e prior=%.3e bound=%.3e ratio=%.3f "
            "rank=%ld rows=%ld\n",
            ran ? posterior(0, 0) : -1.0, prior(0, 0), cancellation_bound,
            ratio, static_cast<long>(psi.cols()),
            static_cast<long>(psi.rows()));

        // Fail-before probe for the bounded-cancellation fix: perturb the
        // prior by 1.5x the local roundoff so the old implementation keeps a
        // too-negative cancellation residual, while the fixed path caps it to
        // the local bound without snapping the sign.
        const double nominal_scale =
            std::abs(prior(0, 0)) + std::abs(projected);
        const double nominal_bound = kCancellationUlps *
                                     std::numeric_limits<double>::epsilon() *
                                     nominal_scale;
        Eigen::MatrixXd biased_prior = prior;
        biased_prior(0, 0) -= 1.5 * nominal_bound;
        Eigen::MatrixXd biased_posterior;
        const bool biased_ran =
            gpr::subtractStableBasisProjectedCrossCovariance(
                basis, column, column, biased_prior, sigma2, biased_posterior);
        const double biased_scale =
            std::abs(biased_prior(0, 0)) + std::abs(projected) +
            std::abs(biased_ran ? biased_posterior(0, 0) : 0.0);
        const double biased_bound = kCancellationUlps *
                                    std::numeric_limits<double>::epsilon() *
                                    biased_scale;
        const double biased_ratio =
            biased_bound > 0.0
                ? std::abs(biased_ran ? biased_posterior(0, 0) : 0.0) /
                      biased_bound
                : -1.0;
        biased_cancel_ok = biased_ran && biased_bound > 0.0 &&
                           biased_posterior(0, 0) < 0.0 &&
                           biased_posterior(0, 0) >= -biased_bound;
        std::printf(
            "[cancel-biased] posterior=%.3e prior=%.3e bound=%.3e ratio=%.3f\n",
            biased_ran ? biased_posterior(0, 0) : -1.0, biased_prior(0, 0),
            biased_bound, biased_ratio);

        // Cross-covariances (&Kstar != &Kright) and contracted conditional
        // means are not variance diagonals and must remain unclamped.
        const Eigen::MatrixXd right_column = column;
        Eigen::MatrixXd cross_posterior;
        const bool cross_ran = gpr::subtractStableBasisProjectedCrossCovariance(
            basis, column, right_column, biased_prior, sigma2, cross_posterior);
        cross_unclamped_ok =
            cross_ran && cross_posterior(0, 0) < -1.25 * nominal_bound;
        std::printf("[cancel-cross] posterior=%.3e expected_below=%.3e\n",
                    cross_ran ? cross_posterior(0, 0) : 0.0,
                    -1.25 * nominal_bound);

        Eigen::MatrixXd contracted_posterior;
        const bool contracted_ran =
            gpr::subtractStableBasisProjectedCrossCovariance(
                basis, column, column, biased_prior, sigma2,
                contracted_posterior, /*contracted_mean=*/true);
        contracted_unclamped_ok = contracted_ran && contracted_posterior(0, 0) <
                                                        -1.25 * nominal_bound;
        std::printf("[cancel-contracted] posterior=%.3e expected_below=%.3e\n",
                    contracted_ran ? contracted_posterior(0, 0) : 0.0,
                    -1.25 * nominal_bound);
    }
    const bool ok = (condPsi < condK / 1e3) && (max_err_target < 1e-6) &&
                    (train_rmse < 1e-8) && eps_ok && cancel_ok &&
                    biased_cancel_ok && cross_unclamped_ok &&
                    contracted_unclamped_ok;
    std::printf("\nSTABLE_BASIS_CPP_PASS=%d\n", ok ? 1 : 0);
    return ok ? 0 : 1;
}
