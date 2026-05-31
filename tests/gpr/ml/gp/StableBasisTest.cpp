// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// C++ validation of the HS-SVD StableBasis1D port: mirrors
// scripts/hssvd_prototype.py -- cond(K_direct) ~ 1e18 collapses to cond(Psi)
// ~ 1 while the interpolant stays identical. Standalone (no gtest) so it can be
// compiled directly against Eigen for a fast gate.

#include "gpr/ml/gp/StableBasis.h"

#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <random>

int main()
{
    const int M = 40;
    const double eps = 0.5, alpha = 1.0;

    std::mt19937 rng(0);
    std::uniform_real_distribution<double> ud(-3.0, 3.0);
    Eigen::VectorXd x(M);
    for (int i = 0; i < M; ++i) x(i) = ud(rng);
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
    const double condK = ksvd.singularValues()(0) /
                         ksvd.singularValues()(ksvd.singularValues().size() - 1);
    const Eigen::VectorXd cD = K.ldlt().solve(y);

    // HS-SVD stable basis.
    gpr::StableBasis1D sb;
    sb.factorize(x, eps, alpha, /*n_extra=*/40);
    const double condPsi = sb.conditionNumber();
    const Eigen::VectorXd b = sb.solve(y);

    // Same interpolant? compare on a test grid.
    const int m = 200;
    Eigen::VectorXd xt(m);
    for (int i = 0; i < m; ++i) xt(i) = -3.0 + 6.0 * i / (m - 1);
    Eigen::MatrixXd Kt(m, M);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < M; ++j)
            Kt(i, j) = std::exp(-eps * eps * (xt(i) - x(j)) * (xt(i) - x(j)));
    const Eigen::VectorXd s_direct = Kt * cD;
    const Eigen::VectorXd s_hssvd = sb.predict(xt, b);
    const double max_pred_diff = (s_direct - s_hssvd).cwiseAbs().maxCoeff();
    const double train_rmse =
        std::sqrt((sb.predict(x, b) - y).squaredNorm() / M);

    std::printf("cond(K_direct)   = %.3e\n", condK);
    std::printf("cond(Psi_X)      = %.6f   (rank %d/%d)\n", condPsi, sb.rank(), M);
    std::printf("cond improvement = %.3e x\n", condK / condPsi);
    std::printf("max|s_direct - s_hssvd| = %.3e\n", max_pred_diff);
    std::printf("HS-SVD train RMSE       = %.3e\n", train_rmse);
    const bool ok = (condPsi < condK / 1e3) && (max_pred_diff < 1e-6) &&
                    (train_rmse < 1e-8);
    std::printf("\nSTABLE_BASIS_CPP_PASS=%d\n", ok ? 1 : 0);
    return ok ? 0 : 1;
}
