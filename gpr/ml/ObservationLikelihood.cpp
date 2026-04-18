// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ObservationLikelihood.h"

#include <cmath>
#include <stdexcept>

namespace gpr {

Eigen::VectorXd findFMode(const EigenMatrix& K,
                          const Eigen::VectorXd& y,
                          const ObservationLikelihood& ol,
                          int max_iter, double tol)
{
    const Eigen::Index n = K.rows();
    if (K.cols() != n || y.size() != n) {
        throw std::invalid_argument(
            "findFMode: dimension mismatch between K and y");
    }
    Eigen::VectorXd f = Eigen::VectorXd::Zero(n);  // R&W standard init

    for (int iter = 0; iter < max_iter; ++iter) {
        Eigen::VectorXd grad = ol.gradLogProb(y, f);
        Eigen::VectorXd W_diag = ol.negHessDiag(y, f);
        // Log-concavity guarantees W >= 0; clip negative rounding noise.
        for (Eigen::Index i = 0; i < n; ++i) {
            if (W_diag(i) < 0.0) W_diag(i) = 0.0;
        }
        const Eigen::VectorXd W_sqrt = W_diag.cwiseSqrt();

        // B = I + W^{1/2} K W^{1/2}. Cholesky for numerical stability.
        EigenMatrix B = EigenMatrix::Identity(n, n);
        B += W_sqrt.asDiagonal() * K * W_sqrt.asDiagonal();
        Eigen::LLT<EigenMatrix> llt(B);
        if (llt.info() != Eigen::Success) {
            throw std::runtime_error("findFMode: B Cholesky failed");
        }

        // R&W Algo 3.1: b = W f + grad;  a = b - W^{1/2} B^{-1} W^{1/2} K b;
        //               f_new = K a.
        const Eigen::VectorXd b_vec = W_diag.asDiagonal() * f + grad;
        const Eigen::VectorXd Kb = K * b_vec;
        const Eigen::VectorXd Binv_WKb =
            llt.solve(W_sqrt.asDiagonal() * Kb);
        const Eigen::VectorXd a = b_vec - W_sqrt.asDiagonal() * Binv_WKb;
        const Eigen::VectorXd f_new = K * a;

        const double delta = (f_new - f).norm();
        f = f_new;
        if (delta < tol * std::max(1.0, f.norm())) return f;
    }
    throw std::runtime_error(
        "findFMode: Newton did not converge within max_iter");
}

double laplaceMarginalLogLik(const EigenMatrix& K,
                              const Eigen::VectorXd& y,
                              const Eigen::VectorXd& f_mode,
                              const ObservationLikelihood& ol)
{
    const Eigen::Index n = K.rows();
    Eigen::VectorXd W_diag = ol.negHessDiag(y, f_mode);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (W_diag(i) < 0.0) W_diag(i) = 0.0;
    }
    const Eigen::VectorXd W_sqrt = W_diag.cwiseSqrt();

    EigenMatrix B = EigenMatrix::Identity(n, n);
    B += W_sqrt.asDiagonal() * K * W_sqrt.asDiagonal();
    Eigen::LLT<EigenMatrix> llt_B(B);
    if (llt_B.info() != Eigen::Success) {
        throw std::runtime_error(
            "laplaceMarginalLogLik: B Cholesky failed");
    }
    // log|B| = 2 * sum log(diag(L_B)).
    const EigenMatrix L_B = llt_B.matrixL();
    double log_det_B = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) log_det_B += std::log(L_B(i, i));
    log_det_B *= 2.0;

    // log N(f_mode | 0, K) = -(1/2) f^T K^{-1} f - (1/2) log|K|
    //                        - (n/2) log(2 pi).
    Eigen::LLT<EigenMatrix> llt_K(K);
    if (llt_K.info() != Eigen::Success) {
        throw std::runtime_error(
            "laplaceMarginalLogLik: K Cholesky failed (check K is PSD)");
    }
    const EigenMatrix L_K = llt_K.matrixL();
    double log_det_K = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) log_det_K += std::log(L_K(i, i));
    log_det_K *= 2.0;

    const Eigen::VectorXd Kinv_f = llt_K.solve(f_mode);
    constexpr double kLog2Pi = 1.8378770664093453;  // log(2 pi)
    const double log_p_f_prior =
        -0.5 * f_mode.dot(Kinv_f) - 0.5 * log_det_K
        - 0.5 * static_cast<double>(n) * kLog2Pi;

    const double log_p_y_f = ol.logProb(y, f_mode);
    return log_p_y_f + log_p_f_prior - 0.5 * log_det_B;
}

}  // namespace gpr
