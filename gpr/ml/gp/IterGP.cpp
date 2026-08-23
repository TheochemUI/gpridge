// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands

#include "gpr/ml/gp/IterGP.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <limits>
#include <cmath>
#include <stdexcept>

namespace gpr {
namespace itergp {

void IterGP::run(const Eigen::MatrixXd& K_hat, const Eigen::VectorXd& y,
                 int iterations, Policy policy)
{
    const Eigen::Index n = K_hat.rows();
    if (K_hat.cols() != n || y.size() != n) {
        throw std::invalid_argument("IterGP: shape mismatch");
    }
    const Eigen::Index iters =
        std::max<Eigen::Index>(0, std::min<Eigen::Index>(iterations, n));
    S_.resize(n, iters);
    KS_.resize(n, iters);

    Eigen::VectorXd v = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd residual = y;
    Eigen::Index taken = 0;

    for (Eigen::Index i = 0; i < iters; ++i) {
        Eigen::VectorXd s;
        if (policy == Policy::Unit) {
            s = Eigen::VectorXd::Zero(n);
            s(i) = 1.0;
        } else {
            // The residual is the direction in which the current iterate still
            // fails to explain the data, which is what CG would explore next.
            s = residual;
            const double nrm = s.norm();
            // A residual that has collapsed carries no new direction; stopping
            // here keeps S full column rank, which the inner solve needs.
            if (!(nrm > 0.0) || !std::isfinite(nrm)) break;
            s /= nrm;
        }
        S_.col(taken) = s;
        KS_.col(taken) = K_hat * s;
        ++taken;

        // Recompute the weights from the whole action set rather than updating
        // them recursively: with an ill-conditioned K_hat the recursive form
        // loses the conjugacy that would make the two equivalent.
        const Eigen::MatrixXd Sblk = S_.leftCols(taken);
        const Eigen::MatrixXd KSblk = KS_.leftCols(taken);
        const Eigen::MatrixXd SKS = Sblk.transpose() * KSblk;
        // (S^T K_hat S)^{-1} through a truncated pseudo-inverse rather than a
        // plain factorization. On an ill-conditioned kernel the CG residuals
        // stop being independent, SKS goes numerically singular, and inverting
        // it yields a C_i that OVER-explains: the reported variance then falls
        // below the exact posterior and even goes negative, losing the one
        // guarantee the method exists to provide. Dropping the small
        // directions instead shrinks C_i, and a smaller C_i can only raise the
        // reported variance, so the bound survives the truncation.
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(SKS);
        if (es.info() != Eigen::Success) {
            --taken;
            break;
        }
        const double lam_max = es.eigenvalues().cwiseAbs().maxCoeff();
        const double floor =
            std::sqrt(std::numeric_limits<double>::epsilon()) * lam_max;
        Sinv_ = Eigen::MatrixXd::Zero(taken, taken);
        for (Eigen::Index k = 0; k < taken; ++k) {
            const double lam = es.eigenvalues()(k);
            if (lam <= floor) continue;
            Sinv_ += (es.eigenvectors().col(k) *
                      es.eigenvectors().col(k).transpose()) /
                     lam;
        }
        v = Sblk * (Sinv_ * (Sblk.transpose() * y));
        residual = y - K_hat * v;
    }

    S_.conservativeResize(n, taken);
    KS_.conservativeResize(n, taken);
    if (taken == 0) {
        Sinv_.resize(0, 0);
        v_ = Eigen::VectorXd::Zero(n);
        return;
    }
    v_ = v;
}

Eigen::MatrixXd IterGP::inverseApproximation() const
{
    if (S_.cols() == 0) {
        return Eigen::MatrixXd::Zero(S_.rows(), S_.rows());
    }
    return S_ * Sinv_ * S_.transpose();
}

double IterGP::posteriorMean(const Eigen::VectorXd& kx) const
{
    if (kx.size() != v_.size()) {
        throw std::invalid_argument("IterGP: cross-covariance size mismatch");
    }
    return kx.dot(v_);
}

double IterGP::combinedVariance(double kxx, const Eigen::VectorXd& kx) const
{
    if (S_.cols() == 0) return kxx;
    if (kx.size() != S_.rows()) {
        throw std::invalid_argument("IterGP: cross-covariance size mismatch");
    }
    const Eigen::VectorXd p = S_.transpose() * kx;
    const double explained = p.dot(Sinv_ * p);
    // C_i is PSD, so the explained part cannot be negative; clamping guards the
    // rounding at convergence rather than hiding a modelling error.
    return kxx - std::max(0.0, explained);
}

double IterGP::computationalVariance(const Eigen::LDLT<Eigen::MatrixXd>& exact,
                                     const Eigen::VectorXd& kx) const
{
    const double exact_explained = kx.dot(exact.solve(kx));
    double approx_explained = 0.0;
    if (S_.cols() > 0) {
        const Eigen::VectorXd p = S_.transpose() * kx;
        approx_explained = p.dot(Sinv_ * p);
    }
    return std::max(0.0, exact_explained - approx_explained);
}

double IterGP::relativeResidual(const Eigen::MatrixXd& K_hat,
                                const Eigen::VectorXd& y) const
{
    const double denom = y.norm();
    if (!(denom > 0.0)) return 0.0;
    return (K_hat * v_ - y).norm() / denom;
}

}  // namespace itergp
}  // namespace gpr
