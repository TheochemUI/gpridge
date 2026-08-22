// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands

#include "gpr/ml/gp/IterGP.h"

#include <algorithm>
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
        const Eigen::LDLT<Eigen::MatrixXd> ldlt(SKS);
        if (ldlt.info() != Eigen::Success) {
            --taken;  // this action added nothing usable
            break;
        }
        Sinv_ = ldlt.solve(Eigen::MatrixXd::Identity(taken, taken));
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
