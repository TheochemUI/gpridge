// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "StudentTProcessRegression.h"

#include <cfloat>
#include <cmath>
#include <limits>

#include "gpr/linalg/Backend.h"
#ifdef GPR_LINALG_KOKKOS
#include "gpr/linalg/KokkosMolecularPosterior.h"
#endif

namespace gpr {

StudentTProcessRegression::StudentTProcessRegression()
    : GaussianProcessRegression()
{
}

void StudentTProcessRegression::setHyperpriorParameters(double a, double b)
{
    hp_a_ = a;
    hp_b_ = b;
    // S does not depend on a or b. A posterior already on record keeps its
    // quadratic form and refreshes (2b + S) / (2a + n - 2).
    if (data_rows_ > 0.0 && std::isfinite(data_quadratic_))
        recordHyperparameterDataTerm(data_rows_, data_quadratic_);
}

double StudentTProcessRegression::evaluateEnergy(const EigenMatrix& x,
                                                 const Eigen::VectorXd& x_ind,
                                                 const Eigen::VectorXd& y)
{
    Index_t n = static_cast<Index_t>(x.rows());
    double energy = 0.0;

    bool decomposed = decomposeCovarianceMatrix(x, x_ind);

    if (!decomposed) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    calculateMeanPrediction(y);

    // TP log marginal likelihood (Cholesky-based):
    //   L = log_det + 0.5*(2a + n)*log(1 + S/(2b))
    double log_det = 0.0;
    double S = 0.0;  // = y^T C^{-1} y
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) {
        const auto parts = device_posterior_->objectiveParts();
        log_det = parts[0];
        S = parts[1];
    } else
#endif
    {
        log_det = backend().log_det_cholesky(L);
        S = b.dot(b);
    }

    double edata =
        log_det + 0.5 * (2.0 * hp_a_ + n) * std::log(1.0 + S / (2.0 * hp_b_));

    // The gradient at this theta weighs its data term with these.
    data_rows_ = static_cast<double>(n);
    data_quadratic_ = S;

    // Cache the TP prefactor for variance scaling
    double n_adj = (n > 2) ? static_cast<double>(n - 2) : 0.0;
    tp_prefactor_ = (2.0 * hp_b_ + S) / (2.0 * hp_a_ + n_adj);

    // Prior contribution (same as GP)
    double eprior = 0.0;
    eprior -= sexpat_cov_func->calculateLogPrior();

    energy = edata + eprior;
    return energy;
}

double StudentTProcessRegression::hyperparameterDataTermScale() const
{
    // d/dtheta of 0.5 (2a + n) log(1 + S / 2b) is -(a + n/2) / (b + S/2) times
    // the Gaussian data term 0.5 alpha^T dK alpha, with S = y^T C^{-1} y. n and
    // S are those recorded with the posterior weights this gradient scales.
    if (data_rows_ <= 0.0) return 1.0;
    return (hp_a_ + 0.5 * data_rows_) / (hp_b_ + 0.5 * data_quadratic_);
}

void StudentTProcessRegression::recordHyperparameterDataTerm(double rows,
                                                             double quadratic)
{
    data_rows_ = rows;
    data_quadratic_ = quadratic;
    if (!std::isfinite(rows) || !std::isfinite(quadratic) || !(rows > 0.0))
        return;
    const double n_adj = (rows > 2.0) ? (rows - 2.0) : 0.0;
    const double denom = 2.0 * hp_a_ + n_adj;
    if (!(denom > 0.0) || !std::isfinite(denom)) return;
    const double prefactor = (2.0 * hp_b_ + quadratic) / denom;
    if (std::isfinite(prefactor)) tp_prefactor_ = prefactor;
}

void StudentTProcessRegression::calculateVariance(Observation& image1)
{
    // Base GP variance
    GaussianProcessRegression::calculateVariance(image1);

    // Scale by TP prefactor
    image1.E.array() *= tp_prefactor_;
    image1.G.array() *= tp_prefactor_;
}

void StudentTProcessRegression::refreshVariancePrefactor(
    const Eigen::VectorXd& y_train)
{
    // calculateMeanPrediction has just been called upstream, so b = L^{-1} y
    // is current for theta_k. Recompute S_k and the TP prefactor so the
    // subsequent calculateVariance (virtual-dispatched back into this class)
    // uses a prefactor consistent with the current grid point.
    //
    // TP prefactor (Shah/Wilson/Ghahramani, eq. 7):
    //     tp_prefactor = (2 hp_b + S) / (2 hp_a + n - 2)
    // where S = y^T K_y^{-1} y = b.dot(b) with b = L^{-1} y.
    double S_k = 0.0;
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) {
        S_k = device_posterior_->objectiveParts()[1];
    } else
#endif
    {
        if (b.size() == 0) {
            return;
        }
        S_k = b.dot(b);
    }
    const double n = static_cast<double>(y_train.size());
    const double n_adj = (n > 2.0) ? (n - 2.0) : 0.0;
    const double denom = 2.0 * hp_a_ + n_adj;
    if (!(denom > 0.0)) {
        return;
    }
    tp_prefactor_ = (2.0 * hp_b_ + S_k) / denom;
}

double StudentTProcessRegression::localVariancePrefactor(
    const Eigen::VectorXd& y_train, const Eigen::VectorXd& b_local) const
{
    if (b_local.size() == 0) return 1.0;
    return localVariancePrefactorFromQuadratic(y_train, b_local.dot(b_local));
}

double StudentTProcessRegression::localVariancePrefactorFromQuadratic(
    const Eigen::VectorXd& y_train, const double y_dot_alpha) const
{
    if (!std::isfinite(y_dot_alpha)) return 1.0;
    const double n = static_cast<double>(y_train.size());
    const double n_adj = (n > 2.0) ? (n - 2.0) : 0.0;
    const double denom = 2.0 * hp_a_ + n_adj;
    if (!(denom > 0.0)) return 1.0;
    return (2.0 * hp_b_ + y_dot_alpha) / denom;
}

}  // namespace gpr
