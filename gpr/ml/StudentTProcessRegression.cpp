// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "StudentTProcessRegression.h"

#include <cfloat>
#include <cmath>
#include <limits>

#include "gpr/linalg/Backend.h"

namespace gpr {

StudentTProcessRegression::StudentTProcessRegression()
    : GaussianProcessRegression()
{
}

void StudentTProcessRegression::setHyperpriorParameters(double a, double b)
{
    hp_a_ = a;
    hp_b_ = b;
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
    double log_det = backend().log_det_cholesky(L);
    double S = b.dot(b);  // = y^T C^{-1} y

    double edata =
        log_det + 0.5 * (2.0 * hp_a_ + n) * std::log(1.0 + S / (2.0 * hp_b_));

    // Cache the TP prefactor for variance scaling
    double n_adj = (n > 2) ? static_cast<double>(n - 2) : 0.0;
    tp_prefactor_ = (2.0 * hp_b_ + S) / (2.0 * hp_a_ + n_adj);

    // Prior contribution (same as GP)
    double eprior = 0.0;
    eprior -= sexpat_cov_func->calculateLogPrior();

    energy = edata + eprior;
    return energy;
}

void StudentTProcessRegression::evaluateGradient(const EigenMatrix& x,
                                                 const Eigen::VectorXd& x_ind,
                                                 const Eigen::VectorXd& y,
                                                 Eigen::VectorXd& gradient)
{
    // The TP gradient has the same structure as GP but with a different
    // scaling on the data term:
    //   GP:  gdata = 0.5 * (Cdl - Bdl)
    //   TP:  gdata = 0.5 * Cdl - tp_scale * 0.5 * Bdl
    //
    // Rather than duplicating the complex block assembly code, we call
    // the base GP gradient and then correct the scaling.
    //
    // This works because:
    //   gp_gdata = 0.5 * Cdl - 0.5 * Bdl
    //   tp_gdata = 0.5 * Cdl - tp_scale * 0.5 * Bdl
    //            = gp_gdata + (1 - tp_scale) * 0.5 * Bdl
    //
    // We compute the correction term separately.

    // First, get the GP gradient
    GaussianProcessRegression::evaluateGradient(x, x_ind, y, gradient);

    // Now compute the correction: (1 - tp_scale) * 0.5 * Bdl for each param
    Index_t n = static_cast<Index_t>(x.rows());
    double S = b.dot(b);
    double tp_scale = (hp_a_ + 0.5 * n) / (hp_b_ + 0.5 * S);
    double correction_factor = (1.0 - tp_scale) * 0.5;

    if (std::abs(correction_factor) > 1e-30) {
        Eigen::VectorXd alpha;
        if (use_precision_) {
            const EigenMatrix precision = backend().cholesky_inverse(L);
            alpha.noalias() = precision * permuteTrainingVector(y);
        } else {
            alpha = backend().back_solve(L, b);
        }

        Eigen::VectorXd uDdim;
        extractUniqueIndices(x_ind, uDdim);

        // Rebuild the derivative kernel matrices (same as base class)
        std::vector<FieldMatrixd> DKffa;
        FieldMatrixd x_loc_0;
        std::vector<EigenMatrix> DKffc;
        FieldMatrixIdx dims1, dims2;
        Index_t nrep = getNumberOfRepetitiveIndices(x_ind);

        x_loc_0.resize(nrep, static_cast<Index_t>(x.cols()) + 1);
        x_loc_0.setZero();
        dims1.resize(1, 1);
        dims2.resize(1, 1);

        extractCoordinatesByIndex(x, x_ind, 0, x_loc_0);
        sexpat_cov_func->calculateGradOfCovMatrix(x_loc_0, x_loc_0, DKffa);

        if (!DKffa.empty()) {
            DKffc.resize(DKffa.size());
            for (Index_t elt = 0; elt < static_cast<Index_t>(DKffa.size());
                 ++elt) {
                DKffc[elt].resize(x.rows(), x.rows());
                assignBlockToMatrix(x_ind, x_ind, 0, 0, DKffa[elt], DKffc[elt]);
            }

            FieldMatrixd x_loc_1, x_loc_2;
            x_loc_1.resize(nrep, static_cast<Index_t>(x.cols()) + 1);
            x_loc_1.setZero();
            x_loc_2.resize(nrep, static_cast<Index_t>(x.cols()) + 1);
            x_loc_2.setZero();
            std::vector<FieldMatrixd> Kdf, Kdf2, D;

            for (Index_t ni = 0; ni < uDdim.size(); ++ni) {
                Kdf.clear();
                Kdf2.clear();
                D.clear();
                dims1(0, 0) = uDdim[ni];
                extractCoordinatesByIndex(x, x_ind, uDdim[ni], x_loc_1);
                sexpat_cov_func->calculateGradOfCovMatrixWithDerivatives(
                    x_loc_1, x_loc_0, dims1, Kdf);
                sexpat_cov_func->calculateGradOfCovMatrixWithDerivatives2(
                    x_loc_1, x_loc_1, dims1, dims1, D);
                for (Index_t elt = 0; elt < static_cast<Index_t>(DKffa.size());
                     ++elt) {
                    assignBlockToMatrix(x_ind, x_ind, uDdim[ni], 0, Kdf[elt],
                                        DKffc[elt]);
                    assignBlockToMatrix(x_ind, x_ind, 0, uDdim[ni], Kdf[elt],
                                        DKffc[elt], true);
                    assignBlockToMatrix(x_ind, x_ind, uDdim[ni], uDdim[ni],
                                        D[elt], DKffc[elt]);
                }
                for (Index_t mi = ni + 1; mi < uDdim.size(); ++mi) {
                    dims2(0, 0) = uDdim[mi];
                    extractCoordinatesByIndex(x, x_ind, uDdim[mi], x_loc_2);
                    sexpat_cov_func->calculateGradOfCovMatrixWithDerivatives2(
                        x_loc_1, x_loc_2, dims1, dims2, Kdf2);
                    for (Index_t elt = 0;
                         elt < static_cast<Index_t>(DKffa.size()); ++elt) {
                        assignBlockToMatrix(x_ind, x_ind, uDdim[ni], uDdim[mi],
                                            Kdf2[elt], DKffc[elt]);
                        assignBlockToMatrix(x_ind, x_ind, uDdim[mi], uDdim[ni],
                                            Kdf2[elt], DKffc[elt], true);
                    }
                }
            }

            // Apply correction: gradient += correction_factor * Bdl
            Eigen::VectorXd DKb;
            for (Index_t elt = 0; elt < static_cast<Index_t>(DKffa.size());
                 ++elt) {
                DKb.noalias() = DKffc[elt] * alpha;
                double Bdl = alpha.dot(DKb);
                gradient(elt) += correction_factor * Bdl;
            }
        }
        if (currentThetaIncludesLikelihoodNoise() &&
            gradient.size() > covarianceParameterCount()) {
            const double Bdl_noise =
                likelihoodNoiseVariance() * alpha.squaredNorm();
            gradient(gradient.size() - 1) += correction_factor * Bdl_noise;
        }
    }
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
    if (b.size() == 0) {
        return;
    }
    const double n = static_cast<double>(y_train.size());
    const double n_adj = (n > 2.0) ? (n - 2.0) : 0.0;
    const double denom = 2.0 * hp_a_ + n_adj;
    if (!(denom > 0.0)) {
        return;
    }
    const double S_k = b.dot(b);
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
