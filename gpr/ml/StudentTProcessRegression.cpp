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
    // where log_det = sum(log(L_ii)), S = b.dot(b) = y^T C^{-1} y
    double log_det = linalg::log_det_cholesky(L);
    double S = b.dot(b);

    double edata = log_det +
                   0.5 * (2.0 * hp_a_ + n) * std::log(1.0 + S / (2.0 * hp_b_));

    // Cache the TP prefactor for variance scaling
    double n_adj = (n > 2) ? static_cast<double>(n - 2) : 0.0;
    tp_prefactor_ = (2.0 * hp_b_ + S) / (2.0 * hp_a_ + n_adj);

    // Prior contribution (same as GP)
    double eprior = 0.0;
    eprior -= sexpat_cov_func->calculateLogPrior();

    energy = edata + eprior;
    return energy;
}

void StudentTProcessRegression::evaluateGradient(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, Eigen::VectorXd& gradient)
{
    // TP gradient differs from GP in the prefactor scaling:
    //   dL/dtheta = -(a + n/2)/(b + S/2) * alpha^T dK/dtheta alpha
    //               + 0.5 * tr(C^{-1} dK/dtheta)

    EigenMatrix invC;
    Eigen::VectorXd alpha;
    Eigen::VectorXd uDdim;
    FieldMatrixd gdata;
    FieldMatrixd gprior;

    // Always ensure C is available (evaluateEnergy populates it via
    // decomposeCovarianceMatrix, but guard against standalone gradient calls)
    evaluateTrainingCovarianceMatrix(x, x_ind, C);

    invC = linalg::cholesky_inverse(L);
    alpha.noalias() = invC * y;

    // TP scaling factor
    Index_t n = static_cast<Index_t>(x.rows());
    double S = b.dot(b);
    double tp_scale = (hp_a_ + 0.5 * n) / (hp_b_ + 0.5 * S);

    extractUniqueIndices(x_ind, uDdim);

    // Gradient with respect to covariance function parameters
    // Use the base class template method, but with TP-scaled data term
    std::vector<FieldMatrixd> DKffa;
    FieldMatrixd x_loc_0;
    std::vector<EigenMatrix> DKffc;
    FieldMatrixIdx dims1;
    FieldMatrixd gprior_cf;
    Index_t number_of_rep_indices = getNumberOfRepetitiveIndices(x_ind);

    x_loc_0.resize(number_of_rep_indices, static_cast<Index_t>(x.cols()) + 1);
    x_loc_0.setZero();
    dims1.resize(1, 1);

    // SexpatCF gradient
    gprior_cf = sexpat_cov_func->calculateLogPriorGradient();
    gprior_cf *= -1.0;

    extractCoordinatesByIndex(x, x_ind, 0, x_loc_0);
    sexpat_cov_func->calculateGradOfCovMatrix(x_loc_0, x_loc_0, DKffa);

    if (!DKffa.empty()) {
        gdata.resize(1, static_cast<Index_t>(DKffa.size()));
        DKffc.resize(DKffa.size());
        for (Index_t elt = 0; elt < static_cast<Index_t>(DKffa.size()); ++elt) {
            DKffc[elt].resize(x.rows(), x.rows());
            assignBlockToMatrix(x_ind, x_ind, 0, 0, DKffa[elt], DKffc[elt]);
        }

        // Build full DKffc with derivative blocks (same as GP base)
        FieldMatrixd x_loc_1, x_loc_2;
        x_loc_1.resize(number_of_rep_indices, static_cast<Index_t>(x.cols()) + 1);
        x_loc_1.setZero();
        x_loc_2.resize(number_of_rep_indices, static_cast<Index_t>(x.cols()) + 1);
        x_loc_2.setZero();
        FieldMatrixIdx dims2;
        dims2.resize(1, 1);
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
            for (Index_t elt = 0; elt < static_cast<Index_t>(DKffa.size()); ++elt) {
                assignBlockToMatrix(x_ind, x_ind, uDdim[ni], 0, Kdf[elt], DKffc[elt]);
                assignBlockToMatrix(x_ind, x_ind, 0, uDdim[ni], Kdf[elt], DKffc[elt], true);
                assignBlockToMatrix(x_ind, x_ind, uDdim[ni], uDdim[ni], D[elt], DKffc[elt]);
            }
            for (Index_t mi = ni + 1; mi < uDdim.size(); ++mi) {
                dims2(0, 0) = uDdim[mi];
                extractCoordinatesByIndex(x, x_ind, uDdim[mi], x_loc_2);
                sexpat_cov_func->calculateGradOfCovMatrixWithDerivatives2(
                    x_loc_1, x_loc_2, dims1, dims2, Kdf2);
                for (Index_t elt = 0; elt < static_cast<Index_t>(DKffa.size()); ++elt) {
                    assignBlockToMatrix(x_ind, x_ind, uDdim[ni], uDdim[mi], Kdf2[elt], DKffc[elt]);
                    assignBlockToMatrix(x_ind, x_ind, uDdim[mi], uDdim[ni], Kdf2[elt], DKffc[elt], true);
                }
            }
        }

        // TP gradient: different from GP in the data term scaling
        Eigen::VectorXd DKb;
        for (Index_t elt = 0; elt < static_cast<Index_t>(DKffa.size()); ++elt) {
            DKb.noalias() = DKffc[elt] * alpha;
            double Bdl = alpha.dot(DKb);
            double Cdl = linalg::trace_product(invC, DKffc[elt]);
            // TP: scale * 0.5 * Bdl instead of GP's 0.5 * Bdl
            *(gdata.data() + elt) = 0.5 * Cdl - tp_scale * 0.5 * Bdl;
        }
        gpr::field::appendRows(gprior, gprior_cf);
    }

    if (gprior.size() != 0) {
        if (gradient.rows() != gprior.size()) gradient.resize(gprior.size());
        gradient =
            Eigen::Map<const Eigen::VectorXd>(gdata.data(), gdata.size()) +
            Eigen::Map<const Eigen::VectorXd>(gprior.data(), gprior.size());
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

}  // namespace gpr
