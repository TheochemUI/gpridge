// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Analytical 2nd-order trainable-covariance Laplace correction (partial scope).
//
// The A1-A8 identities proved in
//   python/tests/test_sympy_laplace_tcov_analytical.py
// give closed forms for dK/dtheta and d^2K/dtheta_i dtheta_j on the complete
// joint energy-gradient training kernel. The directional covariance API
// assembles every EE, EG, GE, and GG block in the training and query layouts.
//
// Under A2, in the partial scope:
//     K_{0, 0} = dK / d log_magn    (so K_{ij} = K_i when j = 0)
//     K_{0, d} = dK / d log_ls_d    (so K_{ij} = K_d when i = 0, j = d > 0)
// and the same identities hold on the train-vs-query cross-covariance by
// A4 (log-space chain rule on the gradient block). Therefore the cache
// only needs K_d for d = 0 (log_magn) and d = 1..n_ls (log_ls_d). The
// log_sn dim is not touched: A2 gives all (log_sn, *) pairs = 0 in the
// partial scope (and exactly 0 on cross-cov by A3).
//
// Implementation:
//   compute()       -> (n_ls + 1) calls to gpr.assembleDirectional-
//                       CovarianceDerivatives(e_d) to build full K_d on
//                       the training block, then one Cholesky-solve per
//                       d for z_d and (n_ls + 1) more for beta_{0, d}.
//   applyCorrection -> builds the same (n_ls + 1) full cross-cov
//                       derivative matrices between training rows and
//                       query-mod rows (R_mod from image1.R) by calling
//                       the SexpatCF directional API block-by-block in
//                       the same layout as applyCrossCovarianceFunction.
//                       Then per-query inner products assemble the
//                       scalar d^2 mu / d theta_i d theta_j (x*).

#include "TCovSecondOrder.h"

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "../../../backend/Macros.h"
#include "../../../structures/Structures.h"
#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../covariance_functions/SexpatCF.h"
#include "../../linalg/Backend.h"
#include "../GaussianProcessRegression.h"

namespace gpr {
namespace laplace {

// Build a full cross-cov derivative matrix for the SexpatCF only along a
// unit direction e_d (d in 0..n_ls). Mirrors the block layout of
// GaussianProcessRegression::applyCrossCovarianceFunction but substitutes
// the directional API for the kernel evaluators. The const-cov-fun
// contribution is identically zero (ConstantCF::calculateGradOfCov* all
// return empty / zero -- see gpr/covariance_functions/ConstantCF.cpp).
//
// @param gpr    GPR carrying R_matrix, R_indices, sexpat_cov_func.
// @param x_q    Query coordinate matrix (R_mod rows).
// @param q_ind  Query indices (R_mod_ind).
// @param dir    Direction vector (1 + n_ls)-dim passed to the SexpatCF
//               directional API; noise dim not included.
// @param K_out  [out] matrix of shape (R_matrix.rows(), x_q.rows())
//               containing `first = dK/d theta` along direction.
// Compute BOTH the first and second directional derivatives of the
// cross-covariance K(R_matrix, x_q) along a theta-direction `dir`.
// Passing nullptr for either output skips the assembly of that order.
//
// The SexpatCF directional API returns first + second in one shot on
// each block, so extracting both is free. Having the 2nd directional
// derivative at the cross-cov lets the Laplace mixture use the
// polarisation identity
//   d^2 K / d theta_i d theta_j = 0.5 * (d^2 K/d(e_i+e_j)^2 - d^2 K/de_i^2 -
//   d^2 K/de_j^2)
// without a new SexpatCF method.
void TCovSecondOrder::assembleCrossCovDirectional(
    const GaussianProcessRegression& gpr, const Eigen::MatrixXd& x_q,
    const Eigen::VectorXd& q_ind, const Eigen::VectorXd& dir,
    Eigen::MatrixXd* K_first_out, Eigen::MatrixXd* K_second_out)
{
    if (gpr.sexpat_cov_func == nullptr) return;
    const EigenMatrix& x1 = gpr.getRMatrix();
    const Eigen::VectorXd& ind1 = gpr.getRIndices();
    SexpatCF& cov = *gpr.sexpat_cov_func;

    Eigen::VectorXd uDdim1, uDdim2;
    gpr.extractUniqueIndices(ind1, uDdim1);
    gpr.extractUniqueIndices(q_ind, uDdim2);

    if (K_first_out) *K_first_out = EigenMatrix::Zero(x1.rows(), x_q.rows());
    if (K_second_out) *K_second_out = EigenMatrix::Zero(x1.rows(), x_q.rows());

    Eigen::Map<const Eigen::ArrayXd> ind1_arr(ind1.data(), ind1.size());
    Eigen::Map<const Eigen::ArrayXd> ind2_arr(q_ind.data(), q_ind.size());

    FieldMatrixd x1_loc_0, x2_loc_0, x1_loc_1, x2_loc_1;
    FieldMatrixd block_first, block_second;
    FieldMatrixIdx dims1(1, 1), dims2(1, 1);

    const Eigen::Index cnt1_0 = (ind1_arr == 0).count();
    const Eigen::Index cnt2_0 = (ind2_arr == 0).count();

    x1_loc_0.resize(cnt1_0, x1.cols() + 1);
    x1_loc_0.setZero();
    x2_loc_0.resize(cnt2_0, x_q.cols() + 1);
    x2_loc_0.setZero();

    gpr.extractCoordinatesByIndex(x1, ind1, 0, x1_loc_0);
    gpr.extractCoordinatesByIndex(x_q, q_ind, 0, x2_loc_0);

    // Block (0, 0): energy train x energy query.
    if (cnt1_0 > 0 && cnt2_0 > 0) {
        cov.calculateDirectionalCovarianceMatrix(x1_loc_0, x2_loc_0, dir,
                                                 block_first, block_second);
        if (K_first_out && block_first.size() != 0) {
            gpr.assignBlockToMatrix(ind1, q_ind, 0, 0, block_first,
                                    *K_first_out);
        }
        if (K_second_out && block_second.size() != 0) {
            gpr.assignBlockToMatrix(ind1, q_ind, 0, 0, block_second,
                                    *K_second_out);
        }
    }

    // Block (0, j): energy train x gradient-j query. Use ginput4 analog:
    // calculateDirectionalCovarianceMatrixWithDerivatives(x_q_1, x1_loc_0,
    // dims2) returns dK/d theta of k(d_j(x_q), x1_loc_0); assign transposed.
    if (cnt1_0 > 0) {
        for (Eigen::Index i = 0; i < uDdim2.size(); ++i) {
            // Index 0 is the energy block, already filled above.
            if (static_cast<Index_t>(uDdim2[i]) == 0) continue;
            dims2(0, 0) = static_cast<Index_t>(uDdim2[i]);
            const Eigen::Index cnt2_j = (ind2_arr == uDdim2[i]).count();
            if (cnt2_j <= 0) continue;
            x2_loc_1.resize(cnt2_j, x_q.cols() + 1);
            x2_loc_1.setZero();
            gpr.extractCoordinatesByIndex(
                x_q, q_ind, static_cast<Index_t>(uDdim2[i]), x2_loc_1);
            cov.calculateDirectionalCovarianceMatrixWithDerivatives(
                x2_loc_1, x1_loc_0, dims2, dir, block_first, block_second);
            if (K_first_out && block_first.size() != 0) {
                gpr.assignBlockToMatrix(ind1, q_ind, 0,
                                        static_cast<Index_t>(uDdim2[i]),
                                        block_first, *K_first_out,
                                        /*transpose_field=*/true);
            }
            if (K_second_out && block_second.size() != 0) {
                gpr.assignBlockToMatrix(ind1, q_ind, 0,
                                        static_cast<Index_t>(uDdim2[i]),
                                        block_second, *K_second_out,
                                        /*transpose_field=*/true);
            }
        }
    }

    // Block (i, 0): gradient-i train x energy query.
    if (cnt2_0 > 0) {
        for (Eigen::Index i = 0; i < uDdim1.size(); ++i) {
            if (static_cast<Index_t>(uDdim1[i]) == 0) continue;
            dims1(0, 0) = static_cast<Index_t>(uDdim1[i]);
            const Eigen::Index cnt1_i = (ind1_arr == uDdim1[i]).count();
            if (cnt1_i <= 0) continue;
            x1_loc_1.resize(cnt1_i, x1.cols() + 1);
            x1_loc_1.setZero();
            gpr.extractCoordinatesByIndex(
                x1, ind1, static_cast<Index_t>(uDdim1[i]), x1_loc_1);
            cov.calculateDirectionalCovarianceMatrixWithDerivatives(
                x1_loc_1, x2_loc_0, dims1, dir, block_first, block_second);
            if (K_first_out && block_first.size() != 0) {
                gpr.assignBlockToMatrix(ind1, q_ind,
                                        static_cast<Index_t>(uDdim1[i]), 0,
                                        block_first, *K_first_out);
            }
            if (K_second_out && block_second.size() != 0) {
                gpr.assignBlockToMatrix(ind1, q_ind,
                                        static_cast<Index_t>(uDdim1[i]), 0,
                                        block_second, *K_second_out);
            }
        }
    }

    // Block (i, j): gradient-i train x gradient-j query.
    for (Eigen::Index i = 0; i < uDdim1.size(); ++i) {
        if (static_cast<Index_t>(uDdim1[i]) == 0) continue;
        dims1(0, 0) = static_cast<Index_t>(uDdim1[i]);
        const Eigen::Index cnt1_i = (ind1_arr == uDdim1[i]).count();
        if (cnt1_i <= 0) continue;
        x1_loc_1.resize(cnt1_i, x1.cols() + 1);
        x1_loc_1.setZero();
        gpr.extractCoordinatesByIndex(x1, ind1, static_cast<Index_t>(uDdim1[i]),
                                      x1_loc_1);
        for (Eigen::Index j = 0; j < uDdim2.size(); ++j) {
            if (static_cast<Index_t>(uDdim2[j]) == 0) continue;
            dims2(0, 0) = static_cast<Index_t>(uDdim2[j]);
            const Eigen::Index cnt2_j = (ind2_arr == uDdim2[j]).count();
            if (cnt2_j <= 0) continue;
            x2_loc_1.resize(cnt2_j, x_q.cols() + 1);
            x2_loc_1.setZero();
            gpr.extractCoordinatesByIndex(
                x_q, q_ind, static_cast<Index_t>(uDdim2[j]), x2_loc_1);
            cov.calculateDirectionalCovarianceMatrixWithDerivatives2(
                x1_loc_1, x2_loc_1, dims1, dims2, dir, block_first,
                block_second);
            if (K_first_out && block_first.size() != 0) {
                gpr.assignBlockToMatrix(
                    ind1, q_ind, static_cast<Index_t>(uDdim1[i]),
                    static_cast<Index_t>(uDdim2[j]), block_first, *K_first_out);
            }
            if (K_second_out && block_second.size() != 0) {
                gpr.assignBlockToMatrix(ind1, q_ind,
                                        static_cast<Index_t>(uDdim1[i]),
                                        static_cast<Index_t>(uDdim2[j]),
                                        block_second, *K_second_out);
            }
        }
    }
}

bool TCovSecondOrder::compute(const GaussianProcessRegression& gpr,
                              const Eigen::MatrixXd& H_inv)
{
    invalidate();

    if (gpr.sexpat_cov_func == nullptr) return false;
    if (gpr.getRMatrix().size() == 0) return false;
    if (gpr.getAlpha().size() == 0) return false;
    // The triangular solves below consult the ScaLAPACK factor cache when
    // the dense L member is empty, so require a USABLE factor rather than
    // dense dimensions (hasTrainingCholeskyFactor covers both states).
    if (!gpr.hasTrainingCholeskyFactor(gpr.getRMatrix().rows())) return false;

    // Partial scope: log_sn is not touched (A2 gives all (log_sn, *) pairs
    // zero, A3 gives cross-cov log_sn derivs zero). We only need K_d for
    // d in {0 (log_magn), 1..n_ls (log_ls)}.
    const auto& ls_ref = gpr.sexpat_cov_func->getLengthScaleRef();
    const Eigen::Index n_ls = ls_ref.size();
    if (n_ls < 1) return false;

    // SexpatCF directional API guards on lengthScale.size() <= 1 with an
    // empty-matrix early return. Without a working directional API on
    // single-pair-type systems, the cache cannot be populated -- refuse
    // and let the caller fall back to MAP. Production atomistic systems
    // (d016, CuH2 multi-pairtype) have n_ls > 1.
    if (n_ls <= 1) return false;

    n_ls_ = static_cast<std::size_t>(n_ls);
    const int p = static_cast<int>(H_inv.rows());
    const int p_expected = 1 + static_cast<int>(n_ls) + 1;  // magn + ls + sn
    if (p != p_expected) return false;
    if (H_inv.cols() != p) return false;
    // The correction contracts H_inv as a covariance. An indefinite
    // matrix flips the sign of the second-order term inside the trust cap.
    if (!H_inv.allFinite()) return false;
    Eigen::MatrixXd H_sym = 0.5 * (H_inv + H_inv.transpose());
    Eigen::LDLT<Eigen::MatrixXd> precision(H_sym);
    if (!H_sym.allFinite() || precision.info() != Eigen::Success ||
        !precision.isPositive()) {
        return false;
    }
    H_inv_ = std::move(H_sym);
    alpha_star_ = gpr.getAlpha();

    Eigen::VectorXd uDdim;
    gpr.extractUniqueIndices(gpr.getRIndices(), uDdim);

    // Build K_d (1st directional) AND K_{dd} (2nd directional) for
    // d = 0..n_ls in a single directional pass along e_d in the
    // (1 + n_ls)-dim SexpatCF direction space. The noise dim is not
    // part of the SexpatCF direction vector.
    const Eigen::Index p_sex = 1 + n_ls;
    K_d_.clear();
    K_d_.reserve(n_ls_ + 1);
    std::vector<EigenMatrix> K_dd_diag;  // K_{dd} = d^2 K / d theta_d^2
    K_dd_diag.reserve(n_ls_ + 1);
    EigenMatrix first, second;
    for (Eigen::Index d = 0; d <= n_ls; ++d) {
        Eigen::VectorXd e_d = Eigen::VectorXd::Zero(p_sex);
        e_d(d) = 1.0;
        first.resize(0, 0);
        second.resize(0, 0);
        gpr.assembleDirectionalCovarianceDerivatives(
            gpr.getRMatrix(), gpr.getRIndices(), uDdim, e_d, first, second);
        if (first.size() == 0 || second.size() == 0) {
            invalidate();
            return false;
        }
        first = gpr.symmetricMatrixInTrainingFactorLayout(first);
        second = gpr.symmetricMatrixInTrainingFactorLayout(second);
        K_d_.push_back(std::move(first));
        K_dd_diag.push_back(std::move(second));
    }

    // Build off-diagonal K_{ij} = d^2 K / d theta_i d theta_j for i < j
    // via polarisation (A7 identity):
    //   K_{ij} = 0.5 * (d^2 K/d(e_i+e_j)^2 - K_{ii} - K_{jj})
    // The sum-direction (e_i + e_j) needs one directional probe per
    // pair. p(p+1)/2 - p = n_ls * (n_ls + 1) / 2 mixed pairs.
    // We index K_ij_full_ flat: entry (i, j) with i <= j lives at
    // index ij_flat_index(i, j).
    const std::size_t p_eff = n_ls_ + 1;  // number of d dims with non-zero K_d
    K_ij_full_.clear();
    K_ij_full_.resize(p_eff * (p_eff + 1) / 2);

    // Fill diagonal slots (i == i) with K_{ii} from the probes above.
    for (std::size_t i = 0; i < p_eff; ++i) {
        K_ij_full_[ijFlatIndex(i, i)] = std::move(K_dd_diag[i]);
    }

    // Fill off-diagonal pairs via polarisation. `second` is reused.
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(p_eff); ++i) {
        for (Eigen::Index j = i + 1; j < static_cast<Eigen::Index>(p_eff);
             ++j) {
            Eigen::VectorXd sum_dir = Eigen::VectorXd::Zero(p_sex);
            sum_dir(i) = 1.0;
            sum_dir(j) = 1.0;
            first.resize(0, 0);
            second.resize(0, 0);
            gpr.assembleDirectionalCovarianceDerivatives(
                gpr.getRMatrix(), gpr.getRIndices(), uDdim, sum_dir, first,
                second);
            if (second.size() == 0) {
                invalidate();
                return false;
            }
            second = gpr.symmetricMatrixInTrainingFactorLayout(second);
            // K_{ij} = 0.5 * (second - K_{ii} - K_{jj})
            EigenMatrix Kij =
                0.5 * (second -
                       K_ij_full_[ijFlatIndex(static_cast<std::size_t>(i),
                                              static_cast<std::size_t>(i))] -
                       K_ij_full_[ijFlatIndex(static_cast<std::size_t>(j),
                                              static_cast<std::size_t>(j))]);
            K_ij_full_[ijFlatIndex(static_cast<std::size_t>(i),
                                   static_cast<std::size_t>(j))] =
                std::move(Kij);
        }
    }

    // z_d = K^{-1} K_d alpha_star for d = 0..n_ls.
    // A shape mismatch asserts inside the product ("invalid matrix product").
    const Eigen::Index n_alpha = alpha_star_.size();
    auto square_factor = [n_alpha](const EigenMatrix& block) {
        return block.rows() == n_alpha && block.cols() == n_alpha;
    };
    if (n_alpha <= 0 || K_d_.size() != p_eff ||
        K_ij_full_.size() != p_eff * (p_eff + 1) / 2) {
        invalidate();
        return false;
    }
    for (std::size_t i = 0; i < p_eff; ++i) {
        if (!square_factor(K_d_[i]) ||
            !square_factor(K_ij_full_[ijFlatIndex(i, i)])) {
            invalidate();
            return false;
        }
        for (std::size_t j = i + 1; j < p_eff; ++j) {
            if (!square_factor(K_ij_full_[ijFlatIndex(i, j)])) {
                invalidate();
                return false;
            }
        }
    }
    z_.clear();
    z_.reserve(p_eff);
    for (std::size_t d = 0; d < p_eff; ++d) {
        const Eigen::VectorXd Kd_alpha = K_d_[d] * alpha_star_;
        if (!Kd_alpha.allFinite()) {
            invalidate();
            return false;
        }
        Eigen::VectorXd z_d =
            gpr.solveTrainingCovarianceInFactorLayout(Kd_alpha);
        if (z_d.size() != n_alpha || !z_d.allFinite()) {
            invalidate();
            return false;
        }
        z_.push_back(std::move(z_d));
    }

    // beta_{ij} = K^{-1} (K_i z_j + K_j z_i - K_{ij} alpha_star) for
    // each i <= j. Symmetric, so we only store upper-triangular (i<=j).
    beta_full_.clear();
    beta_full_.resize(p_eff * (p_eff + 1) / 2);
    for (std::size_t i = 0; i < p_eff; ++i) {
        for (std::size_t j = i; j < p_eff; ++j) {
            const auto& K_ij = K_ij_full_[ijFlatIndex(i, j)];
            Eigen::VectorXd rhs;
            if (i == j) {
                rhs = 2.0 * (K_d_[i] * z_[i]) - K_ij * alpha_star_;
            } else {
                rhs = K_d_[i] * z_[j] + K_d_[j] * z_[i] - K_ij * alpha_star_;
            }
            if (!rhs.allFinite()) {
                invalidate();
                return false;
            }
            Eigen::VectorXd beta_ij =
                gpr.solveTrainingCovarianceInFactorLayout(rhs);
            if (beta_ij.size() != n_alpha || !beta_ij.allFinite()) {
                invalidate();
                return false;
            }
            beta_full_[ijFlatIndex(i, j)] = std::move(beta_ij);
        }
    }

    // Keep the partial-scope beta_ for callers that read it; populate
    // beta_[0..n_ls] as (0, d) pairs per its API contract.
    beta_.clear();
    beta_.reserve(p_eff);
    for (std::size_t d = 0; d < p_eff; ++d) {
        beta_.push_back(beta_full_[ijFlatIndex(0, d)]);
    }

    valid_ = true;
    return true;
}

void TCovSecondOrder::applyCorrection(const GaussianProcessRegression& gpr,
                                      Observation& image1)
{
    if (!valid_) return;
    if (gpr.sexpat_cov_func == nullptr) return;
    if (gpr.getRMatrix().size() == 0) return;

    const Index_t N_im = static_cast<Index_t>(image1.R.rows());
    const Index_t D = static_cast<Index_t>(image1.R.cols());
    if (N_im == 0) return;

    // Build R_mod + R_mod_ind from image1.R using the same stacked layout
    // that calculatePotential uses. Row layout:
    //   [R_im (energy block, 0..N_im-1),
    //    R_im (d=1 block, N_im..2*N_im-1),
    //    ...,
    //    R_im (d=D block, D*N_im..(D+1)*N_im-1)]
    // Column 0 of K_out will contain the energy prediction coefficients,
    // cols N_im..2*N_im-1 the d=1 gradient coefficients, etc.
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    const Eigen::Index n_ls = static_cast<Eigen::Index>(n_ls_);
    const Eigen::Index p_sex = 1 + n_ls;
    const Eigen::Index m_q = R_mod.rows();

    // Build cross-cov k_star(x*, X) between training and query (the
    // full sexpat+const kernel; same as calculatePotential's KK without
    // permutation). We reuse evaluateCovarianceMatrix for this.
    EigenMatrix k_star;
    gpr.evaluateCovarianceMatrix(gpr.getRMatrix(), R_mod, gpr.getRIndices(),
                                 R_mod_ind, k_star);
    k_star = gpr.rowsInTrainingFactorLayout(k_star);

    // Build directional cross-cov derivatives at the query for each
    // theta_d and for the sum-directions (e_i + e_j) needed by the
    // polarisation identity. One directional probe per d returns BOTH
    // first and second derivatives; the second output is the diagonal
    // d^2 k / d theta_d^2 (x*, X). The sum-direction probes then supply
    // the off-diagonal pairs via 0.5 * (d^2 k/d(e_i+e_j)^2 - k_{ii} - k_{jj}).
    const std::size_t p_eff = n_ls_ + 1;
    std::vector<EigenMatrix> dk_cross(p_eff);                     // k_d (first)
    std::vector<EigenMatrix> dk2_cross(p_eff * (p_eff + 1) / 2);  // k_{ij}
    for (Eigen::Index d = 0; d <= n_ls; ++d) {
        Eigen::VectorXd e_d = Eigen::VectorXd::Zero(p_sex);
        e_d(d) = 1.0;
        const std::size_t du = static_cast<std::size_t>(d);
        EigenMatrix diag_second;
        TCovSecondOrder::assembleCrossCovDirectional(
            gpr, R_mod, R_mod_ind, e_d, &dk_cross[du], &diag_second);
        dk_cross[du] = gpr.rowsInTrainingFactorLayout(dk_cross[du]);
        diag_second = gpr.rowsInTrainingFactorLayout(diag_second);
        dk2_cross[ijFlatIndex(du, du)] = std::move(diag_second);
    }
    for (Eigen::Index i = 0; i <= n_ls; ++i) {
        for (Eigen::Index j = i + 1; j <= n_ls; ++j) {
            Eigen::VectorXd sum_dir = Eigen::VectorXd::Zero(p_sex);
            sum_dir(i) = 1.0;
            sum_dir(j) = 1.0;
            EigenMatrix sum_second;
            TCovSecondOrder::assembleCrossCovDirectional(
                gpr, R_mod, R_mod_ind, sum_dir, nullptr, &sum_second);
            sum_second = gpr.rowsInTrainingFactorLayout(sum_second);
            // k_{ij} = 0.5 * (sum_second - k_{ii} - k_{jj})
            const auto& k_ii = dk2_cross[ijFlatIndex(
                static_cast<std::size_t>(i), static_cast<std::size_t>(i))];
            const auto& k_jj = dk2_cross[ijFlatIndex(
                static_cast<std::size_t>(j), static_cast<std::size_t>(j))];
            dk2_cross[ijFlatIndex(static_cast<std::size_t>(i),
                                  static_cast<std::size_t>(j))] =
                0.5 * (sum_second - k_ii - k_jj);
        }
    }

    // Full quadratic-form accumulation with H_inv over all (i, j) pairs
    // i, j in {0..n_ls}. For i == j the coefficient is 0.5 * H_inv(i,i);
    // for i != j, the symmetric pair (i,j) + (j,i) contributes
    // 2 * 0.5 * H_inv(i,j) = H_inv(i,j). Noise dim is omitted (A3 proves
    // all cross-cov log_sn derivatives are zero).
    Eigen::VectorXd corr = Eigen::VectorXd::Zero(m_q);

    const Eigen::Index n_alpha = alpha_star_.size();
    if (n_alpha <= 0 || z_.size() != p_eff ||
        beta_full_.size() != dk2_cross.size() || dk_cross.size() != p_eff ||
        H_inv_.rows() < p_sex || H_inv_.cols() < p_sex ||
        k_star.rows() != n_alpha || k_star.cols() != m_q) {
        return;
    }
    for (std::size_t d = 0; d < p_eff; ++d) {
        if (z_[d].size() != n_alpha || dk_cross[d].rows() != n_alpha ||
            dk_cross[d].cols() != m_q ||
            beta_full_[ijFlatIndex(d, d)].size() != n_alpha) {
            return;
        }
    }

    // Pre-compute the m_q-length inner-product row vectors for each d:
    //   z_dot_k[d][e][q] = z_[e]^T * dk_cross[d].col(q)
    std::vector<std::vector<Eigen::RowVectorXd>> z_dot_k(p_eff);
    for (std::size_t d = 0; d < p_eff; ++d) {
        z_dot_k[d].resize(p_eff);
        for (std::size_t e = 0; e < p_eff; ++e) {
            z_dot_k[d][e] = z_[e].transpose() * dk_cross[d];
        }
    }
    // k_star^T * beta_{ij}: row vector per upper-triangular pair
    std::vector<Eigen::RowVectorXd> kstar_dot_beta(p_eff * (p_eff + 1) / 2);
    for (std::size_t i = 0; i < p_eff; ++i) {
        for (std::size_t j = i; j < p_eff; ++j) {
            kstar_dot_beta[ijFlatIndex(i, j)] =
                beta_full_[ijFlatIndex(i, j)].transpose() * k_star;
        }
    }

    // Accumulate d^2 mu / d theta_i d theta_j contributions.
    //   d^2 mu / d theta_i d theta_j (x*) =
    //       k_{ij}(x*)^T alpha_star
    //     - k_i(x*)^T z_j  -  k_j(x*)^T z_i
    //     + k_star(x*)^T beta_{ij}
    // corr[q] = sum_{i<=j} coeff_{ij} * d2mu_{ij}(x*[q])
    // where coeff_{ii} = 0.5 * H_inv(i,i) and coeff_{ij}_{i<j} = H_inv(i,j).
    for (std::size_t i = 0; i < p_eff; ++i) {
        for (std::size_t j = i; j < p_eff; ++j) {
            const Eigen::Index ii = static_cast<Eigen::Index>(i);
            const Eigen::Index jj = static_cast<Eigen::Index>(j);
            Eigen::RowVectorXd kij_dot_a =
                alpha_star_.transpose() * dk2_cross[ijFlatIndex(i, j)];
            Eigen::RowVectorXd d2_ij = kij_dot_a - z_dot_k[i][j] -
                                       z_dot_k[j][i] +
                                       kstar_dot_beta[ijFlatIndex(i, j)];
            const double coeff =
                (i == j) ? 0.5 * H_inv_(ii, jj) : H_inv_(ii, jj);
            corr += coeff * d2_ij.transpose();
        }
    }

    // Trust-region cap on the Taylor correction (TR2 in
    // python/tests/test_sympy_laplace_trust_region.py): if the
    // correction exceeds tau * |MAP|, fall back to bare MAP for that
    // component. tau < 1 guarantees the corrected gradient stays in
    // the same hemisphere as MAP -- so dimer acquisition decisions
    // don't flip sign even with the (capped) Bayesian correction.
    // Conn-Gould-Toint 2000 trust-region technique applied to the
    // Bayesian Taylor expansion. No-op in the well-conditioned
    // regime (PET-MAD-scale, TR3); active in the small-data regime
    // (CuH2-scale, TR4).
    auto cap = [](double map_val, double corr_val) {
        // Quiet NaN must not reach fabs. Caller also skips this when the
        // MAP energy is non-finite and has already zeroed the gradient.
        if (!std::isfinite(map_val) || !std::isfinite(corr_val)) return 0.0;
        const double bound = TCovSecondOrder::kTrustTau * std::fabs(map_val);
        if (std::fabs(corr_val) <= bound) return corr_val;
        return std::copysign(bound, corr_val);
    };
    // corr is m_q = N_im * (D + 1) entries: first N_im are energy, next
    // N_im are gradient-dim-1, ..., last N_im are gradient-dim-D. Add
    // element-wise to image1.E (RowVector, size N_im) and image1.G
    // (N_im x D), with per-component trust-region cap.
    const Eigen::Index n_im = static_cast<Eigen::Index>(N_im);
    const Eigen::Index n_d = static_cast<Eigen::Index>(D);
    const Eigen::Index index_max = std::numeric_limits<Eigen::Index>::max();
    // Check the product before multiplying: signed overflow is undefined.
    if (n_im <= 0 || n_d < 0 || n_d > index_max - 1 ||
        n_im > index_max / (n_d + 1)) {
        return;
    }
    const Eigen::Index expected = n_im * (n_d + 1);
    if (m_q != expected || corr.size() != expected) return;
    if (image1.E.rows() < 1 || image1.E.cols() < n_im) return;
    const bool gradients_ok = image1.G.rows() >= n_im && image1.G.cols() >= n_d;
    for (Index_t i = 0; i < N_im; ++i) {
        if (!std::isfinite(image1.E(0, i))) {
            if (gradients_ok) image1.G.row(i).setZero();
            continue;
        }
        const Eigen::Index iq = static_cast<Eigen::Index>(i);
        if (iq < 0 || iq >= corr.size()) continue;
        image1.E(0, i) += cap(image1.E(0, i), corr(iq));
    }
    if (!gradients_ok) return;
    for (Index_t d = 0; d < D; ++d) {
        for (Index_t i = 0; i < N_im; ++i) {
            if (!std::isfinite(image1.E(0, i))) continue;
            const double component = image1.G(i, d);
            if (!std::isfinite(component)) {
                image1.G(i, d) = 0.0;
                continue;
            }
            const Eigen::Index idx = (static_cast<Eigen::Index>(d) + 1) * n_im +
                                     static_cast<Eigen::Index>(i);
            if (idx < 0 || idx >= corr.size()) continue;
            image1.G(i, d) += cap(component, corr(idx));
        }
    }
}

}  // namespace laplace
}  // namespace gpr
