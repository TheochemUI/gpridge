// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Cholesky decomposition entrypoints for the training covariance.
// decomposeCovarianceMatrixScalapack assembles the training kernel
// directly into the BLACS block-cyclic buffer consumed by pdpotrf.

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../auxiliary/InverseDistanceDescriptor.h"
#include "../GaussianProcessRegression.h"
#include "../PhaseTimers.h"
#include "Helpers.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#ifdef GPR_LINALG_SLATE
#include "../../linalg/SlateKernels.h"
#endif
#endif

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace gpr {

namespace {
template <typename DerivedA, typename DerivedB>
bool exactEigenArrayMatch(const Eigen::MatrixBase<DerivedA>& a,
                          const Eigen::MatrixBase<DerivedB>& b)
{
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    if (a.size() == 0) return true;
    return (a - b).cwiseAbs().maxCoeff() == 0.0;
}

void fillConservativeVariance(Observation& image)
{
    const Eigen::Index n = image.R.rows();
    const Eigen::Index dof = image.R.cols();
    const double inf = std::numeric_limits<double>::infinity();
    image.E.resize(1, n);
    image.E.setConstant(inf);
    image.G.resize(n, dof);
    image.G.setConstant(inf);
}

void clampPosteriorVarianceDiagonal(Eigen::VectorXd& variance,
                                    const Eigen::VectorXd& prior_diag)
{
    for (Eigen::Index i = 0; i < variance.size(); ++i) {
        const double prior = (i < prior_diag.size()) ? prior_diag(i) : 1.0;
        const double roundoff = std::numeric_limits<double>::epsilon() *
                                std::max(1.0, std::abs(prior));
        if (!std::isfinite(variance(i))) {
            variance(i) = std::numeric_limits<double>::infinity();
        } else if (variance(i) < 0.0) {
            variance(i) = (std::abs(variance(i)) <= roundoff)
                              ? 0.0
                              : std::numeric_limits<double>::infinity();
        }
    }
}

template <typename Emit>
bool assembleHssvdDualKernelEntries(const Eigen::MatrixXd& qtil,
                                    const std::vector<Eigen::MatrixXd>& jtil,
                                    const double magn,
                                    const double const_sigma2, Emit&& emit)
{
    const Eigen::Index ntrain = qtil.rows();
    const Eigen::Index dfeat = qtil.cols();
    const Eigen::Index dof = jtil.empty() ? 0 : jtil.front().cols();
    if (ntrain <= 0 || dfeat <= 0 || dof <= 0 ||
        static_cast<Eigen::Index>(jtil.size()) != ntrain)
        return false;
    for (const auto& J: jtil)
        if (J.rows() != dfeat || J.cols() != dof) return false;

    for (Eigen::Index i = 0; i < ntrain; ++i) {
        const Eigen::MatrixXd& Ji = jtil[static_cast<std::size_t>(i)];
        for (Eigen::Index j = i; j < ntrain; ++j) {
            const Eigen::MatrixXd& Jj = jtil[static_cast<std::size_t>(j)];
            const Eigen::RowVectorXd r = qtil.row(i) - qtil.row(j);
            const double k = magn * std::exp(-r.squaredNorm());
            const double kee = const_sigma2 + k;
            emit(i, j, kee);
            emit(j, i, kee);

            Eigen::VectorXd ri_dot(dof);
            Eigen::VectorXd rj_dot(dof);
            for (Eigen::Index c = 0; c < dof; ++c) {
                ri_dot(c) = r.dot(Ji.col(c));
                rj_dot(c) = r.dot(Jj.col(c));

                const Eigen::Index row_ic = ntrain + c * ntrain + i;
                const Eigen::Index row_jc = ntrain + c * ntrain + j;
                const double force_i_energy_j = -2.0 * k * ri_dot(c);
                const double energy_i_force_j = 2.0 * k * rj_dot(c);
                emit(row_ic, j, force_i_energy_j);
                emit(j, row_ic, force_i_energy_j);
                emit(i, row_jc, energy_i_force_j);
                emit(row_jc, i, energy_i_force_j);
            }

            for (Eigen::Index c = 0; c < dof; ++c) {
                const Eigen::Index row_ic = ntrain + c * ntrain + i;
                for (Eigen::Index d = 0; d < dof; ++d) {
                    const Eigen::Index row_jd = ntrain + d * ntrain + j;
                    const double force_force =
                        2.0 * k * Ji.col(c).dot(Jj.col(d)) -
                        4.0 * k * ri_dot(c) * rj_dot(d);
                    emit(row_ic, row_jd, force_force);
                    emit(row_jd, row_ic, force_force);
                }
            }
        }
    }
    return true;
}
}  // namespace

bool GaussianProcessRegression::hasTrainingCholeskyFactor(
    Eigen::Index expected_rows) const noexcept
{
    const Eigen::Index n = expected_rows;
    if (n <= 0) return false;
    if (L.rows() == n && L.cols() == n) return true;
#ifdef GPR_LINALG_SCALAPACK
    if (training_cholesky_is_distributed_) {
        const auto& st = gpr::linalg::DistributedState::instance();
        return st.cached_L_owned_by(this) &&
               st.cached_n() == static_cast<int>(n);
    }
#endif
    return false;
}

bool GaussianProcessRegression::parkTrainingCholeskyFactor()
{
#ifdef GPR_LINALG_SCALAPACK
    if (!training_cholesky_is_distributed_) return false;
    auto& state = gpr::linalg::DistributedState::instance();
    auto snapshot = state.take_cached_L(this);
    if (!snapshot.valid()) return false;
    parked_training_cholesky_ = std::move(snapshot);
    return true;
#else
    return false;
#endif
}

bool GaussianProcessRegression::activateMaterializedPosterior()
{
    if (hasReusableHssvdPosterior() || rff_replaces_exact_) return true;
    if (!is_decomposed_succesfully || a.size() != R_matrix.rows()) {
        return false;
    }
    if (hasTrainingCholeskyFactor(R_matrix.rows())) {
        return true;
    }
#ifdef GPR_LINALG_SCALAPACK
    if (!training_cholesky_is_distributed_ ||
        parked_training_cholesky_.order != R_matrix.rows()) {
        return false;
    }
    auto snapshot = std::move(parked_training_cholesky_);
    parked_training_cholesky_.clear();
    return gpr::linalg::DistributedState::instance().restore_cached_L(
        std::move(snapshot), this);
#else
    return false;
#endif
}

void GaussianProcessRegression::claimActiveTrainingCholeskyFactor()
{
#ifdef GPR_LINALG_SCALAPACK
    if (!training_cholesky_is_distributed_) return;
    auto& state = gpr::linalg::DistributedState::instance();
    if (state.has_cached_L() &&
        state.cached_n() == static_cast<int>(R_matrix.rows()) &&
        state.cached_L_is_unowned()) {
        state.claim_cached_L(this);
    }
#endif
}

void GaussianProcessRegression::clearHssvdBasisState()
{
    hssvd_basis_valid_ = false;
    hssvd_dual_kernel_ = false;
    descriptor_predictor_ready_ = false;
    hssvd_variance_calibration_factor_ = 1.0;
    hssvd_mean_feat_.resize(0);
    hssvd_l_feat_.resize(0);
    hssvd_feature_basis_.resize(0, 0);
    hssvd_train_qtil_.resize(0, 0);
    hssvd_train_jtil_.clear();
    hssvd_dual_predict_weights_.resize(0);
    hssvd_dual_force_jacobian_weights_.resize(0, 0);
    hssvd_dual_alpha_k_prepared_ = SexpatCF::PreparedAlphaK{};
    hssvd_p_.resize(0);
    hssvd_append_x_.resize(0, 0);
    hssvd_append_x_ind_.resize(0);
    hssvd_append_signature_.resize(0);
    hssvd_append_state_valid_ = false;
    hssvd_full_data_cache_x_.resize(0, 0);
    hssvd_full_data_cache_x_ind_.resize(0);
    hssvd_full_data_cache_y_.resize(0);
    hssvd_full_data_cache_signature_.resize(0);
    hssvd_full_data_cache_valid_ = false;
    hssvd_objective_basis_valid_ = false;
    hssvd_objective_pending_covariance_.resize(0, 0);
    hssvd_objective_alpha_.resize(0);
    hssvd_objective_trace_basis_.resize(0, 0);
    hssvd_objective_trace_weighted_basis_.resize(0, 0);
    hssvd_objective_trace_inv_noise_ = 0.0;
    hssvd_objective_trace_direct_inverse_ = false;
    hssvd_trace_basis_ = nullptr;
    hssvd_trace_weighted_basis_ = nullptr;
    hssvd_trace_inv_noise_ = 0.0;
    hssvd_trace_direct_inverse_ = false;
}

void GaussianProcessRegression::updateStableBasisAppendState(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& signature)
{
    hssvd_append_x_ = x;
    hssvd_append_x_ind_ = x_ind;
    hssvd_append_signature_ = signature;
    hssvd_append_state_valid_ = true;
}

bool GaussianProcessRegression::hssvdFullDataCacheMatches(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, const Eigen::VectorXd& signature,
    bool include_targets) const
{
    if (!hssvd_full_data_cache_valid_ || !hssvd_basis_valid_ ||
        !hssvd_dual_kernel_)
        return false;
    if (!exactEigenArrayMatch(hssvd_full_data_cache_x_, x)) return false;
    if (!exactEigenArrayMatch(hssvd_full_data_cache_x_ind_, x_ind))
        return false;
    if (!exactEigenArrayMatch(hssvd_full_data_cache_signature_, signature))
        return false;
    return !include_targets ||
           exactEigenArrayMatch(hssvd_full_data_cache_y_, y);
}

void GaussianProcessRegression::updateHssvdFullDataCache(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, const Eigen::VectorXd& signature)
{
    hssvd_full_data_cache_x_ = x;
    hssvd_full_data_cache_x_ind_ = x_ind;
    hssvd_full_data_cache_y_ = y;
    hssvd_full_data_cache_signature_ = signature;
    hssvd_full_data_cache_valid_ = true;
}

bool GaussianProcessRegression::tryUpdateStableBasisAppend(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& signature, double sv_abs_tol)
{
    ScopedPhaseTimer factorization_timer(PhaseTimers::factorization_seconds);
    if (!hssvd_basis_valid_ || !hssvd_dual_kernel_ ||
        !hssvd_append_state_valid_ || x.rows() <= hssvd_append_x_.rows() ||
        x.rows() != x_ind.rows() || x.cols() != hssvd_append_x_.cols() ||
        hssvd_append_x_.rows() != hssvd_append_x_ind_.rows())
        return false;
    if (hssvd_dual_randomized_sketch_ > 0) return false;

    if (signature.size() != hssvd_append_signature_.size()) return false;
    if (signature.size() > 0 &&
        (signature - hssvd_append_signature_).cwiseAbs().maxCoeff() > 0.0)
        return false;

    const Eigen::Index D_cart = x.cols() - 1;
    if (D_cart <= 0) return false;
    const Eigen::Index repeat = D_cart + 1;
    if (x.rows() % repeat != 0 || hssvd_append_x_.rows() % repeat != 0)
        return false;
    const Eigen::Index old_images = hssvd_append_x_.rows() / repeat;
    const Eigen::Index new_images = x.rows() / repeat;
    const Eigen::Index delta_images = new_images - old_images;
    if (old_images <= 0 || delta_images <= 0) return false;

    for (Eigen::Index block = 0; block < repeat; ++block) {
        const Eigen::Index old_start = block * old_images;
        const Eigen::Index new_start = block * new_images;
        if ((x.block(new_start, 0, old_images, x.cols()) -
             hssvd_append_x_.block(old_start, 0, old_images,
                                   hssvd_append_x_.cols()))
                .cwiseAbs()
                .maxCoeff() > 0.0)
            return false;
        if ((x_ind.segment(new_start, old_images) -
             hssvd_append_x_ind_.segment(old_start, old_images))
                .cwiseAbs()
                .maxCoeff() > 0.0)
            return false;
    }

    EigenMatrix x_app(delta_images * repeat, x.cols());
    Eigen::VectorXd x_app_ind(delta_images * repeat);
    for (Eigen::Index block = 0; block < repeat; ++block) {
        const Eigen::Index src = block * new_images + old_images;
        const Eigen::Index dst = block * delta_images;
        x_app.block(dst, 0, delta_images, x.cols()) =
            x.block(src, 0, delta_images, x.cols());
        x_app_ind.segment(dst, delta_images) = x_ind.segment(src, delta_images);
    }

    EigenMatrix cross;
    evaluateCovarianceMatrix(hssvd_append_x_, x_app, hssvd_append_x_ind_,
                             x_app_ind, cross, /*serial_per_rank=*/true);
    EigenMatrix new_kernel;
    evaluateTrainingCovarianceMatrix(x_app, x_app_ind, new_kernel,
                                     /*serial_per_rank=*/true);
    if (lik_gaussian != nullptr && new_kernel.rows() == new_kernel.cols())
        new_kernel.diagonal().array() -= lik_gaussian->getSigma2();

    StableBasisND appended_basis;
    appended_basis.setChopNoiseVariance(
        (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2);
    if (!appended_basis.factorizeKernelAppend(
            hssvd_basis_, cross, new_kernel,
            /*sv_rtol=*/std::sqrt(std::numeric_limits<double>::epsilon()),
            sv_abs_tol, hssvd_dual_chop_tol_))
        return false;

    Eigen::VectorXi source_for_target(x.rows());
    const Eigen::Index old_nobs = hssvd_append_x_.rows();
    for (Eigen::Index block = 0; block < repeat; ++block) {
        for (Eigen::Index i = 0; i < old_images; ++i) {
            source_for_target(block * new_images + i) =
                static_cast<int>(block * old_images + i);
        }
        for (Eigen::Index i = 0; i < delta_images; ++i) {
            source_for_target(block * new_images + old_images + i) =
                static_cast<int>(old_nobs + block * delta_images + i);
        }
    }
    if (!appended_basis.permuteObservationRows(source_for_target)) return false;

    hssvd_basis_ = std::move(appended_basis);
    hssvd_basis_valid_ = true;
    hssvd_dual_kernel_ = true;
    hssvd_dual_predict_weights_.resize(0);
    hssvd_p_.resize(0);
    updateStableBasisAppendState(x, x_ind, signature);
    ++hssvd_append_updates_for_testing_;
    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: rank-block append old_images="
                << old_images << " new_images=" << new_images
                << " rank=" << hssvd_basis_.rank()
                << " cond=" << hssvd_basis_.conditionNumber() << ".\n";
    }
    return true;
}

/**
 * @brief Build the HS-SVD stable basis (#87) from the real training set.
 *
 * Maps the production SexpatCF gradient-enhanced kernel onto the StableBasisND
 * Mercer/eigen-form, proven equivalent in scripts/derive_hssvd_sexpat_equiv.py.
 *
 * The covariance input @p x is the repetitive-coordinate matrix produced by
 * AuxiliaryFunctionality::assembleMatrixOfRepetitiveCoordinates(R, x, ind) from
 * the training positions R (N_im configs x D_cart Cartesian DOF). Its layout is
 * BLOCK-major:
 *   - shape: (N_im * (D_cart + 1)) rows x (D_cart + 1) columns;
 *   - block b (rows b*N_im .. (b+1)*N_im-1) holds all N_im positions again;
 *     block 0 is the energy observations, blocks 1..D_cart the gradient
 *     components;
 *   - columns 0..D_cart-1 are the position; the LAST column (index D_cart) is
 *     the constant derivative index b, NOT a coordinate.
 * Hence the unique training configs are rows 0..N_im-1 (block 0), and a config
 * position is x.block(i, 0, 1, D_cart) -- the head, dropping the index column.
 *
 * For each config we form the inverse-distance descriptors q and Jacobian
 * dq/dx (InverseDistanceDescriptor::computeWithJacobian), map the per-pairtype
 * SexpatCF length scales to standardized unit-shape descriptors, and call the
 * affine-span stable-basis factorization with overall_scale = magnSigma2. Sets
 * hssvd_basis_valid_ on success; returns false (leaving it invalid, caller
 * falls back to Cholesky) on any shape or configuration mismatch.
 */
bool GaussianProcessRegression::buildDualDescriptors(
    const EigenMatrix& x, Eigen::VectorXd& l_feat,
    Eigen::RowVectorXd& mean_feat, Eigen::MatrixXd& Q,
    std::vector<Eigen::MatrixXd>& jac) const
{
    if (sexpat_cov_func == nullptr) return false;
    const Eigen::Index D_cart = x.cols() - 1;
    if (D_cart <= 0) return false;
    const Eigen::Index repeat = D_cart + 1;
    if (x.rows() % repeat != 0) return false;
    const Eigen::Index N_im = x.rows() / repeat;
    if (N_im <= 0) return false;
    const std::vector<int> feat_pt =
        InverseDistanceDescriptor::featurePairtypes(atoms_config);
    const auto& ls = sexpat_cov_func->getLengthScaleRef();  // 1 x n_pt
    const Eigen::Index dfeat = static_cast<Eigen::Index>(feat_pt.size());
    if (dfeat <= 0) return false;
    l_feat.resize(dfeat);
    for (Eigen::Index k = 0; k < dfeat; ++k) {
        const int pt = feat_pt[static_cast<std::size_t>(k)];
        if (pt < 0 || pt >= ls.size()) return false;
        const double l = *(ls.data() + pt);
        if (!(l > 0.0)) return false;
        l_feat(k) = l;
    }

    // Descriptors q and Jacobian dq/dx per config. Block 0 (rows 0..N_im-1)
    // holds the positions; the position is the first D_cart columns (the last
    // column is the derivative index, dropped via .head(D_cart)).
    Q.resize(N_im, dfeat);
    jac.assign(static_cast<std::size_t>(N_im), Eigen::MatrixXd());
    for (Eigen::Index i = 0; i < N_im; ++i) {
        Coord xr = x.block(i, 0, 1, D_cart);  // (1 x D_cart) position
        Eigen::VectorXd q;
        EigenMatrix J;
        InverseDistanceDescriptor::computeWithJacobian(xr, atoms_config, q, J);
        if (q.size() != dfeat || J.rows() != dfeat || J.cols() != D_cart)
            return false;
        Q.row(i) = q.transpose();
        jac[static_cast<std::size_t>(i)] = J;
    }

    // Input standardization for the Mercer expansion. The production SexpatCF
    // kernel (SexpatCF.cpp: dist_sq = sum_p two_inv_l2_p (dq_p)^2 with
    // two_inv_l2 = 2/l_p^2, then k = magn exp(-0.5 dist_sq)) is
    //   K = magn * prod_k exp(-(1/l_k^2) (q_k - q'_k)^2)
    //     = magn * prod_k exp(-eps_k^2 (q_k - q'_k)^2),  eps_k = 1/l_k.
    // (NOT 1/(sqrt(2) l_k): the 2/l^2 convention cancels the 0.5, so the shape
    // is 1/l, verified against the assembled C in StableBasisNDTest.) That
    // value is identical on standardized q~_k = (q_k - mean_k)/l_k with the
    // UNIT shape eps~ = 1 (the q-q' difference is mean-shift invariant and the
    // l_k scaling cancels eps_k). The Fasshauer-McCourt Hermite-Mercer basis is
    // centred at the origin with an O(1) Gaussian weight, so feeding raw offset
    // inverse-distance descriptors with a large eps under-resolves the kernel;
    // standardizing returns the data to the convergent regime WITHOUT changing
    // the represented kernel. The gradient feature uses the chain rule
    // dq~/dx = (1/l_k) dq/dx, so the Jacobian rows scale by 1/l_k.
    mean_feat = Q.colwise().mean();
    for (Eigen::Index i = 0; i < N_im; ++i) {
        Q.row(i) = (Q.row(i) - mean_feat).array() / l_feat.transpose().array();
        Eigen::MatrixXd& J = jac[static_cast<std::size_t>(i)];
        for (Eigen::Index k = 0; k < dfeat; ++k)
            J.row(k) /= l_feat(k);
    }
    return true;
}
bool GaussianProcessRegression::factorizeStableBasisFromTraining(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    hssvd_dual_predict_weights_.resize(0);
    hssvd_p_.resize(0);
    auto fail = [&]() {
        clearHssvdBasisState();
        return false;
    };
    if (sexpat_cov_func == nullptr) return fail();
    // x has D_cart+1 columns (position + derivative-index column); the last
    // column is the index, so the Cartesian DOF per config is one fewer.
    const Eigen::Index D_cart = x.cols() - 1;
    if (D_cart <= 0) return fail();
    const Eigen::Index repeat =
        D_cart + 1;  // energy block + D_cart grad blocks
    if (x.rows() % repeat != 0) return fail();
    const Eigen::Index N_im = x.rows() / repeat;  // unique training configs
    if (N_im <= 0) return fail();

    // Per-feature length scale l_k = the pairtype length scale (= per-pairtype
    // descriptor std; setHyperparameters sets the SexpatCF length scale to the
    // training descriptor std -- the standard input normalization).
    Eigen::VectorXd l_feat;
    Eigen::RowVectorXd mean_feat;
    Eigen::MatrixXd Q;
    std::vector<Eigen::MatrixXd> jac;
    if (!buildDualDescriptors(x, l_feat, mean_feat, Q, jac)) return fail();
    const Eigen::Index dfeat = l_feat.size();
    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: descriptors built configs=" << N_im
                << " cart_dim=" << D_cart << " features=" << dfeat << ".\n";
    }
    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: descriptors standardized.\n";
    }

    const double magn = sexpat_cov_func->getMagnSigma2();
    constexpr double hssvd_kernel_target_rel_tol = 1.0e-6;
    const double total_sigma2 =
        (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2;
    const double posterior_shrinkage_tol = hssvd_kernel_target_rel_tol;
    const double hssvd_sv_abs_tol =
        (total_sigma2 > 0.0 && posterior_shrinkage_tol > 0.0 &&
         posterior_shrinkage_tol < 1.0)
            ? std::sqrt(total_sigma2 * posterior_shrinkage_tol /
                        (1.0 - posterior_shrinkage_tol))
            : 0.0;

    const Eigen::VectorXd hssvd_signature = incrementalCholeskySignature();
    if (tryUpdateStableBasisAppend(x, x_ind, hssvd_signature,
                                   hssvd_sv_abs_tol)) {
        hssvd_mean_feat_ = mean_feat;
        hssvd_l_feat_ = l_feat;
        hssvd_feature_basis_.resize(0, 0);
        hssvd_train_qtil_ = Q;
        hssvd_train_jtil_ = jac;
        return true;
    }

    EigenMatrix kernel;
#ifdef GPR_LINALG_SCALAPACK
    bool assembled_distributed = false;
    auto& st = linalg::DistributedState::instance();
    st.initialize(static_cast<int>(repeat));
    if (st.nprocs() > 1) {
        // The HS-SVD rank cut is trajectory-sensitive, so production uses the
        // same covariance contract as the dense path while distributing the
        // block work through evaluateTrainingCovarianceMatrix.
        evaluateTrainingCovarianceMatrix(x, x_ind, kernel,
                                         /*serial_per_rank=*/false);
        if (lik_gaussian != nullptr && kernel.rows() == kernel.cols())
            kernel.diagonal().array() -= lik_gaussian->getSigma2();
        assembled_distributed = kernel.rows() == kernel.cols() &&
                                kernel.rows() == x.rows() && kernel.allFinite();
        if (assembled_distributed)
            ++distributed_hssvd_dual_kernel_assemblies_for_testing_;
    }
    if (!assembled_distributed) {
        evaluateTrainingCovarianceMatrix(x, x_ind, kernel,
                                         /*serial_per_rank=*/false);
        if (lik_gaussian != nullptr && kernel.rows() == kernel.cols())
            kernel.diagonal().array() -= lik_gaussian->getSigma2();
    }
#else
    evaluateTrainingCovarianceMatrix(x, x_ind, kernel,
                                     /*serial_per_rank=*/false);
    if (lik_gaussian != nullptr && kernel.rows() == kernel.cols())
        kernel.diagonal().array() -= lik_gaussian->getSigma2();
#endif
    if (kernel.rows() <= 0 || kernel.rows() != kernel.cols() ||
        !kernel.allFinite())
        return fail();
    // Marchildon-Zingg principled nugget on the dual kernel HS-SVD factorizes
    // (complements the SV cap, orthogonal to it). The lik noise was removed
    // above, so this regularizes the bare gradient-enhanced kernel. Off unless
    // principled_nugget_ is configured (GPRSetup / applyConfigToGP).
    if (principled_nugget_) {
        const double kappa = (kappa_max_ > 1.0)
                                 ? kappa_max_
                                 : gpr::detail::principledKappaMaxDefault();
        (void)gpr::detail::applyPrincipledDiagonalNugget(
            kernel, N_im, D_cart, kappa,
            /*gradient_enhanced=*/true);
    }
    clearHssvdBasisState();
    // Relative singular-value cutoff for the stable-basis truncation. The
    // legacy 1e-13 sat at the float64 noise floor: the marginal retained mode
    // was within BLAS-blocking precision (~1e-13) of the keep/drop threshold,
    // so the number of retained modes -- and hence the basis -- changed with
    // the BLAS thread count (the kernel gemm rounds differently when blocked),
    // tipping the saddle search into a different basin (system 16: barrier 0.99
    // at BLAS<=2 vs 0.166 at BLAS=4). sqrt(eps) places the cutoff far above
    // that noise floor so the rank decision is reduction-order invariant, and
    // it bounds the retained basis condition number at 1/sqrt(eps) = kappa_max
    // (the same principled machine-epsilon bound as the Marchildon-Zingg
    // nugget); modes below it are genuine sub-precision noise that 1/S would
    // otherwise amplify.
    const double hssvd_sv_rtol =
        std::sqrt(std::numeric_limits<double>::epsilon());
    hssvd_basis_.setChopNoiseVariance(total_sigma2);
    const char* hssvd_dual_driver = "eigen";
    bool hssvd_dual_factorized = false;
    if (hssvd_dual_randomized_sketch_ > 0) {
        ++hssvd_full_factorizations_for_testing_;
        hssvd_basis_.factorizeKernelRandomized(
            kernel, hssvd_dual_randomized_sketch_, /*n_power_iter=*/2,
            /*sv_rtol=*/hssvd_sv_rtol, hssvd_sv_abs_tol, hssvd_dual_chop_tol_);
        hssvd_dual_driver = "randomized";
        hssvd_dual_factorized = true;
    }
#ifdef GPR_LINALG_SCALAPACK
    else if (linalg::DistributedState::instance().nprocs() > 1 &&
             hssvd_basis_.factorizeKernelDistributed(
                 kernel, /*sv_rtol=*/hssvd_sv_rtol, hssvd_sv_abs_tol,
                 hssvd_dual_chop_tol_)) {
        ++hssvd_full_factorizations_for_testing_;
        ++distributed_hssvd_dual_kernel_factorizations_for_testing_;
        hssvd_dual_driver = hssvd_basis_.lastKernelFactorizeDriver();
        hssvd_dual_factorized = true;
    }
#endif
    else if (hssvd_dual_lapack_rrr_ &&
             hssvd_basis_.factorizeKernelLapackRrr(
                 kernel, /*sv_rtol=*/hssvd_sv_rtol, hssvd_sv_abs_tol,
                 hssvd_dual_chop_tol_)) {
        ++hssvd_full_factorizations_for_testing_;
        hssvd_dual_driver = hssvd_basis_.usedLapackRrrValueRange()
                                ? "lapack_rrr_range"
                                : "lapack_rrr";
        hssvd_dual_factorized = true;
    } else {
        ++hssvd_full_factorizations_for_testing_;
        hssvd_basis_.factorizeKernel(kernel, /*sv_rtol=*/hssvd_sv_rtol,
                                     hssvd_sv_abs_tol, hssvd_dual_chop_tol_);
        hssvd_dual_factorized = true;
    }
    if (hssvd_dual_factorized && hssvd_basis_.rank() > 0) {
        hssvd_mean_feat_ = mean_feat;
        hssvd_l_feat_ = l_feat;
        hssvd_train_qtil_ = Q;
        hssvd_train_jtil_ = jac;
        hssvd_dual_kernel_ = true;
        hssvd_basis_valid_ = true;
        updateStableBasisAppendState(x, x_ind, hssvd_signature);
        if (report_level >= 2) {
            log_man << "HS-SVD stable basis: dual kernel factorize done rank="
                    << hssvd_basis_.rank()
                    << " basis=" << hssvd_basis_.numBasis()
                    << " cond=" << hssvd_basis_.conditionNumber()
                    << " sv_abs_tol=" << hssvd_sv_abs_tol
                    << " sv_chop_tol=" << hssvd_dual_chop_tol_
                    << " dual_sketch=" << hssvd_dual_randomized_sketch_
                    << " dual_driver=" << hssvd_dual_driver << ".\n";
        }
        return true;
    }

    const Eigen::MatrixXd feature_basis = StableBasisND::affineSpanBasis(Q);
    if (feature_basis.cols() <= 0) {
        if (report_level >= 2) {
            log_man << "HS-SVD stable basis: skipped because the standardized "
                       "descriptor affine span has zero numerical rank.\n";
        }
        return fail();
    }
    Eigen::MatrixXd U;
    Eigen::MatrixXd train_residuals;
    StableBasisND::projectToAffineSpan(Q, feature_basis, U, train_residuals);
    std::vector<Eigen::MatrixXd> jac_tangent(static_cast<std::size_t>(N_im));
    std::vector<Eigen::MatrixXd> jac_normal(static_cast<std::size_t>(N_im));
    for (Eigen::Index i = 0; i < N_im; ++i) {
        const Eigen::MatrixXd& J = jac[static_cast<std::size_t>(i)];
        jac_tangent[static_cast<std::size_t>(i)] =
            feature_basis.transpose() * J;
        jac_normal[static_cast<std::size_t>(i)] =
            J - feature_basis * jac_tangent[static_cast<std::size_t>(i)];
    }
    const Eigen::VectorXd eps =
        Eigen::VectorXd::Constant(feature_basis.cols(), 1.0);
    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: affine span rank="
                << feature_basis.cols()
                << " residual_norm=" << train_residuals.norm() << ".\n";
    }

    // alpha (Gaussian-weight scale) and max_degree are O(1) Mercer-expansion
    // knobs (validated in StableBasisNDTest); graded truncation above the obs
    // count. overall_scale = magnSigma2. component_major matches the GP's
    // [E ; G column-major] target / a_unpermuted layout.
    // Adaptive Chebyshev chopping (doi:10.1145/2998442) selects the Mercer
    // total degree from E_D = prod_k sqrt(lambda_0k) *
    // (max_k sqrt(r_k))^D. The tensor set has C(r + D, D) graded modes; with
    // normal-derivative blocks the design has nobs * (dfeat + 1) rows, so
    // unrepresentable expansions are rejected before multi-index enumeration.
    constexpr int hssvd_degree_cap = 80;
    if (feature_basis.cols() > std::numeric_limits<int>::max()) {
        if (report_level >= 2) {
            log_man << "HS-SVD stable basis: skipped affine_rank="
                    << feature_basis.cols()
                    << " because the span rank exceeds the matrix "
                       "index limit.\n";
        }
        return fail();
    }
    const int affine_rank_int = static_cast<int>(feature_basis.cols());
    const int requested_hssvd_max_degree = StableBasisND::autoMaxDegree(
        eps, /*alpha=*/1.0, affine_rank_int, hssvd_kernel_target_rel_tol,
        hssvd_degree_cap);
    const Eigen::Index nobs_hssvd = x.rows();
    const Eigen::Index matrix_entry_limit =
        nobs_hssvd > 0 ? std::numeric_limits<int>::max() / nobs_hssvd
                       : std::numeric_limits<int>::max();
    const Eigen::Index augmented_blocks = dfeat + 1;
    const Eigen::Index mode_entry_limit =
        augmented_blocks > 0 ? matrix_entry_limit / augmented_blocks : 0;
    const Eigen::Index mode_limit =
        std::max<Eigen::Index>(1, std::min(mode_entry_limit, nobs_hssvd));
    const int hssvd_max_degree = StableBasisND::capMaxDegreeByModeCount(
        affine_rank_int, requested_hssvd_max_degree, mode_limit);
    if (hssvd_max_degree <= 0) {
        if (report_level >= 2) {
            log_man << "HS-SVD stable basis: skipped features=" << dfeat
                    << " affine_rank=" << feature_basis.cols()
                    << " because the augmented affine design has no "
                       "representable Mercer modes under the column budget.\n";
        }
        return fail();
    }
    if (StableBasisND::gradedModeCountExceedsLimit(
            affine_rank_int, hssvd_max_degree, mode_entry_limit)) {
        if (report_level >= 2) {
            log_man << "HS-SVD stable basis: skipped features=" << dfeat
                    << " affine_rank=" << feature_basis.cols()
                    << " max_degree=" << hssvd_max_degree
                    << " because the augmented affine design exceeds the "
                       "matrix index limit.\n";
        }
        return fail();
    }

    const int hssvd_initial_sketch =
        (nobs_hssvd > 1)
            ? static_cast<int>(std::min<Eigen::Index>(
                  (nobs_hssvd + 1) / 2, std::numeric_limits<int>::max()))
            : 0;

    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: factorize start magnSigma2=" << magn
                << " max_degree=" << hssvd_max_degree
                << " requested_degree=" << requested_hssvd_max_degree
                << " mode_limit=" << mode_limit
                << " sv_abs_tol=" << hssvd_sv_abs_tol
                << " sketch=" << hssvd_initial_sketch << ".\n";
    }
    ++hssvd_full_factorizations_for_testing_;
    hssvd_basis_.factorizeGPCartesianAffine(
        U, eps, /*alpha=*/1.0, magn, hssvd_max_degree, jac_tangent, jac_normal,
        /*component_major=*/true, /*sv_rtol=*/hssvd_sv_rtol,
        /*sketch_size=*/hssvd_initial_sketch, /*n_power_iter=*/2,
        /*mode_prune_rtol=*/1e-13, hssvd_sv_abs_tol);
    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: factorize done rank="
                << hssvd_basis_.rank() << " basis=" << hssvd_basis_.numBasis()
                << ".\n";
    }
    // Store the descriptor standardization for the cancellation-free predict.
    hssvd_mean_feat_ = mean_feat;
    hssvd_l_feat_ = l_feat;
    hssvd_feature_basis_ = feature_basis;
    hssvd_basis_valid_ = true;
    return true;
}

bool GaussianProcessRegression::assembleHssvdDualTrainingKernel(
    const Eigen::MatrixXd& qtil, const std::vector<Eigen::MatrixXd>& jtil,
    EigenMatrix& kernel) const
{
    kernel.resize(0, 0);
    if (sexpat_cov_func == nullptr || qtil.rows() <= 0 || qtil.cols() <= 0 ||
        static_cast<Eigen::Index>(jtil.size()) != qtil.rows())
        return false;

    const Eigen::Index ntrain = qtil.rows();
    const Eigen::Index dfeat = qtil.cols();
    const Eigen::Index dof = jtil.empty() ? 0 : jtil.front().cols();
    if (dof <= 0) return false;
    for (const auto& J: jtil)
        if (J.rows() != dfeat || J.cols() != dof) return false;

    const Eigen::Index repeat = dof + 1;
    const Eigen::Index nobs = ntrain * repeat;
    kernel = EigenMatrix::Zero(nobs, nobs);

    auto emit = [&](const Eigen::Index row, const Eigen::Index col,
                    const double value) { kernel(row, col) = value; };
    const bool ok = assembleHssvdDualKernelEntries(
        qtil, jtil, sexpat_cov_func->getMagnSigma2(),
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0, emit);
    return ok && kernel.allFinite();
}

#ifdef GPR_LINALG_SCALAPACK
bool GaussianProcessRegression::assembleHssvdDualTrainingKernelDistributed(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    std::vector<double>& kernel_dist, int desc[9], int& nobs)
{
    kernel_dist.clear();
    std::fill(desc, desc + 9, 0);
    nobs = 0;
    if (sexpat_cov_func == nullptr || x.rows() <= 0 || x.cols() <= 0 ||
        x_ind.size() != x.rows())
        return false;
    if (x.rows() > std::numeric_limits<int>::max()) return false;
    nobs = static_cast<int>(x.rows());
    if (nobs <= 0) return false;

    auto& st = linalg::DistributedState::instance();
    const int tile_size = static_cast<int>(x_ind.maxCoeff()) + 1;
    st.initialize(tile_size);
    prepareTrainingPermutation(x_ind);
    if (!hasTrainingPermutation()) return false;
    if (tile_size <= 0 || nobs % tile_size != 0) return false;

    const EigenMatrix x_tiled = permuteTrainingRows(x);
    const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
    const Eigen::VectorXd tile_ind = x_ind_tiled.head(tile_size);
    Eigen::VectorXd tile_uDdim;
    extractUniqueIndices(tile_ind, tile_uDdim);

    st.make_desc(nobs, nobs, desc);
    const int local_rows = st.local_rows(nobs);
    const int local_cols = st.local_cols(nobs);
    kernel_dist.assign(static_cast<std::size_t>(local_rows) *
                           static_cast<std::size_t>(local_cols),
                       0.0);

    auto owns_any_entry = [&](const int row_start, const Index_t row_count,
                              const int col_start, const Index_t col_count) {
        for (Index_t local_j = 0; local_j < col_count; ++local_j) {
            const int global_j = col_start + static_cast<int>(local_j);
            for (Index_t local_i = 0; local_i < row_count; ++local_i) {
                const int global_i = row_start + static_cast<int>(local_i);
                if (st.owns_global_entry(global_i, global_j)) return true;
            }
        }
        return false;
    };

    const Index_t n_tiles = static_cast<Index_t>(nobs / tile_size);
    EigenMatrix tile_cov;
    EigenMatrix tile_temp;
    for (Index_t obs_i = 0; obs_i < n_tiles; ++obs_i) {
        const int row_start = static_cast<int>(obs_i * tile_size);
        const EigenMatrix x_tile_i = x_tiled.middleRows(row_start, tile_size);
        for (Index_t obs_j = 0; obs_j < n_tiles; ++obs_j) {
            const int col_start = static_cast<int>(obs_j * tile_size);
            if (!owns_any_entry(row_start, tile_size, col_start, tile_size))
                continue;

            const EigenMatrix x_tile_j =
                x_tiled.middleRows(col_start, tile_size);
            tile_cov.resize(tile_size, tile_size);
            tile_cov.setZero();

            applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind,
                                         tile_uDdim, tile_ind, tile_uDdim,
                                         *sexpat_cov_func, tile_temp, false);
            tile_cov.noalias() += tile_temp;
            if (const_cov_fun != nullptr) {
                applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind,
                                             tile_uDdim, tile_ind, tile_uDdim,
                                             *const_cov_fun, tile_temp, false);
                tile_cov.noalias() += tile_temp;
            }

            for (int local_j = 0; local_j < tile_size; ++local_j) {
                const int global_j = col_start + local_j;
                for (int local_i = 0; local_i < tile_size; ++local_i) {
                    const int global_i = row_start + local_i;
                    if (!st.owns_global_entry(global_i, global_j)) continue;
                    const int dist_i = st.local_index_for_global(
                        global_i, st.block_size(), st.myrow(), st.nprow());
                    const int dist_j = st.local_index_for_global(
                        global_j, st.block_size(), st.mycol(), st.npcol());
                    kernel_dist[static_cast<std::size_t>(dist_i) +
                                static_cast<std::size_t>(dist_j) *
                                    static_cast<std::size_t>(local_rows)] =
                        tile_cov(local_i, local_j);
                }
            }
        }
    }
    const bool ok = !kernel_dist.empty() && desc[2] == nobs && desc[3] == nobs;
    const bool finite =
        std::all_of(kernel_dist.begin(), kernel_dist.end(),
                    [](double value) { return std::isfinite(value); });
    if (ok && finite) ++distributed_hssvd_dual_kernel_assemblies_for_testing_;
    return ok && finite;
}
#endif

bool GaussianProcessRegression::refreshFullDataPosteriorHssvd()
{
    if (!use_hssvd_backend_ || R_matrix.rows() <= 0 ||
        R_indices.rows() != R_matrix.rows() ||
        energy_and_gradient.size() != R_matrix.rows())
        return false;

    // The full-data posterior refresh is a clean boundary after the SCG
    // objective. Drop any Cholesky-trace objective state the objective left so
    // the prediction / Laplace paths rebuild their own factors instead of
    // reusing a stale SCG factor.
    hssvd_objective_trace_via_cholesky_ = false;

    prepareTrainingPermutation(R_indices);
    const Eigen::VectorXd hssvd_signature = incrementalCholeskySignature();
    const bool basis_cache_matches = hssvdFullDataCacheMatches(
        R_matrix, R_indices, energy_and_gradient, hssvd_signature,
        /*include_targets=*/false);
    const bool posterior_cache_matches =
        basis_cache_matches &&
        hssvdFullDataCacheMatches(R_matrix, R_indices, energy_and_gradient,
                                  hssvd_signature,
                                  /*include_targets=*/true);
    const bool posterior_weights_valid =
        hssvd_basis_valid_ && hssvd_basis_.rank() > 0 &&
        hssvd_p_.size() == hssvd_basis_.rank() &&
        (!hssvd_dual_kernel_ ||
         hssvd_dual_predict_weights_.size() == hssvd_basis_.numObs());
    if (posterior_cache_matches && posterior_weights_valid) return true;

    if (basis_cache_matches) {
#ifdef GPR_LINALG_SCALAPACK
        auto& st = linalg::DistributedState::instance();
        st.invalidate_L();
        st.invalidate_inv();
#endif
        C.resize(0, 0);
        L.resize(0, 0);
        b.resize(0);
        incremental_cholesky_cache_valid_ = false;
#ifdef GPR_LINALG_SCALAPACK
        training_cholesky_is_distributed_ = false;
#endif
        is_training_cov_matrix_evaluated = false;

        refreshPosteriorWeights(energy_and_gradient);
        updateHssvdFullDataCache(R_matrix, R_indices, energy_and_gradient,
                                 hssvd_signature);
        return hssvd_basis_valid_ && hssvd_basis_.rank() > 0 &&
               hssvd_p_.size() == hssvd_basis_.rank();
    }

    if (!factorizeStableBasisFromTraining(R_matrix, R_indices)) return false;
    if (!hssvd_dual_kernel_) return false;
    maybeDiagnoseHssvd();

#ifdef GPR_LINALG_SCALAPACK
    auto& st = linalg::DistributedState::instance();
    st.invalidate_L();
    st.invalidate_inv();
#endif
    C.resize(0, 0);
    L.resize(0, 0);
    b.resize(0);
    incremental_cholesky_cache_valid_ = false;
#ifdef GPR_LINALG_SCALAPACK
    training_cholesky_is_distributed_ = false;
#endif
    is_training_cov_matrix_evaluated = false;

    refreshPosteriorWeights(energy_and_gradient);
    updateHssvdFullDataCache(R_matrix, R_indices, energy_and_gradient,
                             hssvd_signature);
    return hssvd_basis_valid_ && hssvd_basis_.rank() > 0 &&
           hssvd_p_.size() == hssvd_basis_.rank();
}

void GaussianProcessRegression::predictPotentialHssvd(Observation& image1)
{
    if (hssvd_dual_kernel_) {
        predictPotentialHssvdDual(image1);
        return;
    }

    // Cancellation-free HS-SVD prediction: energy mu_E(x*) = A_E(x*) c and the
    // Cartesian force d mu_E/dx via the chain rule, with c folded into the
    // reduced coeff hssvd_p_ (predictEnergy/predictGradient consume p, never
    // forming the large alpha). The query descriptor is standardized the SAME
    // way the basis was built (q~ = (q-mean)/l), and the descriptor Jacobian is
    // scaled by 1/l so dmu_E/dx = sum_j (dmu_E/dq~_j) (J(x*)_{j,:}/l_j).
    const Eigen::Index N_im = image1.R.rows();
    const Eigen::Index D = image1.R.cols();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    image1.E.resize(1, N_im);
    image1.G.resize(N_im, D);

    Eigen::MatrixXd Qtil(N_im, dfeat);
    std::vector<Eigen::MatrixXd> Jtil(static_cast<std::size_t>(N_im));
    for (Eigen::Index i = 0; i < N_im; ++i) {
        Coord xr = image1.R.row(i);
        Eigen::VectorXd q;
        EigenMatrix J;
        InverseDistanceDescriptor::computeWithJacobian(xr, atoms_config, q, J);
        for (Eigen::Index k = 0; k < dfeat; ++k)
            Qtil(i, k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
        Eigen::MatrixXd Js = J;  // dfeat x D
        for (Eigen::Index k = 0; k < dfeat; ++k)
            Js.row(k) /= hssvd_l_feat_(k);
        Jtil[static_cast<std::size_t>(i)] = Js;
    }

    Eigen::MatrixXd Uq;
    Eigen::MatrixXd Rq;
    StableBasisND::projectToAffineSpan(Qtil, hssvd_feature_basis_, Uq, Rq);

    const Eigen::VectorXd muE = hssvd_basis_.predictEnergyAffine(
        Uq, Rq, hssvd_p_);  // N_im (standardized)
    const Eigen::MatrixXd Gdesc = hssvd_basis_.predictGradientAffine(
        Uq, Rq, hssvd_feature_basis_, hssvd_p_);  // N_im x dfeat

    // Return STANDARDIZED predictions; calculatePotentialDispatched applies the
    // single un-normalization E = y_scale_*E~ + y_mean_, grad = y_scale_*grad~.
    // Applying y_scale_ here too double-counted it whenever output
    // normalization was active (y_scale_ != 1), shrinking the predicted forces
    // by a factor of y_scale_ and derailing the dimer step / trust geometry.
    for (Eigen::Index i = 0; i < N_im; ++i) {
        image1.E(0, i) = muE(i);
        const Eigen::MatrixXd& Js = Jtil[static_cast<std::size_t>(i)];
        for (Eigen::Index c = 0; c < D; ++c) {
            double g = 0.0;
            for (Eigen::Index k = 0; k < dfeat; ++k)
                g += Gdesc(i, k) * Js(k, c);
            image1.G(i, c) = g;
        }
    }
    ++num_of_potential_calls;
}

void GaussianProcessRegression::predictPotentialHssvdDual(Observation& image1)
{
    const Eigen::Index N_im = image1.R.rows();
    const Eigen::Index D = image1.R.cols();

    const double const_sigma2 =
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
    const bool sexpat_only_kernel =
        sexpat_cov_func != nullptr &&
        std::abs(const_sigma2) <= std::numeric_limits<double>::epsilon();
    const bool alpha_k_layout =
        D >= 0 && R_matrix.rows() > 0 &&
        R_matrix.rows() == hssvd_dual_predict_weights_.size() && (D + 1) > 0 &&
        R_matrix.rows() % (D + 1) == 0;
    if (use_alpha_k_predict_mean_ && sexpat_only_kernel && alpha_k_layout) {
        const Eigen::Index num_train_pts = R_matrix.rows() / (D + 1);
        Eigen::VectorXd mu_E_out = Eigen::VectorXd::Zero(N_im);
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
            mu_G_out = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                     Eigen::RowMajor>::Zero(N_im, D);
        if (hssvd_dual_alpha_k_prepared_.valid &&
            hssvd_dual_alpha_k_prepared_.num_train == num_train_pts &&
            hssvd_dual_alpha_k_prepared_.dof == D) {
            sexpat_cov_func->predictMeanAlphaKPrepared(
                hssvd_dual_alpha_k_prepared_, image1.R, mu_E_out, mu_G_out);
        } else {
            sexpat_cov_func->predictMeanAlphaK(
                R_matrix.topRows(num_train_pts), image1.R,
                hssvd_dual_predict_weights_.head(num_train_pts),
                hssvd_dual_predict_weights_, mu_E_out, mu_G_out);
        }

        // Standardized output; calculatePotentialDispatched un-normalizes once.
        image1.E.resize(1, N_im);
        image1.E = mu_E_out.transpose();
        image1.G.resize(N_im, D);
        image1.G = mu_G_out;
        ++num_of_potential_calls;
        return;
    }

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    EigenMatrix Kstar;
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, Kstar,
                             /*serial_per_rank=*/true);
    const Eigen::VectorXd EG_R =
        Kstar.transpose() * hssvd_dual_predict_weights_;

    // Standardized output; calculatePotentialDispatched un-normalizes once.
    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(EG_R.data(), N_im);
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        EG_R.data() + N_im, N_im, D);
    ++num_of_potential_calls;
}

bool GaussianProcessRegression::calculateMeanHessianVectorHssvd(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector) const
{
    ++hssvd_hessian_vector_calls_for_testing_;
    const auto add_physical_prior = [&]() {
        if (zblPriorMeanActive())
            hessian_vector += priors::ZBLPriorMean::applyHessianPairs(
                zbl_prior_mean_->hessianPairs(R.row(0)), direction);
        return hessian_vector.allFinite();
    };
    if (hssvd_dual_kernel_) {
        if (!calculateMeanHessianVectorHssvdDual(R, direction, hessian_vector))
            return false;
        return add_physical_prior();
    }

    if (!use_hssvd_backend_ || !hssvd_basis_valid_ || hssvd_p_.size() == 0 ||
        hssvd_mean_feat_.size() == 0 || R.rows() != 1 ||
        direction.size() != R.cols())
        return false;

    const Eigen::Index dfeat = hssvd_l_feat_.size();
    Coord xr = R.row(0);
    Eigen::VectorXd q;
    EigenMatrix J;
    EigenMatrix HJ_direction;
    InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
        xr, atoms_config, direction, q, J, HJ_direction);

    Eigen::MatrixXd Qtil(1, dfeat);
    Eigen::MatrixXd Dqtil(1, dfeat);
    Eigen::MatrixXd Jtil = J;
    Eigen::MatrixXd HJtil = HJ_direction;
    for (Eigen::Index k = 0; k < dfeat; ++k) {
        Qtil(0, k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
        Jtil.row(k) /= hssvd_l_feat_(k);
        HJtil.row(k) /= hssvd_l_feat_(k);
        Dqtil(0, k) = Jtil.row(k).dot(direction);
    }

    Eigen::MatrixXd Uq;
    Eigen::MatrixXd Rq;
    StableBasisND::projectToAffineSpan(Qtil, hssvd_feature_basis_, Uq, Rq);
    const Eigen::MatrixXd tangent_direction = Dqtil * hssvd_feature_basis_;
    const Eigen::MatrixXd residual_direction =
        Dqtil - tangent_direction * hssvd_feature_basis_.transpose();

    const Eigen::MatrixXd Gdesc = hssvd_basis_.predictGradientAffine(
        Uq, Rq, hssvd_feature_basis_, hssvd_p_);
    const Eigen::MatrixXd Hdesc_direction =
        hssvd_basis_.predictGradientHessianVectorAffine(
            Uq, Rq, hssvd_feature_basis_, tangent_direction, residual_direction,
            hssvd_p_);

    hessian_vector = Jtil.transpose() * Hdesc_direction.row(0).transpose() +
                     HJtil.transpose() * Gdesc.row(0).transpose();
    hessian_vector *= y_scale_;
    return add_physical_prior();
}

std::vector<int> GaussianProcessRegression::selectHssvdLocalActiveSet(
    const Coord& R, const int active_set_size) const
{
    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = R.cols();
    if (active_set_size <= 0 || ntrain <= 0 || active_set_size >= ntrain ||
        R.rows() != 1 || dfeat <= 0 || hssvd_mean_feat_.size() != dfeat)
        return {};

    Coord xr = R.row(0);
    Eigen::VectorXd q;
    EigenMatrix J;
    InverseDistanceDescriptor::computeWithJacobian(xr, atoms_config, q, J);
    if (q.size() != dfeat || J.rows() != dfeat || J.cols() != dof) return {};

    Eigen::RowVectorXd qtil(dfeat);
    for (Eigen::Index k = 0; k < dfeat; ++k) {
        if (!(hssvd_l_feat_(k) > 0.0)) return {};
        qtil(k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
    }

    std::vector<double> distances(static_cast<std::size_t>(ntrain),
                                  std::numeric_limits<double>::infinity());
    std::vector<int> order(static_cast<std::size_t>(ntrain));
    std::iota(order.begin(), order.end(), 0);
    for (Eigen::Index i = 0; i < ntrain; ++i) {
        distances[static_cast<std::size_t>(i)] =
            (hssvd_train_qtil_.row(i) - qtil).squaredNorm();
    }

    const int cap = std::min<int>(active_set_size, static_cast<int>(ntrain));
    std::partial_sort(
        order.begin(), order.begin() + cap, order.end(), [&](int a, int b) {
            const double da = distances[static_cast<std::size_t>(a)];
            const double db = distances[static_cast<std::size_t>(b)];
            if (da == db) return a < b;
            return da < db;
        });
    order.resize(static_cast<std::size_t>(cap));
    std::sort(order.begin(), order.end());
    return order;
}

std::vector<int>
GaussianProcessRegression::selectHssvdLocalActiveSetForPositions(
    const EigenMatrix& positions, const int active_set_size) const
{
    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = positions.cols();
    if (active_set_size <= 0 || ntrain <= 0 || active_set_size >= ntrain ||
        positions.rows() <= 0 || dof <= 0 || dfeat <= 0 ||
        hssvd_mean_feat_.size() != dfeat)
        return {};

    Eigen::MatrixXd query_qtil(positions.rows(), dfeat);
    for (Eigen::Index r = 0; r < positions.rows(); ++r) {
        Coord xr = positions.row(r);
        Eigen::VectorXd q;
        EigenMatrix J;
        InverseDistanceDescriptor::computeWithJacobian(xr, atoms_config, q, J);
        if (q.size() != dfeat || J.rows() != dfeat || J.cols() != dof)
            return {};
        for (Eigen::Index k = 0; k < dfeat; ++k) {
            if (!(hssvd_l_feat_(k) > 0.0)) return {};
            query_qtil(r, k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
        }
    }

    std::vector<double> distances(static_cast<std::size_t>(ntrain),
                                  std::numeric_limits<double>::infinity());
    std::vector<int> order(static_cast<std::size_t>(ntrain));
    std::iota(order.begin(), order.end(), 0);
    for (Eigen::Index i = 0; i < ntrain; ++i) {
        double best = std::numeric_limits<double>::infinity();
        for (Eigen::Index r = 0; r < query_qtil.rows(); ++r) {
            const double dist =
                (hssvd_train_qtil_.row(i) - query_qtil.row(r)).squaredNorm();
            if (dist < best) best = dist;
        }
        distances[static_cast<std::size_t>(i)] = best;
    }

    const int cap = std::min<int>(active_set_size, static_cast<int>(ntrain));
    std::partial_sort(
        order.begin(), order.begin() + cap, order.end(), [&](int a, int b) {
            const double da = distances[static_cast<std::size_t>(a)];
            const double db = distances[static_cast<std::size_t>(b)];
            if (da == db) return a < b;
            return da < db;
        });
    order.resize(static_cast<std::size_t>(cap));
    std::sort(order.begin(), order.end());
    return order;
}

bool GaussianProcessRegression::buildHssvdDualLocalModelFromSelection(
    const std::vector<int>& selected, HssvdDualLocalModel& model) const
{
    model = HssvdDualLocalModel{};
    if (selected.empty()) return false;

    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = R_matrix.cols() - 1;
    const Eigen::Index repeat = dof + 1;
    const Eigen::Index nlocal = static_cast<Eigen::Index>(selected.size());
    if (nlocal <= 0 || dof <= 0 || repeat <= 1 ||
        R_matrix.rows() != ntrain * repeat ||
        R_indices.size() != R_matrix.rows() ||
        energy_and_gradient.size() != R_matrix.rows() ||
        static_cast<Eigen::Index>(hssvd_train_jtil_.size()) != ntrain)
        return false;

    EigenMatrix local_x(nlocal * repeat, R_matrix.cols());
    Eigen::VectorXd local_ind(nlocal * repeat);
    Eigen::VectorXd local_y(nlocal * repeat);
    for (Eigen::Index block = 0; block < repeat; ++block) {
        for (Eigen::Index j = 0; j < nlocal; ++j) {
            const int selected_config = selected[static_cast<std::size_t>(j)];
            if (selected_config < 0 || selected_config >= ntrain) return false;
            const Eigen::Index src =
                block * ntrain + static_cast<Eigen::Index>(selected_config);
            const Eigen::Index dst = block * nlocal + j;
            local_x.row(dst) = R_matrix.row(src);
            local_ind(dst) = R_indices(src);
            local_y(dst) = energy_and_gradient(src);
        }
    }

    EigenMatrix local_kernel;
    auto* mutable_self = const_cast<GaussianProcessRegression*>(this);
    mutable_self->evaluateTrainingCovarianceMatrix(local_x, local_ind,
                                                   local_kernel,
                                                   /*serial_per_rank=*/true);
    if (lik_gaussian != nullptr && local_kernel.rows() == local_kernel.cols()) {
        local_kernel.diagonal().array() -= lik_gaussian->getSigma2();
    }

    // Local active-set Schur complements subtract full Kstar/Kqq blocks.
    // The active-set eigensystem therefore keeps every positive local
    // eigenmode; truncating only Ktrain makes the posterior covariance
    // algebra inconsistent. Psi remains orthonormal, so cond(Psi)=1.
    StableBasisND local_basis;
    bool factorized = false;
    if (hssvd_dual_lapack_rrr_) {
        factorized = local_basis.factorizeKernelLapackRrr(
            local_kernel, /*sv_rtol=*/0.0, /*sv_abs_tol=*/0.0,
            /*sv_chop_tol=*/0.0);
    }
    if (!factorized) {
        local_basis.factorizeKernel(local_kernel, /*sv_rtol=*/0.0,
                                    /*sv_abs_tol=*/0.0,
                                    /*sv_chop_tol=*/0.0);
        factorized = local_basis.rank() > 0;
    }
    if (!factorized || local_basis.rank() <= 0 ||
        local_basis.numObs() != local_y.size())
        return false;

    const double total_sigma2 =
        (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2;
    const StableBasisPosteriorWeights weights =
        local_basis.noisyPosteriorWeights(local_y, total_sigma2);
    if (weights.alpha.size() != local_y.size()) return false;

    model.train_x = std::move(local_x);
    model.train_indices = std::move(local_ind);
    model.basis = std::move(local_basis);
    model.train_qtil.resize(nlocal, dfeat);
    model.train_jtil.clear();
    model.train_jtil.reserve(static_cast<std::size_t>(nlocal));
    for (Eigen::Index j = 0; j < nlocal; ++j) {
        const int src = selected[static_cast<std::size_t>(j)];
        model.train_qtil.row(j) = hssvd_train_qtil_.row(src);
        model.train_jtil.push_back(
            hssvd_train_jtil_[static_cast<std::size_t>(src)]);
    }
    model.predict_weights = weights.alpha;
    model.force_jacobian_weights = Eigen::MatrixXd::Zero(nlocal, dfeat);
    for (Eigen::Index i = 0; i < nlocal; ++i) {
        const Eigen::MatrixXd& Ji =
            model.train_jtil[static_cast<std::size_t>(i)];
        if (Ji.rows() != dfeat || Ji.cols() != dof) return false;
        Eigen::RowVectorXd gi = Eigen::RowVectorXd::Zero(dfeat);
        for (Eigen::Index c = 0; c < dof; ++c) {
            const double wG = model.predict_weights(nlocal + c * nlocal + i);
            gi.noalias() += wG * Ji.col(c).transpose();
        }
        model.force_jacobian_weights.row(i) = gi;
    }
    model.config_count = nlocal;
    model.observation_count = local_y.size();
    model.condition_number = model.basis.conditionNumber();
    return true;
}

bool GaussianProcessRegression::buildHssvdDualLocalModel(
    const Coord& R, HssvdDualLocalModel& model) const
{
    return buildHssvdDualLocalModelFromSelection(
        selectHssvdLocalActiveSet(R, hssvd_local_active_set_size_), model);
}

bool GaussianProcessRegression::prepareMeanHessianVectorHssvdDualFromWeights(
    const Coord& R, const Eigen::MatrixXd& train_qtil,
    const std::vector<Eigen::MatrixXd>& train_jtil,
    const Eigen::VectorXd& predict_weights,
    const Eigen::MatrixXd& force_jacobian_weights,
    PreparedHssvdHessianVector& prepared) const
{
    const Eigen::Index ntrain = train_qtil.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = R.cols();
    if (ntrain <= 0 || dfeat <= 0 ||
        predict_weights.size() != ntrain * (dof + 1) ||
        static_cast<Eigen::Index>(train_jtil.size()) != ntrain)
        return false;

    Coord xr = R.row(0);
    Eigen::VectorXd q;
    EigenMatrix J;
    InverseDistanceDescriptor::computeWithJacobian(xr, atoms_config, q, J);
    if (q.size() != dfeat || J.rows() != dfeat || J.cols() != dof) return false;

    Eigen::RowVectorXd qtil(dfeat);
    Eigen::MatrixXd Jtil = J;
    for (Eigen::Index k = 0; k < dfeat; ++k) {
        if (!(hssvd_l_feat_(k) > 0.0)) return false;
        qtil(k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
        Jtil.row(k) /= hssvd_l_feat_(k);
    }

    const double magn = sexpat_cov_func->getMagnSigma2();
    Eigen::RowVectorXd desc_grad = Eigen::RowVectorXd::Zero(dfeat);
    Eigen::MatrixXd residuals = Eigen::MatrixXd::Zero(ntrain, dfeat);
    Eigen::VectorXd energy_kernel_weights = Eigen::VectorXd::Zero(ntrain);
    Eigen::MatrixXd prepared_force_jacobian_weights =
        Eigen::MatrixXd::Zero(ntrain, dfeat);
    Eigen::VectorXd force_kernel_weights = Eigen::VectorXd::Zero(ntrain);
    Eigen::VectorXd force_residual_dots = Eigen::VectorXd::Zero(ntrain);
    double energy_kernel_weight_sum = 0.0;
    double force_kernel_residual_dot_sum = 0.0;
    // Descriptor-space gradient and Hessian of k(r)=magn*exp(-r^T r).
    // The prepared HVP applies H_desc (J v) in matrix-free form and adds
    // (D_v J)^T grad_desc; tests/symbolic/test_hssvd_dual_hvp.py proves the
    // contraction identities.
    const bool have_force_weight_cache =
        force_jacobian_weights.rows() == ntrain &&
        force_jacobian_weights.cols() == dfeat;
    for (Eigen::Index i = 0; i < ntrain; ++i) {
        const Eigen::RowVectorXd r_row = qtil - train_qtil.row(i);
        const Eigen::VectorXd r = r_row.transpose();
        const double k = magn * std::exp(-r.squaredNorm());
        const double wE = predict_weights(i);
        residuals.row(i) = r_row;
        energy_kernel_weights(i) = wE * k;
        energy_kernel_weight_sum += energy_kernel_weights(i);
        desc_grad += wE * (-2.0 * r_row * k);

        const Eigen::MatrixXd& Ji = train_jtil[static_cast<std::size_t>(i)];
        if (Ji.rows() != dfeat || Ji.cols() != dof) return false;
        Eigen::VectorXd gi = Eigen::VectorXd::Zero(dfeat);
        if (have_force_weight_cache) {
            gi = force_jacobian_weights.row(i).transpose();
        } else {
            for (Eigen::Index c = 0; c < dof; ++c) {
                const double wG = predict_weights(ntrain + c * ntrain + i);
                gi.noalias() += wG * Ji.col(c);
            }
        }
        const double rg = r.dot(gi);
        prepared_force_jacobian_weights.row(i) = gi.transpose();
        force_kernel_weights(i) = k;
        force_residual_dots(i) = rg;
        force_kernel_residual_dot_sum += k * rg;
        desc_grad += (2.0 * gi.transpose() - 4.0 * rg * r_row) * k;
    }

    prepared.R = R;
    prepared.Jtil = std::move(Jtil);
    prepared.desc_grad = std::move(desc_grad);
    prepared.residuals = std::move(residuals);
    prepared.energy_kernel_weights = std::move(energy_kernel_weights);
    prepared.force_jacobian_weights =
        std::move(prepared_force_jacobian_weights);
    prepared.force_kernel_weights = std::move(force_kernel_weights);
    prepared.force_residual_dots = std::move(force_residual_dots);
    prepared.length_scales = hssvd_l_feat_;
    prepared.energy_kernel_weight_sum = energy_kernel_weight_sum;
    prepared.force_kernel_residual_dot_sum = force_kernel_residual_dot_sum;
    prepared.y_scale = y_scale_;
    if (zblPriorMeanActive())
        prepared.prior_hessian_pairs = zbl_prior_mean_->hessianPairs(R.row(0));
    prepared.valid = true;
    return true;
}

bool GaussianProcessRegression::prepareMeanHessianVectorHssvd(
    const Coord& R, PreparedHssvdHessianVector& prepared) const
{
    prepared = PreparedHssvdHessianVector{};
    hssvd_last_local_active_set_config_count_for_testing_ = 0;
    hssvd_last_local_active_set_observation_count_for_testing_ = 0;
    hssvd_last_local_active_set_condition_for_testing_ = 0.0;
    if (!use_hssvd_backend_ || !hssvd_basis_valid_ || !hssvd_dual_kernel_ ||
        hssvd_dual_predict_weights_.size() == 0 ||
        hssvd_train_qtil_.rows() == 0 || R.rows() != 1 ||
        sexpat_cov_func == nullptr)
        return false;

    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index dof = R.cols();
    if (hssvd_dual_predict_weights_.size() != ntrain * (dof + 1)) return false;

    HssvdDualLocalModel local_model;
    if (buildHssvdDualLocalModel(R, local_model)) {
        const bool ok = prepareMeanHessianVectorHssvdDualFromWeights(
            R, local_model.train_qtil, local_model.train_jtil,
            local_model.predict_weights, local_model.force_jacobian_weights,
            prepared);
        if (ok) {
            hssvd_last_local_active_set_config_count_for_testing_ =
                local_model.config_count;
            hssvd_last_local_active_set_observation_count_for_testing_ =
                local_model.observation_count;
            hssvd_last_local_active_set_condition_for_testing_ =
                local_model.condition_number;
        }
        return ok;
    }

    hssvd_last_local_active_set_config_count_for_testing_ = ntrain;
    hssvd_last_local_active_set_observation_count_for_testing_ =
        hssvd_dual_predict_weights_.size();
    hssvd_last_local_active_set_condition_for_testing_ =
        hssvd_basis_.conditionNumber();
    return prepareMeanHessianVectorHssvdDualFromWeights(
        R, hssvd_train_qtil_, hssvd_train_jtil_, hssvd_dual_predict_weights_,
        hssvd_dual_force_jacobian_weights_, prepared);
}

bool GaussianProcessRegression::applyMeanHessianVectorHssvd(
    const PreparedHssvdHessianVector& prepared,
    const Eigen::VectorXd& direction, Eigen::VectorXd& hessian_vector) const
{
    ++hssvd_hessian_vector_calls_for_testing_;
    Eigen::MatrixXd directions(direction.size(), 1);
    directions.col(0) = direction;
    Eigen::MatrixXd hessian_block;
    if (!applyMeanHessianBlockHssvdImpl(prepared, directions, hessian_block)) {
        return false;
    }
    hessian_vector = hessian_block.col(0);
    return hessian_vector.allFinite();
}

bool GaussianProcessRegression::applyMeanHessianBlockHssvd(
    const PreparedHssvdHessianVector& prepared,
    const Eigen::MatrixXd& directions, Eigen::MatrixXd& hessian_block) const
{
    ++hssvd_hessian_vector_calls_for_testing_;
    return applyMeanHessianBlockHssvdImpl(prepared, directions, hessian_block);
}

bool GaussianProcessRegression::applyMeanHessianBlockHssvdImpl(
    const PreparedHssvdHessianVector& prepared,
    const Eigen::MatrixXd& directions, Eigen::MatrixXd& hessian_block) const
{
    if (!prepared.valid || prepared.R.rows() != 1 ||
        directions.rows() != prepared.R.cols() || directions.cols() == 0 ||
        !directions.allFinite() || prepared.Jtil.cols() != directions.rows() ||
        prepared.desc_grad.size() != prepared.Jtil.rows() ||
        prepared.residuals.cols() != prepared.Jtil.rows() ||
        prepared.energy_kernel_weights.size() != prepared.residuals.rows() ||
        prepared.force_jacobian_weights.rows() != prepared.residuals.rows() ||
        prepared.force_jacobian_weights.cols() != prepared.Jtil.rows() ||
        prepared.force_kernel_weights.size() != prepared.residuals.rows() ||
        prepared.force_residual_dots.size() != prepared.residuals.rows() ||
        prepared.length_scales.size() != prepared.Jtil.rows())
        return false;

    const Eigen::MatrixXd vq = prepared.Jtil * directions;
    const Eigen::MatrixXd rv = prepared.residuals * vq;
    Eigen::MatrixXd desc_hv = -2.0 * prepared.energy_kernel_weight_sum * vq;
    const Eigen::VectorXd energy_coeff = 4.0 * prepared.energy_kernel_weights;
    const Eigen::MatrixXd weighted_rv =
        (rv.array().colwise() * energy_coeff.array()).matrix();
    desc_hv.noalias() += prepared.residuals.transpose() * weighted_rv;

    const Eigen::MatrixXd gv = prepared.force_jacobian_weights * vq;
    const Eigen::VectorXd force_g_scale = -4.0 * prepared.force_kernel_weights;
    const Eigen::VectorXd force_rv_scale =
        8.0 * prepared.force_kernel_weights.array() *
        prepared.force_residual_dots.array();
    const Eigen::MatrixXd force_g_coeff =
        (rv.array().colwise() * force_g_scale.array()).matrix();
    const Eigen::MatrixXd force_r_coeff =
        (gv.array().colwise() * force_g_scale.array() +
         rv.array().colwise() * force_rv_scale.array())
            .matrix();
    desc_hv.noalias() +=
        prepared.force_jacobian_weights.transpose() * force_g_coeff;
    desc_hv.noalias() += prepared.residuals.transpose() * force_r_coeff;
    desc_hv.noalias() += -4.0 * prepared.force_kernel_residual_dot_sum * vq;

    hessian_block = prepared.Jtil.transpose() * desc_hv;
    for (Eigen::Index column = 0; column < directions.cols(); ++column) {
        EigenMatrix HJ_direction;
        const Eigen::VectorXd direction = directions.col(column);
        InverseDistanceDescriptor::computeDirectionalHessian(
            prepared.R.row(0), atoms_config, direction, HJ_direction);
        if (HJ_direction.rows() != prepared.Jtil.rows() ||
            HJ_direction.cols() != directions.rows()) {
            return false;
        }
        for (Eigen::Index k = 0; k < HJ_direction.rows(); ++k)
            HJ_direction.row(k) /= prepared.length_scales(k);
        hessian_block.col(column).noalias() +=
            HJ_direction.transpose() * prepared.desc_grad.transpose();
    }
    hessian_block *= prepared.y_scale;
    if (!prepared.prior_hessian_pairs.empty())
        hessian_block += priors::ZBLPriorMean::applyHessianPairs(
            prepared.prior_hessian_pairs, directions);
    return hessian_block.allFinite();
}

bool GaussianProcessRegression::calculateMeanHessianVectorHssvdDual(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector) const
{
    if (!use_hssvd_backend_ || !hssvd_basis_valid_ || !hssvd_dual_kernel_ ||
        hssvd_dual_predict_weights_.size() == 0 ||
        hssvd_train_qtil_.rows() == 0 || R.rows() != 1 ||
        direction.size() != R.cols() || sexpat_cov_func == nullptr)
        return false;

    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = R.cols();
    if (hssvd_dual_predict_weights_.size() != ntrain * (dof + 1)) return false;

    Coord xr = R.row(0);
    Eigen::VectorXd q;
    EigenMatrix J;
    EigenMatrix HJ_direction;
    InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
        xr, atoms_config, direction, q, J, HJ_direction);
    if (q.size() != dfeat || J.rows() != dfeat || HJ_direction.rows() != dfeat)
        return false;

    Eigen::RowVectorXd qtil(dfeat);
    Eigen::MatrixXd Jtil = J;
    Eigen::MatrixXd HJtil = HJ_direction;
    for (Eigen::Index k = 0; k < dfeat; ++k) {
        qtil(k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
        Jtil.row(k) /= hssvd_l_feat_(k);
        HJtil.row(k) /= hssvd_l_feat_(k);
    }
    const Eigen::RowVectorXd vq = (Jtil * direction).transpose();

    const double magn = sexpat_cov_func->getMagnSigma2();
    Eigen::RowVectorXd desc_grad = Eigen::RowVectorXd::Zero(dfeat);
    Eigen::RowVectorXd desc_hv = Eigen::RowVectorXd::Zero(dfeat);
    const bool have_force_weight_cache =
        hssvd_dual_force_jacobian_weights_.rows() == ntrain &&
        hssvd_dual_force_jacobian_weights_.cols() == dfeat;
    for (Eigen::Index i = 0; i < ntrain; ++i) {
        const Eigen::RowVectorXd r = qtil - hssvd_train_qtil_.row(i);
        const double k = magn * std::exp(-r.squaredNorm());
        const double rv = r.dot(vq);
        const double wE = hssvd_dual_predict_weights_(i);
        desc_grad += wE * (-2.0 * r * k);
        desc_hv += wE * (-2.0 * vq + 4.0 * rv * r) * k;

        const Eigen::MatrixXd& Ji =
            hssvd_train_jtil_[static_cast<std::size_t>(i)];
        if (Ji.rows() != dfeat || Ji.cols() != dof) return false;
        if (have_force_weight_cache) {
            const Eigen::RowVectorXd gi =
                hssvd_dual_force_jacobian_weights_.row(i);
            const double rg = r.dot(gi);
            const double vg = gi.dot(vq);
            desc_grad += (2.0 * gi - 4.0 * rg * r) * k;
            desc_hv += (-4.0 * rv * gi - 4.0 * vg * r - 4.0 * rg * vq +
                        8.0 * rg * rv * r) *
                       k;
        } else {
            for (Eigen::Index c = 0; c < dof; ++c) {
                const double wG =
                    hssvd_dual_predict_weights_(ntrain + c * ntrain + i);
                const Eigen::RowVectorXd jc = Ji.col(c).transpose();
                const double a = r.dot(jc);
                const double jv = jc.dot(vq);
                desc_grad += wG * (2.0 * jc * k - 4.0 * a * r * k);
                desc_hv += wG *
                           (-4.0 * rv * jc - 4.0 * jv * r - 4.0 * a * vq +
                            8.0 * a * rv * r) *
                           k;
            }
        }
    }

    hessian_vector = Jtil.transpose() * desc_hv.transpose() +
                     HJtil.transpose() * desc_grad.transpose();
    hessian_vector *= y_scale_;
    return hessian_vector.allFinite();
}

bool GaussianProcessRegression::canUseHssvdVariance() const noexcept
{
    return use_hssvd_backend_ && hssvd_basis_valid_ &&
           (hssvd_dual_kernel_ || hssvd_basis_.hasCrossCovariance()) &&
           hssvd_basis_.rank() > 0;
}

Eigen::VectorXi GaussianProcessRegression::hssvdTrainingChannelsForQueries(
    const EigenMatrix& query_positions) const
{
    if (query_positions.rows() <= 0 || query_positions.cols() <= 0 ||
        !hssvd_basis_valid_ || hssvd_basis_.numObs() <= 0) {
        return Eigen::VectorXi();
    }

    const Eigen::Index N_im = query_positions.rows();
    const Eigen::Index D = query_positions.cols();
    if (R_matrix.cols() != D + 1 || R_matrix.rows() <= 0 ||
        R_matrix.rows() % (D + 1) != 0) {
        return Eigen::VectorXi();
    }
    const Eigen::Index ntrain = R_matrix.rows() / (D + 1);
    if (ntrain <= 0 || hssvd_basis_.numObs() != ntrain * (D + 1)) {
        return Eigen::VectorXi();
    }

    Eigen::VectorXi training_channels =
        Eigen::VectorXi::Constant(N_im * (D + 1), -1);
    constexpr double kPositionTol2 = 1e-12;
    for (Eigen::Index m = 0; m < N_im; ++m) {
        const Eigen::RowVectorXd query = query_positions.row(m);
        Eigen::Index train_config = -1;
        for (Eigen::Index t = 0; t < ntrain; ++t) {
            const double dist2 =
                (R_matrix.row(t).head(D) - query).squaredNorm();
            if (dist2 <= kPositionTol2) {
                train_config = t;
                break;
            }
        }
        if (train_config < 0) continue;

        training_channels(m) = train_config;
        for (Eigen::Index d = 0; d < D; ++d) {
            training_channels(N_im + d * N_im + m) =
                ntrain + d * ntrain + train_config;
        }
    }
    return training_channels;
}

void GaussianProcessRegression::applyHssvdTrainingRowLatentVariance(
    const EigenMatrix& query_positions, Eigen::VectorXd& VarEG_R,
    double likelihood_sigma2) const
{
    // Under the HS-SVD observation model K_r, latent training covariance is
    //   Sigma = eta2 I - eta2^2 (K_r + eta2 I)^{-1}
    // so every channel is in (0, eta2]. Dual variance uses the full dual
    // prior minus a rank-r projection and therefore leaves residual force
    // variance O(prior) even when the query is an exact training geometry.
    if (!(likelihood_sigma2 > 0.0) || !std::isfinite(likelihood_sigma2)) {
        return;
    }

    const Eigen::VectorXi training_channels =
        hssvdTrainingChannelsForQueries(query_positions);
    if (training_channels.size() == 0 ||
        VarEG_R.size() != training_channels.size()) {
        return;
    }
    // Only the channels this query actually matched are read, so the
    // diagonal is formed for those rows rather than for every observation.
    const Eigen::VectorXd inv_diag = hssvd_basis_.noisyInverseDiagonalEntries(
        training_channels, likelihood_sigma2);
    if (inv_diag.size() != training_channels.size()) return;

    for (Eigen::Index query_channel = 0;
         query_channel < training_channels.size(); ++query_channel) {
        const Eigen::Index train_channel = training_channels(query_channel);
        if (train_channel < 0) continue;
        const double q = inv_diag(query_channel);
        if (!(q > 0.0) || !std::isfinite(q)) continue;
        double latent =
            likelihood_sigma2 - likelihood_sigma2 * likelihood_sigma2 * q;
        if (!std::isfinite(latent)) continue;
        latent = std::clamp(latent, 0.0, likelihood_sigma2);
        VarEG_R(query_channel) = latent;
    }
}

void GaussianProcessRegression::applyHssvdTrainingRowLatentCovariance(
    const EigenMatrix& query_positions, EigenMatrix& covariance,
    double likelihood_sigma2) const
{
    if (!(likelihood_sigma2 > 0.0) || !std::isfinite(likelihood_sigma2)) {
        return;
    }
    const Eigen::VectorXi training_channels =
        hssvdTrainingChannelsForQueries(query_positions);
    if (training_channels.size() == 0 ||
        covariance.rows() != training_channels.size() ||
        covariance.cols() != training_channels.size()) {
        return;
    }

    const double factored_sigma2 =
        hssvd_basis_.conditionFlooredNoise(likelihood_sigma2);
    const Eigen::MatrixXd& psi = hssvd_basis_.leftSingularVectors();
    const Eigen::VectorXd& singular_values = hssvd_basis_.singularValues();
    if (!(factored_sigma2 > 0.0) || !std::isfinite(factored_sigma2) ||
        psi.rows() != hssvd_basis_.numObs() ||
        psi.cols() != singular_values.size()) {
        return;
    }
    // Stored noisy eigenvalues include the numerical diagonal jitter used to
    // condition the projection solve. Training-row statistical covariance is
    // governed by the likelihood noise, so form its shifted spectrum from
    // the latent singular values instead.
    const Eigen::ArrayXd noisy_eigenvalues =
        singular_values.array().square() + factored_sigma2;
    if (noisy_eigenvalues.size() != psi.cols() ||
        !(noisy_eigenvalues > 0.0).all() ||
        !noisy_eigenvalues.isFinite().all()) {
        return;
    }
    const double complement_weight =
        hssvd_basis_.complementWeight(factored_sigma2);
    const Eigen::ArrayXd inverse_correction =
        noisy_eigenvalues.inverse() - complement_weight;

    for (Eigen::Index row = 0; row < training_channels.size(); ++row) {
        const Eigen::Index train_row = training_channels(row);
        if (train_row < 0 || train_row >= psi.rows()) continue;
        for (Eigen::Index col = 0; col < training_channels.size(); ++col) {
            const Eigen::Index train_col = training_channels(col);
            if (train_col < 0 || train_col >= psi.rows()) continue;
            double inverse_entry =
                train_row == train_col ? complement_weight : 0.0;
            inverse_entry +=
                (psi.row(train_row).array() * inverse_correction.transpose() *
                 psi.row(train_col).array())
                    .sum();
            double latent =
                (train_row == train_col ? likelihood_sigma2 : 0.0) -
                likelihood_sigma2 * likelihood_sigma2 * inverse_entry;
            if (!std::isfinite(latent)) continue;
            if (row == col) latent = std::clamp(latent, 0.0, likelihood_sigma2);
            covariance(row, col) = latent;
        }
    }
}

void GaussianProcessRegression::calculateVarianceHssvd(Observation& image1)
{
    const Eigen::Index N_im = image1.R.rows();
    const Eigen::Index D = image1.R.cols();
    if (N_im <= 0 || D <= 0 || R_matrix.rows() <= 0 ||
        R_indices.size() != R_matrix.rows() || hssvd_basis_.rank() <= 0) {
        fillConservativeVariance(image1);
        return;
    }

    if (hssvd_dual_kernel_) {
        EigenMatrix Kstar;
        Eigen::VectorXd prior_diag;
        if (assembleHssvdDualFullCrossCovariance(image1.R, Kstar,
                                                 &prior_diag) &&
            Kstar.rows() == hssvd_basis_.numObs() &&
            Kstar.cols() == N_im * (D + 1) &&
            prior_diag.size() == Kstar.cols()) {
            {
                EigenMatrix query_rows;
                Eigen::VectorXd query_ind;
                aux::AuxiliaryFunctionality aux_layout;
                aux_layout.assembleMatrixOfRepetitiveCoordinates(
                    image1.R, query_rows, query_ind);
                if (query_rows.rows() == prior_diag.size()) {
                    priorFromKernelDiagonal(query_rows, prior_diag);
                }
            }
            const double likelihood_sigma2 = lik_gaussian->getSigma2();
            Eigen::VectorXd projected =
                hssvd_basis_.noisyRangeSelfQuadratic(Kstar, likelihood_sigma2);
            if (projected.size() == Kstar.cols() && projected.allFinite()) {
                Eigen::VectorXd VarEG_R = prior_diag - projected;
                clampPosteriorVarianceDiagonal(VarEG_R, prior_diag);
                if (!VarEG_R.allFinite()) {
                    for (Eigen::Index i = 0; i < VarEG_R.size(); ++i)
                        if (!std::isfinite(VarEG_R(i)))
                            VarEG_R(i) =
                                std::numeric_limits<double>::infinity();
                }
                applyHssvdTrainingRowLatentVariance(image1.R, VarEG_R,
                                                    likelihood_sigma2);

                const double s2 = y_scale_ * y_scale_;
                // LOO calibration factor rescales the REPORTED variance only
                // (see hssvd_variance_calibration_factor_); the threshold
                // that gates against it must stay in the model's own units.
                VarEG_R *= s2 * hssvd_variance_calibration_factor_;
                image1.E.resize(1, N_im);
                image1.E =
                    Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), N_im);
                image1.G.resize(N_im, D);
                image1.G = Eigen::Map<const Eigen::Matrix<
                    double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>(
                    VarEG_R.data() + N_im, N_im, D);
                return;
            }
        }
    }

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);
    if (R_mod.rows() != N_im * (D + 1) || R_mod_ind.size() != R_mod.rows()) {
        fillConservativeVariance(image1);
        return;
    }

    EigenMatrix Kstar;
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, Kstar,
                             /*serial_per_rank=*/true);
    if (Kstar.rows() != hssvd_basis_.numObs() || Kstar.cols() != R_mod.rows()) {
        fillConservativeVariance(image1);
        return;
    }

    EigenMatrix cov_matrix;
    evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, cov_matrix,
                                     /*serial_per_rank=*/true);
    if (cov_matrix.rows() != R_mod.rows() ||
        cov_matrix.cols() != R_mod.rows()) {
        fillConservativeVariance(image1);
        return;
    }

    const double likelihood_sigma2 = lik_gaussian->getSigma2();
    Eigen::VectorXd projected =
        hssvd_basis_.noisyRangeSelfQuadratic(Kstar, likelihood_sigma2);
    if (projected.size() != R_mod.rows()) {
        fillConservativeVariance(image1);
        return;
    }

    Eigen::VectorXd prior_diag = cov_matrix.diagonal();
    priorFromTrainingDiagonal(R_mod, prior_diag);
    Eigen::VectorXd VarEG_R = prior_diag - projected;
    clampPosteriorVarianceDiagonal(VarEG_R, prior_diag);
    if (!VarEG_R.allFinite()) {
        for (Eigen::Index i = 0; i < VarEG_R.size(); ++i)
            if (!std::isfinite(VarEG_R(i)))
                VarEG_R(i) = std::numeric_limits<double>::infinity();
    }
    applyHssvdTrainingRowLatentVariance(image1.R, VarEG_R, likelihood_sigma2);

    const double s2 = y_scale_ * y_scale_;
    // LOO calibration factor rescales the REPORTED variance only (see
    // hssvd_variance_calibration_factor_); the threshold that gates against
    // it must stay in the model's own units.
    VarEG_R *= s2 * hssvd_variance_calibration_factor_;

    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), N_im);
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + N_im, N_im, D);
}

bool GaussianProcessRegression::assembleHssvdDualCrossCovariance(
    const EigenMatrix& positions, EigenMatrix& Kstar,
    Eigen::VectorXd* prior_diag, bool energy_only) const
{
    Kstar.resize(0, 0);
    if (prior_diag != nullptr) prior_diag->resize(0);
    if ((!hssvd_dual_kernel_ && !descriptor_predictor_ready_) ||
        sexpat_cov_func == nullptr || positions.cols() <= 0 ||
        hssvd_train_qtil_.rows() <= 0 || hssvd_l_feat_.size() <= 0 ||
        hssvd_mean_feat_.size() != hssvd_l_feat_.size())
        return false;

    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index nquery = positions.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = positions.cols();
    const Eigen::Index repeat = dof + 1;
    if (nquery <= 0 || R_matrix.rows() != ntrain * repeat ||
        R_indices.size() != R_matrix.rows() ||
        static_cast<Eigen::Index>(hssvd_train_jtil_.size()) != ntrain)
        return false;

    Eigen::MatrixXd query_qtil(nquery, dfeat);
    std::vector<Eigen::MatrixXd> query_jtil(static_cast<std::size_t>(nquery));
    for (Eigen::Index m = 0; m < nquery; ++m) {
        Coord xr = positions.row(m);
        Eigen::VectorXd q;
        EigenMatrix J;
        InverseDistanceDescriptor::computeWithJacobian(xr, atoms_config, q, J);
        if (q.size() != dfeat || J.rows() != dfeat || J.cols() != dof) {
            Kstar.resize(0, 0);
            if (prior_diag != nullptr) prior_diag->resize(0);
            return false;
        }
        for (Eigen::Index k = 0; k < dfeat; ++k) {
            if (!(hssvd_l_feat_(k) > 0.0)) {
                Kstar.resize(0, 0);
                if (prior_diag != nullptr) prior_diag->resize(0);
                return false;
            }
            query_qtil(m, k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
            J.row(k) /= hssvd_l_feat_(k);
        }
        query_jtil[static_cast<std::size_t>(m)] = J;
    }

    const double magn = sexpat_cov_func->getMagnSigma2();
    const double const_sigma2 =
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
    // The query side carries one energy column per configuration and,
    // unless energy_only, dof gradient columns; the training side always
    // carries every joint row so the projection sees the whole model.
    const Eigen::Index query_cols = energy_only ? nquery : nquery * repeat;
    Kstar = EigenMatrix::Zero(ntrain * repeat, query_cols);

    if (prior_diag != nullptr) {
        prior_diag->resize(query_cols);
        prior_diag->head(nquery).setConstant(const_sigma2 + magn);
        for (Eigen::Index d = 0; d < dof && !energy_only; ++d) {
            for (Eigen::Index m = 0; m < nquery; ++m) {
                const Eigen::MatrixXd& Jq =
                    query_jtil[static_cast<std::size_t>(m)];
                (*prior_diag)(nquery + d * nquery + m) =
                    2.0 * magn * Jq.col(d).squaredNorm();
            }
        }
    }

    for (Eigen::Index m = 0; m < nquery; ++m) {
        const Eigen::MatrixXd& Jq = query_jtil[static_cast<std::size_t>(m)];
        for (Eigen::Index i = 0; i < ntrain; ++i) {
            const Eigen::MatrixXd& Ji =
                hssvd_train_jtil_[static_cast<std::size_t>(i)];
            if (Ji.rows() != dfeat || Ji.cols() != dof) {
                Kstar.resize(0, 0);
                if (prior_diag != nullptr) prior_diag->resize(0);
                return false;
            }

            const Eigen::RowVectorXd r =
                hssvd_train_qtil_.row(i) - query_qtil.row(m);
            const double k = magn * std::exp(-r.squaredNorm());
            const Eigen::VectorXd train_proj = Ji.transpose() * r.transpose();
            Kstar(i, m) = const_sigma2 + k;
            for (Eigen::Index c = 0; c < dof; ++c) {
                Kstar(ntrain + c * ntrain + i, m) = -2.0 * k * train_proj(c);
            }
            if (energy_only) continue;
            const Eigen::VectorXd query_proj = Jq.transpose() * r.transpose();
            const Eigen::MatrixXd jac_cross = Ji.transpose() * Jq;
            for (Eigen::Index d = 0; d < dof; ++d)
                Kstar(i, nquery + d * nquery + m) = 2.0 * k * query_proj(d);

            for (Eigen::Index c = 0; c < dof; ++c) {
                const Eigen::Index row = ntrain + c * ntrain + i;
                for (Eigen::Index d = 0; d < dof; ++d) {
                    Kstar(row, nquery + d * nquery + m) =
                        k * (2.0 * jac_cross(c, d) -
                             4.0 * train_proj(c) * query_proj(d));
                }
            }
        }
    }
    return Kstar.allFinite() &&
           (prior_diag == nullptr || prior_diag->allFinite());
}

void GaussianProcessRegression::calculateVarianceHssvdDual(Observation& image1)
{
    calculateVarianceHssvd(image1);
}

/**
 * @brief Emit a one-shot cond(Psi) validation line for the active HS-SVD basis.
 *
 * The stable basis is owned by refreshFullDataPosteriorHssvd(); this diagnostic
 * only reports the conditioning of that active posterior state.
 */
void GaussianProcessRegression::maybeDiagnoseHssvd()
{
    if (!use_hssvd_backend_) return;
    static bool printed = false;
    if (printed) return;  // the validation line is one-shot only
    printed = true;
    if (!hssvd_basis_valid_) {
        std::fprintf(stderr,
                     "[hssvd] stable-basis mapping unavailable; Cholesky\n");
        return;
    }
    std::fprintf(stderr, "[hssvd] cond(Psi)=%.6f rank=%d/%d nobs=%lld\n",
                 hssvd_basis_.conditionNumber(), hssvd_basis_.rank(),
                 hssvd_basis_.numBasis(),
                 static_cast<long long>(hssvd_basis_.numObs()));
}

#ifdef GPR_LINALG_SCALAPACK
bool GaussianProcessRegression::decomposeCovarianceMatrixScalapack(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    auto& st = linalg::DistributedState::instance();
    const Index_t obs_tile_size = static_cast<Index_t>(x_ind.maxCoeff()) + 1;
    st.initialize(static_cast<int>(obs_tile_size));
    st.invalidate_L();
    st.invalidate_inv();
    training_cholesky_is_distributed_ = false;

    const int n = static_cast<int>(x.rows());
    if (report_level >= 2) {
        log_man << "ScaLAPACK decompose: start rows=" << n
                << " tile=" << obs_tile_size << " ranks=" << st.nprocs()
                << ".\n";
    }
    if (obs_tile_size <= 0 || n % obs_tile_size != 0) {
        return false;
    }

    const Index_t n_obs = static_cast<Index_t>(n) / obs_tile_size;

    const int local_rows = st.local_rows(n);
    const EigenMatrix x_tiled = permuteTrainingRows(x);
    const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
    const Eigen::VectorXd tile_ind = x_ind_tiled.head(obs_tile_size);
    Eigen::VectorXd tile_uDdim;
    extractUniqueIndices(tile_ind, tile_uDdim);

    int desc[9];
    st.make_desc(n, n, desc);

    auto owns_any_entry = [&](const int row_start, const Index_t row_count,
                              const int col_start, const Index_t col_count) {
        for (Index_t local_j = 0; local_j < col_count; ++local_j) {
            const int global_j = col_start + static_cast<int>(local_j);
            for (Index_t local_i = 0; local_i < row_count; ++local_i) {
                const int global_i = row_start + static_cast<int>(local_i);
                if (st.owns_global_entry(global_i, global_j)) return true;
            }
        }
        return false;
    };

    auto add_diagonal_shift = [&](std::vector<double>& cov_dist,
                                  const double shift) {
        if (shift == 0.0) return;
        for (int i = 0; i < n; ++i) {
            if (!st.owns_global_entry(i, i)) continue;
            const int local_row_start = st.local_index_for_global(
                i, st.block_size(), st.myrow(), st.nprow());
            const int local_col_start = st.local_index_for_global(
                i, st.block_size(), st.mycol(), st.npcol());
            cov_dist[static_cast<size_t>(local_row_start) +
                     static_cast<size_t>(local_col_start) * local_rows] +=
                shift;
        }
    };

    auto diagonal_sum = [&](const std::vector<double>& cov_dist) {
        double local_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            if (!st.owns_global_entry(i, i)) continue;
            const int local_row_start = st.local_index_for_global(
                i, st.block_size(), st.myrow(), st.nprow());
            const int local_col_start = st.local_index_for_global(
                i, st.block_size(), st.mycol(), st.npcol());
            local_sum +=
                cov_dist[static_cast<size_t>(local_row_start) +
                         static_cast<size_t>(local_col_start) * local_rows];
        }

        if (st.nprocs() == 1) return local_sum;

        double global_sum = local_sum;
        linalg::ordered_sum_bcast(&global_sum, 1);
        return global_sum;
    };

    auto build_distributed_covariance = [&]() {
        std::vector<double> cov_dist(
            static_cast<size_t>(local_rows) * st.local_cols(n), 0.0);
        EigenMatrix tile_cov;
        EigenMatrix tile_temp;
        FieldMatrixd C_lik;

        for (Index_t obs_i = 0; obs_i < n_obs; ++obs_i) {
            const int row_start = static_cast<int>(obs_i * obs_tile_size);
            const EigenMatrix x_tile_i =
                x_tiled.middleRows(row_start, obs_tile_size);

            for (Index_t obs_j = 0; obs_j <= obs_i; ++obs_j) {
                const int col_start = static_cast<int>(obs_j * obs_tile_size);
                if (!owns_any_entry(row_start, obs_tile_size, col_start,
                                    obs_tile_size))
                    continue;

                const EigenMatrix x_tile_j =
                    x_tiled.middleRows(col_start, obs_tile_size);
                tile_cov.resize(obs_tile_size, obs_tile_size);
                tile_cov.setZero();

                applyCrossCovarianceFunction(
                    x_tile_i, x_tile_j, tile_ind, tile_uDdim, tile_ind,
                    tile_uDdim, *sexpat_cov_func, tile_temp, false);
                tile_cov.noalias() += tile_temp;
                applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind,
                                             tile_uDdim, tile_ind, tile_uDdim,
                                             *const_cov_fun, tile_temp, false);
                tile_cov.noalias() += tile_temp;

                if (obs_i == obs_j) {
                    lik_gaussian->evaluateTrainingCovarianceMatrix(x_tile_i,
                                                                   C_lik);
                    tile_cov += C_lik;
                }

                for (Index_t local_j = 0; local_j < obs_tile_size; ++local_j) {
                    const int global_j = col_start + static_cast<int>(local_j);
                    for (Index_t local_i = 0; local_i < obs_tile_size;
                         ++local_i) {
                        const int global_i =
                            row_start + static_cast<int>(local_i);
                        if (!st.owns_global_entry(global_i, global_j)) {
                            continue;
                        }
                        const int dist_i = st.local_index_for_global(
                            global_i, st.block_size(), st.myrow(), st.nprow());
                        const int dist_j = st.local_index_for_global(
                            global_j, st.block_size(), st.mycol(), st.npcol());
                        cov_dist[static_cast<size_t>(dist_i) +
                                 static_cast<size_t>(dist_j) * local_rows] =
                            tile_cov(local_i, local_j);
                    }
                }
            }
        }

        return cov_dist;
    };

    const std::vector<double> base_covariance = build_distributed_covariance();
    ++distributed_training_covariance_assemblies_for_testing_;
    if (report_level >= 2) {
        log_man << "ScaLAPACK decompose: covariance assembled local_rows="
                << local_rows << " local_cols=" << st.local_cols(n) << ".\n";
    }

    auto attempt_factorization = [&](const double extra_jitter) {
        std::vector<double> trial = base_covariance;
        add_diagonal_shift(trial, jitter_sigma2 + extra_jitter);

        if (use_correction_) {
            const double K_sum = diagonal_sum(trial);
            const double denom =
                1.0 / correction_eps_ - static_cast<double>(n) * n;
            if (std::abs(denom) > 1e-30) {
                const double corr = K_sum * K_sum / denom;
                add_diagonal_shift(trial, corr);
            }
        }

        if (report_level >= 2) {
            log_man << "ScaLAPACK decompose: cholesky start extra_jitter="
                    << extra_jitter << ".\n";
        }
        return linalg::cholesky_distributed(std::move(trial), desc, n, L);
    };

    if (attempt_factorization(0.0)) {
        st.claim_cached_L(this);
        if (report_level >= 2) {
            log_man << "ScaLAPACK decompose: cholesky done extra_jitter=0.\n";
        }
        C.resize(0, 0);
        is_training_cov_matrix_evaluated = true;
        training_cholesky_is_distributed_ = true;
        return true;
    }

    double rescue_jitter = std::max(jitter_sigma2, 1e-10);
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (attempt_factorization(rescue_jitter)) {
            st.claim_cached_L(this);
            if (report_level >= 2) {
                log_man << "ScaLAPACK decompose: cholesky done extra_jitter="
                        << rescue_jitter << ".\n";
            }
            C.resize(0, 0);
            is_training_cov_matrix_evaluated = true;
            training_cholesky_is_distributed_ = true;
            return true;
        }
        rescue_jitter *= 10.0;
    }

    C.resize(0, 0);
    is_training_cov_matrix_evaluated = true;
    training_cholesky_is_distributed_ = false;
    return false;
}
#endif

Eigen::VectorXd GaussianProcessRegression::incrementalCholeskySignature() const
{
    const Eigen::VectorXd sexpat_parameters =
        sexpat_cov_func ? sexpat_cov_func->combineParameters()
                        : Eigen::VectorXd{};
    const double const_sigma2 =
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
    const double likelihood_sigma2 =
        lik_gaussian ? lik_gaussian->getSigma2() : 0.0;

    Eigen::VectorXd signature(sexpat_parameters.size() + 5);
    if (sexpat_parameters.size() > 0)
        signature.head(sexpat_parameters.size()) = sexpat_parameters;
    Eigen::Index offset = sexpat_parameters.size();
    signature(offset++) = const_sigma2;
    signature(offset++) = likelihood_sigma2;
    signature(offset++) = jitter_sigma2;
    signature(offset++) = use_correction_ ? 1.0 : 0.0;
    signature(offset++) = correction_eps_;
    return signature;
}

void GaussianProcessRegression::updateIncrementalCholeskyCache(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& signature)
{
#ifdef GPR_LINALG_SCALAPACK
    auto& st = linalg::DistributedState::instance();
    if (use_correction_ || !hasTrainingPermutation() ||
        x.rows() != x_ind.rows() || !st.has_cached_L() ||
        st.cached_n() != static_cast<int>(x.rows())) {
        incremental_cholesky_cache_valid_ = false;
        return;
    }

    incremental_cholesky_x_ = permuteTrainingRows(x);
    incremental_cholesky_x_ind_ = permuteTrainingVector(x_ind);
    incremental_cholesky_signature_ = signature;
    incremental_cholesky_cache_valid_ = true;
#else
    if (use_correction_ || !hasTrainingPermutation() || L.rows() != x.rows() ||
        L.cols() != x.rows() || x.rows() != x_ind.rows()) {
        incremental_cholesky_cache_valid_ = false;
        return;
    }

    incremental_cholesky_x_ = permuteTrainingRows(x);
    incremental_cholesky_x_ind_ = permuteTrainingVector(x_ind);
    incremental_cholesky_signature_ = signature;
    incremental_cholesky_cache_valid_ = true;
#endif
}

bool GaussianProcessRegression::tryIncrementalCholeskyAppend(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
#ifdef GPR_LINALG_SCALAPACK
    return tryIncrementalCholeskyAppendScalapack(x, x_ind);
#else
    if (use_correction_ || !incremental_cholesky_cache_valid_ ||
        !hasTrainingPermutation() ||
        x.rows() <= incremental_cholesky_x_.rows() ||
        x.rows() != x_ind.rows() ||
        x.cols() != incremental_cholesky_x_.cols() ||
        L.rows() != incremental_cholesky_x_.rows() ||
        L.cols() != incremental_cholesky_x_.rows()) {
        return false;
    }

    const Eigen::VectorXd signature = incrementalCholeskySignature();
    if (signature.size() != incremental_cholesky_signature_.size())
        return false;
    if (signature.size() > 0 &&
        (signature - incremental_cholesky_signature_).cwiseAbs().maxCoeff() >
            0.0)
        return false;

    const EigenMatrix x_tiled = permuteTrainingRows(x);
    const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
    const Eigen::Index cached_n = incremental_cholesky_x_.rows();
    if ((x_tiled.topRows(cached_n) - incremental_cholesky_x_)
            .cwiseAbs()
            .maxCoeff() > 0.0)
        return false;
    if ((x_ind_tiled.head(cached_n) - incremental_cholesky_x_ind_)
            .cwiseAbs()
            .maxCoeff() > 0.0)
        return false;

    EigenMatrix C_full;
    evaluateTrainingCovarianceMatrix(x, x_ind, C_full);
    C_full = gpr::permuteSymmetricMatrix(C_full, training_permutation_);
    if (jitter_sigma2 > 0.) C_full.diagonal().array() += jitter_sigma2;

    const Eigen::Index delta_n = C_full.rows() - cached_n;
    if (delta_n <= 0) return false;
    const EigenMatrix B = C_full.topRightCorner(cached_n, delta_n);
    const EigenMatrix D = C_full.bottomRightCorner(delta_n, delta_n);
    const EigenMatrix Y = L.triangularView<Eigen::Lower>().solve(B);
    EigenMatrix schur = D - Y.transpose() * Y;
    schur = (0.5 * (schur + schur.transpose())).eval();

    EigenMatrix L_delta;
    if (!linalg::cholesky(schur, L_delta)) return false;

    EigenMatrix L_next = EigenMatrix::Zero(C_full.rows(), C_full.cols());
    L_next.topLeftCorner(cached_n, cached_n) = L;
    L_next.bottomLeftCorner(delta_n, cached_n) = Y.transpose();
    L_next.bottomRightCorner(delta_n, delta_n) = L_delta;

    C = std::move(C_full);
    L = std::move(L_next);
    updateIncrementalCholeskyCache(x, x_ind, signature);
    ++incremental_cholesky_updates_for_testing_;
    return true;
#endif
}

#ifdef GPR_LINALG_SCALAPACK
// Bartels 2023 rank-block Cholesky append, distributed over the BLACS grid.
// Layout: K_new is n x n, partitioned as [[A, B], [B^T, D]] with A the cached
// cached_n x cached_n block, B the cached_n x delta_n top-right block and D the
// delta_n x delta_n bottom-right block. L_new = [[L, 0], [Y^T, L_delta]] with
// Y = L^{-1} B and L_delta = chol(D - Y^T Y). Reuses the existing cached L_dist
// in-place: embed cached L into the top-left, pdtrsm to overwrite B with Y,
// pdsyrk to form the Schur complement in the bottom-right, pdpotrf for L_delta,
// pdtran to transpose Y into the bottom-left.
bool GaussianProcessRegression::tryIncrementalCholeskyAppendScalapack(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    auto& st = linalg::DistributedState::instance();
    if (use_correction_ || !incremental_cholesky_cache_valid_ ||
        !hasTrainingPermutation() ||
        x.rows() <= incremental_cholesky_x_.rows() ||
        x.rows() != x_ind.rows() ||
        x.cols() != incremental_cholesky_x_.cols() ||
        !st.cached_L_owned_by(this) ||
        st.cached_n() != incremental_cholesky_x_.rows()) {
        return false;
    }

    const Eigen::VectorXd signature = incrementalCholeskySignature();
    if (signature.size() != incremental_cholesky_signature_.size())
        return false;
    if (signature.size() > 0 &&
        (signature - incremental_cholesky_signature_).cwiseAbs().maxCoeff() >
            0.0)
        return false;

    const EigenMatrix x_tiled = permuteTrainingRows(x);
    const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
    const Eigen::Index cached_n = incremental_cholesky_x_.rows();
    if ((x_tiled.topRows(cached_n) - incremental_cholesky_x_)
            .cwiseAbs()
            .maxCoeff() > 0.0)
        return false;
    if ((x_ind_tiled.head(cached_n) - incremental_cholesky_x_ind_)
            .cwiseAbs()
            .maxCoeff() > 0.0)
        return false;

    const int n = static_cast<int>(x.rows());
    const int cached_n_int = static_cast<int>(cached_n);
    const int delta_n = n - cached_n_int;
    if (delta_n <= 0) return false;

    const Index_t obs_tile_size =
        static_cast<Index_t>(x_ind_tiled.maxCoeff()) + 1;
    if (obs_tile_size <= 0 || n % obs_tile_size != 0 ||
        cached_n_int % obs_tile_size != 0) {
        return false;
    }

    const int block_size = st.block_size();
    const int local_rows_n = st.local_rows(n);
    const int local_cols_n = st.local_cols(n);
    const int local_rows_cached = st.local_rows(cached_n_int);
    const int local_cols_cached = st.local_cols(cached_n_int);

    const Index_t n_obs = static_cast<Index_t>(n) / obs_tile_size;
    const Eigen::VectorXd tile_ind = x_ind_tiled.head(obs_tile_size);
    Eigen::VectorXd tile_uDdim;
    extractUniqueIndices(tile_ind, tile_uDdim);

    int desc[9];
    st.make_desc(n, n, desc);

    std::vector<double> K_dist(
        static_cast<size_t>(local_rows_n) * static_cast<size_t>(local_cols_n),
        0.0);

    auto owns_any_entry = [&](const int row_start, const Index_t row_count,
                              const int col_start, const Index_t col_count) {
        for (Index_t local_j = 0; local_j < col_count; ++local_j) {
            const int global_j = col_start + static_cast<int>(local_j);
            for (Index_t local_i = 0; local_i < row_count; ++local_i) {
                const int global_i = row_start + static_cast<int>(local_i);
                if (st.owns_global_entry(global_i, global_j)) return true;
            }
        }
        return false;
    };

    // Assemble the full K_new in block-cyclic layout, mirroring
    // build_distributed_covariance from decomposeCovarianceMatrixScalapack but
    // restricted to GP-observation tiles touching the appended rows or columns.
    // The cached/appended cross block is also written into the top-right
    // submatrix because pdtrsm consumes B in the [[A, B], [B^T, D]]
    // partition; the bottom-left block is overwritten by pdtran after Y is
    // solved.
    {
        EigenMatrix tile_cov;
        EigenMatrix tile_temp;
        FieldMatrixd C_lik;
        const Index_t cached_obs =
            static_cast<Index_t>(cached_n_int) / obs_tile_size;

        for (Index_t obs_i = 0; obs_i < n_obs; ++obs_i) {
            const int row_start = static_cast<int>(obs_i * obs_tile_size);
            const EigenMatrix x_tile_i =
                x_tiled.middleRows(row_start, obs_tile_size);

            for (Index_t obs_j = 0; obs_j <= obs_i; ++obs_j) {
                if (obs_i < cached_obs && obs_j < cached_obs) continue;
                const int col_start = static_cast<int>(obs_j * obs_tile_size);
                const bool cached_appended_cross =
                    obs_i >= cached_obs && obs_j < cached_obs;
                if (!owns_any_entry(row_start, obs_tile_size, col_start,
                                    obs_tile_size) &&
                    !(cached_appended_cross &&
                      owns_any_entry(col_start, obs_tile_size, row_start,
                                     obs_tile_size)))
                    continue;

                const EigenMatrix x_tile_j =
                    x_tiled.middleRows(col_start, obs_tile_size);
                tile_cov.resize(obs_tile_size, obs_tile_size);
                tile_cov.setZero();

                applyCrossCovarianceFunction(
                    x_tile_i, x_tile_j, tile_ind, tile_uDdim, tile_ind,
                    tile_uDdim, *sexpat_cov_func, tile_temp, false);
                tile_cov.noalias() += tile_temp;
                applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind,
                                             tile_uDdim, tile_ind, tile_uDdim,
                                             *const_cov_fun, tile_temp, false);
                tile_cov.noalias() += tile_temp;

                if (obs_i == obs_j) {
                    lik_gaussian->evaluateTrainingCovarianceMatrix(x_tile_i,
                                                                   C_lik);
                    tile_cov += C_lik;
                }

                for (Index_t local_j = 0; local_j < obs_tile_size; ++local_j) {
                    const int global_j = col_start + static_cast<int>(local_j);
                    for (Index_t local_i = 0; local_i < obs_tile_size;
                         ++local_i) {
                        const int global_i =
                            row_start + static_cast<int>(local_i);
                        if (st.owns_global_entry(global_i, global_j)) {
                            const int dist_i = st.local_index_for_global(
                                global_i, block_size, st.myrow(), st.nprow());
                            const int dist_j = st.local_index_for_global(
                                global_j, block_size, st.mycol(), st.npcol());
                            K_dist[static_cast<size_t>(dist_i) +
                                   static_cast<size_t>(dist_j) *
                                       static_cast<size_t>(local_rows_n)] =
                                tile_cov(local_i, local_j);
                        }
                        if (cached_appended_cross &&
                            st.owns_global_entry(global_j, global_i)) {
                            const int dist_i = st.local_index_for_global(
                                global_j, block_size, st.myrow(), st.nprow());
                            const int dist_j = st.local_index_for_global(
                                global_i, block_size, st.mycol(), st.npcol());
                            K_dist[static_cast<size_t>(dist_i) +
                                   static_cast<size_t>(dist_j) *
                                       static_cast<size_t>(local_rows_n)] =
                                tile_cov(local_i, local_j);
                        }
                    }
                }
            }
        }
    }

    if (jitter_sigma2 > 0.0) {
        for (Index_t obs = 0; obs < n_obs; ++obs) {
            const int start = static_cast<int>(obs * obs_tile_size);
            if (start < cached_n_int) continue;
            for (Index_t d = 0; d < obs_tile_size; ++d) {
                const int global_i = start + static_cast<int>(d);
                if (!st.owns_global_entry(global_i, global_i)) continue;
                const int dist_i = st.local_index_for_global(
                    global_i, block_size, st.myrow(), st.nprow());
                const int dist_j = st.local_index_for_global(
                    global_i, block_size, st.mycol(), st.npcol());
                K_dist[static_cast<size_t>(dist_i) +
                       static_cast<size_t>(dist_j) *
                           static_cast<size_t>(local_rows_n)] += jitter_sigma2;
            }
        }
    }

    // Embed the cached L into the top-left of K_dist via local-index identity:
    // with the same block size and BLACS grid, every entry (gi, gj) with
    // gi, gj < cached_n maps to the same per-rank (local_row, local_col)
    // offset in both layouts; only the leading dimension differs.
    {
        const double* cached_L = st.cached_L();
        for (int lj = 0; lj < local_cols_cached; ++lj) {
            const size_t src_col_offset =
                static_cast<size_t>(lj) *
                static_cast<size_t>(local_rows_cached);
            const size_t dst_col_offset =
                static_cast<size_t>(lj) * static_cast<size_t>(local_rows_n);
            for (int li = 0; li < local_rows_cached; ++li) {
                K_dist[dst_col_offset + static_cast<size_t>(li)] =
                    cached_L[src_col_offset + static_cast<size_t>(li)];
            }
        }
    }

#ifdef GPR_LINALG_SLATE
    if (!linalg::slate_kernels::rank_block_cholesky_append_lower(
            K_dist.data(), desc, n, cached_n_int)) {
        st.invalidate_L();
        incremental_cholesky_cache_valid_ = false;
        training_cholesky_is_distributed_ = false;
        return false;
    }
#else
    int info = 0;
    const int one = 1;
    const int ja_B = cached_n_int + 1;

    // Y := L^{-1} B in place, overwriting K_dist top-right.
    {
        const double alpha = 1.0;
        pdtrsm_("L", "L", "N", "N", &cached_n_int, &delta_n, &alpha,
                K_dist.data(), &one, &one, desc, K_dist.data(), &one, &ja_B,
                desc);
    }

    // Schur := D - Y^T Y in place on K_dist bottom-right (lower triangle).
    {
        const double alpha = -1.0;
        const double beta = 1.0;
        pdsyrk_("L", "T", &delta_n, &cached_n_int, &alpha, K_dist.data(), &one,
                &ja_B, desc, &beta, K_dist.data(), &ja_B, &ja_B, desc);
    }

    // L_delta := chol(Schur) in place on K_dist bottom-right.
    pdpotrf_("L", &delta_n, K_dist.data(), &ja_B, &ja_B, desc, &info);
    if (info != 0) {
        st.invalidate_L();
        incremental_cholesky_cache_valid_ = false;
        training_cholesky_is_distributed_ = false;
        return false;
    }

    // Move Y^T into the bottom-left via in-place pdtran. The top-right block
    // (sub(A), cached_n x delta_n) and the bottom-left block (sub(C),
    // delta_n x cached_n) live in disjoint (global_row, global_col) ranges,
    // so their per-rank local entries never alias.
    {
        const double alpha = 1.0;
        const double beta = 0.0;
        pdtran_(&delta_n, &cached_n_int, &alpha, K_dist.data(), &one, &ja_B,
                desc, &beta, K_dist.data(), &ja_B, &one, desc);
    }

    // Zero the (now-stale) top-right upper triangle so that subsequent solves
    // that read sub(L) with uplo='L' see a clean lower-triangular L_new.
    // ScaLAPACK pdtrsm with uplo='L' only consults the lower triangle, but
    // pdtran wrote into the lower triangle of bot-left and the top-right block
    // still contains Y from the pdtrsm output; that block is now logically
    // upper-triangular of L_new (zero). We zero it on each rank that owns any
    // of its entries.
    for (int gj = cached_n_int; gj < n; ++gj) {
        for (int gi = 0; gi < cached_n_int; ++gi) {
            if (!st.owns_global_entry(gi, gj)) continue;
            const int li = st.local_index_for_global(gi, block_size, st.myrow(),
                                                     st.nprow());
            const int lj = st.local_index_for_global(gj, block_size, st.mycol(),
                                                     st.npcol());
            K_dist[static_cast<size_t>(li) +
                   static_cast<size_t>(lj) *
                       static_cast<size_t>(local_rows_n)] = 0.0;
        }
    }
#endif

    st.cache_L(std::move(K_dist), desc, n);
    st.claim_cached_L(this);
    incremental_cholesky_x_ = x_tiled;
    incremental_cholesky_x_ind_ = x_ind_tiled;
    incremental_cholesky_signature_ = signature;
    incremental_cholesky_cache_valid_ = true;
    C.resize(0, 0);
    is_training_cov_matrix_evaluated = true;
    training_cholesky_is_distributed_ = true;
    ++incremental_cholesky_updates_for_testing_;
    if (st.is_root() && log_rank_block_cholesky_) {
        std::fprintf(stderr,
                     "[i2fn] append cached_n=%d -> n=%d delta=%d count=%zu\n",
                     cached_n_int, n, delta_n,
                     incremental_cholesky_updates_for_testing_);
    }
    return true;
}
#endif

bool GaussianProcessRegression::decomposeCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
#ifdef GPR_LINALG_SCALAPACK
    prepareTrainingPermutation(x_ind);
    if (tryIncrementalCholeskyAppend(x, x_ind)) {
        return true;
    }

    if (linalg::DistributedState::instance().is_root() &&
        log_rank_block_cholesky_) {
        std::fprintf(stderr, "[i2fn] miss: full pdpotrf at n=%lld\n",
                     static_cast<long long>(x.rows()));
    }
    const Eigen::VectorXd cholesky_signature = incrementalCholeskySignature();
    if (decomposeCovarianceMatrixScalapack(x, x_ind)) {
        updateIncrementalCholeskyCache(x, x_ind, cholesky_signature);
        return true;
    }
    return false;
#else
    prepareTrainingPermutation(x_ind);
    if (tryIncrementalCholeskyAppend(x, x_ind)) {
        return true;
    }

    const Eigen::VectorXd cholesky_signature = incrementalCholeskySignature();

    // Assemble C and apply every configured diagonal regularisation. Factored
    // out so the rescue path below rebuilds the same operator: rebuilding with
    // only the escalating jitter would drop the conditioning bound the
    // principled nugget exists to enforce, on exactly the matrices that just
    // failed to factorise.
    const auto assemble_regularized_C = [&](double extra_jitter) {
        evaluateTrainingCovarianceMatrix(x, x_ind, C);
        if (hasTrainingPermutation())
            C = gpr::permuteSymmetricMatrix(C, training_permutation_);
        if (jitter_sigma2 > 0.) {
            C.diagonal().array() += jitter_sigma2;
        }

        // Catlearn-style corrected noise regularization
        if (use_correction_) {
            double K_sum = C.diagonal().sum();
            Eigen::Index n = C.rows();
            double denom = 1.0 / correction_eps_ - static_cast<double>(n * n);
            if (std::abs(denom) > 1e-30) {
                double corr = K_sum * K_sum / denom;
                C.diagonal().array() += corr;
            }
        }

        // Marchildon-Zingg principled nugget (arXiv:2307.05855): bound
        // cond(K_tilde + eta I) <= kappa_max with a data-driven nugget, folded
        // onto C so the existing forward/back solve yields the
        // un-preconditioned weights. Off unless principled_nugget_ is
        // configured (GPRSetup / applyConfigToGP), no default regression.
        if (principled_nugget_) {
            const Eigen::Index d_desc = x.cols() - 1;
            const Eigen::Index repeat = d_desc + 1;
            const Eigen::Index n_obs = C.rows();
            const bool grad_enh = repeat > 1 && n_obs % repeat == 0;
            const Eigen::Index n_x = grad_enh ? n_obs / repeat : n_obs;
            const double kappa = (kappa_max_ > 1.0)
                                     ? kappa_max_
                                     : gpr::detail::principledKappaMaxDefault();
            (void)gpr::detail::applyPrincipledDiagonalNugget(C, n_x, d_desc,
                                                             kappa, grad_enh);
        }

        if (extra_jitter > 0.) {
            C.diagonal().array() += extra_jitter;
        }
    };

    assemble_regularized_C(0.);

    if (linalg::cholesky(C, L)) {
        updateIncrementalCholeskyCache(x, x_ind, cholesky_signature);
        return true;
    }

    // Cholesky failed: the covariance matrix is not positive definite.
    // This can happen at higher optimization levels (-O2/-O3) due to
    // floating-point rounding in the kernel evaluation. Retry with
    // progressively larger jitter as a numerical safeguard.
    double rescue_jitter = std::max(jitter_sigma2, 1e-10);
    for (int attempt = 0; attempt < 5; ++attempt) {
        assemble_regularized_C(rescue_jitter);
        if (linalg::cholesky(C, L)) {
            incremental_cholesky_cache_valid_ = false;
            return true;
        }
        rescue_jitter *= 10.0;
    }
    incremental_cholesky_cache_valid_ = false;
    return false;
#endif
}

}  // namespace gpr
