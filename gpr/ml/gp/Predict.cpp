// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Predict-mean path: refreshPosteriorWeights (alpha = K^-1 y) + the
// calculatePotential dispatcher chain. Also includes
// calculatePosteriorMeanPrediction and usesRankOwnedMixturePosterior
// which feed the same path.

#include "../GaussianProcessRegression.h"

#ifdef GPR_PREDICT_VIA_PCG
#include "../../linalg/IterativeSolver.h"
#endif

#include "../../auxiliary/AdditionalFunctionality.h"
#include "Helpers.h"
#include "LaplacePosteriorTypes.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#include "../../linalg/Backend.h"
#include "../../linalg/ScalapackBackend.h"
#include "../../linalg/ScalapackState.h"
#endif

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace gpr {

void GaussianProcessRegression::calculatePosteriorMeanPrediction()
{
    // This function mimics the following MATLAB code
    // a = L'\(L\[E_all;G_all(:)]);
    a = linalg::back_solve(L, b);
}

bool GaussianProcessRegression::usesRankOwnedMixturePosterior() const noexcept
{
    return false;
}

void GaussianProcessRegression::refreshPosteriorWeights(
    const Eigen::VectorXd& y)
{
#ifdef GPR_LINALG_SCALAPACK
    if (usesRankOwnedMixturePosterior()) {
        b.resize(0);
        a.resize(0);
        return;
    }
#endif
#ifdef GPR_PREDICT_VIA_PCG
    // Distributed PCG with rank-local block-Jacobi preconditioner.
    // Real HPC shape: K is block-cyclic on the BLACS grid (no
    // replication), apply_K is pdgemv (distributed matvec), the
    // preconditioner is per-rank only (no MPI inside apply_M_inv).
    // PCG state vectors live in the same descriptor as K's row layout.
    //
    // Per iter cost: pdgemv O(N^2/p) flops + comm + a per-rank
    // diagonal-block solve. Setup: build_distributed_covariance
    // O(N^2/p) flops per rank.
    const int m = static_cast<int>(y.size());

    auto& st = linalg::ScalapackState::instance();
    st.initialize();
    if (st.block_size() <= 0 || m % st.block_size() != 0) {
        calculateMeanPrediction(y);
        calculatePosteriorMeanPrediction();
        return;
    }

    // Build K as a block-cyclic distributed matrix (obs-major).
    int desc_K[9];
    std::vector<double> K_dist;
    if (!assembleRegularisedDistributedCovariance(R_matrix, R_indices,
                                                  K_dist, desc_K)) {
        calculateMeanPrediction(y);
        calculatePosteriorMeanPrediction();
        return;
    }

    const int local_rows_K = st.local_rows(m);
    const int local_cols_K = st.local_cols(m);

    // Vectors in this PCG live as block-cyclic (m x 1) distributed on
    // the same 2D grid; rows of the column descriptor mirror the row
    // distribution of K. Each rank's local segment has length
    // local_rows_K (for ranks with mycol == 0; others have lc == 0).
    int desc_v[9];
    st.make_desc(m, 1, desc_v);

    // Scatter y (in dim-major) into obs-major distributed layout.
    EigenMatrix y_obs_mat(m, 1);
    y_obs_mat.col(0) = hasTrainingPermutation()
                           ? permuteTrainingVector(y)
                           : y;
    std::vector<double> b_dist = st.scatter(y_obs_mat, m, 1, desc_v);

    // Rank-local block-Jacobi preconditioner: extract the diagonal
    // sub-block of K corresponding to rows AND columns this rank owns
    // (where (myrow, mycol) covers both axes -- only on the BLACS
    // diagonal does a rank own both row and column for a given index).
    // For non-diagonal ranks the local block is empty; the
    // preconditioner reduces to identity for those rows.
    // Keep simple: apply_M_inv = diagonal-Jacobi on K's local diagonal
    // entries (entries the rank owns on both axes).
    Eigen::VectorXd local_diag = Eigen::VectorXd::Ones(local_rows_K);
    if (local_rows_K > 0 && local_cols_K > 0) {
        for (int i = 0; i < m; ++i) {
            if (!st.owns_global_entry(i, i)) continue;
            const int li = st.local_index_for_global(
                i, st.block_size(), st.myrow(), st.nprow());
            const int lj = st.local_index_for_global(
                i, st.block_size(), st.mycol(), st.npcol());
            local_diag(li) = K_dist[
                static_cast<size_t>(li) +
                static_cast<size_t>(lj) * local_rows_K];
        }
    }
    // For ranks that do not own entries of K (mycol != 0 in our
    // 2D grid for vector layout), the diagonal stays at 1.0 -- the
    // PCG state is zero on those ranks anyway since b_dist is zero
    // for non-mycol-0 ranks.

    // Distributed matvec: y_dist = K * x_dist, both on desc_v.
    const auto apply_K = [&](const Eigen::VectorXd& x_local) -> Eigen::VectorXd {
        std::vector<double> x_buf(static_cast<size_t>(local_rows_K), 0.0);
        std::vector<double> y_buf(static_cast<size_t>(local_rows_K), 0.0);
        if (x_local.size() == local_rows_K) {
            std::copy_n(x_local.data(), local_rows_K, x_buf.data());
        }
        const int one = 1;
        const double alpha = 1.0;
        const double beta = 0.0;
        pdgemv_("N", &m, &m, &alpha,
                K_dist.data(), &one, &one, desc_K,
                x_buf.data(), &one, &one, desc_v, &one,
                &beta,
                y_buf.data(), &one, &one, desc_v, &one);
        Eigen::VectorXd y_local(local_rows_K);
        if (local_rows_K > 0) {
            std::copy_n(y_buf.data(), local_rows_K, y_local.data());
        }
        return y_local;
    };

    const auto apply_M_inv =
        [&](const Eigen::VectorXd& r) -> Eigen::VectorXd {
        return r.cwiseQuotient(local_diag);
    };

    // PCG: state vectors are (local_rows_K x 1) -- the rank's slice of
    // the global m-vector. Inner products via pcg_dot use
    // ordered_sum_bcast, so the local-slice-only contributions sum
    // to the global value deterministically.
    Eigen::VectorXd b_local(local_rows_K);
    if (local_rows_K > 0) {
        std::copy_n(b_dist.data(), local_rows_K, b_local.data());
    }

    linalg::PCGSettings pcg_settings;
    pcg_settings.rtol = 1e-12;
    pcg_settings.max_iterations = static_cast<int>(4 * m);
    auto pcg_result =
        linalg::preconditioned_cg(apply_K, apply_M_inv, b_local,
                                  pcg_settings);

    // Gather the distributed alpha back to all ranks (in obs-major),
    // then permute back to dim-major to match downstream expectations.
    std::vector<double> alpha_buf(static_cast<size_t>(local_rows_K), 0.0);
    if (pcg_result.x.size() == local_rows_K) {
        std::copy_n(pcg_result.x.data(), local_rows_K, alpha_buf.data());
    }
    EigenMatrix alpha_obs = st.gather(alpha_buf.data(), desc_v, m, 1);
    a = alpha_obs.col(0);  // already obs-major; the existing predict path expects this
    b.resize(0);
#else
    calculateMeanPrediction(y);
    calculatePosteriorMeanPrediction();
#endif
}

void GaussianProcessRegression::calculateMeanPrediction(
    const Eigen::VectorXd& y)
{
    // This function mimics the following MATLAB code
    // b = L\[E_all;G_all(:)];
    b = linalg::forward_solve(L, permuteTrainingVector(y));
}

void GaussianProcessRegression::calculatePotential(Observation& image1)
{
    // NOTE: C is a truncated covariance!

    Index_t N_im = image1.R.rows();
    Index_t D = image1.R.cols();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix KK;
    Eigen::VectorXd EG_R;
    aux::AuxiliaryFunctionality aux_func;

    // [repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    // When the most recent Cholesky rescue in decomposeCovarianceMatrix fails,
    // `a` keeps whatever size it had before (stale from a previous iteration
    // with a differently-sized training set). Emit NaN for energy/gradient so
    // the caller's existing "Energy is not finite" path handles the failure
    // cleanly; the path is already wired into the SCG/dimer outer loops as a
    // retry signal. Same NaN-fallback when the model has no training data
    // at all (R_matrix empty): the per-tile cross-cov assembly downstream
    // would otherwise dereference weights[0] on a zero-size alpha.
    if (R_matrix.rows() == 0 || a.size() == 0 || R_matrix.rows() != a.size()) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        image1.E.resize(1, N_im);
        image1.G.resize(N_im, D);
        for (Index_t i = 0; i < N_im; ++i) image1.E(0, i) = nan;
        for (Index_t i = 0; i < N_im; ++i)
            for (Index_t j = 0; j < D; ++j) image1.G(i, j) = nan;
        ++num_of_potential_calls;
        return;
    }

#ifdef GPR_LINALG_SCALAPACK
    Eigen::VectorXd a_unpermuted =
        hasTrainingPermutation() ? gpr::unpermuteVector(a, training_permutation_)
                                 : a;
    Eigen::VectorXd EG_R_local = Eigen::VectorXd::Zero(R_mod.rows());
    Eigen::VectorXd uDdim, uDdim2;
    extractUniqueIndices(R_indices, uDdim);
    extractUniqueIndices(R_mod_ind, uDdim2);

    accumulateCrossCovarianceMatVecLocal(
        R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
        *const_cov_fun, a_unpermuted, EG_R_local);
    {
        Eigen::VectorXd tmp = Eigen::VectorXd::Zero(R_mod.rows());
        accumulateCrossCovarianceMatVecLocal(
            R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
            *sexpat_cov_func, a_unpermuted, tmp);
        EG_R_local += tmp;
    }

    // accumulateCrossCovarianceMatVecLocal() already returns the assembled
    // prediction vector on every rank. Reducing again here scales the final
    // prediction by nprocs and breaks multi-rank correctness.
    EG_R = EG_R_local;
#else
    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);
    KK = permuteTrainingRows(KK);

    // EG_R = KK'*a;
    EG_R.noalias() = KK.transpose() * a;
#endif

    // E_R = EG_R(1:N_im,1);
    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(EG_R.data(), N_im);

    // G_R = reshape(EG_R((N_im+1):end,1),N_im,D);
    // EG_R stores gradient columns contiguously (col-major order in the
    // original loop), so we use a ColMajor map and assign to RowMajor G.
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        EG_R.data() + N_im, N_im, D);

    ++num_of_potential_calls;
}

void GaussianProcessRegression::calculatePotentialDispatched(Observation& image1)
{
    switch (uncertainty_mode_) {
    case UncertaintyMode::LAPLACE:
        calculatePotentialLaplace(image1);
        return;
    case UncertaintyMode::LAPLACE_SLICE:
        // Cheap-mean path (vault note
        // Cheap_Mean_Bounded_INLA_Adaptive_Quadrature_2026_05.org).
        // The dimer's mean predict gets called many times per outer
        // iter (rotation/translation steps) but the variance-gated
        // acquisition only consults variance. Route the mean through
        // MAP (single Cholesky-solve on the trained model, no
        // M-burst) and keep calibrated Bayesian variance via the
        // slice cache in calculateVarianceLaplaceSlice. Mirror of the
        // EB pattern at line 3429.
        //
        // RFF layered path: when rff_features_ > 0 and the model is
        // built (buildRFFModel ran post-fit), route mean predicts
        // through the RFF model instead of MAP. The per-call cost
        // drops from O(N (D+1)) (MAP cross-cov + matvec) to
        // O(D_rff D) (constant in N). INLA-Delta variance is
        // unchanged; only the predict-mean hot path is replaced.
        // RFF is the third layer on top of EMD pruning + LAPLACE_SLICE
        // INLA-Delta -- see vault note
        // RFF_LayeredPredict_2026_05.org.
        //
        // calculatePotentialLaplaceSlice() (the slice mixture mean)
        // is kept reachable for off-dispatch benches and the unit
        // test fixture; it just isn't on the production hot path.
        if (rff_features_ > 0 && rff_model_.isBuilt()) {
            calculatePotentialRFF(image1);
        } else {
            calculatePotential(image1);
        }
        return;
    case UncertaintyMode::SVGD:
        calculatePotentialSVGD(image1);
        return;
    case UncertaintyMode::EB:
        // Empirical Bayes: use the MAP point estimate for the mean
        // (no Taylor correction risk on small data) but route the
        // variance through the LAPLACE mixture for calibrated
        // hyperparameter uncertainty. Carlin & Louis 2008 standard;
        // R-INLA's approx hyperpar.dist mode does the same.
        calculatePotential(image1);
        return;
    case UncertaintyMode::BMA:
        calculatePotentialBMA(image1);
        return;
    case UncertaintyMode::MAP:
    default:
        calculatePotential(image1);
        return;
    }
}

}  // namespace gpr
