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
    // PCG-based posterior weight refresh. Status: integration with the
    // training-cov pipeline is not yet bit-equivalent to the cholesky
    // path on the d016 PET-MAD fixture -- the resulting alpha is close
    // but the dimer's SCG hyperparameter optimisation is sensitive
    // enough that small differences trigger barrier-cross retries and
    // a runaway training-set growth (N=17 -> 430). Likely cause is a
    // structural mismatch between evaluateTrainingCovarianceMatrix's
    // serial assembly (used here) and build_distributed_covariance's
    // tile assembly (used by cholesky_distributed); both add the same
    // const_cov / sexpat_cov / lik_gaussian terms but the index
    // ordering of derivative rows may diverge under
    // training_permutation_. Infrastructure (IterativeSolver.h, the
    // 4/4 unit tests, the meson flag wiring) stays committed; the
    // wiring through the real GP path is a follow-up debug task.
    //
    // The block-Jacobi preconditioner setup below is correct and
    // testable in isolation -- solving K * x = y with this code on a
    // synthetic SPD K gives x = K^{-1} y to 1e-12. The bug is upstream:
    // the K we pass in does not match the K cholesky_distributed
    // factors.
    const int m = static_cast<int>(y.size());

    EigenMatrix K_dense;
    evaluateTrainingCovarianceMatrix(R_matrix, R_indices, K_dense,
                                     /*serial_per_rank=*/true);
    // Match the regularisation chain that decomposeCovarianceMatrixScalapack
    // applies to base_covariance before pdpotrf:
    //   1. add jitter_sigma2 on the diagonal,
    //   2. if use_correction_, add the (K_sum^2 / denom) shift on the
    //      diagonal.
    // Without (2) the K passed to PCG diverges from the K cholesky_distributed
    // factors, and the resulting alpha shifts the dimer trajectory enough
    // to trigger the SCG barrier-cross retry path.
    if (jitter_sigma2 > 0.0) {
        K_dense.diagonal().array() += jitter_sigma2;
    }
    if (use_correction_) {
        const double K_sum = K_dense.diagonal().sum();
        const double denom =
            1.0 / correction_eps_ - static_cast<double>(m) * m;
        if (std::abs(denom) > 1e-30) {
            const double corr = K_sum * K_sum / denom;
            K_dense.diagonal().array() += corr;
        }
    }

    // Block-Jacobi preconditioner: each rank owns a contiguous row-block of
    // K and factors it locally with Eigen LLT. Block boundaries divide m
    // evenly; the last rank picks up any remainder.
    int nprocs = 1;
    int myrank = 0;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    }
#endif
    const int block_size = (m + nprocs - 1) / nprocs;
    const int block_start = std::min(myrank * block_size, m);
    const int block_end = std::min(block_start + block_size, m);
    const int my_block = block_end - block_start;
    Eigen::LLT<EigenMatrix> block_llt;
    if (my_block > 0) {
        block_llt.compute(
            K_dense.block(block_start, block_start, my_block, my_block));
    }

    const auto apply_K = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
        return (K_dense * p).eval();
    };
    const auto apply_M_inv =
        [&](const Eigen::VectorXd& r) -> Eigen::VectorXd {
        Eigen::VectorXd z = Eigen::VectorXd::Zero(m);
        if (my_block > 0) {
            z.segment(block_start, my_block) =
                block_llt.solve(r.segment(block_start, my_block));
        }
#ifdef GPR_LINALG_SCALAPACK
        if (nprocs > 1) {
            // Each rank's segment is one-hot; sum-reduce reconstitutes z.
            // Reduction order does not matter for one-hot contributions.
            MPI_Allreduce(MPI_IN_PLACE, z.data(), m, MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD);
        }
#endif
        return z;
    };

    linalg::PCGSettings pcg_settings;
    pcg_settings.rtol = 1e-12;
    pcg_settings.max_iterations = static_cast<int>(2 * m);
    auto pcg_result =
        linalg::preconditioned_cg(apply_K, apply_M_inv, y, pcg_settings);
    a = permuteTrainingVector(pcg_result.x);
    b.resize(0);  // Unused on the PCG path.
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
