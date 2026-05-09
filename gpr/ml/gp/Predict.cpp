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
    // PCG with domain-decomposed K (LAMMPS/GROMACS shape).
    //
    // Each rank owns a contiguous range of observations [obs_lo, obs_hi);
    // all rows for those observations live in K_local of shape
    // (my_rows x m). x, p, r, z are replicated m-vectors on every rank.
    //
    // apply_K(x):       y_local = K_local * x; Allgatherv -> y_full
    // apply_M_inv(r):   z_local = LLT(K_local[:, my_rows]) \ r_local;
    //                   Allgatherv -> z_full
    //
    // Memory: K is N^2/p per rank (the win). Vectors are tiny.
    // Per iter cost: m^2/p flops per rank (matvec) + m bytes
    // Allgatherv. Setup: same K assembly cost as cholesky_distributed
    // + per-rank LLT of (m/p)^2 block.
    //
    // Earlier attempted matvec-free preconditioners (kept for the
    // record; all failed on derivative-augmented K at N=430):
    //
    //   1. Nystrom with k=108 even-subsampled anchors: dimer forces
    //      stuck at 21+ (vs baseline decreasing to 0.05).
    //   2. Pivoted-Cholesky Nystrom with k=256, tol_pc=1e-8: dimer
    //      forces oscillating 11-12 at np=1 outer iter 23+.
    //   3. Lanczos-deflation with k_lan=64 deflating LARGEST Ritz
    //      values (sign error -- ill-conditioning is from small ones):
    //      forces 6.5 -> 4.5 -> 7.2 bouncing.
    //   4. Lanczos-deflation with k_lan=64, k_eff=32 SMALLEST Ritz
    //      values (correct sign): forces 0.5 - 6 bouncing, also no
    //      convergence within 22 outer iters.
    //
    // Quantitative bound: PCG with deflation preconditioner on the
    // smallest k_eff eigenvalues gives cond(M^-1 K) ~ lambda_max /
    // lambda_{k_eff+1}. For the dimer's outer trust update to be
    // stable, cond(M^-1 K) must be < 100 (alpha error * trust radius
    // bounds by saddle-search contraction modulus). For our K with
    // eigenvalues spanning ~8 decades over N=430 indices roughly
    // log-spaced, the indices needed to reduce cond by a factor of
    // 1e4 (1e6 -> 1e2) are k_eff ~ 0.7 N. At that k_eff the Lanczos
    // setup cost O(N^2 k_eff) >= O(N^3 / 6) full LLT, so no perf win
    // is possible.
    //
    // Wenger 2022 demonstrates PCG-for-GP on energy-only kernels where
    // the spectrum decays exponentially -- a few dozen modes capture
    // > 99% of trace. Derivative augmentation flattens the decay
    // because the K^{partial-partial} block introduces high-frequency
    // content from the second derivatives of the squared-exponential.
    // The Wenger argument does not transfer. See vault memo
    // Wenger_PCG_Critique_2026_05_09.org.
    //
    // K_dense regularisation matches cholesky_distributed:
    //   1. add jitter_sigma2 on the diagonal,
    //   2. if use_correction_, add (K_sum^2 / denom) shift.
    const int m = static_cast<int>(y.size());

    EigenMatrix K_dense;
    evaluateTrainingCovarianceMatrix(R_matrix, R_indices, K_dense,
                                     /*serial_per_rank=*/true);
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

    // Domain-decomposed K_local: each rank assembles a (my_rows x m)
    // strip of K corresponding to a contiguous obs range. The full K
    // is never materialised on any one rank.
    int nprocs = 1;
    int myrank = 0;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        nprocs = linalg::ScalapackState::instance().nprocs();
        myrank = linalg::ScalapackState::instance().myrank();
    }
#endif

    const Eigen::VectorXd y_obs = hasTrainingPermutation()
                                      ? permuteTrainingVector(y)
                                      : y;
    const EigenMatrix R_obs = hasTrainingPermutation()
                                  ? permuteTrainingRows(R_matrix)
                                  : R_matrix;
    const Eigen::VectorXd R_ind_obs =
        hasTrainingPermutation() ? permuteTrainingVector(R_indices)
                                 : R_indices;

    // Assume obs-major layout: rows [obs_i*tile_size, (obs_i+1)*tile_size)
    // belong to obs_i. Pick obs range per rank.
    const int tile_size = static_cast<int>(R_indices.maxCoeff()) + 1;
    if (tile_size <= 0 || m % tile_size != 0) {
        calculateMeanPrediction(y);
        calculatePosteriorMeanPrediction();
        return;
    }
    const int n_obs = m / tile_size;
    const int obs_per_rank = (n_obs + nprocs - 1) / nprocs;
    const int obs_lo = std::min(myrank * obs_per_rank, n_obs);
    const int obs_hi = std::min(obs_lo + obs_per_rank, n_obs);
    const int my_obs_count = obs_hi - obs_lo;
    const int my_row_lo = obs_lo * tile_size;
    const int my_row_count = my_obs_count * tile_size;

    // Build K_local of shape (my_row_count, m): for each owned obs_i,
    // for each obs_j in [0, n_obs), assemble the (D+1) x (D+1) tile
    // and copy into K_local[obs_i_offset, obs_j_offset].
    EigenMatrix K_local =
        EigenMatrix::Zero(std::max(my_row_count, 0), m);
    const Eigen::VectorXd tile_ind = R_ind_obs.head(tile_size);
    Eigen::VectorXd tile_uDdim;
    extractUniqueIndices(tile_ind, tile_uDdim);
    for (int oi = obs_lo; oi < obs_hi; ++oi) {
        const int row_base = (oi - obs_lo) * tile_size;
        const int row_global = oi * tile_size;
        const EigenMatrix x_tile_i =
            R_obs.middleRows(row_global, tile_size);
        for (int oj = 0; oj < n_obs; ++oj) {
            const int col_base = oj * tile_size;
            const EigenMatrix x_tile_j =
                R_obs.middleRows(col_base, tile_size);
            EigenMatrix tile_temp;
            EigenMatrix tile_cov(tile_size, tile_size);
            tile_cov.setZero();
            applyCrossCovarianceFunction(
                x_tile_i, x_tile_j, tile_ind, tile_uDdim, tile_ind,
                tile_uDdim, *sexpat_cov_func, tile_temp, false);
            tile_cov.noalias() += tile_temp;
            applyCrossCovarianceFunction(
                x_tile_i, x_tile_j, tile_ind, tile_uDdim, tile_ind,
                tile_uDdim, *const_cov_fun, tile_temp, false);
            tile_cov.noalias() += tile_temp;
            if (oi == oj) {
                FieldMatrixd C_lik;
                lik_gaussian->evaluateTrainingCovarianceMatrix(x_tile_i,
                                                               C_lik);
                tile_cov += C_lik;
            }
            K_local.block(row_base, col_base, tile_size, tile_size) = tile_cov;
        }
        // Diagonal regularisation on the on-rank diagonal entries.
        for (int d = 0; d < tile_size; ++d) {
            K_local(row_base + d, row_global + d) += jitter_sigma2;
        }
    }
    if (use_correction_) {
        // Compute trace(K) globally first.
        double local_trace = 0.0;
        for (int oi = obs_lo; oi < obs_hi; ++oi) {
            const int row_base = (oi - obs_lo) * tile_size;
            const int row_global = oi * tile_size;
            for (int d = 0; d < tile_size; ++d) {
                local_trace += K_local(row_base + d, row_global + d);
            }
        }
#ifdef GPR_LINALG_SCALAPACK
        double K_sum = local_trace;
        if (nprocs > 1) {
            linalg::ordered_sum_bcast(&K_sum, 1);
        }
#else
        const double K_sum = local_trace;
#endif
        const double denom =
            1.0 / correction_eps_ - static_cast<double>(m) * m;
        if (std::abs(denom) > 1e-30) {
            const double corr = K_sum * K_sum / denom;
            for (int oi = obs_lo; oi < obs_hi; ++oi) {
                const int row_base = (oi - obs_lo) * tile_size;
                const int row_global = oi * tile_size;
                for (int d = 0; d < tile_size; ++d) {
                    K_local(row_base + d, row_global + d) += corr;
                }
            }
        }
    }

    // Per-rank diagonal sub-block: K_local[:, my_global_rows].
    EigenMatrix K_my_block(my_row_count, my_row_count);
    if (my_row_count > 0) {
        K_my_block = K_local.block(0, my_row_lo, my_row_count, my_row_count);
    }
    Eigen::LLT<EigenMatrix> my_block_llt;
    if (my_row_count > 0) {
        my_block_llt.compute(K_my_block);
        if (my_block_llt.info() != Eigen::Success) {
            calculateMeanPrediction(y);
            calculatePosteriorMeanPrediction();
            return;
        }
    }

#ifdef GPR_LINALG_SCALAPACK
    std::vector<int> recv_counts(nprocs);
    std::vector<int> displs(nprocs);
    for (int r = 0; r < nprocs; ++r) {
        const int r_lo = std::min(r * obs_per_rank, n_obs);
        const int r_hi = std::min(r_lo + obs_per_rank, n_obs);
        recv_counts[r] = (r_hi - r_lo) * tile_size;
        displs[r] = r_lo * tile_size;
    }
#endif

    // apply_K: each rank computes K_local * x_full -> y_local
    //          Allgatherv assembles y_full on every rank.
    const auto apply_K = [&](const Eigen::VectorXd& x_full) -> Eigen::VectorXd {
        Eigen::VectorXd y_full = Eigen::VectorXd::Zero(m);
        if (my_row_count > 0) {
            Eigen::VectorXd y_local = K_local * x_full;
#ifdef GPR_LINALG_SCALAPACK
            if (nprocs > 1) {
                MPI_Allgatherv(
                    y_local.data(), my_row_count, MPI_DOUBLE,
                    y_full.data(), recv_counts.data(), displs.data(),
                    MPI_DOUBLE,
                    linalg::ScalapackState::instance().world_comm());
                return y_full;
            }
#endif
            y_full.segment(my_row_lo, my_row_count) = y_local;
        }
#ifdef GPR_LINALG_SCALAPACK
        if (nprocs > 1) {
            // my_row_count == 0 case; still need to participate.
            Eigen::VectorXd zero_local = Eigen::VectorXd::Zero(0);
            MPI_Allgatherv(zero_local.data(), 0, MPI_DOUBLE,
                           y_full.data(), recv_counts.data(),
                           displs.data(), MPI_DOUBLE,
                           linalg::ScalapackState::instance().world_comm());
        }
#endif
        return y_full;
    };

    // apply_M_inv: per-rank block-LLT solve on r_local; Allgatherv.
    const auto apply_M_inv =
        [&](const Eigen::VectorXd& r_full) -> Eigen::VectorXd {
        Eigen::VectorXd z_full = Eigen::VectorXd::Zero(m);
        if (my_row_count > 0) {
            Eigen::VectorXd r_local = r_full.segment(my_row_lo, my_row_count);
            Eigen::VectorXd z_local = my_block_llt.solve(r_local);
#ifdef GPR_LINALG_SCALAPACK
            if (nprocs > 1) {
                MPI_Allgatherv(
                    z_local.data(), my_row_count, MPI_DOUBLE,
                    z_full.data(), recv_counts.data(), displs.data(),
                    MPI_DOUBLE,
                    linalg::ScalapackState::instance().world_comm());
                return z_full;
            }
#endif
            z_full.segment(my_row_lo, my_row_count) = z_local;
        }
#ifdef GPR_LINALG_SCALAPACK
        if (nprocs > 1) {
            Eigen::VectorXd zero_local = Eigen::VectorXd::Zero(0);
            MPI_Allgatherv(zero_local.data(), 0, MPI_DOUBLE,
                           z_full.data(), recv_counts.data(),
                           displs.data(), MPI_DOUBLE,
                           linalg::ScalapackState::instance().world_comm());
        }
#endif
        return z_full;
    };

    linalg::PCGSettings pcg_settings;
    pcg_settings.rtol = 1e-12;
    pcg_settings.max_iterations = static_cast<int>(4 * m);
    auto pcg_result =
        linalg::preconditioned_cg(apply_K, apply_M_inv, y_obs,
                                  pcg_settings);
    a = pcg_result.x;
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
