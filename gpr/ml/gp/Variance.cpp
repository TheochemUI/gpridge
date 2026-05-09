// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Variance / variance-local / potential-local prediction. The MAP-path
// variance estimator and the rank-local prediction helpers used inside
// the Laplace K-grid loop and the SVGD per-particle predict loop.

#include "../GaussianProcessRegression.h"

#include "../../auxiliary/AdditionalFunctionality.h"
#include "Helpers.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#include "../../linalg/Backend.h"
#include "../../linalg/ScalapackState.h"
#endif

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace gpr {

void GaussianProcessRegression::calculateVariance(Observation& image1)
{
    // NOTE: C is a truncated covariance!
    Index_t n = image1.R.rows();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix cov_matrix;
#ifndef GPR_LINALG_SCALAPACK
    EigenMatrix KK;
#endif
    Eigen::VectorXd V;
    Eigen::VectorXd VarEG_R;
    aux::AuxiliaryFunctionality aux_func;

    // R2 = [repmat(R,D+1,1),reshape(repmat(0:D,n,1),[],1)];
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

#ifndef GPR_LINALG_SCALAPACK
    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,n,1),[],1)]);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);
    KK = permuteTrainingRows(KK);
#endif

    // Cov = gp_trcov(gp,R2);
    evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, cov_matrix);

    // V = diag(Cov); only the diagonal is used downstream in the variance
    // subtraction, so the ScaLAPACK path broadcasts n doubles instead of n^2.
#ifdef GPR_LINALG_SCALAPACK
    {
        int mpi_up = 0;
        int nprocs = 1;
        int myrank = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
            MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
        }
        const int n_mod = static_cast<int>(R_mod.rows());
        V.resize(n_mod);
        if (nprocs > 1) {
            if (myrank == 0) V = cov_matrix.diagonal();
            MPI_Bcast(V.data(), n_mod, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else {
            V = cov_matrix.diagonal();
        }
    }
#else
    V = cov_matrix.diagonal();
#endif

    // VarEG_R = diag(Cov) - sum((L\KK)'.*(L\KK)',2)
#ifdef GPR_LINALG_SCALAPACK
    // assembleCrossCovarianceDistributed assumes both x1_ind and x2_ind
    // come in observation-major: each block-cyclic tile is one
    // observation with repeating index pattern [0..D]. The training
    // side is permuted into that layout by prepareTrainingPermutation,
    // but the query R_mod from assembleMatrixOfRepetitiveCoordinates
    // ships in dim-major (N_im copies of dim 0, then dim 1, ...), so
    // tile_j > 0 silently sees the wrong index pattern and the tiled
    // assembly produces junk -- KK_dist's variance subtraction
    // collapses to zero and image1.E returns the full prior.
    //
    // Permute R_mod / R_mod_ind into obs-major to satisfy the tile
    // contract, run the distributed assemble + solve, then permute the
    // per-query-row variance back to the dim-major layout the caller
    // expects (image1.E[0..n] = energy variances, image1.G reshape =
    // gradient variances).
    const Index_t n_q = static_cast<Index_t>(image1.R.rows());
    const Index_t D_q = static_cast<Index_t>(image1.R.cols());
    const Index_t mod_rows = (D_q + 1) * n_q;
    std::vector<Index_t> q_perm(mod_rows);
    for (Index_t k = 0; k < n_q; ++k)
        for (Index_t i = 0; i <= D_q; ++i)
            q_perm[k * (D_q + 1) + i] = i * n_q + k;

    EigenMatrix R_mod_perm(R_mod.rows(), R_mod.cols());
    Eigen::VectorXd R_mod_ind_perm(R_mod_ind.size());
    for (Index_t r = 0; r < mod_rows; ++r) {
        R_mod_perm.row(r) = R_mod.row(q_perm[r]);
        R_mod_ind_perm(r) = R_mod_ind(q_perm[r]);
    }
    Eigen::VectorXd V_perm(V.size());
    for (Index_t r = 0; r < mod_rows; ++r) V_perm(r) = V(q_perm[r]);

    EigenMatrix R_train =
        hasTrainingPermutation() ? permuteTrainingRows(R_matrix) : R_matrix;
    Eigen::VectorXd R_train_ind =
        hasTrainingPermutation() ? permuteTrainingVector(R_indices)
                                 : R_indices;
    int desc_kk[9];
    std::vector<double> KK_dist;
    assembleCrossCovarianceDistributed(R_train, R_mod_perm, R_train_ind,
                                       R_mod_ind_perm, KK_dist, desc_kk);
    Eigen::VectorXd VarEG_perm =
        V_perm - linalg::forward_solve_mat_colwise_squared_norm_distributed(
                     L, std::move(KK_dist), desc_kk,
                     static_cast<int>(R_train.rows()),
                     static_cast<int>(R_mod_perm.rows()));

    VarEG_R.resize(VarEG_perm.size());
    for (Index_t r = 0; r < mod_rows; ++r) VarEG_R(q_perm[r]) = VarEG_perm(r);
#else
    VarEG_R = V - linalg::forward_solve_mat_colwise_squared_norm(L, KK);
#endif

    // VarE_R = VarEG_R(1:n,:);
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);

    // G_R = reshape(VarEG_R((n+1):end), n, D);
    Index_t D = image1.R.cols();
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

void GaussianProcessRegression::calculatePotentialLocal(
    Observation& image1, const Eigen::VectorXd& alpha_local)
{
    // Local-only mean prediction: mu = KK^T * alpha_local.
    // Used inside the per-rank tile of the Laplace K-grid loop and
    // inside the per-particle SVGD predict loop, where each rank
    // holds a different theta_k -- so the cross-cov assembly must
    // run serial-per-rank to avoid the round-robin block distribution
    // and the trailing MPI_Allreduce that the default path fires.
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    Eigen::VectorXd uDdim, uDdim2;
    extractUniqueIndices(R_indices, uDdim);
    extractUniqueIndices(R_mod_ind, uDdim2);

    Eigen::VectorXd mu = Eigen::VectorXd::Zero(R_mod.rows());
    accumulateCrossCovarianceMatVecLocal(
        R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
        *const_cov_fun, alpha_local, mu, /*do_reduce=*/false);
    {
        Eigen::VectorXd tmp = Eigen::VectorXd::Zero(R_mod.rows());
        accumulateCrossCovarianceMatVecLocal(
            R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
            *sexpat_cov_func, alpha_local, tmp, /*do_reduce=*/false);
        mu += tmp;
    }

    const Index_t n = image1.R.rows();
    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(mu.data(), n);
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        mu.data() + n, n, D);
}

void GaussianProcessRegression::calculateVarianceLocal(
    Observation& image1, const EigenMatrix& L_local)
{
    // Local-only variance: V - sum((L_local \ KK)^2, 1)^T.
    // Both kernel assemblies run serial-per-rank since this helper is
    // called from per-particle / per-grid-point loops where each rank
    // holds a different theta and a collective would deadlock.
    const Index_t n = image1.R.rows();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix KK, cov_matrix;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK,
                             /*serial_per_rank=*/true);
    evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, cov_matrix,
                                     /*serial_per_rank=*/true);

    const Eigen::VectorXd V = cov_matrix.diagonal();
    const EigenMatrix W =
        L_local.triangularView<Eigen::Lower>().solve(KK);
    const Eigen::VectorXd VarEG_R =
        V - W.colwise().squaredNorm().transpose();

    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

}  // namespace gpr
