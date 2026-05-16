// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * GaussianProcessRegression.inl
 *
 *  Created on: 17 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ML_GAUSSIANPROCESSREGRESSION_INL_
#define GPR_ML_GAUSSIANPROCESSREGRESSION_INL_

#include "gpr/linalg/Backend.h"
#include "gpr/covariance_functions/SexpatCF.h"
#include <cstdlib>
#include <type_traits>
#include <vector>
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#include "gpr/linalg/ScalapackState.h"
#endif

// Carve-out OpenMP for the local-oracle per-rank gradient regions only.
// Activates inside applyCovarianceFunction(serial_per_rank=true) and
// calculateGradientWithCovFunc(serial_per_rank=true) -- both branches do
// no MPI / ScaLAPACK collective work. The carve-out is gated by the
// build flag use_openmp_local_oracle which sets GPR_OPENMP_LOCAL_ORACLE
// and links libgomp. Both GPR_OPENMP_LOCAL_ORACLE and the toolchain
// macro _OPENMP must be live for the parallel regions to compile in.
#if defined(GPR_OPENMP_LOCAL_ORACLE) && defined(_OPENMP)
#include <omp.h>
#endif

namespace gpr {

inline Index_t GaussianProcessRegression::getNumberOfRepetitiveIndices(
    const Eigen::VectorXd& ind_Ddim) const
{
    Index_t counter = 1;
    Index_t first_elt = ind_Ddim(0);

    for (Index_t n = 1; n < ind_Ddim.rows(); ++n) {
        if (ind_Ddim(n) == first_elt)
            ++counter;
        else
            break;
    }

    return counter;
}

template <typename CovFunc>
void GaussianProcessRegression::applyCovarianceFunction(
    const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
    const Eigen::VectorXd& uDdim, CovFunc& cov_func, EigenMatrix& Ktemp,
    bool do_reduce, bool serial_per_rank) const
{
    FieldMatrixd Kff;
    std::vector<FieldMatrixd> Kdf;
    std::vector<FieldMatrixd> Kdf2;
    std::vector<FieldMatrixd> D;
    FieldMatrixIdx dims1, dims2;
    FieldMatrixd x_loc_0, x_loc_1, x_loc_2;
    Index_t number_of_rep_indices = getNumberOfRepetitiveIndices(ind_Ddim);

    x_loc_0.resize(number_of_rep_indices, (Index_t)x.cols() + 1);
    x_loc_0.setZero();
    x_loc_1.resize(number_of_rep_indices, (Index_t)x.cols() + 1);
    x_loc_1.setZero();
    x_loc_2.resize(number_of_rep_indices, (Index_t)x.cols() + 1);
    x_loc_2.setZero();

    dims1.resize(1, 1);
    dims2.resize(1, 1);

    // One dimensional input
    if (x.cols() < 2) {
        // NOTE: This 1D path is correct (matches MATLAB gp_trvar for 1D)
        // but is untested in integration tests — CuH2 always takes the
        // multi-dimensional branch.
        dims1(0, 0) = 0;

        extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);
        extractCoordinatesByIndex(x, ind_Ddim, 1, x_loc_1);

        cov_func.calculateCovarianceMatrix(x_loc_0, x_loc_0, Kff);
        cov_func.ginput4(x_loc_1, x_loc_0, dims1, Kdf);
        cov_func.ginput2(x_loc_1, x_loc_1, dims1, D);

        // Assembles block matrix [Kff Kdf{1}'; Kdf{1} D{1}]
        Index_t r_kff = Kff.rows(), c_kff = Kff.cols();
        Index_t r_kdf = Kdf[0].rows(), c_kdf = Kdf[0].cols();
        Ktemp.resize(r_kff + r_kdf, c_kff + c_kdf);
        Ktemp.setZero();

        Ktemp.block(0, 0, r_kff, c_kff) = Kff;
        Ktemp.block(r_kff, 0, r_kdf, c_kdf) = Kdf[0];
        Ktemp.block(0, c_kff, r_kff, r_kdf) = Kdf[0].transpose();
        Ktemp.block(r_kff, c_kff, r_kdf, r_kdf) = D[0];
    } else {
        FieldMatrixd tmp_cov;

        Ktemp.resize(x.rows(), x.rows());
        Ktemp.setZero();

#ifdef GPR_LINALG_SCALAPACK
        auto& _mpi_st = linalg::ScalapackState::instance();
        _mpi_st.initialize();
        int _mpi_rank = _mpi_st.myrank(), _mpi_np = _mpi_st.nprocs();
        int _mpi_blk = 0;
        // serial_per_rank: every rank computes every block locally and
        // skips the Allreduce. Used by the local-only oracle path
        // (evaluateEnergyAndGradientLocal) where each rank holds a
        // different theta_k and a collective would deadlock.
#define GPR_OWN_BLOCK() (serial_per_rank ? true : (_mpi_blk++ % _mpi_np == _mpi_rank))
#else
        (void)serial_per_rank;
#define GPR_OWN_BLOCK() true
#endif

        extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);

        if (GPR_OWN_BLOCK()) {
            cov_func.calculateCovarianceMatrix(x_loc_0, x_loc_0, tmp_cov);
            Ktemp.block(0, 0, tmp_cov.rows(), tmp_cov.cols()) = tmp_cov;
        }

        // OpenMP carve-out for the local-oracle path (serial_per_rank=true).
        // Parallelism is over the per-pairtype outer index n. Each (n, *)
        // tuple writes to disjoint blocks of Ktemp via assignBlockToMatrix
        // and reads only from cov_func's already-populated distance cache
        // (no writes to dist_calculator_ during this phase). Per-iteration
        // work buffers (x_loc_1, x_loc_2, Kdf, Kdf2, D, dims1, dims2) are
        // declared firstprivate so each thread gets its own; the hoisted
        // outer-scope copies stay valid for the non-OpenMP fallback.
        // Disabled when serial_per_rank=false: the GPR_OWN_BLOCK macro
        // side-effects _mpi_blk++, which is not race-free.
#if defined(GPR_OPENMP_LOCAL_ORACLE) && defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) if (serial_per_rank)              \
    firstprivate(x_loc_1, x_loc_2, dims1, dims2, Kdf, Kdf2, D)               \
    shared(Ktemp, cov_func, x, ind_Ddim, uDdim, x_loc_0)
#endif
        for (Index_t n = 0; n < uDdim.size(); ++n) {
            dims1(0, 0) = uDdim[n];
            extractCoordinatesByIndex(x, ind_Ddim, uDdim[n], x_loc_1);

            if (GPR_OWN_BLOCK()) {
                cov_func.ginput4(x_loc_1, x_loc_0, dims1, Kdf);
                cov_func.ginput2(x_loc_1, x_loc_1, dims1, D);

                assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[n], 0, Kdf[0],
                                    Ktemp);
                assignBlockToMatrix(ind_Ddim, ind_Ddim, 0, uDdim[n], Kdf[0],
                                    Ktemp, true);
                assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[n], uDdim[n],
                                    D[0], Ktemp);
            }

            for (Index_t m = n + 1; m < uDdim.size(); ++m) {
                if (GPR_OWN_BLOCK()) {
                    dims2(0, 0) = uDdim[m];
                    extractCoordinatesByIndex(x, ind_Ddim, uDdim[m], x_loc_2);
                    cov_func.ginput3(x_loc_1, x_loc_2, dims1, dims2, Kdf2);

                    assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[n], uDdim[m],
                                        Kdf2[0], Ktemp);
                    assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[m], uDdim[n],
                                        Kdf2[0], Ktemp, true);
                }
            }
        }

#ifdef GPR_LINALG_SCALAPACK
        if (do_reduce && !serial_per_rank && _mpi_np > 1)
            MPI_Allreduce(MPI_IN_PLACE, Ktemp.data(),
                          static_cast<int>(Ktemp.size()), MPI_DOUBLE, MPI_SUM,
                          linalg::ScalapackState::instance().world_comm());
#else
        (void)do_reduce;
#endif
#undef GPR_OWN_BLOCK
    }
}

template <typename CovFunc>
void GaussianProcessRegression::applyCrossCovarianceFunction(
    const EigenMatrix& x1, const EigenMatrix& x2,
    const Eigen::VectorXd& ind_Ddim, const Eigen::VectorXd& uDdim,
    const Eigen::VectorXd& ind_Ddim2, const Eigen::VectorXd& uDdim2,
    CovFunc& cov_func, EigenMatrix& Ktemp, bool do_reduce) const
{
    // PERF: For both sexpat and const functions the same matrices x1/x2 and
    // vectors ind_Ddim/ind_Ddim2 are passed. The coordinate extraction is
    // therefore redundant and repeated inside the loop. Optimization possible:
    //   1. Cache extracted coordinates across covariance function calls
    //   2. Reuse allocations for x_loc buffers
    //   3. Arrange memory for better cache locality

    FieldMatrixd x1_loc_0, x2_loc_0, x1_loc_1, x2_loc_1;
    FieldMatrixd C_temp;
    FieldMatrixIdx dims1, dims2;
    std::vector<FieldMatrixd> Kdf(1), Kdf2(1);

    Ktemp.resize(x1.rows(), x2.rows());
    Ktemp.setZero();
    dims1.resize(1, 1);
    dims2.resize(1, 1);

    /* Read-only maps avoid copying the index vectors. */
    Eigen::Map<const Eigen::ArrayXd> ind_Ddim_copy(ind_Ddim.data(),
                                                   ind_Ddim.size()),
        ind_Ddim2_copy(ind_Ddim2.data(), ind_Ddim2.size());

#ifdef GPR_LINALG_SCALAPACK
    auto& _mpi_st = linalg::ScalapackState::instance();
    _mpi_st.initialize();
    int _mpi_rank = _mpi_st.myrank(), _mpi_np = _mpi_st.nprocs();
    int _mpi_blk = 0;
#define GPR_OWN_BLOCK() (do_reduce ? (_mpi_blk++ % _mpi_np == _mpi_rank) : true)
#else
#define GPR_OWN_BLOCK() true
#endif

    x1_loc_0.resize((Index_t)(ind_Ddim_copy == 0).count(),
                    (Index_t)x1.cols() + 1);
    x1_loc_0.setZero();
    x2_loc_0.resize((Index_t)(ind_Ddim2_copy == 0).count(),
                    (Index_t)x2.cols() + 1);
    x2_loc_0.setZero();

    extractCoordinatesByIndex(x1, ind_Ddim, 0, x1_loc_0);
    extractCoordinatesByIndex(x2, ind_Ddim2, 0, x2_loc_0);

    // % Non-derivative observation non-derivative prediction
    if ((ind_Ddim_copy == 0).count() > 0 && (ind_Ddim2_copy == 0).count() > 0) {
        if (GPR_OWN_BLOCK()) {
            cov_func.calculateCovarianceMatrix(x1_loc_0, x2_loc_0, C_temp);
            assignBlockToMatrix(ind_Ddim, ind_Ddim2, 0, 0, C_temp, Ktemp);
        }
    }

    // % Non-derivative observation, derivative prediction
    if ((ind_Ddim_copy == 0).count() > 0) {
        for (Index_t i = 0; i < uDdim2.size(); ++i) {
            if (GPR_OWN_BLOCK()) {
                dims2(0, 0) = uDdim2[i];
                x2_loc_1.resize((Index_t)(ind_Ddim2_copy == uDdim2[i]).count(),
                                (Index_t)x2.cols() + 1);
                x2_loc_1.setZero();
                extractCoordinatesByIndex(x2, ind_Ddim2, uDdim2[i], x2_loc_1);
                cov_func.ginput4(x2_loc_1, x1_loc_0, dims2, Kdf);
                assignBlockToMatrix(ind_Ddim, ind_Ddim2, 0, uDdim2[i], Kdf[0],
                                    Ktemp, true);
            }
        }
    }

    // % Derivative observation non-derivative prediction
    if ((ind_Ddim2_copy == 0).count() > 0) {
        for (Index_t i = 0; i < uDdim.size(); ++i) {
            if (GPR_OWN_BLOCK()) {
                dims1(0, 0) = uDdim[i];
                x1_loc_1.resize((Index_t)(ind_Ddim_copy == uDdim[i]).count(),
                                (Index_t)x1.cols() + 1);
                x1_loc_1.setZero();
                extractCoordinatesByIndex(x1, ind_Ddim, uDdim[i], x1_loc_1);
                cov_func.ginput4(x1_loc_1, x2_loc_0, dims1, Kdf);
                assignBlockToMatrix(ind_Ddim, ind_Ddim2, uDdim[i], 0, Kdf[0],
                                    Ktemp);
            }
        }
    }

    // % Derivative observation, derivative prediction
    for (Index_t i = 0; i < uDdim.size(); ++i) {
        dims1(0, 0) = uDdim[i];
        x1_loc_1.resize((Index_t)(ind_Ddim_copy == uDdim[i]).count(),
                        (Index_t)x1.cols() + 1);
        x1_loc_1.setZero();
        extractCoordinatesByIndex(x1, ind_Ddim, uDdim[i], x1_loc_1);
        for (Index_t j = 0; j < uDdim2.size(); ++j) {
            if (GPR_OWN_BLOCK()) {
                dims2(0, 0) = uDdim2[j];
                x2_loc_1.resize((Index_t)(ind_Ddim2_copy == uDdim2[j]).count(),
                                (Index_t)x2.cols() + 1);
                x2_loc_1.setZero();
                extractCoordinatesByIndex(x2, ind_Ddim2, uDdim2[j], x2_loc_1);
                if (uDdim[i] == uDdim2[j]) {
                    cov_func.ginput2(x1_loc_1, x2_loc_1, dims1, Kdf2);
                } else {
                    cov_func.ginput3(x1_loc_1, x2_loc_1, dims1, dims2, Kdf2);
                }
                assignBlockToMatrix(ind_Ddim, ind_Ddim2, uDdim[i], uDdim2[j],
                                    Kdf2[0], Ktemp);
            }
        }
    }

#ifdef GPR_LINALG_SCALAPACK
    if (do_reduce && _mpi_np > 1)
        MPI_Allreduce(MPI_IN_PLACE, Ktemp.data(),
                      static_cast<int>(Ktemp.size()), MPI_DOUBLE, MPI_SUM,
                      linalg::ScalapackState::instance().world_comm());
#endif
#undef GPR_OWN_BLOCK
}

template <typename CovFunc>
void GaussianProcessRegression::accumulateCrossCovarianceMatVecLocal(
    const EigenMatrix& x1, const EigenMatrix& x2,
    const Eigen::VectorXd& ind_Ddim, const Eigen::VectorXd& uDdim,
    const Eigen::VectorXd& ind_Ddim2, const Eigen::VectorXd& uDdim2,
    CovFunc& cov_func, const Eigen::VectorXd& weights,
    Eigen::VectorXd& output, bool do_reduce) const
{
    FieldMatrixd x1_loc_0, x2_loc_0, x1_loc_1, x2_loc_1;
    FieldMatrixd C_temp;
    FieldMatrixIdx dims1, dims2;
    std::vector<FieldMatrixd> Kdf(1), Kdf2(1);

    const Index_t num_rep1 = getNumberOfRepetitiveIndices(ind_Ddim);
    const Index_t num_rep2 = getNumberOfRepetitiveIndices(ind_Ddim2);

    output.resize(x2.rows());
    output.setZero();
    dims1.resize(1, 1);
    dims2.resize(1, 1);

    const Index_t total_blocks =
        1 + static_cast<Index_t>(uDdim2.size()) + static_cast<Index_t>(uDdim.size()) +
        static_cast<Index_t>(uDdim.size() * uDdim2.size());
    Eigen::MatrixXd block_contribs =
        Eigen::MatrixXd::Zero(total_blocks, num_rep2);
    std::vector<Index_t> block_cols(static_cast<size_t>(total_blocks), 0);

    auto assign_block_contrib =
        [&](const Index_t row_val, const Index_t col_val,
            const FieldMatrixd& field, const Index_t block_idx,
            const bool transpose_field = false) {
            const Index_t row_start = row_val * num_rep1;
            const Eigen::Map<const Eigen::VectorXd> weight_block(
                weights.data() + row_start, num_rep1);

            const auto matrix_block =
                !transpose_field ? field : field.transpose();
            block_contribs.row(block_idx).noalias() =
                (matrix_block.transpose() * weight_block).transpose();
            block_cols[static_cast<size_t>(block_idx)] = col_val;
        };

    Eigen::Map<const Eigen::ArrayXd> ind_Ddim_copy(ind_Ddim.data(),
                                                   ind_Ddim.size());
    Eigen::Map<const Eigen::ArrayXd> ind_Ddim2_copy(ind_Ddim2.data(),
                                                    ind_Ddim2.size());

#ifdef GPR_LINALG_SCALAPACK
    auto& _mpi_st = linalg::ScalapackState::instance();
    _mpi_st.initialize();
    const Index_t mpi_rank = static_cast<Index_t>(_mpi_st.myrank());
    const Index_t mpi_np = static_cast<Index_t>(_mpi_st.nprocs());
    const auto owns_block = [&](const Index_t block_idx) {
        return !do_reduce || block_idx % mpi_np == mpi_rank;
    };
#else
    (void)do_reduce;
    const auto owns_block = [&](const Index_t) { return true; };
#endif

    x1_loc_0.resize((Index_t)(ind_Ddim_copy == 0).count(),
                    (Index_t)x1.cols() + 1);
    x1_loc_0.setZero();
    x2_loc_0.resize((Index_t)(ind_Ddim2_copy == 0).count(),
                    (Index_t)x2.cols() + 1);
    x2_loc_0.setZero();

    extractCoordinatesByIndex(x1, ind_Ddim, 0, x1_loc_0);
    extractCoordinatesByIndex(x2, ind_Ddim2, 0, x2_loc_0);

    Index_t block_idx = 0;
    if ((ind_Ddim_copy == 0).count() > 0 && (ind_Ddim2_copy == 0).count() > 0) {
        block_cols[static_cast<size_t>(block_idx)] = 0;
        if (owns_block(block_idx)) {
            cov_func.calculateCovarianceMatrix(x1_loc_0, x2_loc_0, C_temp);
            assign_block_contrib(0, 0, C_temp, block_idx);
        }
    }
    ++block_idx;

    if ((ind_Ddim_copy == 0).count() > 0) {
        for (Index_t i = 0; i < uDdim2.size(); ++i, ++block_idx) {
            const Index_t pred_block = static_cast<Index_t>(uDdim2[i]);
            block_cols[static_cast<size_t>(block_idx)] = pred_block;
            if (!owns_block(block_idx)) continue;

            dims2(0, 0) = pred_block;
            x2_loc_1.resize((Index_t)(ind_Ddim2_copy == pred_block).count(),
                            (Index_t)x2.cols() + 1);
            x2_loc_1.setZero();
            extractCoordinatesByIndex(x2, ind_Ddim2, pred_block, x2_loc_1);
            cov_func.ginput4(x2_loc_1, x1_loc_0, dims2, Kdf);
            assign_block_contrib(0, pred_block, Kdf[0], block_idx, true);
        }
    } else {
        block_idx += static_cast<Index_t>(uDdim2.size());
    }

    if ((ind_Ddim2_copy == 0).count() > 0) {
        for (Index_t i = 0; i < uDdim.size(); ++i, ++block_idx) {
            const Index_t obs_block = static_cast<Index_t>(uDdim[i]);
            block_cols[static_cast<size_t>(block_idx)] = 0;
            if (!owns_block(block_idx)) continue;

            dims1(0, 0) = obs_block;
            x1_loc_1.resize((Index_t)(ind_Ddim_copy == obs_block).count(),
                            (Index_t)x1.cols() + 1);
            x1_loc_1.setZero();
            extractCoordinatesByIndex(x1, ind_Ddim, obs_block, x1_loc_1);
            cov_func.ginput4(x1_loc_1, x2_loc_0, dims1, Kdf);
            assign_block_contrib(obs_block, 0, Kdf[0], block_idx);
        }
    } else {
        block_idx += static_cast<Index_t>(uDdim.size());
    }

    // Alpha-K GG-block fold (Schmitz / Chmiela JPCL 2022 eq.6,
    // vissue GPOptim-jopq). SexpAt-only env-gated alternative to the
    // per-(d1, d2) per-pair K_GG materialization below. Per-pair calls
    // are kept single-dim (so the cumulative-derivatives invariant on
    // calculateDerivatives* doesn't bite -- see Gradient.h INVARIANT),
    // but the per-pair K_GG matrix is never built; instead each
    // (D1, D2, D12) triple folds into the alpha-contracted
    // accumulators psi (over d1) and Q[d2] (over d1, per d2), then
    // the per-d2 output is reduced once at the end. Saves the
    // D-fold-redundant arithmetic of the 0.25 * D1 * D2 kernel term.
    constexpr bool _is_sexpat = std::is_same_v<CovFunc, SexpatCF>;
    static const bool _alpha_k_gg_enabled =
        std::getenv("GPR_ALPHA_K_GG") != nullptr;
    const bool _use_alpha_k_gg = _is_sexpat && _alpha_k_gg_enabled &&
                                 uDdim.size() > 0 && uDdim2.size() > 0;

    if (_use_alpha_k_gg) {
        if constexpr (_is_sexpat) {
            const Index_t d_train = static_cast<Index_t>(uDdim.size());
            const Index_t d_test = static_cast<Index_t>(uDdim2.size());

            // psi(i, j) = sum_{d1} alpha[d1, i] * D1_for_d1[i, j];
            // captured during the d2 = first iteration of each d1 since
            // D1 depends only on d1 (Schmitz alpha-K fold on the
            // 0.25 * D1 * D2 term).
            FieldMatrixd psi = FieldMatrixd::Zero(num_rep1, num_rep2);
            // Q_per_d2[j](i, j_col) = sum_{d1} alpha[d1, i] *
            //                         D12_for_(d1, j)[i, j_col].
            std::vector<FieldMatrixd> Q_per_d2(
                static_cast<size_t>(d_test),
                FieldMatrixd::Zero(num_rep1, num_rep2));
            // D2 depends only on d2; capture on the d1 = first iter.
            std::vector<FieldMatrixd> D2_cache(
                static_cast<size_t>(d_test));
            FieldMatrixd expdist_cap;
            bool expdist_captured = false;

            // Scratch outputs from computeGGSingleDimComponents.
            FieldMatrixd D1_tmp, D2_tmp, D12_tmp, expdist_tmp;

            for (Index_t i = 0; i < d_train; ++i) {
                const Index_t obs_block = static_cast<Index_t>(uDdim[i]);
                dims1(0, 0) = obs_block;
                x1_loc_1.resize(
                    (Index_t)(ind_Ddim_copy == obs_block).count(),
                    (Index_t)x1.cols() + 1);
                x1_loc_1.setZero();
                extractCoordinatesByIndex(x1, ind_Ddim, obs_block, x1_loc_1);

                const Eigen::Map<const Eigen::VectorXd> alpha_d1(
                    weights.data() + obs_block * num_rep1, num_rep1);

                for (Index_t j = 0; j < d_test; ++j, ++block_idx) {
                    const Index_t pred_block =
                        static_cast<Index_t>(uDdim2[j]);
                    block_cols[static_cast<size_t>(block_idx)] = pred_block;
                    if (!owns_block(block_idx)) continue;

                    dims2(0, 0) = pred_block;
                    x2_loc_1.resize(
                        (Index_t)(ind_Ddim2_copy == pred_block).count(),
                        (Index_t)x2.cols() + 1);
                    x2_loc_1.setZero();
                    extractCoordinatesByIndex(x2, ind_Ddim2, pred_block,
                                              x2_loc_1);

                    cov_func.computeGGSingleDimComponents(
                        x1_loc_1, x2_loc_1, dims1, dims2, D1_tmp, D2_tmp,
                        D12_tmp, expdist_tmp);

                    // D1 depends only on d1; fold into psi once per d1.
                    if (j == 0) {
                        psi.noalias() += alpha_d1.asDiagonal() * D1_tmp;
                    }
                    // D2 depends only on d2; cache once per d2.
                    if (i == 0) {
                        D2_cache[static_cast<size_t>(j)] = D2_tmp;
                    }
                    // expdist depends only on x1, x2 (shared across
                    // all (d1, d2)); capture once.
                    if (!expdist_captured) {
                        expdist_cap = expdist_tmp;
                        expdist_captured = true;
                    }
                    Q_per_d2[static_cast<size_t>(j)].noalias() +=
                        alpha_d1.asDiagonal() * D12_tmp;
                }
            }

            // Per-d2 reduction. Each owned (i=0, d2) block_idx receives
            // the full alpha-K result for that d2; other owned (i>0, d2)
            // block_idx rows stay zero so the trailing
            // ordered_sum_bcast + per-block accumulate at line 461+
            // doesn't double-count.
            if (expdist_captured) {
                const double magn = cov_func.getMagnSigma2Value();
                // block_idx for (i, j) at GG offset = first_GG_block +
                // i * d_test + j. We re-derive first_GG_block from the
                // current block_idx (which after the loop is at
                // first_GG_block + d_train * d_test).
                const Index_t first_GG_block =
                    block_idx - d_train * d_test;
                for (Index_t j = 0; j < d_test; ++j) {
                    const Index_t i0_block_idx = first_GG_block + j;
                    if (!owns_block(i0_block_idx)) continue;
                    const FieldMatrixd& D2_j =
                        D2_cache[static_cast<size_t>(j)];
                    const FieldMatrixd& Q_j =
                        Q_per_d2[static_cast<size_t>(j)];
                    if (D2_j.size() == 0 || Q_j.size() == 0) continue;
                    FieldMatrixd kf =
                        (magn *
                         expdist_cap.array() *
                         (-0.5 * Q_j.array() +
                          0.25 * D2_j.array() * psi.array()))
                            .matrix();
                    Eigen::VectorXd col_sum =
                        kf.colwise().sum().transpose();
                    block_contribs.row(i0_block_idx).noalias() =
                        col_sum.transpose();
                }
            }
        }
    } else {
        for (Index_t i = 0; i < uDdim.size(); ++i) {
            const Index_t obs_block = static_cast<Index_t>(uDdim[i]);
            dims1(0, 0) = obs_block;
            x1_loc_1.resize((Index_t)(ind_Ddim_copy == obs_block).count(),
                            (Index_t)x1.cols() + 1);
            x1_loc_1.setZero();
            extractCoordinatesByIndex(x1, ind_Ddim, obs_block, x1_loc_1);
            for (Index_t j = 0; j < uDdim2.size(); ++j, ++block_idx) {
                const Index_t pred_block = static_cast<Index_t>(uDdim2[j]);
                block_cols[static_cast<size_t>(block_idx)] = pred_block;
                if (!owns_block(block_idx)) continue;

                dims2(0, 0) = pred_block;
                x2_loc_1.resize(
                    (Index_t)(ind_Ddim2_copy == pred_block).count(),
                    (Index_t)x2.cols() + 1);
                x2_loc_1.setZero();
                extractCoordinatesByIndex(x2, ind_Ddim2, pred_block,
                                          x2_loc_1);
                if (obs_block == pred_block) {
                    cov_func.ginput2(x1_loc_1, x2_loc_1, dims1, Kdf2);
                } else {
                    cov_func.ginput3(x1_loc_1, x2_loc_1, dims1, dims2,
                                     Kdf2);
                }
                assign_block_contrib(obs_block, pred_block, Kdf2[0],
                                     block_idx);
            }
        }
    }

#ifdef GPR_LINALG_SCALAPACK
    if (do_reduce && mpi_np > 1) {
        linalg::ordered_sum_bcast(
            block_contribs.data(), static_cast<int>(block_contribs.size()));
    }
    // After ordered_sum_bcast, block_contribs is bit-identical on every rank.
    // block_cols was populated unconditionally per-rank earlier in the loop
    // (set before the owns_block check) so it is also identical. Output
    // therefore assembles to the same value on every rank without needing the
    // previous trailing MPI_Bcast(output) round-trip.
#endif
    for (Index_t idx = 0; idx < total_blocks; ++idx) {
        const Index_t col_start =
            block_cols[static_cast<size_t>(idx)] * num_rep2;
        output.segment(col_start, num_rep2).noalias() +=
            block_contribs.row(idx).transpose();
    }
}

template <typename CovFunc>
void GaussianProcessRegression::calculateGradientWithCovFunc(
    const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
    const Eigen::VectorXd& uDdim, const Eigen::VectorXd& b,
    const EigenMatrix& invC, CovFunc& cov_func, FieldMatrixd& gdata,
    FieldMatrixd& gprior, bool serial_per_rank)
{
#ifdef GPR_LINALG_SCALAPACK
    if (!serial_per_rank) (void)invC;
#else
    (void)serial_per_rank;
#endif
    std::vector<FieldMatrixd> DKffa;
    FieldMatrixd x_loc_0, x_loc_1, x_loc_2;
    FieldMatrixIdx dims1, dims2;
    FieldMatrixd gprior_cf;
    Index_t number_of_rep_indices = getNumberOfRepetitiveIndices(ind_Ddim);

    // NOTE: ind_Ddim encodes pairtype-based repetitive indices; the block
    // size per index equals number_of_rep_indices (atoms per image).
    x_loc_0.resize(number_of_rep_indices, (Index_t)x.cols() + 1);
    x_loc_0.setZero();
    x_loc_1.resize(number_of_rep_indices, (Index_t)x.cols() + 1);
    x_loc_1.setZero();
    x_loc_2.resize(number_of_rep_indices, (Index_t)x.cols() + 1);
    x_loc_2.setZero();

    dims1.resize(1, 1);
    dims2.resize(1, 1);

    gprior_cf = cov_func.calculateLogPriorGradient();
    gprior_cf *= -1.;

    extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);
#ifdef GPR_LINALG_SCALAPACK
    if (!serial_per_rank && hasTrainingPermutation()) {
        FieldMatrixd x_loc_probe_1(1, (Index_t)x.cols() + 1);
        FieldMatrixd x_loc_probe_2(1, (Index_t)x.cols() + 1);
        x_loc_probe_1.setZero();
        x_loc_probe_2.setZero();
        x_loc_probe_1.block(0, 0, 1, x.cols()) = x.block(0, 0, 1, x.cols());
        x_loc_probe_2 = x_loc_probe_1;
        cov_func.calculateGradOfCovMatrix(x_loc_probe_1, x_loc_probe_2, DKffa);
    } else
#endif
    {
        cov_func.calculateGradOfCovMatrix(x_loc_0, x_loc_0, DKffa);
    }

    if (DKffa.size() != 0) {
        gdata.resize(1, (Index_t)DKffa.size());

#ifdef GPR_LINALG_SCALAPACK
        auto& _mpi_st = linalg::ScalapackState::instance();
        if (!serial_per_rank) _mpi_st.initialize();
        int _mpi_np = serial_per_rank ? 1 : _mpi_st.nprocs();
#else
#endif

        const Index_t n_hp = static_cast<Index_t>(DKffa.size());
        std::vector<double> Cdl(n_hp, 0.0);
        std::vector<double> Bdl(n_hp, 0.0);
        const Index_t Ddim_rows = (Index_t)ind_Ddim.rows();
        const Index_t num_rep =
            Ddim_rows / (ind_Ddim(Ddim_rows - 1) + 1);

#ifdef GPR_LINALG_SCALAPACK
        const int dk_n = static_cast<int>(Ddim_rows);
        const int dk_local_rows = serial_per_rank ? 0 : _mpi_st.local_rows(dk_n);
        const int dk_local_cols = serial_per_rank ? 0 : _mpi_st.local_cols(dk_n);
        int dk_desc[9];
        if (!serial_per_rank) _mpi_st.make_desc(dk_n, dk_n, dk_desc);
        std::vector<std::vector<double>> DKdist(
            n_hp, std::vector<double>(static_cast<size_t>(dk_local_rows) *
                                          static_cast<size_t>(dk_local_cols),
                                      0.0));

        auto assign_owned_entry =
            [&](std::vector<double>& dk_local, const Index_t global_row,
                const Index_t global_col, const double value) {
                if (!_mpi_st.owns_global_entry(static_cast<int>(global_row),
                                               static_cast<int>(global_col)))
                    return;

                const int local_i = _mpi_st.local_index_for_global(
                    static_cast<int>(global_row), _mpi_st.block_size(),
                    _mpi_st.myrow(), _mpi_st.nprow());
                const int local_j = _mpi_st.local_index_for_global(
                    static_cast<int>(global_col), _mpi_st.block_size(),
                    _mpi_st.mycol(), _mpi_st.npcol());
                dk_local[static_cast<size_t>(local_i) +
                         static_cast<size_t>(local_j) * dk_local_rows] += value;
            };
        (void)assign_owned_entry;
#endif

#ifdef GPR_LINALG_SCALAPACK
        if (!serial_per_rank && hasTrainingPermutation()) {
            const Index_t tile_size =
                static_cast<Index_t>(_mpi_st.block_size());
            const Index_t expected_tile_size =
                static_cast<Index_t>(ind_Ddim.maxCoeff()) + 1;
            gpr::assertMsg(tile_size == expected_tile_size,
                           "ScaLAPACK gradient path requires tile-sized observation blocks");

            FieldMatrixIdx pair_dims1(1, 1), pair_dims2(1, 1);
            std::vector<Index_t> owned_obs_rows;
            std::vector<Index_t> owned_obs_cols;
            std::vector<FieldMatrixd> pair_lower;
            const Index_t proc_rows = static_cast<Index_t>(_mpi_st.nprow());
            const Index_t proc_cols = static_cast<Index_t>(_mpi_st.npcol());
            const Index_t my_row = static_cast<Index_t>(_mpi_st.myrow());
            const Index_t my_col = static_cast<Index_t>(_mpi_st.mycol());
            for (Index_t obs = 0; obs < num_rep; ++obs) {
                if (obs % proc_rows == my_row)
                    owned_obs_rows.push_back(obs);
                if (obs % proc_cols == my_col)
                    owned_obs_cols.push_back(obs);
            }

            auto build_observation_subset =
                [&](const Index_t dim_ind, const std::vector<Index_t>& obs_inds,
                    FieldMatrixd& x_loc_subset) {
                    x_loc_subset.resize(obs_inds.size(), (Index_t)x.cols() + 1);
                    x_loc_subset.setZero();
                    for (size_t local_idx = 0; local_idx < obs_inds.size();
                         ++local_idx) {
                        x_loc_subset.block(local_idx, 0, 1, x.cols()) =
                            x.block(dim_ind * num_rep + obs_inds[local_idx], 0,
                                    1, x.cols());
                    }
                };

            auto accumulate_owned_subset =
                [&](const Index_t row_val, const Index_t col_val,
                    const std::vector<FieldMatrixd>& fields,
                    const bool transpose_field = false) {
                    // Pass 1: DKdist writes in column-major-contiguous order
                    // (local_j outer, local_i inner) so successive
                    // assign_owned_entry calls walk the dk_local buffer with
                    // stride 1 instead of stride dk_local_rows. At synthetic
                    // n_obs=200 each DKdist[elt] is ~320 KB; the original
                    // i-outer pattern was the source of the 36.5 % LL miss
                    // hotspot cachegrind attributed to this lambda.
                    for (size_t local_j = 0; local_j < owned_obs_cols.size();
                         ++local_j) {
                        const Index_t obs_j = owned_obs_cols[local_j];
                        const Index_t col_j_idx = obs_j * tile_size + col_val;

                        for (size_t local_i = 0;
                             local_i < owned_obs_rows.size(); ++local_i) {
                            const Index_t obs_i = owned_obs_rows[local_i];
                            const Index_t row_i_idx =
                                obs_i * tile_size + row_val;
                            if (!_mpi_st.owns_global_entry(
                                    static_cast<int>(row_i_idx),
                                    static_cast<int>(col_j_idx)))
                                continue;
                            for (Index_t elt = 0; elt < n_hp; ++elt) {
                                const double value =
                                    !transpose_field
                                        ? fields[elt](local_i, local_j)
                                        : fields[elt](local_j, local_i);
                                assign_owned_entry(DKdist[elt], row_i_idx,
                                                   col_j_idx, value);
                            }
                        }
                    }
                    // Pass 2: Bdl accumulates in the original (local_i outer,
                    // local_j inner, elt innermost) order so the floating-point
                    // sum order is byte-for-byte identical to the previous
                    // implementation. The reduction-order sensitivity that
                    // sank the rejected e47e89b2 batched PDTRSM is preserved
                    // here precisely so SCG trajectory does not drift.
                    for (size_t local_i = 0; local_i < owned_obs_rows.size();
                         ++local_i) {
                        const Index_t obs_i = owned_obs_rows[local_i];
                        const Index_t row_i_idx = obs_i * tile_size + row_val;
                        for (size_t local_j = 0;
                             local_j < owned_obs_cols.size(); ++local_j) {
                            const Index_t obs_j = owned_obs_cols[local_j];
                            const Index_t col_j_idx =
                                obs_j * tile_size + col_val;
                            if (!_mpi_st.owns_global_entry(
                                    static_cast<int>(row_i_idx),
                                    static_cast<int>(col_j_idx)))
                                continue;
                            for (Index_t elt = 0; elt < n_hp; ++elt) {
                                const double value =
                                    !transpose_field
                                        ? fields[elt](local_i, local_j)
                                        : fields[elt](local_j, local_i);
                                Bdl[elt] +=
                                    b(row_i_idx) * value * b(col_j_idx);
                            }
                        }
                    }
                };

            if (!owned_obs_rows.empty() && !owned_obs_cols.empty()) {
                FieldMatrixd ff_rows, ff_cols;
                FieldMatrixd df_rows, df_cols;
                FieldMatrixd dg_rows, dg_cols;

                build_observation_subset(0, owned_obs_rows, ff_rows);
                build_observation_subset(0, owned_obs_cols, ff_cols);

                pair_lower.clear();
                cov_func.calculateGradOfCovMatrix(ff_rows, ff_cols, pair_lower);
                accumulate_owned_subset(0, 0, pair_lower);

                for (Index_t n = 0; n < uDdim.size(); ++n) {
                    pair_dims1(0, 0) = uDdim[n];
                    build_observation_subset(uDdim[n], owned_obs_rows, df_rows);
                    build_observation_subset(uDdim[n], owned_obs_cols, df_cols);

                    pair_lower.clear();
                    cov_func.calculateGradOfCovMatrixWithDerivatives(
                        df_rows, ff_cols, pair_dims1, pair_lower);
                    accumulate_owned_subset(uDdim[n], 0, pair_lower);

                    pair_lower.clear();
                    cov_func.calculateGradOfCovMatrixWithDerivatives(
                        df_cols, ff_rows, pair_dims1, pair_lower);
                    accumulate_owned_subset(0, uDdim[n], pair_lower, true);

                    pair_lower.clear();
                    cov_func.calculateGradOfCovMatrixWithDerivatives2(
                        df_rows, df_cols, pair_dims1, pair_dims1, pair_lower);
                    accumulate_owned_subset(uDdim[n], uDdim[n], pair_lower);

                    for (Index_t m = n + 1; m < uDdim.size(); ++m) {
                        pair_dims2(0, 0) = uDdim[m];
                        build_observation_subset(uDdim[m], owned_obs_rows,
                                                 dg_rows);
                        build_observation_subset(uDdim[m], owned_obs_cols,
                                                 dg_cols);

                        pair_lower.clear();
                        cov_func.calculateGradOfCovMatrixWithDerivatives2(
                            df_rows, dg_cols, pair_dims1, pair_dims2,
                            pair_lower);
                        accumulate_owned_subset(uDdim[n], uDdim[m], pair_lower);

                        pair_lower.clear();
                        cov_func.calculateGradOfCovMatrixWithDerivatives2(
                            dg_rows, df_cols, pair_dims2, pair_dims1,
                            pair_lower);
                        accumulate_owned_subset(uDdim[m], uDdim[n], pair_lower);
                    }
                }
            }
        } else if (!serial_per_rank) {
            auto accumulate_distributed_block =
                [&](const Index_t row_val, const Index_t col_val,
                    const FieldMatrixd& field, std::vector<double>& dk_local,
                    double& quad_accum, const bool transpose_field = false) {
                    const Index_t i_start = row_val * num_rep;
                    const Index_t j_start = col_val * num_rep;

                    for (Index_t local_i = 0; local_i < num_rep; ++local_i) {
                        const Index_t global_i = i_start + local_i;
                        const double alpha_i = b(global_i);
                        for (Index_t local_j = 0; local_j < num_rep; ++local_j) {
                            const Index_t global_j = j_start + local_j;
                            const double field_value = !transpose_field
                                                           ? field(local_i, local_j)
                                                           : field(local_j, local_i);

                            int perm_i = static_cast<int>(global_i);
                            int perm_j = static_cast<int>(global_j);
                            if (hasTrainingPermutation()) {
                                perm_i = static_cast<int>(
                                    training_permutation_.inv_perm[global_i]);
                                perm_j = static_cast<int>(
                                    training_permutation_.inv_perm[global_j]);
                            }

                            if (!_mpi_st.owns_global_entry(perm_i, perm_j))
                                continue;

                            assign_owned_entry(
                                dk_local, static_cast<Index_t>(perm_i),
                                static_cast<Index_t>(perm_j), field_value);
                            quad_accum += alpha_i * field_value * b(global_j);
                        }
                    }
                };

            for (Index_t elt = 0; elt < DKffa.size(); ++elt)
                accumulate_distributed_block(0, 0, DKffa[elt], DKdist[elt],
                                             Bdl[elt]);

            std::vector<FieldMatrixd> Kdf;
            std::vector<FieldMatrixd> Kdf2;
            std::vector<FieldMatrixd> D;

            for (Index_t n = 0; n < uDdim.size(); ++n) {
                Kdf.clear();
                Kdf2.clear();
                D.clear();

                dims1(0, 0) = uDdim[n];
                extractCoordinatesByIndex(x, ind_Ddim, uDdim[n], x_loc_1);
                cov_func.calculateGradOfCovMatrixWithDerivatives(
                    x_loc_1, x_loc_0, dims1, Kdf);
                cov_func.calculateGradOfCovMatrixWithDerivatives2(
                    x_loc_1, x_loc_1, dims1, dims1, D);

                for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                    accumulate_distributed_block(uDdim[n], 0, Kdf[elt],
                                                 DKdist[elt], Bdl[elt]);
                    accumulate_distributed_block(0, uDdim[n], Kdf[elt],
                                                 DKdist[elt], Bdl[elt], true);
                    accumulate_distributed_block(uDdim[n], uDdim[n], D[elt],
                                                 DKdist[elt], Bdl[elt]);
                }

                for (Index_t m = n + 1; m < uDdim.size(); ++m) {
                    dims2(0, 0) = uDdim[m];
                    extractCoordinatesByIndex(x, ind_Ddim, uDdim[m], x_loc_2);
                    cov_func.calculateGradOfCovMatrixWithDerivatives2(
                        x_loc_1, x_loc_2, dims1, dims2, Kdf2);

                    for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                        accumulate_distributed_block(uDdim[n], uDdim[m],
                                                     Kdf2[elt], DKdist[elt],
                                                     Bdl[elt]);
                        accumulate_distributed_block(uDdim[m], uDdim[n],
                                                     Kdf2[elt], DKdist[elt],
                                                     Bdl[elt], true);
                    }
                }
            }
        }

        if (!serial_per_rank) {
            // Per-DK PDTRSM math is unchanged (so the bit-reduction-order
            // drift from the rejected e47e89b2 cannot recur). The Cdl
            // ordered_sum_bcast is deferred and coalesced with the Bdl
            // bcast at the gradient-vector assembly site below.
            for (Index_t elt = 0; elt < n_hp; ++elt)
                Cdl[elt] =
                    linalg::trace_cholesky_solve_scalapack_distributed_local(
                        L, DKdist[elt].data(), dk_desc, dk_n, dk_n);
        }
#endif

        // Eigen-style Cdl/Bdl path: always taken in non-SCALAPACK builds
        // and also in SCALAPACK builds when serial_per_rank=true (so the
        // local oracle can compute the gradient without entering any
        // collective). Cdl + Bdl are reset before recomputing under
        // serial_per_rank to avoid double-counting on top of any
        // partial accumulation from the SCALAPACK distributed loops
        // above.
#ifdef GPR_LINALG_SCALAPACK
        if (serial_per_rank) {
            std::fill(Cdl.begin(), Cdl.end(), 0.0);
            std::fill(Bdl.begin(), Bdl.end(), 0.0);
        }
#endif
#ifdef GPR_LINALG_SCALAPACK
        if (serial_per_rank)
#endif
        {
            // Diagonal n=0 contribution: single-shot, no useful parallelism.
            for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                accumulateBlockContribution(ind_Ddim, ind_Ddim, 0, 0,
                                            DKffa[elt], invC, b, Cdl[elt],
                                            Bdl[elt]);
            }

            // OpenMP carve-out for the serial_per_rank=true gradient path.
            // Per-thread Cdl_thread / Bdl_thread length-n_hp accumulators are
            // sum-reduced into the shared Cdl / Bdl in a critical section.
            // Sum order across threads is non-deterministic; for the SVGD
            // oracle that's accepted because dynamic scheduling is what
            // gives the speedup and SVGD steps already carry stochastic
            // noise on top (Liu-Wang 2016 Sec 3 + sympy A3, A7). The
            // if-clause collapses the parallel region back to single-thread
            // when serial_per_rank=false so the macro stays correct in the
            // distributed (non-local-oracle) builds.
#if defined(GPR_OPENMP_LOCAL_ORACLE) && defined(_OPENMP)
#pragma omp parallel if (serial_per_rank)                                    \
    firstprivate(x_loc_1, x_loc_2, dims1, dims2)                             \
    shared(Cdl, Bdl, cov_func, invC, b, x, ind_Ddim, uDdim, x_loc_0,         \
           DKffa, n_hp)
#endif
            {
                std::vector<double> Cdl_thread(static_cast<size_t>(n_hp), 0.0);
                std::vector<double> Bdl_thread(static_cast<size_t>(n_hp), 0.0);
                std::vector<FieldMatrixd> Kdf;
                std::vector<FieldMatrixd> Kdf2;
                std::vector<FieldMatrixd> D;

#if defined(GPR_OPENMP_LOCAL_ORACLE) && defined(_OPENMP)
#pragma omp for schedule(dynamic) nowait
#endif
                for (Index_t n = 0; n < uDdim.size(); ++n) {
                    Kdf.clear();
                    Kdf2.clear();
                    D.clear();

                    dims1(0, 0) = uDdim[n];
                    extractCoordinatesByIndex(x, ind_Ddim, uDdim[n], x_loc_1);

                    cov_func.calculateGradOfCovMatrixWithDerivatives(
                        x_loc_1, x_loc_0, dims1, Kdf);
                    cov_func.calculateGradOfCovMatrixWithDerivatives2(
                        x_loc_1, x_loc_1, dims1, dims1, D);

                    for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                        accumulateBlockContribution(
                            ind_Ddim, ind_Ddim, uDdim[n], 0, Kdf[elt], invC,
                            b, Cdl_thread[elt], Bdl_thread[elt]);
                        accumulateBlockContribution(
                            ind_Ddim, ind_Ddim, 0, uDdim[n], Kdf[elt], invC,
                            b, Cdl_thread[elt], Bdl_thread[elt], true);
                        accumulateBlockContribution(
                            ind_Ddim, ind_Ddim, uDdim[n], uDdim[n], D[elt],
                            invC, b, Cdl_thread[elt], Bdl_thread[elt]);
                    }

                    for (Index_t m = n + 1; m < uDdim.size(); ++m) {
                        dims2(0, 0) = uDdim[m];
                        extractCoordinatesByIndex(x, ind_Ddim, uDdim[m],
                                                  x_loc_2);
                        cov_func.calculateGradOfCovMatrixWithDerivatives2(
                            x_loc_1, x_loc_2, dims1, dims2, Kdf2);

                        for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                            accumulateBlockContribution(
                                ind_Ddim, ind_Ddim, uDdim[n], uDdim[m],
                                Kdf2[elt], invC, b, Cdl_thread[elt],
                                Bdl_thread[elt]);
                            accumulateBlockContribution(
                                ind_Ddim, ind_Ddim, uDdim[m], uDdim[n],
                                Kdf2[elt], invC, b, Cdl_thread[elt],
                                Bdl_thread[elt], true);
                        }
                    }
                }

#if defined(GPR_OPENMP_LOCAL_ORACLE) && defined(_OPENMP)
#pragma omp critical
#endif
                {
                    for (Index_t elt = 0; elt < n_hp; ++elt) {
                        Cdl[elt] += Cdl_thread[elt];
                        Bdl[elt] += Bdl_thread[elt];
                    }
                }
            }
        }

        // Evaluate the gradient with respect to covariance function parameters.
        {
#ifdef GPR_LINALG_SCALAPACK
            if (!serial_per_rank && _mpi_np > 1 && n_hp > 0) {
                // Combine the Cdl (trace term) and Bdl (quadratic term)
                // ordered_sum_bcast collectives into one. Per-element
                // reduction order is identical to two separate bcasts because
                // ordered_sum_bcast iterates entries by index then ranks by
                // canonical order, so the two halves of the buffer reduce
                // independently in the same per-element order.
                std::vector<double> trace_and_quad(2 * n_hp);
                std::copy_n(Cdl.data(), n_hp, trace_and_quad.data());
                std::copy_n(Bdl.data(), n_hp, trace_and_quad.data() + n_hp);
                linalg::ordered_sum_bcast(trace_and_quad.data(),
                                          static_cast<int>(2 * n_hp));
                std::copy_n(trace_and_quad.data(), n_hp, Cdl.data());
                std::copy_n(trace_and_quad.data() + n_hp, n_hp, Bdl.data());
            }
#endif

            for (Index_t elt = 0; elt < n_hp; ++elt)
                *(gdata.data() + elt) = 0.5 * (Cdl[elt] - Bdl[elt]);
        }
        gpr::field::appendRows(gprior, gprior_cf);
    }
}

inline void GaussianProcessRegression::assembleDirectionalCovarianceDerivatives(
    const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
    const Eigen::VectorXd& uDdim, const Eigen::VectorXd& direction,
    EigenMatrix& first, EigenMatrix& second, bool serial_per_rank) const
{
    FieldMatrixd x_loc_0, x_loc_1, x_loc_2;
    FieldMatrixIdx dims1, dims2;
    FieldMatrixd block_first, block_second;
    const Index_t number_of_rep_indices = getNumberOfRepetitiveIndices(ind_Ddim);

    x_loc_0.resize(number_of_rep_indices, static_cast<Index_t>(x.cols()) + 1);
    x_loc_0.setZero();
    x_loc_1.resize(number_of_rep_indices, static_cast<Index_t>(x.cols()) + 1);
    x_loc_1.setZero();
    x_loc_2.resize(number_of_rep_indices, static_cast<Index_t>(x.cols()) + 1);
    x_loc_2.setZero();
    dims1.resize(1, 1);
    dims2.resize(1, 1);

    first.resize(x.rows(), x.rows());
    first.setZero();
    second.resize(x.rows(), x.rows());
    second.setZero();

#ifdef GPR_LINALG_SCALAPACK
    int _mpi_rank = 0, _mpi_np = 1;
    if (!serial_per_rank) {
        auto& _mpi_st = linalg::ScalapackState::instance();
        _mpi_rank = _mpi_st.myrank();
        _mpi_np = _mpi_st.nprocs();
    }
    int _mpi_blk = 0;
#define GPR_OWN_BLOCK() \
    (serial_per_rank || (_mpi_blk++ % _mpi_np == _mpi_rank))
#else
#define GPR_OWN_BLOCK() true
#endif

    extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);
    if (GPR_OWN_BLOCK()) {
        sexpat_cov_func->calculateDirectionalCovarianceMatrix(
            x_loc_0, x_loc_0, direction, block_first, block_second);
        if (block_first.size() != 0) {
            assignBlockToMatrix(ind_Ddim, ind_Ddim, 0, 0, block_first, first);
            assignBlockToMatrix(ind_Ddim, ind_Ddim, 0, 0, block_second, second);
        }
    }

    for (Index_t n = 0; n < uDdim.size(); ++n) {
        dims1(0, 0) = uDdim[n];
        extractCoordinatesByIndex(x, ind_Ddim, uDdim[n], x_loc_1);

        if (GPR_OWN_BLOCK()) {
            sexpat_cov_func->calculateDirectionalCovarianceMatrixWithDerivatives(
                x_loc_1, x_loc_0, dims1, direction, block_first, block_second);
            if (block_first.size() != 0) {
                assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[n], 0,
                                    block_first, first);
                assignBlockToMatrix(ind_Ddim, ind_Ddim, 0, uDdim[n],
                                    block_first, first, true);
                assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[n], 0,
                                    block_second, second);
                assignBlockToMatrix(ind_Ddim, ind_Ddim, 0, uDdim[n],
                                    block_second, second, true);
            }

            sexpat_cov_func
                ->calculateDirectionalCovarianceMatrixWithDerivatives2(
                    x_loc_1, x_loc_1, dims1, dims1, direction, block_first,
                    block_second);
            if (block_first.size() != 0) {
                assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[n], uDdim[n],
                                    block_first, first);
                assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[n], uDdim[n],
                                    block_second, second);
            }
        }

        for (Index_t m = n + 1; m < uDdim.size(); ++m) {
            if (GPR_OWN_BLOCK()) {
                dims2(0, 0) = uDdim[m];
                extractCoordinatesByIndex(x, ind_Ddim, uDdim[m], x_loc_2);
                sexpat_cov_func
                    ->calculateDirectionalCovarianceMatrixWithDerivatives2(
                        x_loc_1, x_loc_2, dims1, dims2, direction, block_first,
                        block_second);
                if (block_first.size() != 0) {
                    assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[n], uDdim[m],
                                        block_first, first);
                    assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[m], uDdim[n],
                                        block_first, first, true);
                    assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[n], uDdim[m],
                                        block_second, second);
                    assignBlockToMatrix(ind_Ddim, ind_Ddim, uDdim[m], uDdim[n],
                                        block_second, second, true);
                }
            }
        }
    }

#ifdef GPR_LINALG_SCALAPACK
    if (!serial_per_rank && _mpi_np > 1) {
        MPI_Allreduce(MPI_IN_PLACE, first.data(), static_cast<int>(first.size()),
                      MPI_DOUBLE, MPI_SUM, linalg::ScalapackState::instance().world_comm());
        MPI_Allreduce(MPI_IN_PLACE, second.data(),
                      static_cast<int>(second.size()), MPI_DOUBLE, MPI_SUM,
                      linalg::ScalapackState::instance().world_comm());
    }
#endif
#undef GPR_OWN_BLOCK

    const Eigen::Index n_cov_params = covarianceParameterCount();
    if (direction.size() > n_cov_params) {
        const double noise = likelihoodNoiseVariance();
        if (noise > 0.0) {
            const double noise_dir = direction(direction.size() - 1);
            first.diagonal().array() += noise * noise_dir;
            second.diagonal().array() += noise * noise_dir * noise_dir;
        }
    }
}

inline void GaussianProcessRegression::setJitterSigma2(const Index_t value)
{
    jitter_sigma2 = value;
    ++laplace_model_revision_;
}

inline void GaussianProcessRegression::setParameters(const GPRSetup& parameters)
{
    sigma2 = parameters.sigma2;
    theta_includes_likelihood_noise_ = false;
    jitter_sigma2 = parameters.jitter_sigma2;
    optimization_alg = parameters.optimization_alg;
    hyperparameter_optimization_mode_ =
        (parameters.optimization_alg == INLA_opt)
            ? HyperparameterOptimizationMode::INLA
            : HyperparameterOptimizationMode::SCG;
    ++laplace_model_revision_;
}

inline LikGaussian& GaussianProcessRegression::getLikGaussian()
{
    return *lik_gaussian;
}

inline const LikGaussian& GaussianProcessRegression::getLikGaussian() const
{
    return *lik_gaussian;
}

inline SexpatCF& GaussianProcessRegression::getSexpAtCovarianceFunction()
{
    return *sexpat_cov_func;
}

inline const SexpatCF&
GaussianProcessRegression::getSexpAtCovarianceFunction() const
{
    return *sexpat_cov_func;
}

inline ConstantCF& GaussianProcessRegression::getConstantCovarianceFunction()
{
    return *const_cov_fun;
}

inline const ConstantCF&
GaussianProcessRegression::getConstantCovarianceFunction() const
{
    return *const_cov_fun;
}

inline Index_t GaussianProcessRegression::getNumberOfPotentialCalls() const
{
    return num_of_potential_calls;
}

} /* namespace gpr */

#endif /* GPR_ML_GAUSSIANPROCESSREGRESSION_INL_ */
