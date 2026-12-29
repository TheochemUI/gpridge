// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

#include "PhaseTimers.h"
#include "gpr/linalg/Backend.h"
#include "gpr/linalg/CompensatedSum.h"
#include "gpr/linalg/ExactSum.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/MpiCollectives.h"
#include "gpr/linalg/TileParallel.h"
#include "gpr/ml/BlockOwnership.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "gpr/linalg/DistributedState.h"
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

#include <cstring>
namespace gpr {

inline Index_t GaussianProcessRegression::getNumberOfRepetitiveIndices(
    const Eigen::VectorXd& ind_Ddim) const
{
    if (ind_Ddim.rows() == 0) {
        return 0;
    }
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
GaussianProcessRegression::CovarianceAssemblyOwnership
GaussianProcessRegression::applyCovarianceFunction(
    const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
    const Eigen::VectorXd& uDdim, CovFunc& cov_func, EigenMatrix& Ktemp,
    bool do_reduce, bool serial_per_rank) const
{
    if constexpr (std::is_same<typename std::decay<CovFunc>::type,
                               SexpatCF>::value) {
        if (assembleCompositeJointCovariance(x, ind_Ddim, cov_func, Ktemp)) {
            return CovarianceAssemblyOwnership::Complete;
        }
    }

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
        // but is untested in integration tests -- CuH2 always takes the
        // multi-dimensional branch.
        dims1(0, 0) = (uDdim.size() > 0) ? uDdim[0] : 1;

        extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);
        extractCoordinatesByIndex(x, ind_Ddim, 1, x_loc_1);

        cov_func.calculateCovarianceMatrix(x_loc_0, x_loc_0, Kff);
        cov_func.ginput4(x_loc_1, x_loc_0, dims1, Kdf);
        cov_func.ginput2(x_loc_1, x_loc_1, dims1, D);

        // Assembles block matrix [Kff Kdf{1}'; Kdf{1} D{1}]
        Index_t r_kff = Kff.rows(), c_kff = Kff.cols();
        Index_t r_kdf = Kdf[0].rows(), c_kdf = Kdf[0].cols();
        Ktemp.resize(r_kff + r_kdf, c_kff + r_kdf);
        Ktemp.setZero();

        Ktemp.block(0, 0, r_kff, c_kff) = Kff;
        Ktemp.block(r_kff, 0, r_kdf, c_kdf) = Kdf[0];
        Ktemp.block(0, c_kff, r_kff, r_kdf) = Kdf[0].transpose();
        Ktemp.block(r_kff, c_kff, r_kdf, r_kdf) = D[0];
    } else {
        FieldMatrixd tmp_cov;

        Ktemp.resize(x.rows(), x.rows());
        Ktemp.setZero();

        int _mpi_rank = 0, _mpi_np = 1;
#ifdef GPR_LINALG_SCALAPACK
        if (!serial_per_rank) {
            auto& _mpi_st = backend().distributed();
            _mpi_st.initialize();
            _mpi_rank = _mpi_st.myrank();
            _mpi_np = _mpi_st.nprocs();
        }
#endif
        // serial_per_rank: every rank computes every block locally and
        // skips the Allreduce. Used by the local-only oracle path
        // (evaluateEnergyAndGradientLocal) where each rank holds a
        // different theta_k and a collective, which includes the creation
        // of the process grid, would deadlock.
        // ownsBlock: see gpr/ml/BlockOwnership.h (one owner per block
        // when reducing; all ranks when serial_per_rank).
        // Block ids are taken with fetch_add. A single thread issues them
        // in loop order, which is the distributed owner map. A team runs
        // only when every rank owns every block (one process, or the
        // local oracle), so a scrambled id still selects the block.
        std::atomic<int> _mpi_blk{0};
        const bool assembly_team = serial_per_rank || _mpi_np == 1;

        extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);

        if (ownsBlock(_mpi_blk.fetch_add(1), _mpi_rank, _mpi_np,
                      serial_per_rank)) {
            cov_func.calculateCovarianceMatrix(x_loc_0, x_loc_0, tmp_cov);
            Ktemp.block(0, 0, tmp_cov.rows(), tmp_cov.cols()) = tmp_cov;
        }

        // Outer OpenMP team is disabled because SexpatCF::ginput* mutates
        // shared Distance scratch buffers (scratch_invr1_/scratch_invr2_).
        (void)assembly_team;
        for (Index_t n = 0; n < uDdim.size(); ++n) {
            dims1(0, 0) = uDdim[n];
            extractCoordinatesByIndex(x, ind_Ddim, uDdim[n], x_loc_1);

            if (ownsBlock(_mpi_blk.fetch_add(1), _mpi_rank, _mpi_np,
                          serial_per_rank)) {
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
                if (ownsBlock(_mpi_blk.fetch_add(1), _mpi_rank, _mpi_np,
                              serial_per_rank)) {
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
        // One owner per (block, transpose-partner) pair: disjoint
        // support, so the Allreduce is exact (see disjoint_sum_bcast).
        if (!serial_per_rank && _mpi_np > 1) {
            if (!do_reduce) return CovarianceAssemblyOwnership::Disjoint;
            backend().disjoint_sum_bcast(Ktemp.data(),
                                         static_cast<int>(Ktemp.size()));
        }
#else
        (void)do_reduce;
#endif
    }
    return CovarianceAssemblyOwnership::Complete;
}

template <typename CovFunc>
void GaussianProcessRegression::applyCrossCovarianceFunction(
    const EigenMatrix& x1, const EigenMatrix& x2,
    const Eigen::VectorXd& ind_Ddim, const Eigen::VectorXd& uDdim,
    const Eigen::VectorXd& ind_Ddim2, const Eigen::VectorXd& uDdim2,
    CovFunc& cov_func, EigenMatrix& Ktemp, bool do_reduce) const
{
    if constexpr (std::is_same<typename std::decay<CovFunc>::type,
                               SexpatCF>::value) {
        if (assembleCompositeJointCrossCovariance(x1, x2, ind_Ddim, ind_Ddim2,
                                                  cov_func, Ktemp)) {
            return;
        }
    }

#ifndef GPR_LINALG_SCALAPACK
    (void)do_reduce;
#endif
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

    int _mpi_rank = 0, _mpi_np = 1;
#ifdef GPR_LINALG_SCALAPACK
    // Without the reduction every rank computes every block, and a caller may
    // be alone on its rank. Creating the process grid is collective.
    if (do_reduce) {
        auto& _mpi_st = backend().distributed();
        _mpi_st.initialize();
        _mpi_rank = _mpi_st.myrank();
        _mpi_np = _mpi_st.nprocs();
    }
#endif
    int _mpi_blk = 0;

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
        if (ownsBlockIfReduce(_mpi_blk++, _mpi_rank, _mpi_np, do_reduce)) {
            cov_func.calculateCovarianceMatrix(x1_loc_0, x2_loc_0, C_temp);
            assignBlockToMatrix(ind_Ddim, ind_Ddim2, 0, 0, C_temp, Ktemp);
        }
    }

    // % Non-derivative observation, derivative prediction
    if ((ind_Ddim_copy == 0).count() > 0) {
        for (Index_t i = 0; i < uDdim2.size(); ++i) {
            if (ownsBlockIfReduce(_mpi_blk++, _mpi_rank, _mpi_np, do_reduce)) {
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
            if (ownsBlockIfReduce(_mpi_blk++, _mpi_rank, _mpi_np, do_reduce)) {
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
            if (ownsBlockIfReduce(_mpi_blk++, _mpi_rank, _mpi_np, do_reduce)) {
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
    // One owner per block: disjoint support, exact under Allreduce
    // (see disjoint_sum_bcast).
    if (do_reduce && _mpi_np > 1)
        backend().disjoint_sum_bcast(Ktemp.data(),
                                     static_cast<int>(Ktemp.size()));
#endif
}

template <typename CovFunc>
void GaussianProcessRegression::accumulateCrossCovarianceMatVecLocal(
    const EigenMatrix& x1, const EigenMatrix& x2,
    const Eigen::VectorXd& ind_Ddim, const Eigen::VectorXd& uDdim,
    const Eigen::VectorXd& ind_Ddim2, const Eigen::VectorXd& uDdim2,
    CovFunc& cov_func, const Eigen::VectorXd& weights, Eigen::VectorXd& output,
    bool do_reduce, bool select_prediction_product) const
{
    const auto product_mode = select_prediction_product
                                  ? linalg::productMode()
                                  : linalg::ProductMode::Compensated;
    const auto contract = [&](const auto& matrix,
                              const Eigen::VectorXd& coefficients) {
        using MatrixType = std::decay_t<decltype(matrix)>;
        Eigen::VectorXd result(matrix.cols());
        if constexpr (!MatrixType::IsRowMajor) {
            const int length = static_cast<int>(coefficients.size());
            const double* coeff_ptr = coefficients.data();
            for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
                result(col) = linalg::evaluateStoredProduct(
                    matrix.col(col).data(), coeff_ptr, length, product_mode);
            }
        } else {
            Eigen::VectorXd column(coefficients.size());
            const int length = static_cast<int>(coefficients.size());
            const double* coeff_ptr = coefficients.data();
            for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
                column = matrix.col(col);
                result(col) = linalg::evaluateStoredProduct(
                    column.data(), coeff_ptr, length, product_mode);
            }
        }
        return result;
    };
    if constexpr (std::is_same<typename std::decay<CovFunc>::type,
                               SexpatCF>::value) {
        EigenMatrix joint_covariance;
        if (assembleCompositeJointCrossCovariance(x1, x2, ind_Ddim, ind_Ddim2,
                                                  cov_func, joint_covariance)) {
            if (weights.size() != joint_covariance.rows()) {
                throw std::invalid_argument(
                    "manifold covariance weights do not match joint rows");
            }
            output = contract(joint_covariance, weights);
            return;
        }
    }

    FieldMatrixd x1_loc_0, x2_loc_0, x1_loc_1, x2_loc_1;
    FieldMatrixd C_temp;
    FieldMatrixIdx dims1, dims2;
    std::vector<FieldMatrixd> Kdf(1), Kdf2(1);

    const detail::ObservationChannelLayout training_channels(ind_Ddim);
    const detail::ObservationChannelLayout prediction_channels(ind_Ddim2);
    if (!training_channels.valid() || !prediction_channels.valid() ||
        ind_Ddim.size() != x1.rows() || ind_Ddim2.size() != x2.rows() ||
        weights.size() != x1.rows())
        throw std::invalid_argument(
            "cross covariance channels have invalid shape");
    Eigen::Index max_prediction_rows = prediction_channels.block(0).count;
    for (Eigen::Index channel = 0; channel < uDdim2.size(); ++channel)
        max_prediction_rows = std::max(
            max_prediction_rows,
            prediction_channels.block(static_cast<Index_t>(uDdim2(channel)))
                .count);

    output.resize(x2.rows());
    output.setZero();
    dims1.resize(1, 1);
    dims2.resize(1, 1);

    const Index_t total_blocks =
        1 + static_cast<Index_t>(uDdim2.size()) +
        static_cast<Index_t>(uDdim.size()) +
        static_cast<Index_t>(uDdim.size() * uDdim2.size());
    Eigen::MatrixXd block_contribs =
        Eigen::MatrixXd::Zero(total_blocks, max_prediction_rows);
    std::vector<Index_t> block_cols(static_cast<size_t>(total_blocks), 0);
    std::vector<Index_t> block_sizes(static_cast<size_t>(total_blocks), 0);

    auto assign_block_contrib = [&](const Index_t row_val,
                                    const Index_t col_val,
                                    const FieldMatrixd& field,
                                    const Index_t block_idx,
                                    const bool transpose_field = false) {
        const auto row_block = training_channels.block(row_val);
        const auto col_block = prediction_channels.block(col_val);
        const Eigen::Map<const Eigen::VectorXd> weight_block(
            weights.data() + row_block.start, row_block.count);

        const auto matrix_block = !transpose_field ? field : field.transpose();
        block_contribs.row(block_idx).head(col_block.count) =
            contract(matrix_block, weight_block).transpose();
        block_cols[static_cast<size_t>(block_idx)] = col_block.start;
        block_sizes[static_cast<size_t>(block_idx)] = col_block.count;
    };

    Eigen::Map<const Eigen::ArrayXd> ind_Ddim_copy(ind_Ddim.data(),
                                                   ind_Ddim.size());
    Eigen::Map<const Eigen::ArrayXd> ind_Ddim2_copy(ind_Ddim2.data(),
                                                    ind_Ddim2.size());

#ifdef GPR_LINALG_SCALAPACK
    Index_t mpi_rank = 0, mpi_np = 1;
    // Creating the process grid is collective, and without the reduction a
    // caller may be alone on its rank.
    if (do_reduce) {
        auto& _mpi_st = backend().distributed();
        _mpi_st.initialize();
        mpi_rank = static_cast<Index_t>(_mpi_st.myrank());
        mpi_np = static_cast<Index_t>(_mpi_st.nprocs());
    }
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
        block_sizes[static_cast<size_t>(block_idx)] =
            prediction_channels.block(0).count;
        if (owns_block(block_idx)) {
            cov_func.calculateCovarianceMatrix(x1_loc_0, x2_loc_0, C_temp);
            assign_block_contrib(0, 0, C_temp, block_idx);
        }
    }
    ++block_idx;

    if ((ind_Ddim_copy == 0).count() > 0) {
        for (Index_t i = 0; i < uDdim2.size(); ++i, ++block_idx) {
            const Index_t pred_block = static_cast<Index_t>(uDdim2[i]);
            block_cols[static_cast<size_t>(block_idx)] =
                prediction_channels.block(pred_block).start;
            block_sizes[static_cast<size_t>(block_idx)] =
                prediction_channels.block(pred_block).count;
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
            block_sizes[static_cast<size_t>(block_idx)] =
                prediction_channels.block(0).count;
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

    for (Index_t i = 0; i < uDdim.size(); ++i) {
        const Index_t obs_block = static_cast<Index_t>(uDdim[i]);
        dims1(0, 0) = obs_block;
        x1_loc_1.resize((Index_t)(ind_Ddim_copy == obs_block).count(),
                        (Index_t)x1.cols() + 1);
        x1_loc_1.setZero();
        extractCoordinatesByIndex(x1, ind_Ddim, obs_block, x1_loc_1);
        for (Index_t j = 0; j < uDdim2.size(); ++j, ++block_idx) {
            const Index_t pred_block = static_cast<Index_t>(uDdim2[j]);
            block_cols[static_cast<size_t>(block_idx)] =
                prediction_channels.block(pred_block).start;
            block_sizes[static_cast<size_t>(block_idx)] =
                prediction_channels.block(pred_block).count;
            if (!owns_block(block_idx)) continue;

            dims2(0, 0) = pred_block;
            x2_loc_1.resize((Index_t)(ind_Ddim2_copy == pred_block).count(),
                            (Index_t)x2.cols() + 1);
            x2_loc_1.setZero();
            extractCoordinatesByIndex(x2, ind_Ddim2, pred_block, x2_loc_1);
            if (obs_block == pred_block) {
                cov_func.ginput2(x1_loc_1, x2_loc_1, dims1, Kdf2);
            } else {
                cov_func.ginput3(x1_loc_1, x2_loc_1, dims1, dims2, Kdf2);
            }
            assign_block_contrib(obs_block, pred_block, Kdf2[0], block_idx);
        }
    }

#ifdef GPR_LINALG_SCALAPACK
    if (do_reduce && mpi_np > 1) {
        // Each block_contribs row is written by exactly one owning
        // rank: disjoint support, exact under Allreduce (see
        // disjoint_sum_bcast).
        backend().disjoint_sum_bcast(block_contribs.data(),
                                     static_cast<int>(block_contribs.size()));
    }
    // disjoint_sum_bcast makes block_contribs bit-identical on every rank.
    // block_cols is populated unconditionally per-rank at the top of the
    // block loop, so the output assembles identically without an extra
    // trailing MPI_Bcast(output) round-trip.
#endif
    for (Index_t idx = 0; idx < total_blocks; ++idx) {
        const Index_t col_start = block_cols[static_cast<size_t>(idx)];
        const Index_t count = block_sizes[static_cast<size_t>(idx)];
        output.segment(col_start, count).noalias() +=
            block_contribs.row(idx).head(count).transpose();
    }
}

template <typename CovFunc>
void GaussianProcessRegression::calculateGradientWithCovFunc(
    const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
    const Eigen::VectorXd& uDdim, const Eigen::VectorXd& b,
    const EigenMatrix& invC, CovFunc& cov_func, FieldMatrixd& gdata,
    FieldMatrixd& gprior, bool serial_per_rank,
    const TrainingKernelGeometry* training_geom,
    const EigenMatrix* trace_factor,
    const detail::RigidDeflationState* deflation_override)
{
    const detail::RigidDeflationState& active_deflation =
        deflation_override != nullptr ? *deflation_override : rigid_deflation_;
    ScopedPhaseTimer gradient_timer(PhaseTimers::gradient_seconds);
    ++PhaseTimers::gradient_count;
    const double diagonal_nugget = kernelNuggetCoefficient(x.rows());
#ifdef GPR_LINALG_SCALAPACK
    if (!serial_per_rank) (void)invC;
#else
    (void)serial_per_rank;
#endif
    if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
        if (cov_func.usesManifoldChart()) {
            // Composite (charted) covariance: exact marginal-likelihood
            // gradient dNLML/dtheta_j = 1/2 tr(C^-1 dC_j) - 1/2 b^T dC_j b
            // from the operator-algebra derivative tensors. invC and b are
            // the dense whole-rank objects (HS-SVD is off under a chart).
            std::vector<EigenMatrix> dC;
            if (!assembleCompositeJointCovarianceDerivatives(x, ind_Ddim,
                                                             cov_func, dC)) {
                throw std::logic_error(
                    "charted Sexpat gradient requires the composite "
                    "derivative assembly");
            }
            const Eigen::Index n_joint = dC.front().rows();
            // Solve tr(K^{-1} dC) against the factor. A supplied inverse is
            // only the fallback when no factor is in the derivative's order.
            EigenMatrix chart_factor;
            bool chart_factor_permuted = false;
            bool have_chart_factor = false;
            if (trace_factor != nullptr && trace_factor->rows() == n_joint &&
                trace_factor->cols() == n_joint) {
                chart_factor = *trace_factor;
                chart_factor_permuted = true;
                have_chart_factor = true;
            }
#ifdef GPR_LINALG_SCALAPACK
            else if (const EigenMatrix L_whole =
                         wholeRankCachedCholeskyFactor();
                     L_whole.rows() == n_joint && L_whole.cols() == n_joint) {
                chart_factor = L_whole;
                chart_factor_permuted = true;
                have_chart_factor = true;
            }
#endif
            else if (
#ifndef GPR_LINALG_CHOLMOD
                !(invC.rows() == n_joint && invC.cols() == n_joint)
#else
                // CHOLMOD has no inverse fallback. A missing factor used to
                // leave the trace at zero. Factor the training covariance
                // in observation order instead.
                true
#endif
            ) {
                EigenMatrix C_chart;
                evaluateTrainingCovarianceMatrix(x, ind_Ddim, C_chart,
                                                 /*serial_per_rank=*/true);
                if (jitter_sigma2 > 0.0)
                    C_chart.diagonal().array() += jitter_sigma2;
                if (C_chart.rows() != n_joint || C_chart.cols() != n_joint) {
                    throw std::logic_error(
                        "charted Sexpat gradient: training covariance and "
                        "derivative tensor shapes disagree (C=" +
                        std::to_string(C_chart.rows()) +
                        ", dC=" + std::to_string(n_joint) + ")");
                }
#ifdef GPR_LINALG_CHOLMOD
                EigenMatrix factored;
                if (!linalg::cholesky(C_chart, factored)) {
                    throw std::runtime_error(
                        "charted Sexpat gradient: training covariance is "
                        "not positive definite");
                }
                chart_factor = std::move(factored);
#else
                Eigen::LLT<EigenMatrix> llt(C_chart);
                if (llt.info() != Eigen::Success) {
                    throw std::runtime_error(
                        "charted Sexpat gradient: training covariance is "
                        "not positive definite");
                }
                chart_factor = llt.matrixL();
#endif
                have_chart_factor = true;
            }
            Eigen::VectorXd alpha_chart = b;
#ifdef GPR_LINALG_SCALAPACK
            if (!serial_per_rank && hasTrainingPermutation())
                alpha_chart = unpermuteTrainingVector(b);
#endif
            if (alpha_chart.size() != n_joint) {
                throw std::logic_error(
                    "charted Sexpat gradient: posterior weights and "
                    "derivative tensor shapes disagree (alpha=" +
                    std::to_string(alpha_chart.size()) +
                    ", dC=" + std::to_string(n_joint) + ")");
            }
            gdata.resize(1, static_cast<Index_t>(dC.size()));
            for (std::size_t j = 0; j < dC.size(); ++j) {
                double trace_term = 0.0;
                if (have_chart_factor) {
                    EigenMatrix rhs = dC[j];
                    if (chart_factor_permuted && hasTrainingPermutation() &&
                        static_cast<Eigen::Index>(
                            training_permutation_.perm.size()) == n_joint)
                        rhs = gpr::permuteSymmetricMatrix(
                            dC[j], training_permutation_);
                    trace_term = linalg::trace_solve_product(chart_factor, rhs);
                }
#ifndef GPR_LINALG_CHOLMOD
                else {
                    trace_term = invC.cwiseProduct(dC[j]).sum();
                }
#endif
                const double quad_term = alpha_chart.dot(dC[j] * alpha_chart);
                *(gdata.data() + j) = 0.5 * (trace_term - quad_term);
            }
            FieldMatrixd gprior_chart = cov_func.calculateLogPriorGradient();
            gprior_chart *= -1.;
            gpr::field::appendRows(gprior, gprior_chart);
            return;
        }
    }
    std::vector<FieldMatrixd> DKffa;
    FieldMatrixd x_loc_0, x_loc_1, x_loc_2;
    FieldMatrixIdx dims1, dims2;
    FieldMatrixd gprior_cf;
    const detail::ObservationChannelLayout channel_layout(ind_Ddim);
    if (!channel_layout.valid())
        throw std::invalid_argument(
            "observation channels must be grouped in order");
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

    std::vector<Eigen::Index> selected_parameters;
    const std::vector<Eigen::Index>* parameter_indices = nullptr;
    if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
        const auto& mask = scg_opt_settings.active_parameters;
        const Eigen::Index count = cov_func.combineParameters().size();
        if (gprior.size() == 0 && gprior_cf.size() == count &&
            mask.size() >= static_cast<std::size_t>(count)) {
            for (Eigen::Index i = 0; i < count; ++i)
                if (mask[static_cast<std::size_t>(i)])
                    selected_parameters.push_back(i);
            if (selected_parameters.size() < static_cast<std::size_t>(count)) {
                if (selected_parameters.empty()) {
                    gdata.setZero(1, count);
                    gpr::field::appendRows(gprior, gprior_cf);
                    return;
                }
                parameter_indices = &selected_parameters;
            }
        }
    }
    const auto select_live_gradient_blocks =
        [&](std::vector<FieldMatrixd>& blocks) {
            if (parameter_indices == nullptr) return;
            std::vector<FieldMatrixd> selected;
            selected.reserve(parameter_indices->size());
            for (const Eigen::Index index: *parameter_indices)
                selected.push_back(std::move(blocks.at(index)));
            blocks = std::move(selected);
        };

    extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);

    // dK-from-geometry fast path. Active only for SexpatCF and only when the
    // caller supplied a training geometry for this objective evaluation.
    // shared_kernel is built once per evaluateGradient call and reused across
    // all per-block dK computations below. Rank-local callers supply alpha
    // and the inverse in the full geometry's observation-channel ordering.
    // Other covariance functions and incompatible geometry use the live
    // calculateGradOfCovMatrix* calls.
    bool grad_geom_active = false;
    Eigen::VectorXd grad_geom_theta;
    FieldMatrixd grad_geom_shared_kernel;
    [[maybe_unused]] const TrainingKernelGeometry* grad_geom_handle = nullptr;
    const auto record_live_gradient_geometry = [&]() {
        if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
            if (training_geom != nullptr && training_geom->streamed) {
                std::atomic_ref(
                    training_geom->gradient_live_geometry_builds_for_testing)
                    .fetch_add(1, std::memory_order_relaxed);
            }
        }
    };
    const auto resolve_gradient_geometry =
        [&](Index_t block_n, Index_t block_m,
            SexpatCF::CrossBlockGeometry& scratch)
        -> const SexpatCF::CrossBlockGeometry* {
        if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
            if (grad_geom_handle != nullptr) {
                const auto* block = grad_geom_handle->find(block_n, block_m);
                if (block != nullptr) {
                    return resolveTrainingBlockGeometry(
                        cov_func, *grad_geom_handle, *block, scratch);
                }
            }
        }
        return nullptr;
    };
    if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
        if (training_geom != nullptr && training_geom->valid &&
            training_geom->shared_coordinates && training_geom->n == x.rows()) {
            grad_geom_handle = training_geom;
            grad_geom_theta = cov_func.combineParameters();
            if (cov_func.buildSharedKernel(
                    grad_geom_handle->shared_distance_neg_per_pt,
                    grad_geom_theta, grad_geom_shared_kernel)) {
                grad_geom_active = true;
            }
        }
    }

#ifdef GPR_LINALG_SCALAPACK
    bool use_observation_tile_fast_path = false;
    if (!serial_per_rank && hasTrainingPermutation()) {
        auto& st_for_gradient_layout = backend().distributed();
        st_for_gradient_layout.initialize();
        const Index_t expected_tile_size =
            static_cast<Index_t>(channel_layout.channelCount());
        use_observation_tile_fast_path =
            channel_layout.rowsPerChannel() > 0 &&
            static_cast<Index_t>(st_for_gradient_layout.block_size()) ==
                expected_tile_size;
    }
    if (use_observation_tile_fast_path) {
        FieldMatrixd x_loc_probe_1(1, (Index_t)x.cols() + 1);
        FieldMatrixd x_loc_probe_2(1, (Index_t)x.cols() + 1);
        x_loc_probe_1.setZero();
        x_loc_probe_2.setZero();
        x_loc_probe_1.block(0, 0, 1, x.cols()) = x.block(0, 0, 1, x.cols());
        x_loc_probe_2 = x_loc_probe_1;
        // n_hp probe: the distributed path only needs DKffa.size() to size
        // downstream buffers; the actual Kff dK values get re-computed via
        // the geometry path further below when grad_geom_active.
        if (parameter_indices != nullptr && grad_geom_active) {
            DKffa.resize(parameter_indices->size());
        } else {
            cov_func.calculateGradOfCovMatrix(x_loc_probe_1, x_loc_probe_2,
                                              DKffa);
            select_live_gradient_blocks(DKffa);
        }
    } else
#endif
        if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
        bool produced = false;
        if (grad_geom_active) {
            produced = cov_func.calculateGradOfCovMatrixFromGeometry(
                grad_geom_shared_kernel,
                grad_geom_handle->shared_distance_neg_per_pt, grad_geom_theta,
                DKffa, parameter_indices);
        }
        if (!produced) {
            cov_func.calculateGradOfCovMatrix(x_loc_0, x_loc_0, DKffa);
            select_live_gradient_blocks(DKffa);
        }
    } else {
        cov_func.calculateGradOfCovMatrix(x_loc_0, x_loc_0, DKffa);
        select_live_gradient_blocks(DKffa);
    }

    if (DKffa.size() != 0) {
        gdata.resize(1, (Index_t)DKffa.size());

#ifdef GPR_LINALG_SCALAPACK
        auto& _mpi_st = backend().distributed();
        if (!serial_per_rank) _mpi_st.initialize();
        int _mpi_np = serial_per_rank ? 1 : _mpi_st.nprocs();
#else
#endif

        const Index_t n_hp = static_cast<Index_t>(DKffa.size());
        if (n_hp == 0) {
            // A covariance function without hyperparameter derivative
            // blocks (the constant kernel) contributes only its prior
            // gradient; walking every channel-block pair for it doubled
            // the block traffic of each gradient.
            gpr::field::appendRows(gprior, gprior_cf);
            return;
        }
        std::vector<Eigen::Index> pair_derivative_groups;
        std::vector<Eigen::Index> pair_parameter_indices(
            static_cast<std::size_t>(n_hp));
        for (Index_t elt = 0; elt < n_hp; ++elt)
            pair_parameter_indices[static_cast<std::size_t>(elt)] =
                parameter_indices != nullptr
                    ? (*parameter_indices)[static_cast<std::size_t>(elt)]
                    : static_cast<Eigen::Index>(elt);
        if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
            const Eigen::Index length_count = grad_geom_theta.size() - 1;
            if (tied_length_scale_gradient_ && grad_geom_active &&
                lengthScaleTiesActive(length_count)) {
                std::vector<bool> selected(
                    static_cast<std::size_t>(length_count), false);
                for (const Eigen::Index p: pair_parameter_indices)
                    if (p > 0) selected[static_cast<std::size_t>(p - 1)] = true;
                std::vector<Eigen::Index> leader_groups(
                    static_cast<std::size_t>(length_count), -1);
                pair_derivative_groups.resize(
                    static_cast<std::size_t>(length_count));
                Eigen::Index group_count = 0;
                Eigen::Index held_group = -1;
                for (Eigen::Index t = 0; t < length_count; ++t) {
                    const auto index = static_cast<std::size_t>(t);
                    // A masked member still contributes to K, but cannot
                    // contribute to a selected group's derivative sum.
                    Eigen::Index& group =
                        selected[index]
                            ? leader_groups[static_cast<std::size_t>(
                                  length_scale_ties_.leader[index])]
                            : held_group;
                    if (group < 0) group = group_count++;
                    pair_derivative_groups[index] = group;
                }
                if (group_count < length_count) {
                    std::vector<bool> represented(
                        static_cast<std::size_t>(group_count), false);
                    for (Eigen::Index& p: pair_parameter_indices) {
                        if (p == 0) continue;
                        const Eigen::Index group =
                            pair_derivative_groups[static_cast<std::size_t>(p -
                                                                            1)];
                        const auto index = static_cast<std::size_t>(group);
                        p = represented[index] ? -1 : 1 + group;
                        represented[index] = true;
                    }
                } else {
                    pair_derivative_groups.clear();
                }
            }
        }
        // Only the trace and tile nugget terms are scattered by group.
        // The independent alpha-K contraction and prior retain fine
        // coordinates; the tied wrapper sums all three terms once.
        std::vector<double> Cdl(n_hp, 0.0);
        std::vector<double> Bdl(n_hp, 0.0);
#ifdef GPR_LINALG_SCALAPACK
        // Keep the three channels separate through rounding, but place
        // them side by side for one collective. A cached inverse supplies
        // its own trace, so the last channel can stay local in that case.
        const std::size_t parameter_count = n_hp;
        std::vector<linalg::ExactSum> owned_terms(parameter_count *
                                                  (serial_per_rank ? 1 : 3));
        auto* Bex = owned_terms.data();
        auto* Bdist = serial_per_rank ? nullptr : Bex + parameter_count;
        auto* Cdist = serial_per_rank ? nullptr : Bdist + parameter_count;
#endif
        const Index_t Ddim_rows = (Index_t)ind_Ddim.rows();
        const Index_t num_rep =
            static_cast<Index_t>(channel_layout.rowsPerChannel());
        std::vector<double> alpha_k_quadratic;
        if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
            const Eigen::Index physical_dimensions =
                3 * cov_func.getConfInfo().atoms_mov.type.size();
            if (channel_layout.completeCartesian(physical_dimensions) &&
                channel_layout.repeatsCoordinates(x, physical_dimensions) &&
                num_rep > 0 && b.rows() == Ddim_rows) {
                Eigen::VectorXd alpha_for_alpha_k = b;
#ifdef GPR_LINALG_SCALAPACK
                if (!serial_per_rank && hasTrainingPermutation())
                    alpha_for_alpha_k = unpermuteTrainingVector(b);
#endif
                Eigen::VectorXd alpha_k_quad = Eigen::VectorXd::Zero(
                    parameter_indices != nullptr
                        ? cov_func.combineParameters().size()
                        : static_cast<Eigen::Index>(n_hp));
                const EigenMatrix x_train_pts = x.topRows(num_rep);
                const Eigen::VectorXd alpha_E = alpha_for_alpha_k.head(num_rep);
                const auto process_group = mpiContext();
                cov_func.trainingGradientAlphaK(
                    x_train_pts, alpha_E, alpha_for_alpha_k, alpha_k_quad,
                    !serial_per_rank, nullptr, &process_group);
                if (parameter_indices != nullptr && alpha_k_quad.size() > 0) {
                    for (const Eigen::Index index: *parameter_indices)
                        alpha_k_quadratic.push_back(alpha_k_quad(index));
                } else {
                    alpha_k_quadratic.assign(
                        alpha_k_quad.data(),
                        alpha_k_quad.data() + alpha_k_quad.size());
                }
            }
        }

#ifdef GPR_LINALG_SCALAPACK
        const int dk_n = static_cast<int>(Ddim_rows);
        const int dk_local_rows =
            serial_per_rank ? 0 : _mpi_st.local_rows(dk_n);
        const int dk_local_cols =
            serial_per_rank ? 0 : _mpi_st.local_cols(dk_n);
        int dk_desc[9];
        if (!serial_per_rank) _mpi_st.make_desc(dk_n, dk_n, dk_desc);
        bool use_cached_inverse_trace = false;
        bool use_pair_non_tile_trace = false;
        if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
            use_pair_non_tile_trace =
                !serial_per_rank && !use_observation_tile_fast_path &&
                hasTrainingPermutation() && grad_geom_active &&
                hutch_trace_W_ == nullptr && hssvd_trace_basis_ == nullptr &&
                grad_geom_handle->pair_local.valid &&
                grad_geom_handle->pair_local.n_conf == num_rep &&
                (grad_geom_handle->pair_local.dof + 1) * num_rep == Ddim_rows &&
                !alpha_k_quadratic.empty();
        }
        std::vector<linalg::ExactSum> cached_inverse_trace(n_hp);
        if (use_observation_tile_fast_path || use_pair_non_tile_trace) {
            {
                ScopedPhaseTimer inverse_timer(
                    PhaseTimers::gradient_inverse_seconds);
                backend().cache_cholesky_inverse(L);
            }
            use_cached_inverse_trace =
                _mpi_st.has_cached_inv() && _mpi_st.cached_inv_n() == dk_n;
        }
        std::vector<std::vector<double>> DKdist;
        if (!serial_per_rank && !use_cached_inverse_trace) {
            DKdist.assign(n_hp, std::vector<double>(
                                    static_cast<size_t>(dk_local_rows) *
                                        static_cast<size_t>(dk_local_cols),
                                    0.0));
        }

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

        auto accumulate_trace_or_store_entry = [&](const Index_t elt,
                                                   const Index_t global_row,
                                                   const Index_t global_col,
                                                   double value) {
            if (global_row == global_col && diagonal_nugget > 0.0) {
                const double shift = diagonal_nugget * value;
                value += shift;
                if (!alpha_k_quadratic.empty())
                    Bex[elt].addTripleProduct(b(global_row), shift,
                                              b(global_row));
            }
            if (use_cached_inverse_trace) {
                if (global_row < global_col) return;
                if (!_mpi_st.owns_global_entry(static_cast<int>(global_row),
                                               static_cast<int>(global_col)))
                    return;
                const double weight = (global_row == global_col) ? 1.0 : 2.0;
                cached_inverse_trace[elt].addProduct(
                    weight * _mpi_st.cached_inv_local_entry(
                                 static_cast<int>(global_row),
                                 static_cast<int>(global_col)),
                    value);
                return;
            }
            assign_owned_entry(DKdist[elt], global_row, global_col, value);
        };
        (void)accumulate_trace_or_store_entry;
#endif

#ifdef GPR_LINALG_SCALAPACK
        bool pair_non_tile_trace_done = false;
        if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
            if (use_pair_non_tile_trace && use_cached_inverse_trace) {
                const pairlocal::Weights weights =
                    pairlocal::weightsFromLogParameters(
                        grad_geom_theta, grad_geom_handle->pair_local.n_pt);
                if (weights.valid) {
                    pairlocal::TileEvaluator evaluator(
                        grad_geom_handle->pair_local, weights,
                        pair_derivative_groups);
                    if (!pair_derivative_groups.empty())
                        ++pair_local_grouped_gradients_for_testing_;
                    const Index_t tile_size = evaluator.tileSize();
                    // Each observation block has one contraction owner. The
                    // computation layout may split it, so redistribute the
                    // inverse entries before doing floating-point arithmetic.
                    // Summing rounded contractions of zero-padded pieces
                    // would make the derivative depend on the process grid.
                    const int observation_block = static_cast<int>(tile_size);
                    const int process_rows = _mpi_st.nprow();
                    const int process_cols = _mpi_st.npcol();
                    const int process_row = _mpi_st.myrow();
                    const int process_col = _mpi_st.mycol();
                    const double* inverse = _mpi_st.cached_inv();
                    int inverse_ld = _mpi_st.cached_inv_desc()[8];
                    std::vector<double> observation_inverse;
                    if (_mpi_st.nprocs() > 1) {
                        const int zero = 0;
                        const int local_rows =
                            numroc_(&dk_n, &observation_block, &process_row,
                                    &zero, &process_rows);
                        const int local_cols =
                            numroc_(&dk_n, &observation_block, &process_col,
                                    &zero, &process_cols);
                        inverse_ld = std::max(1, local_rows);
                        const int context = _mpi_st.context();
                        int descriptor[9], info = 0;
                        descinit_(descriptor, &dk_n, &dk_n, &observation_block,
                                  &observation_block, &zero, &zero, &context,
                                  &inverse_ld, &info);
                        if (info != 0)
                            throw std::runtime_error(
                                "cannot describe observation inverse blocks");
                        _mpi_st.require_lp64(
                            _mpi_st.cached_inv_desc(),
                            "observation inverse redistribution");
                        _mpi_st.require_lp64(
                            descriptor, "observation inverse redistribution");
                        const std::int64_t entries =
                            static_cast<std::int64_t>(inverse_ld) * local_cols;
                        linalg::canonical::requireWorkspaceBudget(
                            _mpi_st, "observation inverse blocks",
                            entries * sizeof(double),
                            linalg::availableHostBudget());
                        observation_inverse.resize(static_cast<std::size_t>(
                            std::max<std::int64_t>(1, entries)));
                        Cpdgemr2d(dk_n, dk_n, inverse, 1, 1,
                                  _mpi_st.cached_inv_desc(),
                                  observation_inverse.data(), 1, 1, descriptor,
                                  context);
                        inverse = observation_inverse.data();
                    }
                    if (tile_size > std::numeric_limits<std::int64_t>::max() /
                                        sizeof(double) / tile_size)
                        throw std::length_error(
                            "canonical contraction exceeds addressable "
                            "storage");
                    std::vector<std::pair<Index_t, Index_t>> owned_pairs;
                    for (Index_t obs_i = process_row; obs_i < num_rep;
                         obs_i += process_rows) {
                        for (Index_t obs_j = process_col; obs_j <= obs_i;
                             obs_j += process_cols) {
                            owned_pairs.emplace_back(obs_i, obs_j);
                        }
                    }
                    const bool has_pairs = !owned_pairs.empty();
                    const std::int64_t bytes =
                        has_pairs ? static_cast<std::int64_t>(tile_size) *
                                        tile_size * sizeof(double)
                                  : 0;
                    linalg::canonical::requireWorkspaceBudget(
                        _mpi_st, "canonical contraction block", bytes,
                        linalg::availableHostBudget());
                    const int nb = _mpi_st.block_size();
                    const auto contract_range =
                        [&](pairlocal::TileEvaluator& eval,
                            std::size_t start_idx, std::size_t stride,
                            std::vector<linalg::ExactSum>& trace_acc,
                            linalg::ExactSum* bex_acc) {
                            Eigen::MatrixXd diag, contraction_piece;
                            Eigen::VectorXd part;
                            std::vector<int> row_lane, col_lane;
                            for (std::size_t k = start_idx;
                                 k < owned_pairs.size(); k += stride) {
                                const auto [obs_i, obs_j] = owned_pairs[k];
                                const double* block =
                                    inverse +
                                    (obs_i / process_rows) * tile_size +
                                    (obs_j / process_cols) * tile_size *
                                        inverse_ld;
                                eval.prepare(obs_i, obs_j);
                                const double weight =
                                    obs_i == obs_j ? 1.0 : 2.0;
                                const auto accumulate_part = [&] {
                                    for (Index_t elt = 0; elt < n_hp; ++elt) {
                                        const Eigen::Index p =
                                            pair_parameter_indices
                                                [static_cast<std::size_t>(elt)];
                                        if (p >= 0)
                                            trace_acc[elt].addProduct(weight,
                                                                      part(p));
                                    }
                                };
                                // Two logical lanes per axis fix the rounding
                                // partition of the factor blocks. When a tile
                                // sits inside one block-cyclic lane on both
                                // axes, contracting it directly reproduces the
                                // single non-empty lane piece without copying.
                                const bool single_row_lane =
                                    (obs_i * tile_size) / nb ==
                                    (obs_i * tile_size + tile_size - 1) / nb;
                                const bool single_col_lane =
                                    (obs_j * tile_size) / nb ==
                                    (obs_j * tile_size + tile_size - 1) / nb;
                                if (single_row_lane && single_col_lane) {
                                    eval.contract(block, 1, inverse_ld,
                                                  obs_i == obs_j, part);
                                    accumulate_part();
                                } else {
                                    if (contraction_piece.rows() != tile_size) {
                                        contraction_piece.resize(tile_size,
                                                                 tile_size);
                                        row_lane.resize(tile_size);
                                        col_lane.resize(tile_size);
                                    }
                                    for (Index_t c = 0; c < tile_size; ++c) {
                                        row_lane[c] =
                                            ((obs_i * tile_size + c) / nb) % 2;
                                        col_lane[c] =
                                            ((obs_j * tile_size + c) / nb) % 2;
                                    }
                                    for (int lane_i = 0; lane_i < 2; ++lane_i) {
                                        for (int lane_j = 0; lane_j < 2;
                                             ++lane_j) {
                                            contraction_piece.setZero();
                                            bool has_entries = false;
                                            for (Index_t col = 0;
                                                 col < tile_size; ++col) {
                                                if (col_lane[col] != lane_j)
                                                    continue;
                                                const Index_t first =
                                                    obs_i == obs_j ? col : 0;
                                                for (Index_t row = first;
                                                     row < tile_size; ++row) {
                                                    if (row_lane[row] != lane_i)
                                                        continue;
                                                    contraction_piece(row,
                                                                      col) =
                                                        block[row +
                                                              col * inverse_ld];
                                                    has_entries = true;
                                                }
                                            }
                                            if (!has_entries) continue;
                                            eval.contract(
                                                contraction_piece.data(), 1,
                                                tile_size, obs_i == obs_j,
                                                part);
                                            accumulate_part();
                                        }
                                    }
                                }
                                if (obs_i != obs_j || diagonal_nugget <= 0.0)
                                    continue;
                                eval.diagonals(diag);
                                for (Index_t channel = 0; channel < tile_size;
                                     ++channel) {
                                    const int global = static_cast<int>(
                                        obs_i * tile_size + channel);
                                    const double alpha = b(global);
                                    for (Index_t elt = 0; elt < n_hp; ++elt) {
                                        const Eigen::Index p =
                                            pair_parameter_indices
                                                [static_cast<std::size_t>(elt)];
                                        if (p < 0) continue;
                                        const double shift =
                                            diagonal_nugget * diag(p, channel);
                                        trace_acc[elt].addProduct(
                                            block[channel +
                                                  channel * inverse_ld],
                                            shift);
                                        bex_acc[elt].addTripleProduct(
                                            alpha, shift, alpha);
                                    }
                                }
                            }
                        };
                    const int thread_budget = std::max(
                        1, std::max(backend().local().concurrency(),
                                    linalg::tileThreadCount().load()));
                    const std::size_t workers = std::min(
                        owned_pairs.size(),
                        static_cast<std::size_t>(thread_budget));
                    if (workers > 1) {
                        std::vector<std::vector<linalg::ExactSum>> worker_trace(
                            workers, std::vector<linalg::ExactSum>(n_hp));
                        std::vector<std::vector<linalg::ExactSum>> worker_bex(
                            diagonal_nugget > 0.0 ? workers : 0,
                            std::vector<linalg::ExactSum>(n_hp));
                        {
                            const linalg::ScopedSerialProducts serial_products;
                            linalg::TilePool::instance().runWith(
                                static_cast<int>(workers),
                                static_cast<long>(workers), [&](long worker) {
                                    const auto w =
                                        static_cast<std::size_t>(worker);
                                    pairlocal::TileEvaluator local_evaluator(
                                        grad_geom_handle->pair_local, weights,
                                        pair_derivative_groups);
                                    contract_range(
                                        local_evaluator, w, workers,
                                        worker_trace[w],
                                        diagonal_nugget > 0.0
                                            ? worker_bex[w].data()
                                            : nullptr);
                                });
                        }
                        for (std::size_t w = 0; w < workers; ++w) {
                            for (Index_t elt = 0; elt < n_hp; ++elt) {
                                cached_inverse_trace[elt].merge(
                                    worker_trace[w][elt]);
                                if (diagonal_nugget > 0.0)
                                    Bex[elt].merge(worker_bex[w][elt]);
                            }
                        }
                    } else if (has_pairs) {
                        contract_range(evaluator, 0, 1, cached_inverse_trace,
                                       Bex);
                    }
                    pair_non_tile_trace_done = true;
                }
            }
        }
        if (use_observation_tile_fast_path) {
            const Index_t tile_size =
                static_cast<Index_t>(channel_layout.channelCount());

            FieldMatrixIdx pair_dims1(1, 1), pair_dims2(1, 1);
            std::vector<Index_t> owned_obs_rows;
            std::vector<Index_t> owned_obs_cols;
            std::vector<FieldMatrixd> pair_lower;
            const Index_t proc_rows = static_cast<Index_t>(_mpi_st.nprow());
            const Index_t proc_cols = static_cast<Index_t>(_mpi_st.npcol());
            const Index_t my_row = static_cast<Index_t>(_mpi_st.myrow());
            const Index_t my_col = static_cast<Index_t>(_mpi_st.mycol());
            for (Index_t obs = 0; obs < num_rep; ++obs) {
                if (obs % proc_rows == my_row) owned_obs_rows.push_back(obs);
                if (obs % proc_cols == my_col) owned_obs_cols.push_back(obs);
            }

            auto build_observation_subset =
                [&](const Index_t dim_ind, const std::vector<Index_t>& obs_inds,
                    FieldMatrixd& x_loc_subset) {
                    const auto channel = channel_layout.block(dim_ind);
                    if (channel.count == 0) {
                        x_loc_subset.resize(0, (Index_t)x.cols() + 1);
                        return;
                    }
                    x_loc_subset.resize(obs_inds.size(), (Index_t)x.cols() + 1);
                    x_loc_subset.setZero();
                    const Eigen::Index start = channel.start;
                    for (size_t local_idx = 0; local_idx < obs_inds.size();
                         ++local_idx) {
                        x_loc_subset.block(local_idx, 0, 1, x.cols()) = x.block(
                            start + obs_inds[local_idx], 0, 1, x.cols());
                    }
                };

            // One rank owns every entry and the local index is the global
            // index, so a (row block, column block) pair contracts against
            // the cached inverse with plain strided reads instead of an
            // ownership test, an index translation, and a compensated
            // update per entry. The inverse is held in its lower triangle
            // only, so the trace walks the entries with global row >= column
            // (weight two off the global diagonal), exactly the rule of the
            // entrywise path; the quadratic form needs only the field and
            // is a dense product.
            const bool single_rank_dense_trace =
                use_cached_inverse_trace && _mpi_st.nprow() == 1 &&
                _mpi_st.npcol() == 1 &&
                std::getenv("GPR_GRADIENT_DENSE") != nullptr &&
                owned_obs_rows.size() == static_cast<std::size_t>(num_rep) &&
                owned_obs_cols.size() == static_cast<std::size_t>(num_rep);
            const Eigen::Index inverse_leading_dimension =
                single_rank_dense_trace ? _mpi_st.cached_inv_desc()[8] : 0;
            using StridedVector =
                Eigen::Map<const Eigen::VectorXd, 0, Eigen::InnerStride<>>;
            auto accumulate_owned_subset_dense =
                [&](const Index_t row_val, const Index_t col_val,
                    const std::vector<FieldMatrixd>& fields,
                    const bool transpose_field,
                    std::vector<linalg::ExactSum>& trace_out,
                    std::vector<double>& quad_out) {
                    const double* inverse = _mpi_st.cached_inv();
                    const Eigen::Index row_channel =
                        channel_layout.ordinal(row_val);
                    const Eigen::Index col_channel =
                        channel_layout.ordinal(col_val);
                    if (row_channel < 0 || col_channel < 0) return;
                    const Eigen::Index stride =
                        static_cast<Eigen::Index>(tile_size);
                    const Eigen::Index lld = inverse_leading_dimension;
                    const StridedVector b_rows(b.data() + row_channel, num_rep,
                                               Eigen::InnerStride<>(stride));
                    const StridedVector b_cols(b.data() + col_channel, num_rep,
                                               Eigen::InnerStride<>(stride));
                    const bool diagonal_block = row_val == col_val;
                    const bool quadratic = alpha_k_quadratic.empty();
                    // Global row >= column holds for obs_i > obs_j in every
                    // block, and for obs_i == obs_j when row_val >= col_val.
                    const bool include_equal_obs = row_val >= col_val;
                    for (Index_t elt = 0; elt < n_hp; ++elt) {
                        const EigenMatrix F =
                            transpose_field
                                ? EigenMatrix(fields[elt].transpose())
                                : EigenMatrix(fields[elt]);
                        // Compensated products as in the entrywise path,
                        // so the two orderings differ only at the level of
                        // the final rounding.
                        linalg::CompensatedSum block_trace;
                        for (Eigen::Index j = 0; j < num_rep; ++j) {
                            const double* column =
                                inverse + (j * stride + col_channel) * lld +
                                row_channel;
                            for (Eigen::Index i = j + 1; i < num_rep; ++i)
                                block_trace.addProduct(2.0 * column[i * stride],
                                                       F(i, j));
                            if (include_equal_obs) {
                                const double weight =
                                    diagonal_block ? 1.0 + diagonal_nugget
                                                   : 2.0;
                                block_trace.addProduct(
                                    weight * column[j * stride], F(j, j));
                            }
                        }
                        const double trace_term = block_trace.value();
                        double quad_term =
                            quadratic ? b_rows.dot(F * b_cols) : 0.0;
                        if (diagonal_block && diagonal_nugget > 0.0) {
                            const double shift =
                                diagonal_nugget *
                                b_rows.cwiseProduct(b_rows).dot(F.diagonal());
                            if (quadratic)
                                quad_term += shift;
                            else
                                quad_out[elt] += shift;
                        }
                        trace_out[elt].add(trace_term);
                        if (quadratic) quad_out[elt] += quad_term;
                    }
                };
            // GPR_GRADIENT_DENSE selects the dense contraction.
            // GPR_GRADIENT_CHECK compares both accumulations on each block
            // and reports disagreements in trace or quadratic contributions.
            const bool check_dense_against_entrywise =
                single_rank_dense_trace &&
                std::getenv("GPR_GRADIENT_CHECK") != nullptr;
            struct DenseCheck {
                std::vector<linalg::ExactSum>& trace;
                std::vector<double>& quad;
                std::vector<linalg::ExactSum> trace_dense;
                std::vector<double> quad_dense;
                std::vector<double> trace_before;
                std::vector<double> quad_before;
                Index_t row_val, col_val;
                ~DenseCheck()
                {
                    for (std::size_t elt = 0; elt < trace_dense.size(); ++elt) {
                        const double entry_trace =
                            trace[elt].value() - trace_before[elt];
                        const double entry_quad = quad[elt] - quad_before[elt];
                        const double dense_trace = trace_dense[elt].value();
                        const double dense_quad = quad_dense[elt];
                        const bool trace_off =
                            std::abs(entry_trace - dense_trace) >
                            1e-9 * (1.0 + std::abs(entry_trace));
                        const bool quad_off =
                            std::abs(entry_quad - dense_quad) >
                            1e-9 * (1.0 + std::abs(entry_quad));
                        if (trace_off || quad_off)
                            std::fprintf(stderr,
                                         "[gradient-check] block (%ld,%ld) "
                                         "elt %zu trace entry %.17g dense "
                                         "%.17g quad entry %.17g dense %.17g\n",
                                         static_cast<long>(row_val),
                                         static_cast<long>(col_val), elt,
                                         entry_trace, dense_trace, entry_quad,
                                         dense_quad);
                    }
                }
            };
            auto accumulate_owned_subset =
                [&](const Index_t row_val, const Index_t col_val,
                    const std::vector<FieldMatrixd>& fields,
                    const bool transpose_field = false) {
                    ScopedPhaseTimer accumulate_timer(
                        PhaseTimers::gradient_accumulate_seconds);
                    const Eigen::Index row_channel =
                        channel_layout.ordinal(row_val);
                    const Eigen::Index col_channel =
                        channel_layout.ordinal(col_val);
                    if (row_channel < 0 || col_channel < 0) return;
                    if (single_rank_dense_trace &&
                        !check_dense_against_entrywise) {
                        accumulate_owned_subset_dense(
                            row_val, col_val, fields, transpose_field,
                            cached_inverse_trace, Bdl);
                        return;
                    }
                    std::unique_ptr<DenseCheck> check;
                    if (check_dense_against_entrywise) {
                        check.reset(new DenseCheck{
                            cached_inverse_trace, Bdl,
                            std::vector<linalg::ExactSum>(n_hp),
                            std::vector<double>(n_hp, 0.0),
                            std::vector<double>(n_hp, 0.0),
                            std::vector<double>(n_hp, 0.0), row_val, col_val});
                        for (Index_t elt = 0; elt < n_hp; ++elt) {
                            check->trace_before[elt] =
                                cached_inverse_trace[elt].value();
                            check->quad_before[elt] = Bdl[elt];
                        }
                        accumulate_owned_subset_dense(
                            row_val, col_val, fields, transpose_field,
                            check->trace_dense, check->quad_dense);
                    }
                    // Pass 1 walks owned entries in column-major order. The
                    // solve-based fallback stores DKdist contiguously, while
                    // cached-inverse trace mode uses the same traversal for a
                    // deterministic lower-triangle contraction.
                    for (size_t local_j = 0; local_j < owned_obs_cols.size();
                         ++local_j) {
                        const Index_t obs_j = owned_obs_cols[local_j];
                        const Index_t col_j_idx =
                            obs_j * tile_size + col_channel;

                        for (size_t local_i = 0;
                             local_i < owned_obs_rows.size(); ++local_i) {
                            const Index_t obs_i = owned_obs_rows[local_i];
                            const Index_t row_i_idx =
                                obs_i * tile_size + row_channel;
                            if (!_mpi_st.owns_global_entry(
                                    static_cast<int>(row_i_idx),
                                    static_cast<int>(col_j_idx)))
                                continue;
                            for (Index_t elt = 0; elt < n_hp; ++elt) {
                                const double value =
                                    !transpose_field
                                        ? fields[elt](local_i, local_j)
                                        : fields[elt](local_j, local_i);
                                accumulate_trace_or_store_entry(
                                    elt, row_i_idx, col_j_idx, value);
                            }
                        }
                    }
                    if (!alpha_k_quadratic.empty()) return;
                    // Pass 2: Bdl accumulates in the scalar reference order
                    // (local_i outer, local_j inner, elt innermost). Keeping
                    // this sum order stable protects the SCG trajectory from
                    // reduction-order drift.
                    for (size_t local_i = 0; local_i < owned_obs_rows.size();
                         ++local_i) {
                        const Index_t obs_i = owned_obs_rows[local_i];
                        const Index_t row_i_idx =
                            obs_i * tile_size + row_channel;
                        for (size_t local_j = 0;
                             local_j < owned_obs_cols.size(); ++local_j) {
                            const Index_t obs_j = owned_obs_cols[local_j];
                            const Index_t col_j_idx =
                                obs_j * tile_size + col_channel;
                            if (!_mpi_st.owns_global_entry(
                                    static_cast<int>(row_i_idx),
                                    static_cast<int>(col_j_idx)))
                                continue;
                            for (Index_t elt = 0; elt < n_hp; ++elt) {
                                double value =
                                    !transpose_field
                                        ? fields[elt](local_i, local_j)
                                        : fields[elt](local_j, local_i);
                                if (row_i_idx == col_j_idx)
                                    value += diagonal_nugget * value;
                                Bex[elt].addTripleProduct(b(row_i_idx), value,
                                                          b(col_j_idx));
                            }
                        }
                    }
                };

            // Pair-local tiles: each owned (i >= j) tile of the cached
            // inverse contracts with the covariance tile and its
            // hyperparameter derivatives directly; nothing is walked per
            // channel pair.
            bool pair_local_trace_done = false;
            if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
                if (grad_geom_active && use_cached_inverse_trace &&
                    hutch_trace_W_ == nullptr &&
                    grad_geom_handle->pair_local.valid &&
                    grad_geom_handle->pair_local.n_conf == num_rep &&
                    grad_geom_handle->pair_local.dof + 1 == tile_size &&
                    !alpha_k_quadratic.empty() && !owned_obs_rows.empty() &&
                    !owned_obs_cols.empty()) {
                    const pairlocal::Weights weights =
                        pairlocal::weightsFromLogParameters(
                            grad_geom_theta, grad_geom_handle->pair_local.n_pt);
                    if (weights.valid) {
                        pairlocal::TileEvaluator evaluator(
                            grad_geom_handle->pair_local, weights,
                            pair_derivative_groups);
                        if (!pair_derivative_groups.empty())
                            ++pair_local_grouped_gradients_for_testing_;
                        const auto parameter_of = [&](Index_t elt) {
                            return pair_parameter_indices
                                [static_cast<std::size_t>(elt)];
                        };
                        std::vector<std::pair<Index_t, Index_t>> owned_pairs;
                        for (const Index_t obs_i: owned_obs_rows) {
                            for (const Index_t obs_j: owned_obs_cols) {
                                if (obs_j > obs_i) continue;
                                const int global_row =
                                    static_cast<int>(obs_i * tile_size);
                                const int global_col =
                                    static_cast<int>(obs_j * tile_size);
                                if (!_mpi_st.owns_global_entry(global_row,
                                                               global_col))
                                    continue;
                                owned_pairs.emplace_back(obs_i, obs_j);
                            }
                        }
                        const auto contract_range =
                            [&](pairlocal::TileEvaluator& eval,
                                std::size_t start_idx, std::size_t stride,
                                std::vector<linalg::ExactSum>& trace_acc,
                                linalg::ExactSum* bex_acc) {
                                Eigen::VectorXd part;
                                EigenMatrix diag;
                                for (std::size_t k = start_idx;
                                     k < owned_pairs.size(); k += stride) {
                                    const auto [obs_i, obs_j] = owned_pairs[k];
                                    const int global_row =
                                        static_cast<int>(obs_i * tile_size);
                                    const int global_col =
                                        static_cast<int>(obs_j * tile_size);
                                    int lld = 0;
                                    const double* W =
                                        _mpi_st.cached_inv_block(global_row,
                                                                 global_col,
                                                                 lld);
                                    eval.prepare(obs_i, obs_j);
                                    eval.contract(
                                        W, 1, lld,
                                        /*lower_only=*/obs_i == obs_j, part);
                                    const double weight =
                                        obs_i == obs_j ? 1.0 : 2.0;
                                    for (Index_t elt = 0; elt < n_hp; ++elt) {
                                        const Eigen::Index p =
                                            parameter_of(elt);
                                        if (p >= 0)
                                            trace_acc[elt].addProduct(weight,
                                                                      part(p));
                                    }
                                    if (obs_i == obs_j &&
                                        diagonal_nugget > 0.0) {
                                        eval.diagonals(diag);
                                        for (Index_t elt = 0; elt < n_hp;
                                             ++elt) {
                                            const Eigen::Index p =
                                                parameter_of(elt);
                                            if (p < 0) continue;
                                            for (Index_t c = 0; c < tile_size;
                                                 ++c) {
                                                const double value =
                                                    diagonal_nugget *
                                                    diag(p, c);
                                                trace_acc[elt].addProduct(
                                                    W[c + c * lld], value);
                                                if (!alpha_k_quadratic
                                                         .empty()) {
                                                    const double bc =
                                                        b(global_row + c);
                                                    bex_acc[elt]
                                                        .addTripleProduct(
                                                            bc, value, bc);
                                                }
                                            }
                                        }
                                    }
                                }
                            };
                        const int thread_budget = std::max(
                            1, std::max(backend().local().concurrency(),
                                        linalg::tileThreadCount().load()));
                        const std::size_t workers = std::min(
                            owned_pairs.size(),
                            static_cast<std::size_t>(thread_budget));
                        if (workers > 1) {
                            const bool track_bex =
                                diagonal_nugget > 0.0 &&
                                !alpha_k_quadratic.empty();
                            std::vector<std::vector<linalg::ExactSum>>
                                worker_trace(
                                    workers,
                                    std::vector<linalg::ExactSum>(n_hp));
                            std::vector<std::vector<linalg::ExactSum>>
                                worker_bex(
                                    track_bex ? workers : 0,
                                    std::vector<linalg::ExactSum>(n_hp));
                            {
                                const linalg::ScopedSerialProducts
                                    serial_products;
                                linalg::TilePool::instance().runWith(
                                    static_cast<int>(workers),
                                    static_cast<long>(workers),
                                    [&](long worker) {
                                        const auto w =
                                            static_cast<std::size_t>(worker);
                                        pairlocal::TileEvaluator
                                            local_evaluator(
                                                grad_geom_handle->pair_local,
                                                weights,
                                                pair_derivative_groups);
                                        contract_range(
                                            local_evaluator, w, workers,
                                            worker_trace[w],
                                            track_bex ? worker_bex[w].data()
                                                      : nullptr);
                                    });
                            }
                            for (std::size_t w = 0; w < workers; ++w) {
                                for (Index_t elt = 0; elt < n_hp; ++elt) {
                                    cached_inverse_trace[elt].merge(
                                        worker_trace[w][elt]);
                                    if (track_bex)
                                        Bex[elt].merge(worker_bex[w][elt]);
                                }
                            }
                        } else if (!owned_pairs.empty()) {
                            contract_range(evaluator, 0, 1,
                                           cached_inverse_trace, Bex);
                        }
                        pair_local_trace_done = true;
                    }
                }
            }
            if (!pair_local_trace_done && !owned_obs_rows.empty() &&
                !owned_obs_cols.empty()) {
                FieldMatrixd ff_rows, ff_cols;
                FieldMatrixd df_rows, df_cols;
                FieldMatrixd dg_rows, dg_cols;

                build_observation_subset(0, owned_obs_rows, ff_rows);
                build_observation_subset(0, owned_obs_cols, ff_cols);

                // Per-rank subset geometry dispatch. At np=1 owned ==
                // full so the subset blocks coincide with the full
                // geometry; at np>1 each rank uses its own subset shape.
                // rc = (owned_rows, owned_cols) shape;
                // cr = (owned_cols, owned_rows) shape (for the
                // transpose-flavour Kdf_t call only).
                const bool use_rc_subset =
                    grad_geom_active && grad_geom_handle->has_per_rank_subset &&
                    grad_geom_handle->rows_cols.valid;
                const bool use_cr_subset =
                    grad_geom_active && grad_geom_handle->has_per_rank_subset &&
                    grad_geom_handle->cols_rows.valid;
                const bool use_streamed_subset =
                    grad_geom_active && grad_geom_handle->streamed;
                FieldMatrixd shared_kernel_rc_storage;
                FieldMatrixd shared_kernel_cr_storage;
                std::vector<FieldMatrixd> shared_distances_rc_storage;
                std::vector<FieldMatrixd> shared_distances_cr_storage;
                const FieldMatrixd* shared_kernel_rc = nullptr;
                const FieldMatrixd* shared_kernel_cr = nullptr;
                const std::vector<FieldMatrixd>* shared_distances_rc = nullptr;
                const std::vector<FieldMatrixd>* shared_distances_cr = nullptr;
                const auto select_owned_field =
                    [](const FieldMatrixd& field,
                       const std::vector<Index_t>& rows,
                       const std::vector<Index_t>& cols) {
                        FieldMatrixd subset(rows.size(), cols.size());
                        for (std::size_t j = 0; j < cols.size(); ++j)
                            for (std::size_t i = 0; i < rows.size(); ++i)
                                subset(i, j) = field(rows[i], cols[j]);
                        return subset;
                    };
                if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
                    auto subset_is_full =
                        [&](const TrainingKernelGeometrySubset& subset) {
                            return subset.n_rows ==
                                       grad_geom_handle
                                           ->num_repetitive_indices &&
                                   subset.n_cols ==
                                       grad_geom_handle->num_repetitive_indices;
                        };
                    if (use_rc_subset) {
                        shared_distances_rc = &grad_geom_handle->rows_cols
                                                   .shared_distance_neg_per_pt;
                        if (subset_is_full(grad_geom_handle->rows_cols)) {
                            shared_kernel_rc = &grad_geom_shared_kernel;
                        } else if (cov_func.buildSharedKernel(
                                       grad_geom_handle->rows_cols
                                           .shared_distance_neg_per_pt,
                                       grad_geom_theta,
                                       shared_kernel_rc_storage)) {
                            shared_kernel_rc = &shared_kernel_rc_storage;
                        }
                    }
                    if (use_cr_subset) {
                        shared_distances_cr = &grad_geom_handle->cols_rows
                                                   .shared_distance_neg_per_pt;
                        if (subset_is_full(grad_geom_handle->cols_rows)) {
                            shared_kernel_cr = &grad_geom_shared_kernel;
                        } else if (cov_func.buildSharedKernel(
                                       grad_geom_handle->cols_rows
                                           .shared_distance_neg_per_pt,
                                       grad_geom_theta,
                                       shared_kernel_cr_storage)) {
                            shared_kernel_cr = &shared_kernel_cr_storage;
                        }
                    }
                    if (use_streamed_subset) {
                        const auto prepare_streamed_subset =
                            [&](const std::vector<Index_t>& rows,
                                const std::vector<Index_t>& cols,
                                FieldMatrixd& kernel_storage,
                                std::vector<FieldMatrixd>& distances_storage,
                                const FieldMatrixd*& kernel,
                                const std::vector<FieldMatrixd>*& distances) {
                                if (rows.size() ==
                                        static_cast<std::size_t>(num_rep) &&
                                    cols.size() ==
                                        static_cast<std::size_t>(num_rep)) {
                                    kernel = &grad_geom_shared_kernel;
                                    distances =
                                        &grad_geom_handle
                                             ->shared_distance_neg_per_pt;
                                    return;
                                }
                                kernel_storage = select_owned_field(
                                    grad_geom_shared_kernel, rows, cols);
                                for (const auto& field:
                                     grad_geom_handle
                                         ->shared_distance_neg_per_pt)
                                    distances_storage.push_back(
                                        select_owned_field(field, rows, cols));
                                kernel = &kernel_storage;
                                distances = &distances_storage;
                            };
                        prepare_streamed_subset(owned_obs_rows, owned_obs_cols,
                                                shared_kernel_rc_storage,
                                                shared_distances_rc_storage,
                                                shared_kernel_rc,
                                                shared_distances_rc);
                        prepare_streamed_subset(owned_obs_cols, owned_obs_rows,
                                                shared_kernel_cr_storage,
                                                shared_distances_cr_storage,
                                                shared_kernel_cr,
                                                shared_distances_cr);
                    }
                }
                const bool rc_ready = shared_distances_rc != nullptr &&
                                      shared_kernel_rc != nullptr;
                const bool cr_ready = shared_distances_cr != nullptr &&
                                      shared_kernel_cr != nullptr;
                const auto resolve_owned_geometry =
                    [&](Index_t block_n, Index_t block_m, bool transpose,
                        SexpatCF::CrossBlockGeometry& scratch)
                    -> const SexpatCF::CrossBlockGeometry* {
                    if (use_streamed_subset) {
                        const uint8_t options =
                            block_m == 0 ? OptionsForGradCalculation::D1
                                         : OptionsForGradCalculation::D1 |
                                               OptionsForGradCalculation::D2 |
                                               OptionsForGradCalculation::D12;
                        const auto& rows =
                            transpose ? owned_obs_cols : owned_obs_rows;
                        const auto& cols =
                            transpose ? owned_obs_rows : owned_obs_cols;
                        if (!grad_geom_handle->factors.valid) {
                            // A spilled walked cache rebuilds the same owned
                            // geometry and uses the shared-kernel derivative
                            // formula, preserving the cached contraction bits.
                            if constexpr (std::is_same_v<std::decay_t<CovFunc>,
                                                         SexpatCF>) {
                                FieldMatrixd row_coordinates, col_coordinates;
                                build_observation_subset(block_n, rows,
                                                         row_coordinates);
                                build_observation_subset(block_m, cols,
                                                         col_coordinates);
                                FieldMatrixIdx row_dimension(1, 1),
                                    col_dimension(1, 1);
                                row_dimension(0, 0) = block_n;
                                col_dimension(0, 0) = block_m;
                                return cov_func.buildCrossBlockDerivativesOnly(
                                           row_coordinates, col_coordinates,
                                           options, row_dimension,
                                           col_dimension, scratch)
                                           ? &scratch
                                           : nullptr;
                            }
                            return nullptr;
                        }
                        if (!buildCrossBlockDerivativesFactored(
                                grad_geom_handle->factors, block_n, block_m,
                                options, scratch))
                            return nullptr;
                        if (rows.size() != static_cast<std::size_t>(num_rep) ||
                            cols.size() != static_cast<std::size_t>(num_rep)) {
                            for (auto* fields:
                                 {&scratch.d1, &scratch.d2, &scratch.d12})
                                for (auto& field: *fields)
                                    field =
                                        select_owned_field(field, rows, cols);
                        }
                        return &scratch;
                    }
                    const auto& subset = transpose
                                             ? grad_geom_handle->cols_rows
                                             : grad_geom_handle->rows_cols;
                    const auto* block = subset.find(block_n, block_m);
                    return block == nullptr ? nullptr : &block->geometry;
                };

                bool kff_geom = false;
                if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
                    if (rc_ready) {
                        kff_geom =
                            cov_func.calculateGradOfCovMatrixFromGeometry(
                                *shared_kernel_rc, *shared_distances_rc,
                                grad_geom_theta, pair_lower, parameter_indices);
                    }
                }
                if (!kff_geom) {
                    pair_lower.clear();
                    cov_func.calculateGradOfCovMatrix(ff_rows, ff_cols,
                                                      pair_lower);
                    select_live_gradient_blocks(pair_lower);
                }
                accumulate_owned_subset(0, 0, pair_lower);

                for (Index_t n = 0; n < uDdim.size(); ++n) {
                    pair_dims1(0, 0) = uDdim[n];
                    build_observation_subset(uDdim[n], owned_obs_rows, df_rows);
                    build_observation_subset(uDdim[n], owned_obs_cols, df_cols);
                    bool kdf_geom = false;
                    if constexpr (std::is_same_v<std::decay_t<CovFunc>,
                                                 SexpatCF>) {
                        if (rc_ready) {
                            SexpatCF::CrossBlockGeometry scratch;
                            const auto* kdf_block = resolve_owned_geometry(
                                static_cast<Index_t>(uDdim[n]), 0, false,
                                scratch);
                            if (kdf_block != nullptr) {
                                kdf_geom =
                                    cov_func
                                        .calculateGradOfCovMatrixWithDerivativesFromGeometry(
                                            *kdf_block, *shared_kernel_rc,
                                            *shared_distances_rc,
                                            grad_geom_theta, pair_lower,
                                            parameter_indices);
                            }
                        }
                    }
                    if (!kdf_geom) {
                        pair_lower.clear();
                        record_live_gradient_geometry();
                        cov_func.calculateGradOfCovMatrixWithDerivatives(
                            df_rows, ff_cols, pair_dims1, pair_lower);
                        select_live_gradient_blocks(pair_lower);
                    }
                    accumulate_owned_subset(uDdim[n], 0, pair_lower);
                    bool kdf_t_geom = false;
                    if constexpr (std::is_same_v<std::decay_t<CovFunc>,
                                                 SexpatCF>) {
                        if (cr_ready) {
                            // (df_cols, ff_rows) shape -- use cols_rows
                            // subset block (uDdim[n], 0).
                            SexpatCF::CrossBlockGeometry scratch;
                            const auto* kdf_block = resolve_owned_geometry(
                                static_cast<Index_t>(uDdim[n]), 0, true,
                                scratch);
                            if (kdf_block != nullptr) {
                                kdf_t_geom =
                                    cov_func
                                        .calculateGradOfCovMatrixWithDerivativesFromGeometry(
                                            *kdf_block, *shared_kernel_cr,
                                            *shared_distances_cr,
                                            grad_geom_theta, pair_lower,
                                            parameter_indices);
                            }
                        }
                    }
                    if (!kdf_t_geom) {
                        pair_lower.clear();
                        record_live_gradient_geometry();
                        cov_func.calculateGradOfCovMatrixWithDerivatives(
                            df_cols, ff_rows, pair_dims1, pair_lower);
                        select_live_gradient_blocks(pair_lower);
                    }
                    accumulate_owned_subset(0, uDdim[n], pair_lower, true);
                    bool d_geom = false;
                    if constexpr (std::is_same_v<std::decay_t<CovFunc>,
                                                 SexpatCF>) {
                        if (rc_ready) {
                            SexpatCF::CrossBlockGeometry scratch;
                            const auto* d_block = resolve_owned_geometry(
                                static_cast<Index_t>(uDdim[n]),
                                static_cast<Index_t>(uDdim[n]), false, scratch);
                            if (d_block != nullptr) {
                                d_geom =
                                    cov_func
                                        .calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                                            *d_block, *shared_kernel_rc,
                                            *shared_distances_rc,
                                            grad_geom_theta, pair_lower,
                                            parameter_indices);
                            }
                        }
                    }
                    if (!d_geom) {
                        pair_lower.clear();
                        record_live_gradient_geometry();
                        cov_func.calculateGradOfCovMatrixWithDerivatives2(
                            df_rows, df_cols, pair_dims1, pair_dims1,
                            pair_lower);
                        select_live_gradient_blocks(pair_lower);
                    }
                    accumulate_owned_subset(uDdim[n], uDdim[n], pair_lower);

                    for (Index_t m = n + 1; m < uDdim.size(); ++m) {
                        pair_dims2(0, 0) = uDdim[m];
                        build_observation_subset(uDdim[m], owned_obs_rows,
                                                 dg_rows);
                        build_observation_subset(uDdim[m], owned_obs_cols,
                                                 dg_cols);
                        bool kdf2_geom = false;
                        if constexpr (std::is_same_v<std::decay_t<CovFunc>,
                                                     SexpatCF>) {
                            if (rc_ready) {
                                SexpatCF::CrossBlockGeometry scratch;
                                const auto* kdf2_block = resolve_owned_geometry(
                                    static_cast<Index_t>(uDdim[n]),
                                    static_cast<Index_t>(uDdim[m]), false,
                                    scratch);
                                if (kdf2_block != nullptr) {
                                    kdf2_geom =
                                        cov_func
                                            .calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                                                *kdf2_block, *shared_kernel_rc,
                                                *shared_distances_rc,
                                                grad_geom_theta, pair_lower,
                                                parameter_indices);
                                }
                            }
                        }
                        if (!kdf2_geom) {
                            pair_lower.clear();
                            record_live_gradient_geometry();
                            cov_func.calculateGradOfCovMatrixWithDerivatives2(
                                df_rows, dg_cols, pair_dims1, pair_dims2,
                                pair_lower);
                            select_live_gradient_blocks(pair_lower);
                        }
                        accumulate_owned_subset(uDdim[n], uDdim[m], pair_lower);
                        bool kdf2_t_geom = false;
                        if constexpr (std::is_same_v<std::decay_t<CovFunc>,
                                                     SexpatCF>) {
                            if (rc_ready) {
                                // (dg_rows, df_cols) shape -- use rows_cols
                                // subset block (uDdim[m], uDdim[n]) provided
                                // by fill_subset.
                                SexpatCF::CrossBlockGeometry scratch;
                                const auto* kdf2_t_block =
                                    resolve_owned_geometry(
                                        static_cast<Index_t>(uDdim[m]),
                                        static_cast<Index_t>(uDdim[n]), false,
                                        scratch);
                                if (kdf2_t_block != nullptr) {
                                    kdf2_t_geom =
                                        cov_func
                                            .calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                                                *kdf2_t_block,
                                                *shared_kernel_rc,
                                                *shared_distances_rc,
                                                grad_geom_theta, pair_lower,
                                                parameter_indices);
                                }
                            }
                        }
                        if (!kdf2_t_geom) {
                            pair_lower.clear();
                            record_live_gradient_geometry();
                            cov_func.calculateGradOfCovMatrixWithDerivatives2(
                                dg_rows, df_cols, pair_dims2, pair_dims1,
                                pair_lower);
                            select_live_gradient_blocks(pair_lower);
                        }
                        accumulate_owned_subset(uDdim[m], uDdim[n], pair_lower);
                    }
                }
            }
        } else if (!serial_per_rank && !pair_non_tile_trace_done) {
            auto accumulate_distributed_block =
                [&](const Index_t row_val, const Index_t col_val,
                    const FieldMatrixd& field, const Index_t elt,
                    linalg::ExactSum& quad_accum,
                    const bool transpose_field = false) {
                    const auto row_block = channel_layout.block(row_val);
                    const auto col_block = channel_layout.block(col_val);
                    const Eigen::Index i_start = row_block.start;
                    const Eigen::Index j_start = col_block.start;

                    for (Index_t local_i = 0; local_i < row_block.count;
                         ++local_i) {
                        const Index_t global_i = i_start + local_i;
                        for (Index_t local_j = 0; local_j < col_block.count;
                             ++local_j) {
                            const Index_t global_j = j_start + local_j;
                            const double field_value =
                                !transpose_field ? field(local_i, local_j)
                                                 : field(local_j, local_i);

                            int perm_i = static_cast<int>(global_i);
                            int perm_j = static_cast<int>(global_j);
                            Index_t alpha_i_index = global_i;
                            Index_t alpha_j_index = global_j;
                            if (hasTrainingPermutation()) {
                                perm_i = static_cast<int>(
                                    training_permutation_.inv_perm[global_i]);
                                perm_j = static_cast<int>(
                                    training_permutation_.inv_perm[global_j]);
                                alpha_i_index = static_cast<Index_t>(perm_i);
                                alpha_j_index = static_cast<Index_t>(perm_j);
                            }

                            if (!_mpi_st.owns_global_entry(perm_i, perm_j))
                                continue;

                            accumulate_trace_or_store_entry(
                                elt, static_cast<Index_t>(perm_i),
                                static_cast<Index_t>(perm_j), field_value);
                            if (alpha_k_quadratic.empty())
                                quad_accum.addTripleProduct(
                                    b(alpha_i_index),
                                    field_value * (global_i == global_j
                                                       ? 1.0 + diagonal_nugget
                                                       : 1.0),
                                    b(alpha_j_index));
                        }
                    }
                };

            for (Index_t elt = 0; elt < DKffa.size(); ++elt)
                accumulate_distributed_block(0, 0, DKffa[elt], elt, Bdist[elt]);

            std::vector<FieldMatrixd> Kdf;
            std::vector<FieldMatrixd> Kdf2;
            std::vector<FieldMatrixd> D;

            for (Index_t n = 0; n < uDdim.size(); ++n) {
                dims1(0, 0) = uDdim[n];
                extractCoordinatesByIndex(x, ind_Ddim, uDdim[n], x_loc_1);

                bool kdf_geom = false, d_geom = false;
                if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
                    if (grad_geom_active) {
                        SexpatCF::CrossBlockGeometry kdf_block_scratch;
                        const auto* kdf_block = resolve_gradient_geometry(
                            static_cast<Index_t>(uDdim[n]), 0,
                            kdf_block_scratch);
                        if (kdf_block != nullptr) {
                            kdf_geom =
                                cov_func
                                    .calculateGradOfCovMatrixWithDerivativesFromGeometry(
                                        *kdf_block, grad_geom_shared_kernel,
                                        grad_geom_handle
                                            ->shared_distance_neg_per_pt,
                                        grad_geom_theta, Kdf,
                                        parameter_indices);
                        }
                        SexpatCF::CrossBlockGeometry d_block_scratch;
                        const auto* d_block = resolve_gradient_geometry(
                            static_cast<Index_t>(uDdim[n]),
                            static_cast<Index_t>(uDdim[n]), d_block_scratch);
                        if (d_block != nullptr) {
                            d_geom =
                                cov_func
                                    .calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                                        *d_block, grad_geom_shared_kernel,
                                        grad_geom_handle
                                            ->shared_distance_neg_per_pt,
                                        grad_geom_theta, D, parameter_indices);
                        }
                    }
                }
                if (!kdf_geom) {
                    Kdf.clear();
                    record_live_gradient_geometry();
                    cov_func.calculateGradOfCovMatrixWithDerivatives(
                        x_loc_1, x_loc_0, dims1, Kdf);
                    select_live_gradient_blocks(Kdf);
                }
                if (!d_geom) {
                    D.clear();
                    record_live_gradient_geometry();
                    cov_func.calculateGradOfCovMatrixWithDerivatives2(
                        x_loc_1, x_loc_1, dims1, dims1, D);
                    select_live_gradient_blocks(D);
                }

                for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                    accumulate_distributed_block(uDdim[n], 0, Kdf[elt], elt,
                                                 Bdist[elt]);
                    accumulate_distributed_block(0, uDdim[n], Kdf[elt], elt,
                                                 Bdist[elt], true);
                    accumulate_distributed_block(uDdim[n], uDdim[n], D[elt],
                                                 elt, Bdist[elt]);
                }

                for (Index_t m = n + 1; m < uDdim.size(); ++m) {
                    dims2(0, 0) = uDdim[m];
                    extractCoordinatesByIndex(x, ind_Ddim, uDdim[m], x_loc_2);

                    bool kdf2_geom = false;
                    if constexpr (std::is_same_v<std::decay_t<CovFunc>,
                                                 SexpatCF>) {
                        if (grad_geom_active) {
                            SexpatCF::CrossBlockGeometry kdf2_block_scratch;
                            const auto* kdf2_block = resolve_gradient_geometry(
                                static_cast<Index_t>(uDdim[n]),
                                static_cast<Index_t>(uDdim[m]),
                                kdf2_block_scratch);
                            if (kdf2_block != nullptr) {
                                kdf2_geom =
                                    cov_func
                                        .calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                                            *kdf2_block,
                                            grad_geom_shared_kernel,
                                            grad_geom_handle
                                                ->shared_distance_neg_per_pt,
                                            grad_geom_theta, Kdf2,
                                            parameter_indices);
                            }
                        }
                    }
                    if (!kdf2_geom) {
                        Kdf2.clear();
                        record_live_gradient_geometry();
                        cov_func.calculateGradOfCovMatrixWithDerivatives2(
                            x_loc_1, x_loc_2, dims1, dims2, Kdf2);
                        select_live_gradient_blocks(Kdf2);
                    }

                    for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                        accumulate_distributed_block(
                            uDdim[n], uDdim[m], Kdf2[elt], elt, Bdist[elt]);
                        accumulate_distributed_block(uDdim[m], uDdim[n],
                                                     Kdf2[elt], elt, Bdist[elt],
                                                     true);
                    }
                }
            }
        }

        if (!serial_per_rank && !use_cached_inverse_trace && n_hp > 0) {
            // tr(C^{-1} dK) for every parameter from one inverse of the
            // factor: about 2n^3/3 in place of 2n^3 per parameter for
            // substitutions, by the same formula at every rank count. The
            // inverse is not kept.
            std::vector<double> inverse;
            int inverse_desc[9];
            bool inverse_ok = false;
            {
                ScopedPhaseTimer inverse_timer(
                    PhaseTimers::gradient_inverse_seconds);
                inverse_ok = backend().factor_inverse_lower(L, dk_n, inverse,
                                                            inverse_desc);
            }
            if (!inverse_ok)
                throw std::runtime_error(
                    "ScaLAPACK gradient path could not invert the training "
                    "Cholesky factor");
            const int dk_ld = std::max(1, dk_desc[8]);
            for (Index_t elt = 0; elt < n_hp; ++elt) {
                const double* dk = DKdist[elt].data();
                Cdist[elt] = backend().trace_lower_symmetric_local(
                    inverse.data(), std::max(1, inverse_desc[8]), dk_n,
                    [&](int, int, int il, int jl) {
                        return dk[static_cast<size_t>(il) +
                                  static_cast<size_t>(jl) * dk_ld];
                    });
            }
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
            const bool accumulate_quad_blocks = alpha_k_quadratic.empty();
            bool dense_pair_local_done = false;
            const Eigen::Index expected_trace_rows =
                active_deflation.activeOrderFor(
                    static_cast<Eigen::Index>(Ddim_rows));
            const bool solve_trace =
                trace_factor != nullptr &&
                trace_factor->rows() == expected_trace_rows &&
                trace_factor->cols() == expected_trace_rows &&
                hutch_trace_W_ == nullptr && hssvd_trace_basis_ == nullptr;
            if (!solve_trace && hutch_trace_W_ == nullptr &&
                hssvd_trace_basis_ == nullptr &&
                !(invC.rows() == Ddim_rows && invC.cols() == Ddim_rows)) {
                throw std::logic_error(
                    "gradient: no covariance factor, inverse or trace "
                    "estimator for tr(C^{-1} dK)");
            }
            std::vector<EigenMatrix> dk_trace;
#ifndef GPR_LINALG_CHOLMOD
            auto build_local_trace_inverse = [&]() -> EigenMatrix {
                ScopedPhaseTimer inverse_timer(
                    PhaseTimers::gradient_inverse_seconds);
                EigenMatrix inv_local =
                    linalg::dense_factor_inverse(*trace_factor);
                if (active_deflation.isActiveForFullOrder(Ddim_rows) &&
                    trace_factor->rows() == active_deflation.deflated_rows &&
                    trace_factor->cols() == active_deflation.deflated_rows) {
                    const EigenMatrix left =
                        active_deflation.liftRowsZeroRigid(inv_local);
                    inv_local =
                        active_deflation.liftRowsZeroRigid(left.transpose())
                            .transpose();
                    inv_local = 0.5 * (inv_local + inv_local.transpose());
                }
                if (hasTrainingPermutation() &&
                    static_cast<Eigen::Index>(
                        training_permutation_.perm.size()) == Ddim_rows) {
                    inv_local = gpr::unpermuteSymmetricMatrix(
                        inv_local, training_permutation_);
                }
                return inv_local;
            };
#endif
            if constexpr (std::is_same_v<std::decay_t<CovFunc>, SexpatCF>) {
                // Pair-local tiles in the repetitive layout: entry
                // (c, i; c', j) sits at row c * N + i, column c' * N + j.
                // When n_active_hp <= 2, the trace solves K X = dK per
                // hyperparameter (preserving single-species factor-solve bits);
                // when n_active_hp > 2, forming K^{-1} = L^{-T} L^{-1} once
                // avoids O(n_hp * N^2) memory and O(n_hp * N^3) triangular
                // solves while contracting all pair tiles in one O(N^2) pass.
                if (grad_geom_active && hutch_trace_W_ == nullptr &&
                    hssvd_trace_basis_ == nullptr &&
                    grad_geom_handle->pair_local.valid &&
                    grad_geom_handle->pair_local.n_conf == num_rep &&
                    (grad_geom_handle->pair_local.dof + 1) * num_rep ==
                        Ddim_rows &&
#ifdef GPR_LINALG_CHOLMOD
                    solve_trace &&
#else
                    (solve_trace ||
                     (invC.rows() == Ddim_rows && invC.cols() == Ddim_rows)) &&
#endif
                    (!accumulate_quad_blocks || b.size() == Ddim_rows)) {
                    const pairlocal::Weights weights =
                        pairlocal::weightsFromLogParameters(
                            grad_geom_theta, grad_geom_handle->pair_local.n_pt);
                    if (weights.valid) {
                        pairlocal::TileEvaluator evaluator(
                            grad_geom_handle->pair_local, weights,
                            pair_derivative_groups);
                        if (!pair_derivative_groups.empty())
                            ++pair_local_grouped_gradients_for_testing_;
                        const Index_t tile = evaluator.tileSize();
                        const auto parameter_of = [&](Index_t elt) {
                            return pair_parameter_indices
                                [static_cast<std::size_t>(elt)];
                        };
#ifndef GPR_LINALG_CHOLMOD
                        Index_t n_active_pair_hp = 0;
                        for (Index_t elt = 0; elt < n_hp; ++elt)
                            if (parameter_of(elt) >= 0) ++n_active_pair_hp;
                        const bool use_local_inverse_trace =
                            solve_trace && n_active_pair_hp > 2;
                        const bool solve_trace_per_hp =
                            solve_trace && !use_local_inverse_trace;
                        EigenMatrix local_invC;
                        if (use_local_inverse_trace)
                            local_invC = build_local_trace_inverse();
                        const EigenMatrix& trace_inv =
                            use_local_inverse_trace ? local_invC : invC;
                        std::vector<linalg::CompensatedSum> trace(
                            static_cast<std::size_t>(n_hp));
                        Eigen::VectorXd part;
#else
                        const bool solve_trace_per_hp = solve_trace;
#endif
                        std::vector<linalg::CompensatedSum> quad(
                            static_cast<std::size_t>(n_hp));
                        Eigen::VectorXd quad_part;
                        Eigen::VectorXd alpha_i, alpha_j;
                        EigenMatrix diag;
                        EigenMatrix deriv_tile;
                        std::vector<EigenMatrix> solved_dk;
                        if (solve_trace_per_hp) {
                            solved_dk.resize(static_cast<std::size_t>(n_hp));
                            for (auto& matrix: solved_dk)
                                matrix =
                                    EigenMatrix::Zero(Ddim_rows, Ddim_rows);
                        }
#ifndef GPR_LINALG_CHOLMOD
                        const double* W =
                            solve_trace_per_hp ? nullptr : trace_inv.data();
                        const Index_t row_stride = num_rep;
                        const Index_t col_stride = num_rep * Ddim_rows;
#endif
                        const auto scatter_tile = [&](EigenMatrix& dest,
                                                      const EigenMatrix& block,
                                                      Index_t obs_row,
                                                      Index_t obs_col) {
                            const Index_t channels =
                                static_cast<Index_t>(block.rows());
                            const Index_t partners =
                                static_cast<Index_t>(block.cols());
                            for (Index_t c = 0; c < channels; ++c) {
                                for (Index_t cp = 0; cp < partners; ++cp) {
                                    dest(c * num_rep + obs_row,
                                         cp * num_rep + obs_col) = block(c, cp);
                                }
                            }
                        };
                        for (Index_t obs_i = 0; obs_i < num_rep; ++obs_i) {
                            for (Index_t obs_j = 0; obs_j <= obs_i; ++obs_j) {
                                evaluator.prepare(obs_i, obs_j);
                                const double weight =
                                    obs_i == obs_j ? 1.0 : 2.0;
                                if (solve_trace_per_hp) {
                                    for (Index_t elt = 0; elt < n_hp; ++elt) {
                                        const Eigen::Index p =
                                            parameter_of(elt);
                                        if (p < 0) continue;
                                        evaluator.tile(p, deriv_tile);
                                        scatter_tile(solved_dk[elt], deriv_tile,
                                                     obs_i, obs_j);
                                        if (obs_i != obs_j) {
                                            const EigenMatrix flipped =
                                                deriv_tile.transpose();
                                            scatter_tile(solved_dk[elt],
                                                         flipped, obs_j, obs_i);
                                        }
                                        if (obs_i == obs_j &&
                                            diagonal_nugget > 0.0) {
                                            for (Index_t c = 0; c < tile; ++c) {
                                                const Index_t row =
                                                    c * num_rep + obs_i;
                                                solved_dk[elt](row, row) +=
                                                    diagonal_nugget *
                                                    deriv_tile(c, c);
                                            }
                                        }
                                    }
                                }
#ifndef GPR_LINALG_CHOLMOD
                                else {
                                    evaluator.contract(
                                        W + obs_i + obs_j * Ddim_rows,
                                        row_stride, col_stride,
                                        /*lower_only=*/false, part);
                                    for (Index_t elt = 0; elt < n_hp; ++elt) {
                                        const Eigen::Index p =
                                            parameter_of(elt);
                                        if (p >= 0)
                                            trace[static_cast<std::size_t>(elt)]
                                                .addProduct(weight, part(p));
                                    }
                                }
#endif
                                if (accumulate_quad_blocks) {
                                    alpha_i.resize(tile);
                                    alpha_j.resize(tile);
                                    for (Index_t c = 0; c < tile; ++c) {
                                        alpha_i(c) = b(c * num_rep + obs_i);
                                        alpha_j(c) = b(c * num_rep + obs_j);
                                    }
                                    evaluator.quadratic(alpha_i.data(),
                                                        alpha_j.data(),
                                                        quad_part);
                                    for (Index_t elt = 0; elt < n_hp; ++elt) {
                                        const Eigen::Index p =
                                            parameter_of(elt);
                                        if (p >= 0)
                                            quad[static_cast<std::size_t>(elt)]
                                                .addProduct(weight,
                                                            quad_part(p));
                                    }
                                }
                                if (obs_i == obs_j && diagonal_nugget > 0.0) {
                                    evaluator.diagonals(diag);
                                    for (Index_t elt = 0; elt < n_hp; ++elt) {
                                        const Eigen::Index p =
                                            parameter_of(elt);
                                        if (p < 0) continue;
                                        for (Index_t c = 0; c < tile; ++c) {
                                            const Index_t row =
                                                c * num_rep + obs_i;
                                            const double value =
                                                diagonal_nugget * diag(p, c);
#ifndef GPR_LINALG_CHOLMOD
                                            if (!solve_trace_per_hp)
                                                trace[static_cast<std::size_t>(
                                                          elt)]
                                                    .addProduct(
                                                        trace_inv(row, row),
                                                        value);
#endif
                                            if (accumulate_quad_blocks ||
                                                !alpha_k_quadratic.empty())
                                                quad[static_cast<std::size_t>(
                                                         elt)]
                                                    .addProduct(b(row) * value,
                                                                b(row));
                                        }
                                    }
                                }
                            }
                        }
                        if (solve_trace_per_hp) {
                            ScopedPhaseTimer inverse_timer(
                                PhaseTimers::gradient_inverse_seconds);
                            for (Index_t elt = 0; elt < n_hp; ++elt)
                                Cdl[elt] += traceInverseProduct(
                                    *trace_factor, solved_dk[elt],
                                    &active_deflation);
                        }
#ifndef GPR_LINALG_CHOLMOD
                        else {
                            for (Index_t elt = 0; elt < n_hp; ++elt)
                                Cdl[elt] += trace[static_cast<std::size_t>(elt)]
                                                .value();
                        }
#endif
                        for (Index_t elt = 0; elt < n_hp; ++elt)
                            Bdl[elt] +=
                                quad[static_cast<std::size_t>(elt)].value();
                        dense_pair_local_done = true;
                    }
                }
            }
#ifndef GPR_LINALG_CHOLMOD
            const bool fallback_use_local_inv =
                solve_trace && !dense_pair_local_done && n_hp > 2;
            const bool fallback_solve_trace =
                solve_trace && !fallback_use_local_inv;
            EigenMatrix fallback_local_invC;
            if (fallback_use_local_inv)
                fallback_local_invC = build_local_trace_inverse();
            const EigenMatrix& fallback_invC =
                fallback_use_local_inv ? fallback_local_invC : invC;
#else
            const bool fallback_solve_trace = solve_trace;
            const EigenMatrix& fallback_invC = invC;
#endif
            if (fallback_solve_trace && !dense_pair_local_done) {
                dk_trace.resize(static_cast<std::size_t>(n_hp));
                for (auto& matrix: dk_trace)
                    matrix = EigenMatrix::Zero(Ddim_rows, Ddim_rows);
            }
            if (!dense_pair_local_done)
                // Diagonal n=0 contribution: single-shot, no useful
                // parallelism.
                for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                    accumulateBlockContribution(
                        ind_Ddim, ind_Ddim, 0, 0, DKffa[elt], fallback_invC, b,
                        Cdl[elt], Bdl[elt],
                        /*transpose_field=*/false, accumulate_quad_blocks,
                        diagonal_nugget,
                        fallback_solve_trace ? &dk_trace[elt] : nullptr);
                }

            // OpenMP carve-out for the serial_per_rank=true gradient path.
            // Each observation writes its own column of Cdl_slots and
            // Bdl_slots. The columns fold in observation order through
            // ExactSum, so the gradient does not follow the thread count.
            // The if-clause collapses the parallel region to one thread when
            // serial_per_rank is false, which keeps the macro correct in the
            // distributed builds.
            if (!dense_pair_local_done && uDdim.size() > 0 && n_hp > 0) {
                EigenMatrix Cdl_slots = EigenMatrix::Zero(n_hp, uDdim.size());
                EigenMatrix Bdl_slots = EigenMatrix::Zero(n_hp, uDdim.size());
#if defined(GPR_OPENMP_LOCAL_ORACLE) && defined(_OPENMP)
#pragma omp parallel if (serial_per_rank)                                 \
    firstprivate(x_loc_1, x_loc_2, dims1, dims2)                          \
    shared(Cdl_slots, Bdl_slots, cov_func, fallback_invC, b, x, ind_Ddim, \
               uDdim, x_loc_0, DKffa, n_hp)
#endif
                {
                    std::vector<double> Cdl_col(static_cast<size_t>(n_hp), 0.0);
                    std::vector<double> Bdl_col(static_cast<size_t>(n_hp), 0.0);
                    std::vector<FieldMatrixd> Kdf;
                    std::vector<FieldMatrixd> Kdf2;
                    std::vector<FieldMatrixd> D;

#if defined(GPR_OPENMP_LOCAL_ORACLE) && defined(_OPENMP)
#pragma omp for schedule(static)
#endif
                    for (Index_t n = 0; n < uDdim.size(); ++n) {
                        std::fill(Cdl_col.begin(), Cdl_col.end(), 0.0);
                        std::fill(Bdl_col.begin(), Bdl_col.end(), 0.0);
                        dims1(0, 0) = uDdim[n];
                        extractCoordinatesByIndex(x, ind_Ddim, uDdim[n],
                                                  x_loc_1);

                        bool kdf_geom = false, d_geom = false;
                        if constexpr (std::is_same_v<std::decay_t<CovFunc>,
                                                     SexpatCF>) {
                            if (grad_geom_active) {
                                SexpatCF::CrossBlockGeometry kdf_block_scratch;
                                const auto* kdf_block =
                                    resolve_gradient_geometry(
                                        static_cast<Index_t>(uDdim[n]), 0,
                                        kdf_block_scratch);
                                if (kdf_block != nullptr) {
                                    kdf_geom =
                                        cov_func
                                            .calculateGradOfCovMatrixWithDerivativesFromGeometry(
                                                *kdf_block,
                                                grad_geom_shared_kernel,
                                                grad_geom_handle
                                                    ->shared_distance_neg_per_pt,
                                                grad_geom_theta, Kdf,
                                                parameter_indices);
                                }
                                SexpatCF::CrossBlockGeometry d_block_scratch;
                                const auto* d_block = resolve_gradient_geometry(
                                    static_cast<Index_t>(uDdim[n]),
                                    static_cast<Index_t>(uDdim[n]),
                                    d_block_scratch);
                                if (d_block != nullptr) {
                                    d_geom =
                                        cov_func
                                            .calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                                                *d_block,
                                                grad_geom_shared_kernel,
                                                grad_geom_handle
                                                    ->shared_distance_neg_per_pt,
                                                grad_geom_theta, D,
                                                parameter_indices);
                                }
                            }
                        }
                        if (!kdf_geom) {
                            Kdf.clear();
                            record_live_gradient_geometry();
                            cov_func.calculateGradOfCovMatrixWithDerivatives(
                                x_loc_1, x_loc_0, dims1, Kdf);
                            select_live_gradient_blocks(Kdf);
                        }
                        if (!d_geom) {
                            D.clear();
                            record_live_gradient_geometry();
                            cov_func.calculateGradOfCovMatrixWithDerivatives2(
                                x_loc_1, x_loc_1, dims1, dims1, D);
                            select_live_gradient_blocks(D);
                        }

                        for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                            accumulateBlockContribution(
                                ind_Ddim, ind_Ddim, uDdim[n], 0, Kdf[elt],
                                fallback_invC, b, Cdl_col[elt], Bdl_col[elt],
                                /*transpose_field=*/false,
                                accumulate_quad_blocks, diagonal_nugget,
                                fallback_solve_trace ? &dk_trace[elt]
                                                     : nullptr);
                            accumulateBlockContribution(
                                ind_Ddim, ind_Ddim, 0, uDdim[n], Kdf[elt],
                                fallback_invC, b, Cdl_col[elt], Bdl_col[elt],
                                /*transpose_field=*/true,
                                accumulate_quad_blocks, diagonal_nugget,
                                fallback_solve_trace ? &dk_trace[elt]
                                                     : nullptr);
                            accumulateBlockContribution(
                                ind_Ddim, ind_Ddim, uDdim[n], uDdim[n], D[elt],
                                fallback_invC, b, Cdl_col[elt], Bdl_col[elt],
                                /*transpose_field=*/false,
                                accumulate_quad_blocks, diagonal_nugget,
                                fallback_solve_trace ? &dk_trace[elt]
                                                     : nullptr);
                        }

                        for (Index_t m = n + 1; m < uDdim.size(); ++m) {
                            dims2(0, 0) = uDdim[m];
                            extractCoordinatesByIndex(x, ind_Ddim, uDdim[m],
                                                      x_loc_2);
                            bool kdf2_geom = false;
                            if constexpr (std::is_same_v<std::decay_t<CovFunc>,
                                                         SexpatCF>) {
                                if (grad_geom_active) {
                                    SexpatCF::CrossBlockGeometry
                                        kdf2_block_scratch;
                                    const auto* kdf2_block =
                                        resolve_gradient_geometry(
                                            static_cast<Index_t>(uDdim[n]),
                                            static_cast<Index_t>(uDdim[m]),
                                            kdf2_block_scratch);
                                    if (kdf2_block != nullptr) {
                                        kdf2_geom =
                                            cov_func.calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                                                *kdf2_block,
                                                grad_geom_shared_kernel,
                                                grad_geom_handle
                                                    ->shared_distance_neg_per_pt,
                                                grad_geom_theta, Kdf2,
                                                parameter_indices);
                                    }
                                }
                            }
                            if (!kdf2_geom) {
                                Kdf2.clear();
                                record_live_gradient_geometry();
                                cov_func
                                    .calculateGradOfCovMatrixWithDerivatives2(
                                        x_loc_1, x_loc_2, dims1, dims2, Kdf2);
                                select_live_gradient_blocks(Kdf2);
                            }

                            for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                                accumulateBlockContribution(
                                    ind_Ddim, ind_Ddim, uDdim[n], uDdim[m],
                                    Kdf2[elt], fallback_invC, b, Cdl_col[elt],
                                    Bdl_col[elt], /*transpose_field=*/false,
                                    accumulate_quad_blocks, diagonal_nugget,
                                    fallback_solve_trace ? &dk_trace[elt]
                                                         : nullptr);
                                accumulateBlockContribution(
                                    ind_Ddim, ind_Ddim, uDdim[m], uDdim[n],
                                    Kdf2[elt], fallback_invC, b, Cdl_col[elt],
                                    Bdl_col[elt], /*transpose_field=*/true,
                                    accumulate_quad_blocks, diagonal_nugget,
                                    fallback_solve_trace ? &dk_trace[elt]
                                                         : nullptr);
                            }
                        }

                        for (Index_t elt = 0; elt < n_hp; ++elt) {
                            Cdl_slots(elt, n) = Cdl_col[elt];
                            Bdl_slots(elt, n) = Bdl_col[elt];
                        }
                    }
                }
                for (Index_t elt = 0; elt < n_hp; ++elt) {
                    linalg::ExactAccumulator<1> c_sum, b_sum;
                    c_sum.add(Cdl[elt]);
                    b_sum.add(Bdl[elt]);
                    for (Index_t n = 0; n < uDdim.size(); ++n) {
                        c_sum.add(Cdl_slots(elt, n));
                        b_sum.add(Bdl_slots(elt, n));
                    }
                    Cdl[elt] = c_sum.value();
                    Bdl[elt] = b_sum.value();
                }
            }
            if (fallback_solve_trace && !dense_pair_local_done) {
                ScopedPhaseTimer inverse_timer(
                    PhaseTimers::gradient_inverse_seconds);
                for (Index_t elt = 0; elt < n_hp; ++elt)
                    Cdl[elt] += traceInverseProduct(
                        *trace_factor, dk_trace[elt], &active_deflation);
            }
        }

        // Evaluate the gradient with respect to covariance function parameters.
        {
#ifdef GPR_LINALG_SCALAPACK
            if (use_cached_inverse_trace && n_hp > 0) {
                // Exact accumulators merge by integer addition, so the
                // reduced trace is the correctly rounded exact sum for any
                // partition of the entries over ranks.
                if (_mpi_np > 1)
                    linalg::exact_sum_bcast(cached_inverse_trace.data(),
                                            static_cast<int>(n_hp),
                                            mpiContext());
                for (Index_t elt = 0; elt < n_hp; ++elt)
                    Cdl[elt] = cached_inverse_trace[elt].value();
                if (std::getenv("GPR_GRADIENT_PRINT") != nullptr) {
                    std::fprintf(stderr, "[gradient-final] n=%ld",
                                 static_cast<long>(Ddim_rows));
                    const Eigen::VectorXd theta_now =
                        cov_func.combineParameters();
                    for (Eigen::Index k = 0; k < theta_now.size(); ++k)
                        std::fprintf(stderr, " w[%ld]=%.17g",
                                     static_cast<long>(k), theta_now(k));
                    for (Index_t elt = 0; elt < n_hp; ++elt)
                        std::fprintf(stderr, " C[%ld]=%.17g B[%ld]=%.17g",
                                     static_cast<long>(elt), Cdl[elt],
                                     static_cast<long>(elt), Bdl[elt]);
                    std::fprintf(stderr, "\n");
                }
            }
            // The owned trace, quadratic and nugget terms are exact
            // accumulators in every distributed mode; their merge across
            // ranks is an integer sum, so the gradient is the correctly
            // rounded value for any partition of the entries.
            if (!serial_per_rank && n_hp > 0) {
                if (_mpi_np > 1) {
                    backend().exact_sum_bcast(
                        owned_terms.data(),
                        parameter_count * (use_cached_inverse_trace ? 2 : 3));
                }
                for (Index_t elt = 0; elt < n_hp; ++elt) {
                    if (!use_cached_inverse_trace)
                        Cdl[elt] += Cdist[elt].value();
                    Bdl[elt] += Bdist[elt].value() + Bex[elt].value();
                }
            } else if (n_hp > 0) {
                for (Index_t elt = 0; elt < n_hp; ++elt)
                    Bdl[elt] += Bex[elt].value();
            }
#endif

            // Serial Hutchinson walks store sum_j w_j^T dK z_j in Cdl and
            // divide by the probe count. A ScaLAPACK distributed trace is
            // already tr(K^{-1} dK) (serial_per_rank is false there) and
            // must stay unscaled. The quadratic term is exact either way.
            const double hutch_inv_m =
#ifdef GPR_LINALG_SCALAPACK
                (serial_per_rank && hutch_trace_W_ != nullptr &&
                 hutch_trace_W_->cols() > 0)
#else
                (hutch_trace_W_ != nullptr && hutch_trace_W_->cols() > 0)
#endif
                    ? 1.0 / static_cast<double>(hutch_trace_W_->cols())
                    : 1.0;
            for (Index_t elt = 0; elt < n_hp; ++elt) {
                const double quad_term =
                    alpha_k_quadratic.empty()
                        ? Bdl[elt]
                        : alpha_k_quadratic[static_cast<size_t>(elt)] +
                              Bdl[elt];
                *(gdata.data() + elt) =
                    0.5 * (Cdl[elt] * hutch_inv_m - quad_term);
            }
        }
        if (parameter_indices != nullptr) {
            FieldMatrixd full_gradient =
                FieldMatrixd::Zero(1, gprior_cf.size());
            for (std::size_t i = 0; i < parameter_indices->size(); ++i)
                full_gradient.data()[(*parameter_indices)[i]] = gdata.data()[i];
            gdata = std::move(full_gradient);
        }
        gpr::field::appendRows(gprior, gprior_cf);
    }
}

inline void GaussianProcessRegression::assembleDirectionalCovarianceDerivatives(
    const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
    const Eigen::VectorXd& uDdim, const Eigen::VectorXd& direction,
    EigenMatrix& first, EigenMatrix& second, bool serial_per_rank) const
{
#ifndef GPR_LINALG_SCALAPACK
    (void)serial_per_rank;
#endif
    FieldMatrixd x_loc_0;
    FieldMatrixIdx dims1, dims2;
    FieldMatrixd block_first, block_second;
    const Index_t number_of_rep_indices =
        getNumberOfRepetitiveIndices(ind_Ddim);

    x_loc_0.resize(number_of_rep_indices, static_cast<Index_t>(x.cols()) + 1);
    x_loc_0.setZero();
    dims1.resize(1, 1);
    dims2.resize(1, 1);

    std::vector<FieldMatrixd> x_loc_by_udim(
        static_cast<std::size_t>(uDdim.size()));
    for (Index_t n = 0; n < uDdim.size(); ++n) {
        auto& x_loc = x_loc_by_udim[static_cast<std::size_t>(n)];
        x_loc.resize(number_of_rep_indices, static_cast<Index_t>(x.cols()) + 1);
        x_loc.setZero();
        extractCoordinatesByIndex(x, ind_Ddim, uDdim[n], x_loc);
    }

    first.resize(x.rows(), x.rows());
    first.setZero();
    second.resize(x.rows(), x.rows());
    second.setZero();

#ifdef GPR_LINALG_SCALAPACK
    int _mpi_rank = 0, _mpi_np = 1;
    if (!serial_per_rank) {
        auto& _mpi_st = backend().distributed();
        _mpi_rank = _mpi_st.myrank();
        _mpi_np = _mpi_st.nprocs();
    }
#else
    const int _mpi_rank = 0, _mpi_np = 1;
#endif
    int _mpi_blk = 0;

    extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);
    if (ownsBlock(_mpi_blk++, _mpi_rank, _mpi_np, serial_per_rank)) {
        sexpat_cov_func->calculateDirectionalCovarianceMatrix(
            x_loc_0, x_loc_0, direction, block_first, block_second);
        if (block_first.size() != 0) {
            assignBlockToMatrix(ind_Ddim, ind_Ddim, 0, 0, block_first, first);
            assignBlockToMatrix(ind_Ddim, ind_Ddim, 0, 0, block_second, second);
        }
    }

    for (Index_t n = 0; n < uDdim.size(); ++n) {
        dims1(0, 0) = uDdim[n];
        auto& x_loc_1 = x_loc_by_udim[static_cast<std::size_t>(n)];

        if (ownsBlock(_mpi_blk++, _mpi_rank, _mpi_np, serial_per_rank)) {
            sexpat_cov_func
                ->calculateDirectionalCovarianceMatrixWithDerivatives(
                    x_loc_1, x_loc_0, dims1, direction, block_first,
                    block_second);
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
            if (ownsBlock(_mpi_blk++, _mpi_rank, _mpi_np, serial_per_rank)) {
                dims2(0, 0) = uDdim[m];
                auto& x_loc_2 = x_loc_by_udim[static_cast<std::size_t>(m)];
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
        // Each derivative block and its transpose have one owner.
        const auto group = backend().mpi();
        linalg::replicate_owned_values(first.data(), first.size(), group);
        linalg::replicate_owned_values(second.data(), second.size(), group);
    }
#endif

    applyKernelNugget(first, x.rows());
    applyKernelNugget(second, x.rows());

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

inline bool
GaussianProcessRegression::assembleDirectionalCovarianceDerivativesFromGeometry(
    const TrainingKernelGeometry& geom, const EigenMatrix& x,
    const Eigen::VectorXd& ind_Ddim, const Eigen::VectorXd& uDdim,
    const Eigen::VectorXd& direction, EigenMatrix& first, EigenMatrix& second,
    bool serial_per_rank) const
{
#ifndef GPR_LINALG_SCALAPACK
    (void)serial_per_rank;
#endif
    first.resize(0, 0);
    second.resize(0, 0);
#ifdef GPR_LINALG_SCALAPACK
    int mpi_rank = 0, mpi_np = 1;
    if (!serial_per_rank) {
        auto& mpi_st = backend().distributed();
        mpi_st.initialize();
        mpi_rank = mpi_st.myrank();
        mpi_np = mpi_st.nprocs();
    }
#else
    const int mpi_rank = 0, mpi_np = 1;
#endif

    [[maybe_unused]] bool pair_tiles_used = false;
    const bool local_ok = [&]() {
        if (!geom.valid || sexpat_cov_func == nullptr) return false;
        if (geom.n != x.rows() || ind_Ddim.size() != x.rows()) return false;
        if (uDdim.size() != geom.uDdim.size()) return false;
        for (Eigen::Index i = 0; i < uDdim.size(); ++i) {
            if (static_cast<Index_t>(uDdim(i)) !=
                static_cast<Index_t>(geom.uDdim(i))) {
                return false;
            }
        }

        const auto local = tryPairLocalDirectionalCovariance(
            geom, ind_Ddim, direction, first, second, mpi_rank, mpi_np);
        if (local.has_value()) {
            pair_tiles_used = true;
            return *local;
        }

        const Eigen::VectorXd theta = sexpat_cov_func->combineParameters();
        FieldMatrixd shared_kernel;
        if (!sexpat_cov_func->buildSharedKernel(geom.shared_distance_neg_per_pt,
                                                theta, shared_kernel)) {
            return false;
        }

        first.resize(x.rows(), x.rows());
        first.setZero();
        second.resize(x.rows(), x.rows());
        second.setZero();

        std::vector<std::size_t> owned;
        owned.reserve(geom.blocks.size());
        for (std::size_t index = 0; index < geom.blocks.size(); ++index) {
            if (ownsBlock(static_cast<long>(index), mpi_rank, mpi_np,
                          serial_per_rank))
                owned.push_back(index);
        }
        std::vector<uint8_t> block_ok(owned.size(), 1);
        std::atomic<std::size_t> resolved{0};
        const std::size_t workers = std::max<std::size_t>(
            1, std::min(owned.size(), static_cast<std::size_t>(
                                          backend().local().concurrency())));
        if (!owned.empty()) {
            backend().local().forEach(workers, [&](std::size_t worker) {
                FieldMatrixd block_first, block_second, block_kernel;
                SexpatCF::CrossBlockGeometry streamed_scratch;
                for (std::size_t task = worker; task < owned.size();
                     task += workers) {
                    const auto& block = geom.blocks[owned[task]];
                    const SexpatCF::CrossBlockGeometry* block_geometry =
                        resolveTrainingBlockGeometry(*sexpat_cov_func, geom,
                                                     block, streamed_scratch);
                    if (block_geometry == nullptr) {
                        block_ok[task] = 0;
                        return;
                    }
                    resolved.fetch_add(1, std::memory_order_relaxed);
                    const FieldMatrixd* kernel = &shared_kernel;
                    const std::vector<FieldMatrixd>* distances =
                        &geom.shared_distance_neg_per_pt;
                    if (!geom.shared_coordinates &&
                        block.derivative_options != 0) {
                        distances = &block_geometry->distance;
                        if (!sexpat_cov_func->buildSharedKernel(
                                *distances, theta, block_kernel)) {
                            block_ok[task] = 0;
                            return;
                        }
                        kernel = &block_kernel;
                    }

                    bool ok = false;
                    if (block.derivative_options == 0) {
                        ok =
                            sexpat_cov_func
                                ->calculateDirectionalCovarianceMatrixFromGeometry(
                                    *kernel, *distances, theta, direction,
                                    block_first, block_second);
                    } else if (block.derivative_options ==
                               OptionsForGradCalculation::D1) {
                        ok =
                            sexpat_cov_func
                                ->calculateDirectionalCovarianceMatrixWithDerivativesFromGeometry(
                                    *block_geometry, *kernel, *distances, theta,
                                    direction, block_first, block_second);
                    } else {
                        ok =
                            sexpat_cov_func
                                ->calculateDirectionalCovarianceMatrixWithDerivatives2FromGeometry(
                                    *block_geometry, *kernel, *distances, theta,
                                    direction, block_first, block_second);
                    }
                    if (!ok || block_first.size() == 0 ||
                        block_second.size() == 0) {
                        block_ok[task] = 0;
                        return;
                    }

                    if (block.block_n == 0 && block.block_m == 0 &&
                        block.derivative_options == 0) {
                        if (block_first.rows() > first.rows() ||
                            block_first.cols() > first.cols() ||
                            block_second.rows() > second.rows() ||
                            block_second.cols() > second.cols()) {
                            block_ok[task] = 0;
                            return;
                        }
                        first.block(0, 0, block_first.rows(),
                                    block_first.cols()) = block_first;
                        second.block(0, 0, block_second.rows(),
                                     block_second.cols()) = block_second;
                    } else if (block.block_n != 0 && block.block_m == 0) {
                        assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_n,
                                            0, block_first, first);
                        assignBlockToMatrix(ind_Ddim, ind_Ddim, 0,
                                            block.block_n, block_first, first,
                                            /*transpose_field=*/true);
                        assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_n,
                                            0, block_second, second);
                        assignBlockToMatrix(ind_Ddim, ind_Ddim, 0,
                                            block.block_n, block_second, second,
                                            /*transpose_field=*/true);
                    } else if (block.block_n == block.block_m) {
                        assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_n,
                                            block.block_n, block_first, first);
                        assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_n,
                                            block.block_n, block_second,
                                            second);
                    } else {
                        assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_n,
                                            block.block_m, block_first, first);
                        assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_m,
                                            block.block_n, block_first, first,
                                            /*transpose_field=*/true);
                        assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_n,
                                            block.block_m, block_second,
                                            second);
                        assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_m,
                                            block.block_n, block_second, second,
                                            /*transpose_field=*/true);
                    }
                }
            });
        }
        geom.directional_geometry_blocks_for_testing += resolved.load();
        if (std::find(block_ok.begin(), block_ok.end(), 0) != block_ok.end())
            return false;

        return true;
    }();
    bool failed = !local_ok;
#ifdef GPR_LINALG_SCALAPACK
    if (!serial_per_rank && mpi_np > 1) {
        int state[3] = {failed, pair_tiles_used, !pair_tiles_used};
        MPI_Allreduce(MPI_IN_PLACE, state, 3, MPI_INT, MPI_MAX,
                      backend().distributed().world_comm());
        failed = state[0] || (state[1] && state[2]);
    }
#endif
    // All ranks agree on rejection before entering covariance collectives.
    if (failed) {
        first.resize(0, 0);
        second.resize(0, 0);
        return false;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (!serial_per_rank && mpi_np > 1) {
        // Each derivative block and its transpose have one owner.
        const auto group = backend().mpi();
        linalg::replicate_owned_values(first.data(), first.size(), group);
        linalg::replicate_owned_values(second.data(), second.size(), group);
    }
#endif

    applyKernelNugget(first, x.rows());
    applyKernelNugget(second, x.rows());

    const Eigen::Index n_cov_params = covarianceParameterCount();
    if (direction.size() > n_cov_params) {
        const double noise = likelihoodNoiseVariance();
        if (noise > 0.0) {
            const double noise_dir = direction(direction.size() - 1);
            first.diagonal().array() += noise * noise_dir;
            second.diagonal().array() += noise * noise_dir * noise_dir;
        }
    }
    return true;
}

inline void GaussianProcessRegression::setJitterSigma2(double value)
{
    requireFiniteJitter(value);
    jitter_sigma2 = value;
    ++laplace_model_revision_;
}

inline void GaussianProcessRegression::setParameters(const GPRSetup& parameters)
{
    requireFiniteJitter(parameters.jitter_sigma2);
    sigma2 = parameters.sigma2;
    theta_includes_likelihood_noise_ = false;
    jitter_sigma2 = parameters.jitter_sigma2;
    optimization_alg = parameters.optimization_alg;
    use_ls_prior_ = parameters.ls_prior;
    detail::validateRigidNullDeflationConfiguration(
        use_rigid_null_deflation_, parameters.principled_nugget);
    principled_nugget_ = parameters.principled_nugget;
    kappa_max_ = parameters.kappa_max;
    scg_opt_settings.map_prior_weight_mode = parameters.map_prior_weight_mode;
    scg_opt_settings.map_use_configured_magn_prior =
        parameters.map_use_configured_priors;
    scg_opt_settings.map_use_configured_lengthscale_prior =
        parameters.map_use_configured_priors;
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

inline const SexpatCF& GaussianProcessRegression::getSexpAtCovarianceFunction()
    const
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
