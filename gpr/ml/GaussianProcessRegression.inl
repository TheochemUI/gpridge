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
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#include "gpr/linalg/ScalapackState.h"
#endif

namespace gpr {

inline Index_t GaussianProcessRegression::getNumberOfRepetitiveIndices(
    const Eigen::VectorXd& ind_Ddim)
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
    bool do_reduce)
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
#define GPR_OWN_BLOCK() (_mpi_blk++ % _mpi_np == _mpi_rank)
#else
#define GPR_OWN_BLOCK() true
#endif

        extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);

        if (GPR_OWN_BLOCK()) {
            cov_func.calculateCovarianceMatrix(x_loc_0, x_loc_0, tmp_cov);
            Ktemp.block(0, 0, tmp_cov.rows(), tmp_cov.cols()) = tmp_cov;
        }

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
        if (do_reduce && _mpi_np > 1)
            MPI_Allreduce(MPI_IN_PLACE, Ktemp.data(),
                          static_cast<int>(Ktemp.size()), MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD);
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
    CovFunc& cov_func, EigenMatrix& Ktemp, bool do_reduce)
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
                      MPI_COMM_WORLD);
#endif
#undef GPR_OWN_BLOCK
}

template <typename CovFunc>
void GaussianProcessRegression::accumulateCrossCovarianceMatVecLocal(
    const EigenMatrix& x1, const EigenMatrix& x2,
    const Eigen::VectorXd& ind_Ddim, const Eigen::VectorXd& uDdim,
    const Eigen::VectorXd& ind_Ddim2, const Eigen::VectorXd& uDdim2,
    CovFunc& cov_func, const Eigen::VectorXd& weights,
    Eigen::VectorXd& output)
{
    FieldMatrixd x1_loc_0, x2_loc_0, x1_loc_1, x2_loc_1;
    FieldMatrixd C_temp;
    FieldMatrixIdx dims1, dims2;
    std::vector<FieldMatrixd> Kdf(1), Kdf2(1);

    const Index_t num_rep1 = getNumberOfRepetitiveIndices(ind_Ddim);
    const Index_t num_rep2 = getNumberOfRepetitiveIndices(ind_Ddim2);

    auto accumulate_block = [&](const Index_t row_val, const Index_t col_val,
                                const FieldMatrixd& field,
                                const bool transpose_field = false) {
        const Index_t row_start = row_val * num_rep1;
        const Index_t col_start = col_val * num_rep2;
        const Eigen::Map<const Eigen::VectorXd> weight_block(
            weights.data() + row_start, num_rep1);

        const auto matrix_block = !transpose_field ? field : field.transpose();
        output.segment(col_start, num_rep2).noalias() +=
            matrix_block.transpose() * weight_block;
    };

    output.resize(x2.rows());
    output.setZero();
    dims1.resize(1, 1);
    dims2.resize(1, 1);

    Eigen::Map<const Eigen::ArrayXd> ind_Ddim_copy(ind_Ddim.data(),
                                                   ind_Ddim.size());
    Eigen::Map<const Eigen::ArrayXd> ind_Ddim2_copy(ind_Ddim2.data(),
                                                    ind_Ddim2.size());

#ifdef GPR_LINALG_SCALAPACK
    auto& _mpi_st = linalg::ScalapackState::instance();
    _mpi_st.initialize();
    int _mpi_rank = _mpi_st.myrank(), _mpi_np = _mpi_st.nprocs();
    int _mpi_blk = 0;
#define GPR_OWN_BLOCK() (_mpi_blk++ % _mpi_np == _mpi_rank)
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

    if ((ind_Ddim_copy == 0).count() > 0 && (ind_Ddim2_copy == 0).count() > 0) {
        if (GPR_OWN_BLOCK()) {
            cov_func.calculateCovarianceMatrix(x1_loc_0, x2_loc_0, C_temp);
            accumulate_block(0, 0, C_temp);
        }
    }

    if ((ind_Ddim_copy == 0).count() > 0) {
        for (Index_t i = 0; i < uDdim2.size(); ++i) {
            if (GPR_OWN_BLOCK()) {
                dims2(0, 0) = uDdim2[i];
                x2_loc_1.resize((Index_t)(ind_Ddim2_copy == uDdim2[i]).count(),
                                (Index_t)x2.cols() + 1);
                x2_loc_1.setZero();
                extractCoordinatesByIndex(x2, ind_Ddim2, uDdim2[i], x2_loc_1);
                cov_func.ginput4(x2_loc_1, x1_loc_0, dims2, Kdf);
                accumulate_block(0, uDdim2[i], Kdf[0], true);
            }
        }
    }

    if ((ind_Ddim2_copy == 0).count() > 0) {
        for (Index_t i = 0; i < uDdim.size(); ++i) {
            if (GPR_OWN_BLOCK()) {
                dims1(0, 0) = uDdim[i];
                x1_loc_1.resize((Index_t)(ind_Ddim_copy == uDdim[i]).count(),
                                (Index_t)x1.cols() + 1);
                x1_loc_1.setZero();
                extractCoordinatesByIndex(x1, ind_Ddim, uDdim[i], x1_loc_1);
                cov_func.ginput4(x1_loc_1, x2_loc_0, dims1, Kdf);
                accumulate_block(uDdim[i], 0, Kdf[0]);
            }
        }
    }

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
                accumulate_block(uDdim[i], uDdim2[j], Kdf2[0]);
            }
        }
    }

#undef GPR_OWN_BLOCK
}

template <typename CovFunc>
void GaussianProcessRegression::calculateGradientWithCovFunc(
    const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
    const Eigen::VectorXd& uDdim, const Eigen::VectorXd& b,
    const EigenMatrix& invC, CovFunc& cov_func, FieldMatrixd& gdata,
    FieldMatrixd& gprior)
{
#ifdef GPR_LINALG_SCALAPACK
    (void)invC;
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

#ifdef GPR_LINALG_SCALAPACK
    if (hasTrainingPermutation()) {
        auto& st = linalg::ScalapackState::instance();
        st.initialize();

        const Index_t tile_size = static_cast<Index_t>(st.block_size());
        const Index_t n_rows = static_cast<Index_t>(x.rows());
        gpr::assertMsg(tile_size > 0 && n_rows % tile_size == 0,
                       "ScaLAPACK gradient path requires aligned observation tiles");
        gpr::assertMsg(st.has_cached_inv(),
                       "ScaLAPACK gradient path requires cached inverse");
        gpr::assertMsg(static_cast<Index_t>(st.cached_inv_n()) == n_rows,
                       "Cached inverse dimension mismatch in gradient path");

        const EigenMatrix x_tiled = permuteTrainingRows(x);
        const Eigen::VectorXd ind_tiled = permuteTrainingVector(ind_Ddim);
        const Eigen::VectorXd tile_ind = ind_tiled.head(tile_size);
        Eigen::VectorXd tile_uDdim;
        extractUniqueIndices(tile_ind, tile_uDdim);

        auto assemble_gradient_tile =
            [&](const EigenMatrix& x1_tile, const EigenMatrix& x2_tile,
                std::vector<FieldMatrixd>& tile_grads) {
                tile_grads.clear();

                FieldMatrixd x1_loc_0, x2_loc_0, x1_loc_1, x2_loc_1;
                FieldMatrixIdx tile_dims1, tile_dims2;
                std::vector<FieldMatrixd> dK00, dKdf, dKdf2, dD;

                const Index_t tile_rep =
                    getNumberOfRepetitiveIndices(tile_ind);
                x1_loc_0.resize(tile_rep, static_cast<Index_t>(x1_tile.cols()) + 1);
                x1_loc_0.setZero();
                x2_loc_0.resize(tile_rep, static_cast<Index_t>(x2_tile.cols()) + 1);
                x2_loc_0.setZero();
                extractCoordinatesByIndex(x1_tile, tile_ind, 0, x1_loc_0);
                extractCoordinatesByIndex(x2_tile, tile_ind, 0, x2_loc_0);

                cov_func.calculateGradOfCovMatrix(x1_loc_0, x2_loc_0, dK00);
                if (dK00.empty()) return;

                tile_grads.resize(dK00.size());
                for (auto& grad_tile : tile_grads) {
                    grad_tile.resize(tile_size, tile_size);
                    grad_tile.setZero();
                }

                for (Index_t elt = 0; elt < static_cast<Index_t>(dK00.size()); ++elt)
                    assignBlockToMatrix(tile_ind, tile_ind, 0, 0, dK00[elt],
                                        tile_grads[elt]);

                tile_dims1.resize(1, 1);
                tile_dims2.resize(1, 1);
                x1_loc_1.resize(tile_rep, static_cast<Index_t>(x1_tile.cols()) + 1);
                x1_loc_1.setZero();
                x2_loc_1.resize(tile_rep, static_cast<Index_t>(x2_tile.cols()) + 1);
                x2_loc_1.setZero();

                if ((tile_ind.array() == 0).count() > 0) {
                    for (Index_t i = 0; i < tile_uDdim.size(); ++i) {
                        tile_dims2(0, 0) = tile_uDdim(i);
                        x2_loc_1.setZero();
                        extractCoordinatesByIndex(x2_tile, tile_ind,
                                                  tile_uDdim(i), x2_loc_1);
                        cov_func.calculateGradOfCovMatrixWithDerivatives(
                            x2_loc_1, x1_loc_0, tile_dims2, dKdf);
                        for (Index_t elt = 0;
                             elt < static_cast<Index_t>(dKdf.size()); ++elt)
                            assignBlockToMatrix(tile_ind, tile_ind, 0,
                                                tile_uDdim(i), dKdf[elt],
                                                tile_grads[elt], true);
                    }
                }

                if ((tile_ind.array() == 0).count() > 0) {
                    for (Index_t i = 0; i < tile_uDdim.size(); ++i) {
                        tile_dims1(0, 0) = tile_uDdim(i);
                        x1_loc_1.setZero();
                        extractCoordinatesByIndex(x1_tile, tile_ind,
                                                  tile_uDdim(i), x1_loc_1);
                        cov_func.calculateGradOfCovMatrixWithDerivatives(
                            x1_loc_1, x2_loc_0, tile_dims1, dKdf);
                        for (Index_t elt = 0;
                             elt < static_cast<Index_t>(dKdf.size()); ++elt)
                            assignBlockToMatrix(tile_ind, tile_ind,
                                                tile_uDdim(i), 0, dKdf[elt],
                                                tile_grads[elt]);
                    }
                }

                for (Index_t i = 0; i < tile_uDdim.size(); ++i) {
                    tile_dims1(0, 0) = tile_uDdim(i);
                    x1_loc_1.setZero();
                    extractCoordinatesByIndex(x1_tile, tile_ind,
                                              tile_uDdim(i), x1_loc_1);
                    for (Index_t j = 0; j < tile_uDdim.size(); ++j) {
                        tile_dims2(0, 0) = tile_uDdim(j);
                        x2_loc_1.setZero();
                        extractCoordinatesByIndex(x2_tile, tile_ind,
                                                  tile_uDdim(j), x2_loc_1);
                        if (tile_uDdim(i) == tile_uDdim(j)) {
                            cov_func.calculateGradOfCovMatrixWithDerivatives2(
                                x1_loc_1, x2_loc_1, tile_dims1, tile_dims1, dD);
                            for (Index_t elt = 0;
                                 elt < static_cast<Index_t>(dD.size()); ++elt)
                                assignBlockToMatrix(tile_ind, tile_ind,
                                                    tile_uDdim(i), tile_uDdim(j),
                                                    dD[elt], tile_grads[elt]);
                        } else {
                            cov_func.calculateGradOfCovMatrixWithDerivatives2(
                                x1_loc_1, x2_loc_1, tile_dims1, tile_dims2, dKdf2);
                            for (Index_t elt = 0;
                                 elt < static_cast<Index_t>(dKdf2.size()); ++elt)
                                assignBlockToMatrix(tile_ind, tile_ind,
                                                    tile_uDdim(i), tile_uDdim(j),
                                                    dKdf2[elt], tile_grads[elt]);
                        }
                    }
                }
            };

        std::vector<FieldMatrixd> first_tile_grads;
        assemble_gradient_tile(x_tiled.middleRows(0, tile_size),
                               x_tiled.middleRows(0, tile_size),
                               first_tile_grads);
        if (!first_tile_grads.empty()) {
            const Index_t n_hp = static_cast<Index_t>(first_tile_grads.size());
            gdata.resize(1, n_hp);
            std::vector<double> Cdl(n_hp, 0.0);
            std::vector<double> Bdl(n_hp, 0.0);
            const Index_t n_obs = n_rows / tile_size;

            auto accumulate_tile =
                [&](const Index_t obs_i, const Index_t obs_j,
                    const std::vector<FieldMatrixd>& tile_grads) {
                    const Index_t row_start = obs_i * tile_size;
                    const Index_t col_start = obs_j * tile_size;
                    const bool diagonal_tile = (obs_i == obs_j);

                    for (Index_t elt = 0; elt < n_hp; ++elt) {
                        const auto& grad_tile = tile_grads[elt];
                        for (Index_t local_i = 0; local_i < tile_size; ++local_i) {
                            const Index_t global_i = row_start + local_i;
                            const double alpha_i = b(global_i);

                            const Index_t j_limit =
                                diagonal_tile ? (local_i + 1) : tile_size;
                            for (Index_t local_j = 0; local_j < j_limit; ++local_j) {
                                const Index_t global_j = col_start + local_j;
                                const double alpha_j = b(global_j);
                                const double inv_value =
                                    st.cached_inv_local_entry(
                                        static_cast<int>(global_i),
                                        static_cast<int>(global_j));
                                const double field_value =
                                    grad_tile(local_i, local_j);

                                double weight = 2.0;
                                if (diagonal_tile && local_i == local_j)
                                    weight = 1.0;

                                Cdl[elt] += weight * inv_value * field_value;
                                Bdl[elt] +=
                                    weight * alpha_i * field_value * alpha_j;
                            }
                        }
                    }
                };

            if (st.owns_global_entry(0, 0))
                accumulate_tile(0, 0, first_tile_grads);

            for (Index_t obs_i = 0; obs_i < n_obs; ++obs_i) {
                const EigenMatrix x_i =
                    x_tiled.middleRows(obs_i * tile_size, tile_size);
                const Index_t j_stop = (obs_i == 0) ? 0 : (obs_i + 1);
                for (Index_t obs_j = 0; obs_j < j_stop; ++obs_j) {
                    if (obs_i == 0 && obs_j == 0) continue;
                    const int row_start = static_cast<int>(obs_i * tile_size);
                    const int col_start = static_cast<int>(obs_j * tile_size);
                    if (!st.owns_global_entry(row_start, col_start)) continue;

                    const EigenMatrix x_j =
                        x_tiled.middleRows(obs_j * tile_size, tile_size);
                    std::vector<FieldMatrixd> tile_grads;
                    assemble_gradient_tile(x_i, x_j, tile_grads);
                    accumulate_tile(obs_i, obs_j, tile_grads);
                }
            }

            if (st.nprocs() > 1 && n_hp > 0) {
                MPI_Allreduce(MPI_IN_PLACE, Cdl.data(),
                              static_cast<int>(n_hp), MPI_DOUBLE, MPI_SUM,
                              MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, Bdl.data(),
                              static_cast<int>(n_hp), MPI_DOUBLE, MPI_SUM,
                              MPI_COMM_WORLD);
            }

            for (Index_t elt = 0; elt < n_hp; ++elt)
                *(gdata.data() + elt) = 0.5 * (Cdl[elt] - Bdl[elt]);
        }
        gpr::field::appendRows(gprior, gprior_cf);
        return;
    }
#endif

    extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);
    cov_func.calculateGradOfCovMatrix(x_loc_0, x_loc_0, DKffa);

    if (DKffa.size() != 0) {
        gdata.resize(1, (Index_t)DKffa.size());

#ifdef GPR_LINALG_SCALAPACK
        auto& _mpi_st = linalg::ScalapackState::instance();
        _mpi_st.initialize();
        int _mpi_np = _mpi_st.nprocs();
#else
#endif

        const Index_t n_hp = static_cast<Index_t>(DKffa.size());
        std::vector<double> Cdl(n_hp, 0.0);
        std::vector<double> Bdl(n_hp, 0.0);
        const Index_t Ddim_rows = (Index_t)ind_Ddim.rows();
        const Index_t num_rep =
            Ddim_rows / (ind_Ddim(Ddim_rows - 1) + 1);

#ifndef GPR_LINALG_SCALAPACK
        auto accumulate_local_block =
            [&](const Index_t row_val, const Index_t col_val,
                const FieldMatrixd& field, const EigenMatrix& inv_block,
                double& trace_accum, double& quad_accum,
                const bool transpose_field = false) {
                const Index_t i_start = row_val * num_rep;
                const Index_t j_start = col_val * num_rep;
                const auto b_row = b.segment(i_start, num_rep);
                const auto b_col = b.segment(j_start, num_rep);

                if (!transpose_field) {
                    const auto field_block =
                        field.block(0, 0, num_rep, num_rep);
                    trace_accum +=
                        (inv_block.array() * field_block.array()).sum();
                    quad_accum += b_row.dot(field_block * b_col);
                } else {
                    const EigenMatrix field_block =
                        field.block(0, 0, num_rep, num_rep).transpose();
                    trace_accum +=
                        (inv_block.array() * field_block.array()).sum();
                    quad_accum += b_row.dot(field_block * b_col);
                }
            };
#endif

#ifdef GPR_LINALG_SCALAPACK
        gpr::assertMsg(_mpi_st.has_cached_inv(),
                       "ScaLAPACK gradient path requires cached inverse");
        gpr::assertMsg(static_cast<Index_t>(_mpi_st.cached_inv_n()) == Ddim_rows,
                       "Cached inverse dimension mismatch in gradient path");

        auto accumulate_distributed_block =
            [&](const Index_t row_val, const Index_t col_val,
                const FieldMatrixd& field, double& trace_accum,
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
                            perm_i =
                                static_cast<int>(training_permutation_.inv_perm[global_i]);
                            perm_j =
                                static_cast<int>(training_permutation_.inv_perm[global_j]);
                        }

                        if (perm_i < perm_j) std::swap(perm_i, perm_j);
                        if (!_mpi_st.owns_global_entry(perm_i, perm_j)) continue;

                        const double inv_value =
                            _mpi_st.cached_inv_local_entry(perm_i, perm_j);
                        trace_accum += inv_value * field_value;
                        quad_accum += alpha_i * field_value * b(global_j);
                    }
                }
            };

        for (Index_t elt = 0; elt < DKffa.size(); ++elt)
            accumulate_distributed_block(0, 0, DKffa[elt], Cdl[elt], Bdl[elt]);
#else
        for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
            if (true) {
                accumulateBlockContribution(ind_Ddim, ind_Ddim, 0, 0,
                                            DKffa[elt], invC, b, Cdl[elt],
                                            Bdl[elt]);
            }
        }
#endif

        std::vector<FieldMatrixd> Kdf;
        std::vector<FieldMatrixd> Kdf2;
        std::vector<FieldMatrixd> D;

        for (Index_t n = 0; n < uDdim.size(); ++n) {
            Kdf.clear();
            Kdf2.clear();
            D.clear();

            dims1(0, 0) = uDdim[n];
            extractCoordinatesByIndex(x, ind_Ddim, uDdim[n], x_loc_1);

#ifdef GPR_LINALG_SCALAPACK
            cov_func.calculateGradOfCovMatrixWithDerivatives(
                x_loc_1, x_loc_0, dims1, Kdf);
            cov_func.calculateGradOfCovMatrixWithDerivatives2(
                x_loc_1, x_loc_1, dims1, dims1, D);

            for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                accumulate_distributed_block(uDdim[n], 0, Kdf[elt], Cdl[elt],
                                             Bdl[elt]);
                accumulate_distributed_block(0, uDdim[n], Kdf[elt], Cdl[elt],
                                             Bdl[elt], true);
                accumulate_distributed_block(uDdim[n], uDdim[n], D[elt],
                                             Cdl[elt], Bdl[elt]);
            }
#else
            if (true) {
                cov_func.calculateGradOfCovMatrixWithDerivatives(
                    x_loc_1, x_loc_0, dims1, Kdf);
                cov_func.calculateGradOfCovMatrixWithDerivatives2(
                    x_loc_1, x_loc_1, dims1, dims1, D);

                for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                    accumulateBlockContribution(ind_Ddim, ind_Ddim, uDdim[n],
                                                0, Kdf[elt], invC, b,
                                                Cdl[elt], Bdl[elt]);
                    accumulateBlockContribution(ind_Ddim, ind_Ddim, 0,
                                                uDdim[n], Kdf[elt], invC, b,
                                                Cdl[elt], Bdl[elt], true);
                    accumulateBlockContribution(ind_Ddim, ind_Ddim, uDdim[n],
                                                uDdim[n], D[elt], invC, b,
                                                Cdl[elt], Bdl[elt]);
                }
            }
#endif

            for (Index_t m = n + 1; m < uDdim.size(); ++m) {
#ifdef GPR_LINALG_SCALAPACK
                dims2(0, 0) = uDdim[m];
                extractCoordinatesByIndex(x, ind_Ddim, uDdim[m], x_loc_2);
                cov_func.calculateGradOfCovMatrixWithDerivatives2(
                    x_loc_1, x_loc_2, dims1, dims2, Kdf2);

                for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                    accumulate_distributed_block(uDdim[n], uDdim[m], Kdf2[elt],
                                                 Cdl[elt], Bdl[elt]);
                    accumulate_distributed_block(uDdim[m], uDdim[n], Kdf2[elt],
                                                 Cdl[elt], Bdl[elt], true);
                }
#else
                if (true) {
                    dims2(0, 0) = uDdim[m];
                    extractCoordinatesByIndex(x, ind_Ddim, uDdim[m], x_loc_2);
                    cov_func.calculateGradOfCovMatrixWithDerivatives2(
                        x_loc_1, x_loc_2, dims1, dims2, Kdf2);

                    for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                        accumulateBlockContribution(ind_Ddim, ind_Ddim,
                                                    uDdim[n], uDdim[m],
                                                    Kdf2[elt], invC, b,
                                                    Cdl[elt], Bdl[elt]);
                        accumulateBlockContribution(ind_Ddim, ind_Ddim,
                                                    uDdim[m], uDdim[n],
                                                    Kdf2[elt], invC, b,
                                                    Cdl[elt], Bdl[elt], true);
                    }
                }
#endif
            }
        }

        // Evaluate the gradient with respect to covariance function parameters.
        {
#ifdef GPR_LINALG_SCALAPACK
            if (_mpi_np > 1 && n_hp > 0) {
                MPI_Allreduce(MPI_IN_PLACE, Cdl.data(),
                              static_cast<int>(n_hp), MPI_DOUBLE, MPI_SUM,
                              MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, Bdl.data(),
                              static_cast<int>(n_hp), MPI_DOUBLE, MPI_SUM,
                              MPI_COMM_WORLD);
            }
#endif

            for (Index_t elt = 0; elt < n_hp; ++elt)
                *(gdata.data() + elt) = 0.5 * (Cdl[elt] - Bdl[elt]);
        }
        gpr::field::appendRows(gprior, gprior_cf);
    }
}

inline void GaussianProcessRegression::setJitterSigma2(const Index_t value)
{
    jitter_sigma2 = value;
}

inline void GaussianProcessRegression::setParameters(const GPRSetup& parameters)
{
    sigma2 = parameters.sigma2;
    jitter_sigma2 = parameters.jitter_sigma2;
    optimization_alg = parameters.optimization_alg;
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
