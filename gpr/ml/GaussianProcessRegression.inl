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
    CovFunc& cov_func, EigenMatrix& Ktemp)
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
                extractCoordinatesByIndex(x2, ind_Ddim2, uDdim2[i], x2_loc_1);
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
    if (_mpi_np > 1)
        MPI_Allreduce(MPI_IN_PLACE, Ktemp.data(),
                      static_cast<int>(Ktemp.size()), MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
#endif
#undef GPR_OWN_BLOCK
}

template <typename CovFunc>
void GaussianProcessRegression::calculateGradientWithCovFunc(
    const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
    const Eigen::VectorXd& uDdim, const Eigen::VectorXd& b,
    const EigenMatrix& invC, CovFunc& cov_func, FieldMatrixd& gdata,
    FieldMatrixd& gprior)
{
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
    cov_func.calculateGradOfCovMatrix(x_loc_0, x_loc_0, DKffa);

    if (DKffa.size() != 0) {
        gdata.resize(1, (Index_t)DKffa.size());
        const Index_t n_hp = static_cast<Index_t>(DKffa.size());

#ifdef GPR_LINALG_SCALAPACK
        auto& _mpi_st = linalg::ScalapackState::instance();
        _mpi_st.initialize();
        int _mpi_rank = _mpi_st.myrank(), _mpi_np = _mpi_st.nprocs();
        int _mpi_blk = 0;
        const int _mpi_n = _mpi_st.cached_inv_n();
        const int _mpi_lr = _mpi_st.local_rows(_mpi_n);
        const int _mpi_bs = _mpi_st.block_size();
        const double* _mpi_inv = _mpi_st.cached_inv();
#else
#endif

        std::vector<double> Cdl(n_hp, 0.0);
        std::vector<double> Bdl(n_hp, 0.0);

        auto accumulate_local_block =
            [&](const Index_t row_val, const Index_t col_val,
                const FieldMatrixd& field, const EigenMatrix& inv_block,
                double& trace_accum, double& quad_accum,
                const bool transpose_field = false) {
                const Index_t Ddim_rows = (Index_t)ind_Ddim.rows();
                const Index_t num_rep =
                    Ddim_rows / (ind_Ddim(Ddim_rows - 1) + 1);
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

#ifdef GPR_LINALG_SCALAPACK
        auto next_owner = [&]() { return _mpi_blk++ % _mpi_np; };

        auto accumulate_trace_local_owned =
            [&](const Index_t row_val, const Index_t col_val,
                const EigenMatrix& block, double& trace_accum) {
                const Index_t Ddim_rows = (Index_t)ind_Ddim.rows();
                const Index_t num_rep =
                    Ddim_rows / (ind_Ddim(Ddim_rows - 1) + 1);
                const Index_t i_start = row_val * num_rep;
                const Index_t j_start = col_val * num_rep;

                for (Index_t i = 0; i < num_rep; ++i) {
                    const int global_i = static_cast<int>(i_start + i);
                    const int owner_row =
                        (global_i / _mpi_bs) % _mpi_st.nprow();
                    if (owner_row != _mpi_st.myrow()) continue;

                    const int local_i = _mpi_st.local_index_for_global(
                        global_i, _mpi_bs, _mpi_st.myrow(), _mpi_st.nprow());

                    for (Index_t j = 0; j < num_rep; ++j) {
                        const int global_j = static_cast<int>(j_start + j);
                        const int owner_col =
                            (global_j / _mpi_bs) % _mpi_st.npcol();
                        if (owner_col != _mpi_st.mycol()) continue;

                        const int local_j = _mpi_st.local_index_for_global(
                            global_j, _mpi_bs, _mpi_st.mycol(),
                            _mpi_st.npcol());
                        trace_accum +=
                            _mpi_inv[static_cast<std::size_t>(local_i) +
                                     static_cast<std::size_t>(local_j) *
                                         _mpi_lr] *
                            block(i, j);
                    }
                }
            };

        auto accumulate_owned_block = [&](const int owner, const Index_t row_val,
                                          const Index_t col_val,
                                          const std::vector<FieldMatrixd>& fields,
                                          const bool transpose_field = false) {
            const Index_t Ddim_rows = (Index_t)ind_Ddim.rows();
            const Index_t num_rep =
                Ddim_rows / (ind_Ddim(Ddim_rows - 1) + 1);

            for (Index_t elt = 0; elt < n_hp; ++elt) {
                EigenMatrix root_block(num_rep, num_rep);
                if (_mpi_rank == owner) {
                    if (!transpose_field) {
                        root_block =
                            fields[elt].block(0, 0, num_rep, num_rep);
                    } else {
                        root_block = fields[elt]
                                         .block(0, 0, num_rep, num_rep)
                                         .transpose();
                    }
                }

                if (_mpi_np > 1) {
                    MPI_Bcast(root_block.data(),
                              static_cast<int>(num_rep * num_rep),
                              MPI_DOUBLE, owner, MPI_COMM_WORLD);
                }
                accumulate_trace_local_owned(row_val, col_val, root_block,
                                             Cdl[elt]);
            }
        };
#endif

#ifdef GPR_LINALG_SCALAPACK
        const int owner00 = next_owner();
        for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
            if (owner00 == _mpi_rank) {
                const EigenMatrix inv00 =
                    EigenMatrix::Zero(number_of_rep_indices,
                                      number_of_rep_indices);
                accumulate_local_block(0, 0, DKffa[elt], inv00, Cdl[elt],
                                       Bdl[elt]);
            }
        }
        accumulate_owned_block(owner00, 0, 0, DKffa);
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
            const int owner_kdf = next_owner();
            const int owner_diag = next_owner();

            if (owner_kdf == _mpi_rank) {
                cov_func.calculateGradOfCovMatrixWithDerivatives(
                    x_loc_1, x_loc_0, dims1, Kdf);

                for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                    const EigenMatrix inv10 =
                        EigenMatrix::Zero(number_of_rep_indices,
                                          number_of_rep_indices);
                    accumulate_local_block(uDdim[n], 0, Kdf[elt], inv10,
                                           Cdl[elt], Bdl[elt]);
                    accumulate_local_block(0, uDdim[n], Kdf[elt], inv10,
                                           Cdl[elt], Bdl[elt], true);
                }
            }
            accumulate_owned_block(owner_kdf, uDdim[n], 0, Kdf);
            accumulate_owned_block(owner_kdf, 0, uDdim[n], Kdf, true);

            if (owner_diag == _mpi_rank) {
                cov_func.calculateGradOfCovMatrixWithDerivatives2(
                    x_loc_1, x_loc_1, dims1, dims1, D);

                for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                    const EigenMatrix inv11 =
                        EigenMatrix::Zero(number_of_rep_indices,
                                          number_of_rep_indices);
                    accumulate_local_block(uDdim[n], uDdim[n], D[elt], inv11,
                                           Cdl[elt], Bdl[elt]);
                }
            }
            accumulate_owned_block(owner_diag, uDdim[n], uDdim[n], D);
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
                const int owner_pair = next_owner();
                if (owner_pair == _mpi_rank) {
                    dims2(0, 0) = uDdim[m];
                    extractCoordinatesByIndex(x, ind_Ddim, uDdim[m], x_loc_2);
                    cov_func.calculateGradOfCovMatrixWithDerivatives2(
                        x_loc_1, x_loc_2, dims1, dims2, Kdf2);

                    for (Index_t elt = 0; elt < DKffa.size(); ++elt) {
                        const EigenMatrix inv_nm =
                            EigenMatrix::Zero(number_of_rep_indices,
                                              number_of_rep_indices);
                        accumulate_local_block(uDdim[n], uDdim[m], Kdf2[elt],
                                               inv_nm, Cdl[elt], Bdl[elt]);
                        accumulate_local_block(uDdim[m], uDdim[n], Kdf2[elt],
                                               inv_nm, Cdl[elt], Bdl[elt],
                                               true);
                    }
                }
                accumulate_owned_block(owner_pair, uDdim[n], uDdim[m], Kdf2);
                accumulate_owned_block(owner_pair, uDdim[m], uDdim[n], Kdf2,
                                       true);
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
