// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Covariance matrix assembly: full training kernel, train-vs-query
// kernel, distributed tile assembly, plus the supporting helpers
// (assignBlockToMatrix, accumulateBlockContribution,
// extractCoordinatesByIndex, removeColumn, extractUniqueIndices).

#include "../GaussianProcessRegression.h"

#include "../../auxiliary/AdditionalFunctionality.h"
#include "Helpers.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#include "../../linalg/ScalapackState.h"
#endif

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <vector>

namespace gpr {

using detail::addConstantCovarianceBlock;

namespace {

// Assemble the SexpAt training-cov contribution from a precomputed
// per-block geometry cache. Each block's CrossBlockGeometry was built
// at unit lengthscale by prepareTrainingKernelGeometry; this walks the
// stored blocks, evaluates each one at the current theta via
// SexpatCF::evaluateCrossBlockGeometry, and accumulates into Ktemp
// via the same assignBlockToMatrix pattern as the live applyCovariance-
// Function. The serial_per_rank flag is passed through but the live
// distributed-block-ownership pattern (GPR_OWN_BLOCK) is replicated
// here so that np > 1 stays bit-equivalent.
[[nodiscard]] bool assembleSexpatCovFromGeometry(
    GaussianProcessRegression& gpr, const TrainingKernelGeometry& geom,
    SexpatCF& sexpat_cf, const Eigen::VectorXd& ind_Ddim, EigenMatrix& Ktemp,
    bool do_reduce, bool serial_per_rank)
{
    const Index_t n = static_cast<Index_t>(geom.n);
    Ktemp.resize(n, n);
    Ktemp.setZero();

    const Eigen::VectorXd theta = sexpat_cf.combineParameters();
    if (theta.size() < 2) return false;

    // Build the shared kernel once per inner iter: exp(theta(0)) *
    // exp(-0.5 * sum_pt inv_l_pt^2 * dist_neg_per_pt). Reused across all
    // (block_n, block_m) blocks since the atom positions are identical
    // by construction of assembleMatrixOfRepetitiveCoordinates. One exp()
    // call instead of one per block (946-fold reduction on PETMAD d016
    // D=42 with 43 dim slices).
    FieldMatrixd shared_kernel;
    if (!sexpat_cf.buildSharedKernel(geom.shared_distance_neg_per_pt, theta,
                                     shared_kernel)) {
        return false;
    }

    FieldMatrixd block_out;
#ifdef GPR_LINALG_SCALAPACK
    auto& mpi_st = linalg::ScalapackState::instance();
    mpi_st.initialize();
    const int mpi_rank = mpi_st.myrank();
    const int mpi_np = mpi_st.nprocs();
    int mpi_blk = 0;
#define GPR_OWN_BLOCK_GEOM() \
    (serial_per_rank ? true : (mpi_blk++ % mpi_np == mpi_rank))
#else
    (void)serial_per_rank;
#define GPR_OWN_BLOCK_GEOM() true
#endif

    for (const auto& block : geom.blocks) {
        const bool own = GPR_OWN_BLOCK_GEOM();
        if (!own) continue;

        if (!sexpat_cf.evaluateCrossBlockGeometryWithSharedKernel(
                block.geometry, shared_kernel, theta, block_out)) {
            return false;
        }

        if (block.block_n == 0 && block.block_m == 0 &&
            block.derivative_options == 0) {
            // Kff: top-left corner of size block.geometry's matrix.
            if (block_out.rows() > Ktemp.rows() ||
                block_out.cols() > Ktemp.cols()) {
                return false;
            }
            Ktemp.block(0, 0, block_out.rows(), block_out.cols()) = block_out;
        } else if (block.block_n != 0 && block.block_m == 0) {
            // Kdf at (block_n, 0): write block + transpose.
            gpr.assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_n, 0,
                                block_out, Ktemp);
            gpr.assignBlockToMatrix(ind_Ddim, ind_Ddim, 0, block.block_n,
                                block_out, Ktemp, /*transpose=*/true);
        } else if (block.block_n == block.block_m) {
            // D at (block_n, block_n): diagonal derivative block.
            gpr.assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_n,
                                block.block_n, block_out, Ktemp);
        } else {
            // Kdf2 at (block_n, block_m) with block_m > block_n: write
            // block + transpose for the symmetric partner.
            gpr.assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_n,
                                block.block_m, block_out, Ktemp);
            gpr.assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_m,
                                block.block_n, block_out, Ktemp,
                                /*transpose=*/true);
        }
    }

#ifdef GPR_LINALG_SCALAPACK
    if (do_reduce && !serial_per_rank && mpi_np > 1) {
        MPI_Allreduce(MPI_IN_PLACE, Ktemp.data(),
                      static_cast<int>(Ktemp.size()), MPI_DOUBLE, MPI_SUM,
                      mpi_st.world_comm());
    }
#else
    (void)do_reduce;
#endif
#undef GPR_OWN_BLOCK_GEOM
    return true;
}

}  // namespace

bool GaussianProcessRegression::prepareTrainingKernelGeometry(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    TrainingKernelGeometry& out) const
{
    out.clear();
    if (sexpat_cov_func == nullptr) return false;
    if (x.cols() < 2) {
        // The 1D path in applyCovarianceFunction takes a different code path
        // (blocked [Kff Kdf; Kdf D] layout). Skip the geometry cache there;
        // CuH2/PETMAD do not hit this branch.
        return false;
    }

    extractUniqueIndices(x_ind, out.uDdim);
    out.num_repetitive_indices = getNumberOfRepetitiveIndices(x_ind);
    out.n = x.rows();

    FieldMatrixd x_loc_0, x_loc_1, x_loc_2;
    FieldMatrixIdx dims1(1, 1), dims2(1, 1);

    x_loc_0.resize(out.num_repetitive_indices, x.cols() + 1);
    x_loc_0.setZero();
    x_loc_1.resize(out.num_repetitive_indices, x.cols() + 1);
    x_loc_1.setZero();
    x_loc_2.resize(out.num_repetitive_indices, x.cols() + 1);
    x_loc_2.setZero();

    extractCoordinatesByIndex(x, x_ind, 0, x_loc_0);

    // Compute the per-pairtype distance ONCE at unit lengthscale. All
    // training-cov assembly blocks share these atom positions because
    // assembleMatrixOfRepetitiveCoordinates replicates the coord block
    // D+1 times; the only per-block difference is the appended dim-tag
    // column which dist_at_vec does not consult. Stored once in
    // out.shared_distance_neg_per_pt and consumed by the apply path via
    // SexpatCF::evaluateCrossBlockGeometryShared.
    if (!sexpat_cov_func->buildSharedDistanceForTrainingGeometry(
            x_loc_0, out.shared_distance_neg_per_pt)) {
        return false;
    }

    // Kff: (0, 0), derivative_options = 0. Distance field left empty;
    // shared tensor populated above.
    {
        TrainingKernelGeometryBlock b;
        b.block_n = 0;
        b.block_m = 0;
        b.derivative_options = 0;
        if (!sexpat_cov_func->buildCrossBlockDerivativesOnly(
                x_loc_0, x_loc_0, /*derivative_options=*/0, dims1, dims2,
                b.geometry)) {
            return false;
        }
        out.blocks.push_back(std::move(b));
    }

    const uint8_t full_grad =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12;

    for (Index_t n = 0; n < out.uDdim.size(); ++n) {
        dims1(0, 0) = static_cast<Index_t>(out.uDdim[n]);
        x_loc_1.setZero();
        extractCoordinatesByIndex(x, x_ind, dims1(0, 0), x_loc_1);

        // Kdf at (block_n, 0): D1 only. ginput4 equivalent.
        {
            TrainingKernelGeometryBlock b;
            b.block_n = dims1(0, 0);
            b.block_m = 0;
            b.derivative_options = OptionsForGradCalculation::D1;
            if (!sexpat_cov_func->buildCrossBlockDerivativesOnly(
                    x_loc_1, x_loc_0, OptionsForGradCalculation::D1, dims1,
                    dims2, b.geometry)) {
                return false;
            }
            out.blocks.push_back(std::move(b));
        }

        // D at (block_n, block_n): full grad on (x_loc_1, x_loc_1). ginput2.
        {
            TrainingKernelGeometryBlock b;
            b.block_n = dims1(0, 0);
            b.block_m = dims1(0, 0);
            b.derivative_options = full_grad;
            if (!sexpat_cov_func->buildCrossBlockDerivativesOnly(
                    x_loc_1, x_loc_1, full_grad, dims1, dims1, b.geometry)) {
                return false;
            }
            out.blocks.push_back(std::move(b));
        }

        // Kdf2 at (block_n, block_m) with block_m > block_n: ginput3.
        for (Index_t m = n + 1; m < out.uDdim.size(); ++m) {
            dims2(0, 0) = static_cast<Index_t>(out.uDdim[m]);
            x_loc_2.setZero();
            extractCoordinatesByIndex(x, x_ind, dims2(0, 0), x_loc_2);
            TrainingKernelGeometryBlock b;
            b.block_n = dims1(0, 0);
            b.block_m = dims2(0, 0);
            b.derivative_options = full_grad;
            if (!sexpat_cov_func->buildCrossBlockDerivativesOnly(
                    x_loc_1, x_loc_2, full_grad, dims1, dims2, b.geometry)) {
                return false;
            }
            out.blocks.push_back(std::move(b));
        }
    }

    // Index blocks by (block_n, block_m) so the gradient walk can find
    // cached geometry per block without linear scan.
    out.block_index_by_nm.clear();
    for (std::size_t i = 0; i < out.blocks.size(); ++i) {
        const auto& blk = out.blocks[i];
        out.block_index_by_nm[{blk.block_n, blk.block_m}] = i;
    }
    out.n_pairtypes =
        static_cast<Index_t>(out.shared_distance_neg_per_pt.size());

    out.valid = true;
    return true;
}

void GaussianProcessRegression::evaluateTrainingCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix,
    bool serial_per_rank)
{
    Index_t n = (Index_t)x.rows();
    Eigen::VectorXd uDdim;  // unique derivatives' dimensions
    EigenMatrix Ktemp;

    cov_matrix.resize(n, n);
    cov_matrix.setZero();

    extractUniqueIndices(x_ind, uDdim);

#ifdef GPR_LINALG_SCALAPACK
    if (serial_per_rank) {
        // Local path required by callers that hold rank-divergent kernel
        // state (e.g. SVGD per-particle predict, evaluateEnergyAnd-
        // GradientLocal): every rank assembles the full kernel without
        // touching MPI / BLACS. applyCovarianceFunction with
        // serial_per_rank=true skips both the round-robin block
        // distribution and the Allreduce. The LikGaussian noise diagonal
        // is rank-local already.
        addConstantCovarianceBlock(const_cov_fun.get(), x_ind, x_ind,
                                   cov_matrix);
        applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp,
                                /*do_reduce=*/false, /*serial_per_rank=*/true);
        cov_matrix.noalias() += Ktemp;
        FieldMatrixd C_lik;
        lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
        cov_matrix += C_lik;
    } else {
        // Fused distributed path: compute both kernels without reduction,
        // accumulate into cov_matrix, then reduce only to the root rank
        // which hands the matrix to ScaLAPACK for factorization. Avoids
        // replicating the dense training covariance on every rank before
        // immediately redistributing it.
        auto& _st = linalg::ScalapackState::instance();
        const int tile_size = static_cast<int>(x_ind.maxCoeff()) + 1;
        _st.initialize(tile_size);
        if (_st.nprocs() <= 1 || _st.myrank() == 0) {
            addConstantCovarianceBlock(const_cov_fun.get(), x_ind, x_ind,
                                       cov_matrix);
        }
        applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp,
                                false /* no reduce */);

        // Accumulate both partial results into the rank-local dense buffer.
        cov_matrix.noalias() += Ktemp;

        if (_st.nprocs() > 1) {
            EigenMatrix root_cov =
                _st.is_root() ? EigenMatrix::Zero(n, n) : EigenMatrix();
            MPI_Reduce(cov_matrix.data(),
                       _st.is_root() ? root_cov.data() : nullptr,
                       static_cast<int>(cov_matrix.size()), MPI_DOUBLE,
                       MPI_SUM, 0, MPI_COMM_WORLD);

            if (_st.is_root()) {
                FieldMatrixd C_lik;
                lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
                root_cov += C_lik;
                cov_matrix = std::move(root_cov);
            }
        } else {
            FieldMatrixd C_lik;
            lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
            cov_matrix += C_lik;
        }
    }
#else
    (void)serial_per_rank;
    // Non-MPI path: sequential dense assembly.
    addConstantCovarianceBlock(const_cov_fun.get(), x_ind, x_ind, cov_matrix);

    applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp);
    cov_matrix.noalias() += Ktemp;

    FieldMatrixd C_lik;

#ifndef NDEBUG
    gpr::assertMsg(lik_gaussian != nullptr,
                   "Object of Gausian likelihood is not allocated!");
#endif
    lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);

    cov_matrix += C_lik;
#endif

    // log_man << "Training covariance matrix is " << cov_matrix.size() << "
    // over ( " << cov_matrix.rows() << ", " << cov_matrix.cols() << " )" <<
    // "\n";
    is_training_cov_matrix_evaluated = true;
}

bool GaussianProcessRegression::evaluateTrainingCovarianceMatrixFromGeometry(
    const TrainingKernelGeometry& geom, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix)
{
    if (!geom.valid || geom.n != x.rows() || sexpat_cov_func == nullptr) {
        return false;
    }
    const Index_t n = static_cast<Index_t>(x.rows());
    cov_matrix.resize(n, n);
    cov_matrix.setZero();

    EigenMatrix Ktemp;
#ifdef GPR_LINALG_SCALAPACK
    auto& _st = linalg::ScalapackState::instance();
    const int tile_size = static_cast<int>(x_ind.maxCoeff()) + 1;
    _st.initialize(tile_size);
    if (_st.nprocs() <= 1 || _st.myrank() == 0) {
        addConstantCovarianceBlock(const_cov_fun.get(), x_ind, x_ind,
                                   cov_matrix);
    }
    if (!assembleSexpatCovFromGeometry(*this, geom, *sexpat_cov_func, x_ind,
                                       Ktemp, /*do_reduce=*/false,
                                       /*serial_per_rank=*/false)) {
        return false;
    }
    cov_matrix.noalias() += Ktemp;
    if (_st.nprocs() > 1) {
        EigenMatrix root_cov =
            _st.is_root() ? EigenMatrix::Zero(n, n) : EigenMatrix();
        MPI_Reduce(cov_matrix.data(),
                   _st.is_root() ? root_cov.data() : nullptr,
                   static_cast<int>(cov_matrix.size()), MPI_DOUBLE, MPI_SUM,
                   0, MPI_COMM_WORLD);
        if (_st.is_root()) {
            FieldMatrixd C_lik;
            lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
            root_cov += C_lik;
            cov_matrix = std::move(root_cov);
        }
    } else {
        FieldMatrixd C_lik;
        lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
        cov_matrix += C_lik;
    }
#else
    addConstantCovarianceBlock(const_cov_fun.get(), x_ind, x_ind, cov_matrix);
    if (!assembleSexpatCovFromGeometry(*this, geom, *sexpat_cov_func, x_ind,
                                       Ktemp, /*do_reduce=*/false,
                                       /*serial_per_rank=*/false)) {
        return false;
    }
    cov_matrix.noalias() += Ktemp;
    FieldMatrixd C_lik;
    lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
    cov_matrix += C_lik;
#endif
    is_training_cov_matrix_evaluated = true;
    ++training_geometry_apply_calls_for_testing_;
    if (std::getenv("GPR_LOG_GEOM")) {
        std::fprintf(stderr, "[geom] apply count=%zu n=%lld blocks=%zu\n",
                     training_geometry_apply_calls_for_testing_,
                     static_cast<long long>(geom.n), geom.blocks.size());
    }
    return true;
}

void GaussianProcessRegression::evaluateCovarianceMatrix(
    const EigenMatrix& x1, const EigenMatrix& x2, const Eigen::VectorXd& x1_ind,
    const Eigen::VectorXd& x2_ind, EigenMatrix& C, bool serial_per_rank) const
{
    Index_t n = (Index_t)x1.rows();
    Index_t n1 = (Index_t)x2.rows();
    EigenMatrix Ktemp;
    Eigen::VectorXd uDdim, uDdim2;

    C.resize(n, n1);

    C.setZero();
    extractUniqueIndices(x1_ind, uDdim);
    extractUniqueIndices(x2_ind, uDdim2);

    // applyCrossCovarianceFunction's GPR_OWN_BLOCK gating already
    // becomes a no-op when do_reduce=false (see the inl-side macro);
    // the do_reduce=false branch also skips the trailing MPI_Allreduce.
    // serial_per_rank=true therefore translates to do_reduce=false
    // here, giving every rank the full kernel without any collective.
    const bool do_reduce = !serial_per_rank;
    applyCrossCovarianceFunction(x1, x2, x1_ind, uDdim, x2_ind, uDdim2,
                                 *sexpat_cov_func, Ktemp, do_reduce);
    C.noalias() += Ktemp;

    addConstantCovarianceBlock(const_cov_fun.get(), x1_ind, x2_ind, C);
}

#ifdef GPR_LINALG_SCALAPACK
void GaussianProcessRegression::assembleCrossCovarianceDistributed(
    const EigenMatrix& x1, const EigenMatrix& x2,
    const Eigen::VectorXd& x1_ind, const Eigen::VectorXd& x2_ind,
    std::vector<double>& cov_dist, int* desc)
{
    auto& st = linalg::ScalapackState::instance();
    st.initialize(static_cast<int>(x1_ind.maxCoeff()) + 1);

    const int m = static_cast<int>(x1.rows());
    const int n = static_cast<int>(x2.rows());
    const Index_t tile_size = static_cast<Index_t>(st.block_size());
    gpr::assertMsg(tile_size > 0 && m % tile_size == 0 && n % tile_size == 0,
                   "ScaLAPACK cross-covariance assembly requires aligned blocks");

    st.make_desc(m, n, desc);
    const int local_rows = st.local_rows(m);
    cov_dist.assign(static_cast<size_t>(local_rows) * st.local_cols(n), 0.0);

    const Index_t n_obs1 = static_cast<Index_t>(m) / tile_size;
    const Index_t n_obs2 = static_cast<Index_t>(n) / tile_size;
    const Eigen::VectorXd tile_ind1 = x1_ind.head(tile_size);
    const Eigen::VectorXd tile_ind2 = x2_ind.head(tile_size);
    Eigen::VectorXd tile_uDdim1, tile_uDdim2;
    extractUniqueIndices(tile_ind1, tile_uDdim1);
    extractUniqueIndices(tile_ind2, tile_uDdim2);

    EigenMatrix tile_cov;
    EigenMatrix tile_temp;
    for (Index_t obs_i = 0; obs_i < n_obs1; ++obs_i) {
        const int row_start = static_cast<int>(obs_i * tile_size);
        const EigenMatrix x_tile_i = x1.middleRows(row_start, tile_size);

        for (Index_t obs_j = 0; obs_j < n_obs2; ++obs_j) {
            const int col_start = static_cast<int>(obs_j * tile_size);
            if (!st.owns_global_entry(row_start, col_start)) continue;

            const EigenMatrix x_tile_j = x2.middleRows(col_start, tile_size);
            tile_cov.resize(tile_size, tile_size);
            tile_cov.setZero();

            applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind1,
                                         tile_uDdim1, tile_ind2, tile_uDdim2,
                                         *sexpat_cov_func, tile_temp, false);
            tile_cov.noalias() += tile_temp;
            addConstantCovarianceBlock(const_cov_fun.get(), tile_ind1,
                                       tile_ind2, tile_cov);

            const int local_row_start =
                st.local_index_for_global(row_start, st.block_size(),
                                          st.myrow(), st.nprow());
            const int local_col_start =
                st.local_index_for_global(col_start, st.block_size(),
                                          st.mycol(), st.npcol());
            for (Index_t local_j = 0; local_j < tile_size; ++local_j) {
                const size_t col_offset =
                    static_cast<size_t>(local_col_start + local_j) *
                    local_rows;
                for (Index_t local_i = 0; local_i < tile_size; ++local_i) {
                    cov_dist[static_cast<size_t>(local_row_start + local_i) +
                             col_offset] = tile_cov(local_i, local_j);
                }
            }
        }
    }
}
#endif

void GaussianProcessRegression::assignBlockToMatrix(
    const Eigen::VectorXd& ind_Ddim1, const Eigen::VectorXd& ind_Ddim2,
    const Index_t row_val, const Index_t col_val, const FieldMatrixd& field,
    EigenMatrix& matrix, bool transpose_field) const
{
    Index_t Ddim1_rows = (Index_t)ind_Ddim1.rows();
    Index_t Ddim2_rows = (Index_t)ind_Ddim2.rows();
    Index_t num_rep_Ddim1 = Ddim1_rows / (ind_Ddim1(Ddim1_rows - 1) + 1);
    Index_t num_rep_Ddim2 = Ddim2_rows / (ind_Ddim2(Ddim2_rows - 1) + 1);

    Index_t i_start = row_val * num_rep_Ddim1;
    Index_t j_start = col_val * num_rep_Ddim2;
    Index_t block_rows = num_rep_Ddim1;
    Index_t block_cols = num_rep_Ddim2;

    if (!transpose_field) {
        matrix.block(i_start, j_start, block_rows, block_cols) =
            field.block(0, 0, block_rows, block_cols);
    } else {
        matrix.block(i_start, j_start, block_rows, block_cols) =
            field.block(0, 0, block_cols, block_rows).transpose();
    }
}

void GaussianProcessRegression::accumulateBlockContribution(
    const Eigen::VectorXd& ind_Ddim1, const Eigen::VectorXd& ind_Ddim2,
    const Index_t row_val, const Index_t col_val, const FieldMatrixd& field,
    const EigenMatrix& invC, const Eigen::VectorXd& b, double& trace_accum,
    double& quad_accum, bool transpose_field)
{
    Index_t Ddim1_rows = (Index_t)ind_Ddim1.rows();
    Index_t Ddim2_rows = (Index_t)ind_Ddim2.rows();
    Index_t num_rep_Ddim1 = Ddim1_rows / (ind_Ddim1(Ddim1_rows - 1) + 1);
    Index_t num_rep_Ddim2 = Ddim2_rows / (ind_Ddim2(Ddim2_rows - 1) + 1);

    Index_t i_start = row_val * num_rep_Ddim1;
    Index_t j_start = col_val * num_rep_Ddim2;
    Index_t block_rows = num_rep_Ddim1;
    Index_t block_cols = num_rep_Ddim2;

    const auto b_row = b.segment(i_start, block_rows);
    const auto b_col = b.segment(j_start, block_cols);

    const auto inv_block = invC.block(i_start, j_start, block_rows, block_cols);

    if (!transpose_field) {
        const auto field_block = field.block(0, 0, block_rows, block_cols);
        trace_accum += (inv_block.array() * field_block.array()).sum();
        quad_accum += b_row.dot(field_block * b_col);
    } else {
        const EigenMatrix field_block =
            field.block(0, 0, block_cols, block_rows).transpose();
        trace_accum += (inv_block.array() * field_block.array()).sum();
        quad_accum += b_row.dot(field_block * b_col);
    }
}

void GaussianProcessRegression::extractCoordinatesByIndex(
    const EigenMatrix& x, [[maybe_unused]] const Eigen::VectorXd& ind_Ddim,
    const Index_t ind, FieldMatrixd& x_loc) const
{
    const Eigen::Index block_size = x_loc.rows();
    const Eigen::Index n_cols = x.cols();
    const Eigen::Index start = ind * block_size;
    x_loc.block(0, 0, block_size, n_cols) =
        x.block(start, 0, block_size, n_cols);
}

void GaussianProcessRegression::removeColumn(const Index_t column_ind,
                                             EigenMatrix& matrix)
{
    Index_t num_rows = (Index_t)matrix.rows();
    Index_t num_cols = (Index_t)matrix.cols() - 1;

    if (column_ind < num_cols)
        matrix.block(0, column_ind, num_rows, num_cols - column_ind) =
            matrix.block(0, column_ind + 1, num_rows, num_cols - column_ind);

    matrix.conservativeResize(num_rows, num_cols);
}

void GaussianProcessRegression::extractUniqueIndices(
    const Eigen::VectorXd& input_ind, Eigen::VectorXd& output_ind) const
{
    // NOTE: O(n log n) scan; fine for typical sizes (n < 1000)
    std::vector<double> unique_ind_loc;

    unique_ind_loc.insert(unique_ind_loc.begin(), input_ind.data(),
                          input_ind.data() + input_ind.size());

    // Erase all non-positive values
    auto it = std::remove_if(unique_ind_loc.begin(), unique_ind_loc.end(),
                             [](const double value) { return value <= 0; });
    unique_ind_loc.erase(it, unique_ind_loc.end());

    // erase all duplicates and sort
    sort(unique_ind_loc.begin(), unique_ind_loc.end());
    unique_ind_loc.erase(unique(unique_ind_loc.begin(), unique_ind_loc.end()),
                         unique_ind_loc.end());

    Eigen::Map<Eigen::VectorXd> map(unique_ind_loc.data(),
                                    unique_ind_loc.size());
    output_ind = map;
}

}  // namespace gpr
