// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Covariance matrix assembly: full training kernel, train-vs-query
// kernel, distributed tile assembly, plus the supporting helpers
// (assignBlockToMatrix, accumulateBlockContribution,
// extractCoordinatesByIndex, removeColumn, extractUniqueIndices).

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../covariance_functions/KernelOperator.h"
#include "../PhaseTimers.h"
#include "../BlockOwnership.h"
#include "../GaussianProcessRegression.h"
#include "Helpers.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#endif

#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace gpr {

// Cumulative wall time spent rebuilding the training kernel geometry
// (prepareTrainingKernelGeometry). Attribution probe for the incremental-
// geometry redesign: compared against the end-to-end wall it shows whether the
// per-outer full O(D^2 N^2) geometry rebuild is worth making incremental.
double g_geom_build_seconds = 0.0;

using detail::addConstantCovarianceBlock;

namespace {

// Assemble the SexpAt training-cov contribution from a precomputed
// per-block geometry cache. Each block's CrossBlockGeometry was built
// at unit lengthscale by prepareTrainingKernelGeometry; this walks the
// stored blocks, evaluates each one at the current theta via
// SexpatCF::evaluateCrossBlockGeometry, and accumulates into Ktemp
// via the same assignBlockToMatrix pattern as the live applyCovariance-
// Function. The serial_per_rank flag is passed through and ownsBlock
// (gpr/ml/BlockOwnership.h) is used so that np > 1 stays bit-equivalent.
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
    auto& mpi_st = linalg::DistributedState::instance();
    mpi_st.initialize();
    const int mpi_rank = mpi_st.myrank();
    const int mpi_np = mpi_st.nprocs();
#else
    const int mpi_rank = 0;
    const int mpi_np = 1;
#endif
    int mpi_blk = 0;

    for (const auto& block: geom.blocks) {
        const bool own =
            ownsBlock(mpi_blk++, mpi_rank, mpi_np, serial_per_rank);
        if (!own) continue;

        if (block.block_n == 0 && block.block_m == 0 &&
            block.derivative_options == 0) {
            // Kff is shared_kernel. evaluate*(case 0) is a copy of it.
            if (shared_kernel.rows() > Ktemp.rows() ||
                shared_kernel.cols() > Ktemp.cols()) {
                return false;
            }
            Ktemp.block(0, 0, shared_kernel.rows(), shared_kernel.cols()) =
                shared_kernel;
            continue;
        }

        if (!sexpat_cf.evaluateCrossBlockGeometryWithSharedKernel(
                block.geometry, shared_kernel, theta, block_out)) {
            return false;
        }

        if (block.block_n != 0 && block.block_m == 0) {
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
    // One owner per (block, transpose-partner) pair: disjoint support,
    // exact under Allreduce (see disjoint_sum_bcast).
    if (do_reduce && !serial_per_rank && mpi_np > 1) {
        linalg::disjoint_sum_bcast(Ktemp.data(),
                                   static_cast<int>(Ktemp.size()));
    }
#else
    (void)do_reduce;
#endif
    return true;
}

// Complete blocked joint book: energy rows, then one gradient channel
// block per Cartesian coordinate, each block a replica of the same
// geometries. applyCovarianceFunction also sees channel subsets and
// permuted tiles; those are not this layout, so the caller falls
// through to the Sexpat block path instead of aborting the process.
[[nodiscard]] std::optional<Coord> extractJointPositions(
    const EigenMatrix& rows, const Eigen::VectorXd& indices,
    Eigen::Index dimensions)
{
    if (rows.rows() != indices.rows() || dimensions <= 0 ||
        rows.cols() < dimensions || indices.size() == 0 || indices(0) != 0.0) {
        return std::nullopt;
    }

    Eigen::Index geometry_count = 0;
    while (geometry_count < indices.size() &&
           indices(geometry_count) == 0.0) {
        ++geometry_count;
    }
    if (geometry_count <= 0 ||
        indices.size() != geometry_count * (dimensions + 1)) {
        return std::nullopt;
    }

    const Coord positions = rows.topRows(geometry_count).leftCols(dimensions);
    if (!positions.allFinite()) {
        return std::nullopt;
    }
    for (Eigen::Index channel = 0; channel <= dimensions; ++channel) {
        const Eigen::Index offset = channel * geometry_count;
        if (!(indices.segment(offset, geometry_count).array() ==
              static_cast<double>(channel))
                 .all() ||
            !(rows.block(offset, 0, geometry_count, dimensions).array() ==
              positions.array())
                 .all()) {
            return std::nullopt;
        }
    }
    return positions;
}

}  // namespace

bool GaussianProcessRegression::assembleCompositeJointCovariance(
    const EigenMatrix& x, const Eigen::VectorXd& indices,
    SexpatCF& covariance, EigenMatrix& result) const
{
    if (covariance.usesManifoldChart() && covariance.usesGeodesicHeatKernel()) {
        throw std::logic_error(
            "fixed manifold and soft geodesic kernels are an assembly error");
    }
    if (covariance.usesManifoldChart()) {
        const std::optional<Coord> positions = extractJointPositions(
            x, indices, covariance.manifoldDimensions());
        if (!positions) return false;
        const Pullback pullback(
            covariance.manifoldChart(), covariance.getMagnSigma2(),
            covariance.getLengthScaleRef()(0, 0));
        result = pullback.jointEnergyGradientCovariance(*positions);
        covariance.addManifoldGeometryRowsEvaluatedForTesting(positions->rows(),
                                                             0);
        return true;
    }
    // Geodesic add is Sum(Sexpat, GeodesicHeat). Ordinary Sexpat block
    // methods assemble that operator, so they remain the source of truth.
    return false;
}

bool GaussianProcessRegression::assembleCompositeJointCrossCovariance(
    const EigenMatrix& left, const EigenMatrix& right,
    const Eigen::VectorXd& left_indices,
    const Eigen::VectorXd& right_indices, SexpatCF& covariance,
    EigenMatrix& result) const
{
    if (covariance.usesManifoldChart() && covariance.usesGeodesicHeatKernel()) {
        throw std::logic_error(
            "fixed manifold and soft geodesic kernels are an assembly error");
    }
    if (!covariance.usesManifoldChart()) return false;
    const Eigen::Index dimensions = covariance.manifoldDimensions();
    const std::optional<Coord> left_positions =
        extractJointPositions(left, left_indices, dimensions);
    const std::optional<Coord> right_positions =
        extractJointPositions(right, right_indices, dimensions);
    if (!left_positions || !right_positions) return false;
    const Pullback pullback(covariance.manifoldChart(),
                            covariance.getMagnSigma2(),
                            covariance.getLengthScaleRef()(0, 0));
    result = pullback.jointEnergyGradientCrossCovariance(*left_positions,
                                                         *right_positions);
    covariance.addManifoldGeometryRowsEvaluatedForTesting(
        left_positions->rows(), right_positions->rows());
    return true;
}

bool GaussianProcessRegression::prepareTrainingKernelGeometry(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    TrainingKernelGeometry& out) const
{
    // RAII timer: accumulate this build's wall into g_geom_build_seconds on
    // every return path (attribution probe for the incremental-geometry work).
    struct GeomTimer {
        std::chrono::steady_clock::time_point t0 =
            std::chrono::steady_clock::now();
        ~GeomTimer()
        {
            g_geom_build_seconds += std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count();
        }
    } geom_timer;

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

    const uint8_t full_grad = OptionsForGradCalculation::D1 |
                              OptionsForGradCalculation::D2 |
                              OptionsForGradCalculation::D12;
    auto build_derivative_geometry =
        [&](const FieldMatrixd& x1_block, const FieldMatrixd& x2_block,
            const uint8_t derivative_options, const FieldMatrixIdx& block_dims1,
            const FieldMatrixIdx& block_dims2,
            SexpatCF::CrossBlockGeometry& geometry) -> bool {
        if (derivative_options != 0) {
            ++out.derivative_geometry_build_calls_for_testing;
        }
        return sexpat_cov_func->buildCrossBlockDerivativesOnly(
            x1_block, x2_block, derivative_options, block_dims1, block_dims2,
            geometry);
    };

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
            if (!build_derivative_geometry(x_loc_1, x_loc_0,
                                           OptionsForGradCalculation::D1, dims1,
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
            if (!build_derivative_geometry(x_loc_1, x_loc_1, full_grad, dims1,
                                           dims1, b.geometry)) {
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
            if (!build_derivative_geometry(x_loc_1, x_loc_2, full_grad, dims1,
                                           dims2, b.geometry)) {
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

    // Per-rank owned-subset geometry. At np>1 each rank's owned observation
    // subset is distinct (determined by the BLACS grid below), so the full
    // geometry's blocks don't directly apply to the permuted gradient walk.
    // At np=1 the subset has the full shape, but it keeps the same assembly
    // path as distributed runs and preserves the validated dimer trajectory.
#ifdef GPR_LINALG_SCALAPACK
    auto& _mpi_st_subset = linalg::DistributedState::instance();
    _mpi_st_subset.initialize();
    const Index_t proc_rows = static_cast<Index_t>(_mpi_st_subset.nprow());
    const Index_t proc_cols = static_cast<Index_t>(_mpi_st_subset.npcol());
    const Index_t my_row = static_cast<Index_t>(_mpi_st_subset.myrow());
    const Index_t my_col = static_cast<Index_t>(_mpi_st_subset.mycol());
    std::vector<Index_t> owned_obs_rows;
    std::vector<Index_t> owned_obs_cols;
    for (Index_t obs = 0; obs < out.num_repetitive_indices; ++obs) {
        if (obs % proc_rows == my_row) owned_obs_rows.push_back(obs);
        if (obs % proc_cols == my_col) owned_obs_cols.push_back(obs);
    }
    const auto build_obs_subset = [&](Index_t dim_ind,
                                      const std::vector<Index_t>& obs_inds,
                                      FieldMatrixd& x_loc_subset) {
        x_loc_subset.resize(static_cast<Index_t>(obs_inds.size()),
                            x.cols() + 1);
        x_loc_subset.setZero();
        for (std::size_t local_idx = 0; local_idx < obs_inds.size();
             ++local_idx) {
            x_loc_subset.block(static_cast<Index_t>(local_idx), 0, 1,
                               x.cols()) =
                x.block(
                    dim_ind * out.num_repetitive_indices + obs_inds[local_idx],
                    0, 1, x.cols());
        }
    };
    const auto fill_subset = [&](TrainingKernelGeometrySubset& subset,
                                 const std::vector<Index_t>& obs_rows,
                                 const std::vector<Index_t>& obs_cols) -> bool {
        subset.clear();
        if (obs_rows.empty() || obs_cols.empty()) {
            subset.valid = true;
            return true;
        }
        // When this rank owns the entire observation set on both axes (np=1,
        // and any full-owning rank) the subset is built on exactly the full
        // geometry's coordinates, so the shared distance and every block are
        // bit-for-bit identical to the full geometry's. Reuse them (the
        // (m,n) shape via transpose) instead of recomputing dist_at +
        // per-pair derivatives. The geometry is a deterministic function of
        // the coordinates, so this is bit-identical; np>1 partial subsets
        // skip the reuse and rebuild as before.
        const auto is_full_obs = [&](const std::vector<Index_t>& inds) {
            if (static_cast<Index_t>(inds.size()) != out.num_repetitive_indices)
                return false;
            for (std::size_t i = 0; i < inds.size(); ++i)
                if (inds[i] != static_cast<Index_t>(i)) return false;
            return true;
        };
        const bool diag_reusable_from_full =
            is_full_obs(obs_rows) && is_full_obs(obs_cols);
        FieldMatrixd x_loc_0_rows, x_loc_0_cols;
        build_obs_subset(0, obs_rows, x_loc_0_rows);
        build_obs_subset(0, obs_cols, x_loc_0_cols);

        // Shared distance for this rank's (rows × cols) shape.
        if (diag_reusable_from_full) {
            subset.shared_distance_neg_per_pt = out.shared_distance_neg_per_pt;
        } else {
            FieldMatrixd unit_length_scale(1,
                                           sexpat_cov_func->getConfInfo().n_pt);
            unit_length_scale.setOnes();
            aux::Distance distance_calc;
            std::vector<FieldMatrixd> dist_pt;
            distance_calc.dist_at_vec(x_loc_0_rows, x_loc_0_cols,
                                      sexpat_cov_func->getConfInfo(),
                                      unit_length_scale, dist_pt);
            if (dist_pt.size() !=
                static_cast<std::size_t>(sexpat_cov_func->getConfInfo().n_pt)) {
                return false;
            }
            subset.shared_distance_neg_per_pt.resize(dist_pt.size());
            for (std::size_t pt = 0; pt < dist_pt.size(); ++pt) {
                subset.shared_distance_neg_per_pt[pt] = -dist_pt[pt];
            }
        }
        subset.n_rows = static_cast<Index_t>(obs_rows.size());
        subset.n_cols = static_cast<Index_t>(obs_cols.size());

        FieldMatrixIdx ds1(1, 1), ds2(1, 1);
        // Kff at (0, 0) -- block value uses shared kernel directly; we
        // store an empty-derivatives placeholder block so find((0, 0))
        // returns a valid entry.
        {
            TrainingKernelGeometryBlock b;
            b.block_n = 0;
            b.block_m = 0;
            b.derivative_options = 0;
            if (!sexpat_cov_func->buildCrossBlockDerivativesOnly(
                    x_loc_0_rows, x_loc_0_cols, /*derivative_options=*/0, ds1,
                    ds2, b.geometry)) {
                return false;
            }
            subset.blocks.push_back(std::move(b));
        }
        FieldMatrixd x_loc_1_rows, x_loc_1_cols, x_loc_2_rows, x_loc_2_cols;
        for (Index_t n = 0; n < out.uDdim.size(); ++n) {
            ds1(0, 0) = static_cast<Index_t>(out.uDdim[n]);
            build_obs_subset(ds1(0, 0), obs_rows, x_loc_1_rows);
            build_obs_subset(ds1(0, 0), obs_cols, x_loc_1_cols);

            // Kdf at (block_n, 0): reuse the full geometry's identical block
            // when this rank owns the whole obs set on both axes.
            {
                TrainingKernelGeometryBlock b;
                b.block_n = ds1(0, 0);
                b.block_m = 0;
                b.derivative_options = OptionsForGradCalculation::D1;
                bool reused = false;
                if (diag_reusable_from_full) {
                    const auto it = out.block_index_by_nm.find({ds1(0, 0), 0});
                    if (it != out.block_index_by_nm.end() &&
                        out.blocks[it->second].derivative_options ==
                            b.derivative_options) {
                        b.geometry = out.blocks[it->second].geometry;
                        reused = true;
                    }
                }
                if (!reused &&
                    !build_derivative_geometry(x_loc_1_rows, x_loc_0_cols,
                                               OptionsForGradCalculation::D1,
                                               ds1, ds2, b.geometry)) {
                    return false;
                }
                subset.blocks.push_back(std::move(b));
            }
            // D at (block_n, block_n): reuse the full geometry's identical
            // diagonal block when this rank owns the whole obs set on both
            // axes (bit-identical copy, skips a rebuild); otherwise build.
            {
                TrainingKernelGeometryBlock b;
                b.block_n = ds1(0, 0);
                b.block_m = ds1(0, 0);
                b.derivative_options = OptionsForGradCalculation::D1 |
                                       OptionsForGradCalculation::D2 |
                                       OptionsForGradCalculation::D12;
                bool reused = false;
                if (diag_reusable_from_full) {
                    const auto it =
                        out.block_index_by_nm.find({ds1(0, 0), ds1(0, 0)});
                    if (it != out.block_index_by_nm.end() &&
                        out.blocks[it->second].derivative_options ==
                            b.derivative_options) {
                        b.geometry = out.blocks[it->second].geometry;
                        reused = true;
                    }
                }
                if (!reused &&
                    !build_derivative_geometry(x_loc_1_rows, x_loc_1_cols,
                                               b.derivative_options, ds1, ds1,
                                               b.geometry)) {
                    return false;
                }
                subset.blocks.push_back(std::move(b));
            }
            // Kdf2 at (n, m) and (m, n) for m > n. The permuted gradient
            // walk hits both shapes: (df_rows, dg_cols) for (n, m) and
            // (dg_rows, df_cols) for (m, n). Build both so dispatch covers
            // every block.
            for (Index_t m = n + 1; m < out.uDdim.size(); ++m) {
                ds2(0, 0) = static_cast<Index_t>(out.uDdim[m]);
                build_obs_subset(ds2(0, 0), obs_rows, x_loc_2_rows);
                build_obs_subset(ds2(0, 0), obs_cols, x_loc_2_cols);
                {
                    TrainingKernelGeometryBlock b;
                    b.block_n = ds1(0, 0);
                    b.block_m = ds2(0, 0);
                    b.derivative_options = OptionsForGradCalculation::D1 |
                                           OptionsForGradCalculation::D2 |
                                           OptionsForGradCalculation::D12;
                    bool reused = false;
                    if (diag_reusable_from_full) {
                        const auto it =
                            out.block_index_by_nm.find({ds1(0, 0), ds2(0, 0)});
                        if (it != out.block_index_by_nm.end() &&
                            out.blocks[it->second].derivative_options ==
                                b.derivative_options) {
                            b.geometry = out.blocks[it->second].geometry;
                            reused = true;
                        }
                    }
                    if (!reused &&
                        !build_derivative_geometry(x_loc_1_rows, x_loc_2_cols,
                                                   b.derivative_options, ds1,
                                                   ds2, b.geometry)) {
                        return false;
                    }
                    subset.blocks.push_back(std::move(b));
                }
                {
                    TrainingKernelGeometryBlock b;
                    b.block_n = ds2(0, 0);
                    b.block_m = ds1(0, 0);
                    b.derivative_options = OptionsForGradCalculation::D1 |
                                           OptionsForGradCalculation::D2 |
                                           OptionsForGradCalculation::D12;
                    // (m,n) is the transpose of the full geometry's (n,m)
                    // block: dist(m,n)=dist(n,m)^T, and the first/second
                    // derivative roles swap with the row/col axes, so
                    // d1(m,n)=d2(n,m)^T, d2(m,n)=d1(n,m)^T, d12(m,n)=
                    // d12(n,m)^T. The kernel is symmetric so this equals a
                    // rebuild bit-for-bit. Only fires when this rank owns
                    // the full obs set on both axes.
                    bool reused = false;
                    if (diag_reusable_from_full) {
                        const auto it =
                            out.block_index_by_nm.find({ds1(0, 0), ds2(0, 0)});
                        if (it != out.block_index_by_nm.end() &&
                            out.blocks[it->second].derivative_options ==
                                b.derivative_options) {
                            const auto& src = out.blocks[it->second].geometry;
                            auto transpose_vec =
                                [](const std::vector<FieldMatrixd>& in,
                                   std::vector<FieldMatrixd>& dst) {
                                    dst.resize(in.size());
                                    for (std::size_t p = 0; p < in.size(); ++p)
                                        dst[p] = in[p].transpose();
                                };
                            b.geometry.derivative_options =
                                src.derivative_options;
                            transpose_vec(src.distance, b.geometry.distance);
                            transpose_vec(src.d2, b.geometry.d1);
                            transpose_vec(src.d1, b.geometry.d2);
                            transpose_vec(src.d12, b.geometry.d12);
                            b.geometry.valid = src.valid;
                            reused = true;
                        }
                    }
                    if (!reused &&
                        !build_derivative_geometry(x_loc_2_rows, x_loc_1_cols,
                                                   b.derivative_options, ds2,
                                                   ds1, b.geometry)) {
                        return false;
                    }
                    subset.blocks.push_back(std::move(b));
                }
            }
        }
        subset.block_index_by_nm.clear();
        for (std::size_t i = 0; i < subset.blocks.size(); ++i) {
            const auto& blk = subset.blocks[i];
            subset.block_index_by_nm[{blk.block_n, blk.block_m}] = i;
        }
        subset.valid = true;
        return true;
    };
    if (!fill_subset(out.rows_cols, owned_obs_rows, owned_obs_cols) ||
        !fill_subset(out.cols_rows, owned_obs_cols, owned_obs_rows)) {
        return false;
    }
    out.has_per_rank_subset = true;
#endif

    out.valid = true;
    return true;
}

void GaussianProcessRegression::evaluateTrainingCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix,
    bool serial_per_rank)
{
    ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
    Index_t n = (Index_t)x.rows();
    Eigen::VectorXd uDdim;  // unique derivatives' dimensions
    EigenMatrix Ktemp;

    // The per-block assembly below walks every (block_n, block_m) pair and
    // recomputes dist_at plus its exp() for each one, over coordinates that
    // assembleMatrixOfRepetitiveCoordinates replicated IDENTICALLY across
    // all D+1 blocks -- only the appended dimension tag differs. The
    // geometry route builds that shared content once and applies it
    // elementwise per block, which is the same saving the hyperparameter
    // sweep already takes through INLA and the gradient path. Leaving the
    // rematerialize on the per-block route cost roughly a second of wall
    // per training row on the Baker board, which is where the surrogate
    // spent the time it saved on true forces.
    TrainingKernelGeometry shared_geometry;
    if (sexpat_cov_func != nullptr &&
        prepareTrainingKernelGeometry(x, x_ind, shared_geometry) &&
        evaluateTrainingCovarianceMatrixFromGeometry(
            shared_geometry, x, x_ind, cov_matrix, serial_per_rank)) {
        return;
    }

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
        // Public dense assembly contract: every rank receives the same
        // covariance matrix. The direct Cholesky path uses
        // decomposeCovarianceMatrixScalapack and bypasses this dense API.
        auto& _st = linalg::DistributedState::instance();
        const int tile_size = static_cast<int>(x_ind.maxCoeff()) + 1;
        _st.initialize(tile_size);
        applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp,
                                false /* no reduce */);

        // Reduce the one-owner-per-block sexpat partials BEFORE the
        // constant block and noise diagonal: every Ktemp entry then has
        // exactly one contributor, so the disjoint Allreduce is exact
        // and the subsequent rank-local const + lik adds reproduce the
        // single-rank assembly order (const, sexpat, lik) bit-for-bit
        // at every rank count.
        if (_st.nprocs() > 1) {
            linalg::disjoint_sum_bcast(Ktemp.data(),
                                       static_cast<int>(Ktemp.size()));
            ++distributed_training_covariance_assemblies_for_testing_;
        }
        addConstantCovarianceBlock(const_cov_fun.get(), x_ind, x_ind,
                                   cov_matrix);
        cov_matrix.noalias() += Ktemp;
        FieldMatrixd C_lik;
        lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
        cov_matrix += C_lik;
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
    const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix, bool serial_per_rank)
{
    ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
    if (!geom.valid || geom.n != x.rows() || sexpat_cov_func == nullptr) {
        return false;
    }
    const Index_t n = static_cast<Index_t>(x.rows());
    cov_matrix.resize(n, n);
    cov_matrix.setZero();

    EigenMatrix Ktemp;
#ifdef GPR_LINALG_SCALAPACK
    auto& _st = linalg::DistributedState::instance();
    // serial_per_rank callers assemble rank-locally and must not touch
    // BLACS: initialize() rebuilds the grid whenever the requested block
    // size differs from the live one, and that drops the cached Cholesky
    // factor. A query side carries one channel per configuration, so it
    // requests a block size of 1 against a training grid tiled by D+1 and
    // would destroy a factor the caller still needs.
    if (!serial_per_rank) {
        const int tile_size = static_cast<int>(x_ind.maxCoeff()) + 1;
        _st.initialize(tile_size);
    }
    if (!assembleSexpatCovFromGeometry(*this, geom, *sexpat_cov_func, x_ind,
                                       Ktemp, /*do_reduce=*/false,
                                       serial_per_rank)) {
        return false;
    }
    // Reduce the one-owner-per-block sexpat partials BEFORE the
    // constant block and noise diagonal: disjoint support keeps the
    // Allreduce exact, and the rank-local const + lik adds reproduce
    // the single-rank assembly order bit-for-bit at every rank count.
    if (!serial_per_rank && _st.nprocs() > 1) {
        linalg::disjoint_sum_bcast(Ktemp.data(),
                                   static_cast<int>(Ktemp.size()));
    }
    addConstantCovarianceBlock(const_cov_fun.get(), x_ind, x_ind, cov_matrix);
    cov_matrix.noalias() += Ktemp;
    FieldMatrixd C_lik;
    lik_gaussian->evaluateTrainingCovarianceMatrix(x, C_lik);
    cov_matrix += C_lik;
#else
    (void)serial_per_rank;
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
    if (log_training_geometry_) {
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

    // applyCrossCovarianceFunction's ownsBlock gating already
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
    const EigenMatrix& x1, const EigenMatrix& x2, const Eigen::VectorXd& x1_ind,
    const Eigen::VectorXd& x2_ind, std::vector<double>& cov_dist, int* desc)
{
    if (x1.rows() == 0 || x2.rows() == 0 || x1_ind.size() == 0 ||
        x2_ind.size() == 0) {
        cov_dist.clear();
        if (desc != nullptr) std::fill(desc, desc + 9, 0);
        return;
    }

    auto& st = linalg::DistributedState::instance();
    const Index_t obs_tile_size1 = static_cast<Index_t>(x1_ind.maxCoeff()) + 1;
    const Index_t obs_tile_size2 = static_cast<Index_t>(x2_ind.maxCoeff()) + 1;
    st.initialize(static_cast<int>(obs_tile_size1));

    const int m = static_cast<int>(x1.rows());
    const int n = static_cast<int>(x2.rows());
    gpr::assertMsg(
        obs_tile_size1 > 0 && obs_tile_size2 > 0 && m % obs_tile_size1 == 0 &&
            n % obs_tile_size2 == 0,
        "ScaLAPACK cross-covariance assembly requires observation blocks");

    st.make_desc(m, n, desc);
    const int local_rows = st.local_rows(m);
    cov_dist.assign(static_cast<size_t>(local_rows) * st.local_cols(n), 0.0);

    const Index_t n_obs1 = static_cast<Index_t>(m) / obs_tile_size1;
    const Index_t n_obs2 = static_cast<Index_t>(n) / obs_tile_size2;
    const Eigen::VectorXd tile_ind1 = x1_ind.head(obs_tile_size1);
    const Eigen::VectorXd tile_ind2 = x2_ind.head(obs_tile_size2);
    Eigen::VectorXd tile_uDdim1, tile_uDdim2;
    extractUniqueIndices(tile_ind1, tile_uDdim1);
    extractUniqueIndices(tile_ind2, tile_uDdim2);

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

    EigenMatrix tile_cov;
    EigenMatrix tile_temp;
    for (Index_t obs_i = 0; obs_i < n_obs1; ++obs_i) {
        const int row_start = static_cast<int>(obs_i * obs_tile_size1);
        const EigenMatrix x_tile_i = x1.middleRows(row_start, obs_tile_size1);

        for (Index_t obs_j = 0; obs_j < n_obs2; ++obs_j) {
            const int col_start = static_cast<int>(obs_j * obs_tile_size2);
            if (!owns_any_entry(row_start, obs_tile_size1, col_start,
                                obs_tile_size2))
                continue;

            const EigenMatrix x_tile_j =
                x2.middleRows(col_start, obs_tile_size2);
            tile_cov.resize(obs_tile_size1, obs_tile_size2);
            tile_cov.setZero();

            applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind1,
                                         tile_uDdim1, tile_ind2, tile_uDdim2,
                                         *sexpat_cov_func, tile_temp, false);
            tile_cov.noalias() += tile_temp;
            addConstantCovarianceBlock(const_cov_fun.get(), tile_ind1,
                                       tile_ind2, tile_cov);

            for (Index_t local_j = 0; local_j < obs_tile_size2; ++local_j) {
                const int global_j = col_start + static_cast<int>(local_j);
                for (Index_t local_i = 0; local_i < obs_tile_size1; ++local_i) {
                    const int global_i = row_start + static_cast<int>(local_i);
                    if (!st.owns_global_entry(global_i, global_j)) continue;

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
    double& quad_accum, bool transpose_field, bool accumulate_quad)
{
    const EigenMatrix* trace_probe_W = hutch_trace_W_;
    const EigenMatrix* trace_probe_Z = hutch_trace_Z_;
    const EigenMatrix* hssvd_trace_basis = hssvd_trace_basis_;
    const EigenMatrix* hssvd_trace_weighted_basis = hssvd_trace_weighted_basis_;
    Index_t Ddim1_rows = (Index_t)ind_Ddim1.rows();
    Index_t Ddim2_rows = (Index_t)ind_Ddim2.rows();
    Index_t num_rep_Ddim1 = Ddim1_rows / (ind_Ddim1(Ddim1_rows - 1) + 1);
    Index_t num_rep_Ddim2 = Ddim2_rows / (ind_Ddim2(Ddim2_rows - 1) + 1);

    Index_t i_start = row_val * num_rep_Ddim1;
    Index_t j_start = col_val * num_rep_Ddim2;
    Index_t block_rows = num_rep_Ddim1;
    Index_t block_cols = num_rep_Ddim2;

    const bool hutchinson =
        trace_probe_W != nullptr && trace_probe_Z != nullptr;
    const bool hssvd_trace =
        hssvd_trace_basis != nullptr && hssvd_trace_weighted_basis != nullptr &&
        (hssvd_trace_inv_noise_ > 0.0 || hssvd_trace_direct_inverse_) &&
        hssvd_trace_basis->rows() >= i_start + block_rows &&
        hssvd_trace_weighted_basis->rows() >= j_start + block_cols &&
        hssvd_trace_basis->cols() == hssvd_trace_weighted_basis->cols();

    // Stochastic trace term: sum_j (W_block.col(j))^T field_block
    // (Z_block.col(j)) accumulated over blocks. With M = field_block *
    // Z_block (block_rows x m) this is the Frobenius inner product
    // <W_block, M>. The quadratic term below is byte-identical to the exact
    // path -- only the trace contribution is swapped.
    auto trace_probe_contrib = [&](const auto& field_block) -> double {
        const Eigen::Index m = trace_probe_W->cols();
        const auto W_block = trace_probe_W->block(i_start, 0, block_rows, m);
        const auto Z_block = trace_probe_Z->block(j_start, 0, block_cols, m);
        return (W_block.array() * (field_block * Z_block).array()).sum();
    };

    auto hssvd_trace_contrib = [&](const auto& field_block) -> double {
        double diagonal_trace = 0.0;
        if (i_start == j_start && block_rows == block_cols) {
            diagonal_trace = field_block.trace();
        }
        const Eigen::Index rank = hssvd_trace_basis->cols();
        const auto U_block =
            hssvd_trace_basis->block(i_start, 0, block_rows, rank);
        const auto Urho_block =
            hssvd_trace_weighted_basis->block(j_start, 0, block_cols, rank);
        const double projected_trace =
            (U_block.array() * (field_block * Urho_block).array()).sum();
        if (hssvd_trace_direct_inverse_) return projected_trace;
        return hssvd_trace_inv_noise_ * (diagonal_trace - projected_trace);
    };

    auto accumulate_from_block = [&](const auto& field_block) {
        if (hssvd_trace) {
            trace_accum += hssvd_trace_contrib(field_block);
        } else if (hutchinson) {
            trace_accum += trace_probe_contrib(field_block);
        } else {
            const auto inv_block =
                invC.block(i_start, j_start, block_rows, block_cols);
            trace_accum += (inv_block.array() * field_block.array()).sum();
        }
        if (accumulate_quad) {
            const auto b_row = b.segment(i_start, block_rows);
            const auto b_col = b.segment(j_start, block_cols);
            quad_accum += b_row.dot(field_block * b_col);
        }
    };

    if (!transpose_field) {
        const auto field_block = field.block(0, 0, block_rows, block_cols);
        accumulate_from_block(field_block);
    } else {
        const auto field_block =
            field.block(0, 0, block_cols, block_rows).transpose();
        accumulate_from_block(field_block);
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
    // Index_t is unsigned, so cols() - 1 on an empty matrix wraps to
    // 4294967295 and feeds that to block() and conservativeResize().
    if (matrix.cols() == 0) return;
    const Eigen::Index num_rows = matrix.rows();
    const Eigen::Index num_cols = matrix.cols() - 1;
    const Eigen::Index ind = static_cast<Eigen::Index>(column_ind);
    if (ind > num_cols) return;

    if (ind < num_cols)
        matrix.block(0, ind, num_rows, num_cols - ind) =
            matrix.block(0, ind + 1, num_rows, num_cols - ind);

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
