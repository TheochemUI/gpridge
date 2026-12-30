// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Covariance matrix assembly: full training kernel, train-vs-query
// kernel, distributed tile assembly, plus the supporting helpers
// (assignBlockToMatrix, accumulateBlockContribution,
// extractCoordinatesByIndex, removeColumn, extractUniqueIndices).

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../auxiliary/InverseDistanceDescriptor.h"
#include "../../covariance_functions/KernelOperator.h"
#include "../../linalg/CompensatedSum.h"
#include "../../linalg/LinalgThreads.h"
#include "../../linalg/MemoryBudget.h"
#include "../../linalg/MpiCollectives.h"
#include "../../linalg/TileParallel.h"
#include "../BlockOwnership.h"
#include "../GaussianProcessRegression.h"
#include "../PhaseTimers.h"
#include "Helpers.h"
#include "KernelGeometryIdentity.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#endif

#include <Eigen/Core>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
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
namespace {
struct ObservationChannelBlock {
    Eigen::Index start;
    Eigen::Index count;
};

// Sorted channel values identify contiguous blocks. Missing derivative
// components do not reserve rows in the assembled observation matrix.
ObservationChannelBlock observationChannelBlock(const Eigen::VectorXd& indices,
                                                Index_t channel)
{
    if (indices.size() == 0) return {0, 0};
    const double value = static_cast<double>(channel);
    const double* begin = indices.data();
    const double* end = begin + indices.size();
    const double* first = std::lower_bound(begin, end, value);
    const double* last = std::upper_bound(first, end, value);
    return {first - begin, last - first};
}

/// Half of this rank's allocation headroom leaves room for fit workspaces.
/// An exhausted measured limit differs from an unavailable measurement.
linalg::AvailableMemory geometryCacheBudgetBytes(int sharing_ranks)
{
    auto budget = linalg::availableHostBudget();
    if (budget) *budget = *budget / 2 / std::max(1, sharing_ranks);
    return budget;
}
}  // namespace
}  // namespace

bool buildFactoredTrainingGeometry(const AtomsConfiguration& conf_info,
                                   const FieldMatrixd& x_loc,
                                   FactoredTrainingGeometry& out,
                                   double far_field_radius)
{
    out = FactoredTrainingGeometry{};
    const Index_t n_conf = static_cast<Index_t>(x_loc.rows());
    const Index_t n_coord =
        3 * static_cast<Index_t>(conf_info.atoms_mov.type.size());
    if (n_conf == 0 || n_coord == 0 || x_loc.cols() < n_coord ||
        conf_info.n_pt == 0)
        return false;
    const std::vector<int> fpt = InverseDistanceDescriptor::featurePairtypes(
        conf_info, far_field_radius);
    const Index_t d_feat = static_cast<Index_t>(fpt.size());
    if (d_feat <= 0) return false;
    out.n_pt = conf_info.n_pt;
    out.features_by_pt.assign(static_cast<std::size_t>(conf_info.n_pt), {});
    for (Index_t f = 0; f < d_feat; ++f) {
        const int pt = fpt[static_cast<std::size_t>(f)];
        if (pt < 0 || static_cast<Index_t>(pt) >= conf_info.n_pt) return false;
        out.features_by_pt[static_cast<std::size_t>(pt)].push_back(f);
    }
    out.Q.resize(n_conf, d_feat);
    out.J.assign(static_cast<std::size_t>(n_coord),
                 EigenMatrix::Zero(n_conf, d_feat));
    Eigen::VectorXd phi;
    EigenMatrix J_phi;
    for (Index_t i = 0; i < n_conf; ++i) {
        Coord xi(1, n_coord);
        xi.row(0) = x_loc.block(i, 0, 1, n_coord);
        InverseDistanceDescriptor::computeWithJacobian(xi, conf_info, phi,
                                                       J_phi, far_field_radius);
        if (phi.size() != d_feat || J_phi.rows() != d_feat ||
            J_phi.cols() != n_coord || !phi.allFinite() || !J_phi.allFinite()) {
            return false;
        }
        out.Q.row(i) = phi.transpose();
        for (Index_t d = 0; d < n_coord; ++d) {
            out.J[static_cast<std::size_t>(d)].row(i) =
                J_phi.col(d).transpose();
        }
    }
    out.valid = true;
    return true;
}

bool buildCrossBlockDerivativesFactored(const FactoredTrainingGeometry& factors,
                                        Index_t block_n, Index_t block_m,
                                        uint8_t derivative_options,
                                        SexpatCF::CrossBlockGeometry& out)
{
    out = SexpatCF::CrossBlockGeometry{};
    out.derivative_options = derivative_options;
    if (!factors.valid || derivative_options == 0) {
        out.valid = derivative_options == 0;
        return out.valid;
    }
    // Block dimension values count the energy block as 0; coordinate d of
    // the Jacobian is dimension value d + 1.
    const Index_t n_dims = static_cast<Index_t>(factors.J.size());
    const bool want_d2 =
        (derivative_options & OptionsForGradCalculation::D2) != 0;
    const bool want_d12 =
        (derivative_options & OptionsForGradCalculation::D12) != 0;
    if (block_n == 0 || block_n - 1 >= n_dims ||
        ((want_d2 || want_d12) && (block_m == 0 || block_m - 1 >= n_dims))) {
        return false;
    }
    const Index_t dn = block_n - 1;
    const Index_t dm = block_m - 1;
    const EigenMatrix& Jn = factors.J[static_cast<std::size_t>(dn)];
    const EigenMatrix* Jm = (want_d2 || want_d12)
                                ? &factors.J[static_cast<std::size_t>(dm)]
                                : nullptr;
    const Index_t n_conf = factors.Q.rows();
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(n_conf);
    out.d1.assign(static_cast<std::size_t>(factors.n_pt), FieldMatrixd());
    if (want_d2)
        out.d2.assign(static_cast<std::size_t>(factors.n_pt), FieldMatrixd());
    if (want_d12)
        out.d12.assign(static_cast<std::size_t>(factors.n_pt), FieldMatrixd());
    for (Index_t pt = 0; pt < factors.n_pt; ++pt) {
        const auto& F = factors.features_by_pt[static_cast<std::size_t>(pt)];
        const Index_t nf = static_cast<Index_t>(F.size());
        EigenMatrix Qf(n_conf, nf), Jnf(n_conf, nf),
            Jmf(n_conf, want_d2 || want_d12 ? nf : 0);
        for (Index_t k = 0; k < nf; ++k) {
            Qf.col(k) = factors.Q.col(F[static_cast<std::size_t>(k)]);
            Jnf.col(k) = Jn.col(F[static_cast<std::size_t>(k)]);
            if (Jm) Jmf.col(k) = Jm->col(F[static_cast<std::size_t>(k)]);
        }
        const Eigen::VectorXd cn = (Jnf.array() * Qf.array()).rowwise().sum();
        // Convention of buildCrossBlockDerivativesOnly (measured against
        // the walked blocks in FactoredBlockDerivativesMatchTheWalkedGeometry):
        // the stored fields are twice the pair-type derivatives, d1 and d2
        // (d1, d2 with the sign of the derivative, d12 with that sign too).
        out.d1[static_cast<std::size_t>(pt)] =
            4.0 * cn * ones.transpose() - 4.0 * Jnf * Qf.transpose();
        if (want_d2) {
            const Eigen::VectorXd cm =
                (Jmf.array() * Qf.array()).rowwise().sum();
            out.d2[static_cast<std::size_t>(pt)] =
                4.0 * ones * cm.transpose() - 4.0 * Qf * Jmf.transpose();
        }
        if (want_d12) {
            out.d12[static_cast<std::size_t>(pt)] =
                -4.0 * Jnf * Jmf.transpose();
        }
    }
    out.valid = true;
    return true;
}

namespace {
bool trainingBlockGeometryUsable(const TrainingKernelGeometry& geometry,
                                 const TrainingKernelGeometryBlock& block)
{
    const auto& stored = block.geometry;
    if (stored.valid) return true;
    // Streamed derivatives may be absent: the factors or coordinates supply
    // them. An invalid populated descriptor still rejects the whole fit.
    return geometry.streamed && block.derivative_options != 0 &&
           stored.derivative_options == 0 && stored.distance.empty() &&
           stored.d1.empty() && stored.d2.empty() && stored.d12.empty();
}
}  // namespace

const SexpatCF::CrossBlockGeometry* resolveTrainingBlockGeometry(
    const SexpatCF& covariance, const TrainingKernelGeometry& geom,
    const TrainingKernelGeometryBlock& block,
    SexpatCF::CrossBlockGeometry& scratch)
{
    if (!trainingBlockGeometryUsable(geom, block)) return nullptr;
    if (!geom.streamed || block.derivative_options == 0) {
        return &block.geometry;
    }
    const auto dim_block = [&](Index_t dim) -> const FieldMatrixd* {
        if (dim >= static_cast<Index_t>(geom.x_loc_by_dim.size()) ||
            geom.x_loc_by_dim[static_cast<std::size_t>(dim)].size() == 0) {
            return nullptr;
        }
        return &geom.x_loc_by_dim[static_cast<std::size_t>(dim)];
    };
    const FactoredTrainingGeometry* factors = &geom.factors;
    if (!factors->valid && geom.lazy_factors) {
        auto& cached = *geom.lazy_factors;
        std::call_once(cached.initialize, [&] {
            (void)buildFactoredTrainingGeometry(
                cached.configuration, cached.coordinates, cached.factors,
                cached.far_field_radius);
        });
        factors = &cached.factors;
    }
    if (factors->valid) {
        return buildCrossBlockDerivativesFactored(
                   *factors, block.block_n, block.block_m,
                   block.derivative_options, scratch)
                   ? &scratch
                   : nullptr;
    }
    const FieldMatrixd* x1 = dim_block(block.block_n);
    const FieldMatrixd* x2 = dim_block(block.block_m);
    if (x1 == nullptr || x2 == nullptr) return nullptr;
    FieldMatrixIdx dims1(1, 1), dims2(1, 1);
    dims1(0, 0) = block.block_n;
    dims2(0, 0) = block.block_m;
    if (!geom.shared_coordinates)
        return covariance.buildCrossBlockGeometry(
                   *x1, *x2, block.derivative_options, dims1, dims2, scratch)
                   ? &scratch
                   : nullptr;
    if (!covariance.buildCrossBlockDerivativesOnly(
            *x1, *x2, block.derivative_options, dims1, dims2, scratch)) {
        return nullptr;
    }
    return &scratch;
}

namespace {
bool activeLogParameters(SexpatCF* kernel, const Eigen::VectorXd& theta,
                         const std::vector<bool>& active,
                         const std::vector<Eigen::Index>& derivatives,
                         Eigen::VectorXd& result)
{
    if (kernel == nullptr || kernel->usesManifoldChart()) return false;
    const Eigen::Index count = kernel->getLengthScaleRef().size();
    if (count <= 0 || theta.size() != count + 1 ||
        active.size() != static_cast<std::size_t>(count) || !theta.allFinite())
        return false;
    const double amplitude = std::exp(theta(0));
    if (!(amplitude > 0.0) || !std::isfinite(amplitude)) return false;
    for (const auto index: derivatives)
        if (index <= 0 || index > count || !active[index - 1]) return false;
    result = theta;
    for (Eigen::Index index = 0; index < count; ++index) {
        if (!active[index]) {
            // Infinite length gives the exact zero weight in the SE metric.
            result(index + 1) = std::numeric_limits<double>::infinity();
        } else if (!std::isfinite(std::exp(-2.0 * theta(index + 1)))) {
            return false;
        }
    }
    return true;
}

/// The pair-local tiles cover the training layout when every configuration
/// carries its energy and all D gradient channels, in the order
/// assembleMatrixOfRepetitiveCoordinates lays them out.
[[nodiscard]] bool pairLocalCoversGeometry(const TrainingKernelGeometry& geom)
{
    if (!geom.shared_coordinates) return false;
    const auto& local = geom.pair_local;
    // uDdim lists the gradient channels 1..D; the energy channel 0 is
    // implicit.
    if (!local.valid || local.n_conf != geom.num_repetitive_indices ||
        geom.n != local.n_conf * (local.dof + 1) ||
        geom.uDdim.size() != local.dof)
        return false;
    for (Eigen::Index k = 0; k < geom.uDdim.size(); ++k)
        if (static_cast<Eigen::Index>(geom.uDdim(k)) != k + 1) return false;
    return true;
}

/// Assembles the training covariance (and, on request, its derivative
/// matrices or their contractions with a weight) from the pair-local
/// tiles. Every rank produces the whole matrix.
[[nodiscard]] bool assemblePairLocalCovariance(
    linalg::BackendContext& workspace, const pairlocal::Geometry& local,
    const pairlocal::Weights& weights, EigenMatrix& Ktemp,
    std::vector<EigenMatrix>* covariance_derivatives,
    const std::vector<Eigen::Index>* derivative_indices,
    const EigenMatrix* contraction_weight, Eigen::VectorXd* contractions,
    bool do_reduce, bool serial_per_rank,
    const std::vector<Index_t>* placement = nullptr)
{
    if (local.n_conf < 0 || local.dof < 0) return false;
    const Index_t n_conf = static_cast<Index_t>(local.n_conf);
    const Index_t tile = static_cast<Index_t>(local.dof) + 1;
    // Index_t is uint32. A wrapped n_conf * tile becomes a small matrix
    // and the channel scatter then writes past it.
    if (tile == 0 || n_conf > std::numeric_limits<Index_t>::max() / tile)
        return false;
    const Index_t n = n_conf * tile;
    const std::size_t n_tiles = static_cast<std::size_t>(n_conf) *
                                (static_cast<std::size_t>(n_conf) + 1) / 2;
    const auto context =
        serial_per_rank ? linalg::MpiContext::local() : workspace.mpi();
    const auto rank = static_cast<std::size_t>(context.rank);
    const auto ranks = static_cast<std::size_t>(context.nprocs);
    const std::size_t owned =
        rank < n_tiles ? 1 + (n_tiles - 1 - rank) / ranks : 0;
    const auto tile_pair = [&](std::size_t index, Index_t& i, Index_t& j) {
        // Lower triangle numbered row by row: (0,0), (1,0), (1,1), ...
        Index_t row = static_cast<Index_t>(
            (std::sqrt(8.0 * static_cast<double>(index) + 1.0) - 1.0) / 2.0);
        while (static_cast<std::size_t>(row) * (row + 1) / 2 > index)
            --row;
        while (static_cast<std::size_t>(row + 1) * (row + 2) / 2 <= index)
            ++row;
        i = row;
        j = static_cast<Index_t>(index -
                                 static_cast<std::size_t>(row) * (row + 1) / 2);
    };
    if (contractions != nullptr) {
        if (contraction_weight == nullptr || derivative_indices == nullptr ||
            contraction_weight->rows() != n || contraction_weight->cols() != n)
            return false;
        Ktemp.resize(0, 0);
        const Eigen::Index parameter_count =
            pairlocal::TileEvaluator(local, weights).parameterCount();
        for (const auto parameter: *derivative_indices)
            if (parameter <= 0 || parameter >= parameter_count) return false;
        const int thread_budget =
            std::max(1, std::max(workspace.local().concurrency(),
                                 linalg::tileThreadCount().load()));
        const std::size_t workers =
            std::min(owned, static_cast<std::size_t>(thread_budget));
        // Each pair owns two columns, retaining the direct and transposed
        // products separately so the final sum follows the serial order.
        Eigen::MatrixXd products = Eigen::MatrixXd::Zero(
            parameter_count, static_cast<Eigen::Index>(2 * n_tiles));
        const double* weight = contraction_weight->data();
        // Channel stride is n_conf * n. Both factors fit in Index_t, but
        // the product does not: j * n and n_conf * n wrap to the wrong
        // address while the n-by-n weight check still passes.
        const Eigen::Index row_stride = static_cast<Eigen::Index>(n_conf);
        const Eigen::Index n_index = static_cast<Eigen::Index>(n);
        const Eigen::Index col_stride = row_stride * n_index;
        PhaseTimers::pair_contraction_tiles.fetch_add(
            owned, std::memory_order_relaxed);
        const auto run_contraction_worker = [&](long worker) {
            pairlocal::TileEvaluator evaluator(local, weights);
            Eigen::VectorXd part;
            for (std::size_t position = static_cast<std::size_t>(worker);
                 position < owned; position += workers) {
                const std::size_t index = rank + position * ranks;
                Index_t i = 0, j = 0;
                tile_pair(index, i, j);
                evaluator.prepare(i, j);
                const Eigen::Index direct =
                    static_cast<Eigen::Index>(i) +
                    static_cast<Eigen::Index>(j) * n_index;
                evaluator.contract(weight + direct, row_stride, col_stride,
                                   /*lower_only=*/false, part);
                products.col(static_cast<Eigen::Index>(2 * index)) = part;
                if (i == j) continue;
                // <W_ji, dK_ij^T> through the transposed strides.
                const Eigen::Index transposed =
                    static_cast<Eigen::Index>(j) +
                    static_cast<Eigen::Index>(i) * n_index;
                evaluator.contract(weight + transposed, col_stride, row_stride,
                                   /*lower_only=*/false, part);
                products.col(static_cast<Eigen::Index>(2 * index + 1)) = part;
            }
        };
        if (workers > 1) {
            const linalg::ScopedSerialProducts serial_products;
            linalg::TilePool::instance().runWith(static_cast<int>(workers),
                                                 static_cast<long>(workers),
                                                 run_contraction_worker);
        } else if (workers == 1) {
            run_contraction_worker(0);
        }
        // Workers enter no collectives. Every entry has one owner, so this
        // reduction gathers values without changing their rounding order.
        for (Eigen::Index offset = 0; offset < products.size();) {
            const int count = static_cast<int>(std::min<Eigen::Index>(
                products.size() - offset, std::numeric_limits<int>::max()));
            linalg::disjoint_sum_bcast(products.data() + offset, count,
                                       context);
            offset += count;
        }
        std::vector<linalg::CompensatedSum> sums(
            static_cast<std::size_t>(parameter_count));
        for (std::size_t index = 0; index < n_tiles; ++index) {
            Index_t i = 0, j = 0;
            tile_pair(index, i, j);
            const auto column = static_cast<Eigen::Index>(2 * index);
            for (Eigen::Index p = 0; p < parameter_count; ++p)
                sums[static_cast<std::size_t>(p)].add(products(p, column));
            if (i == j) continue;
            for (Eigen::Index p = 0; p < parameter_count; ++p)
                sums[static_cast<std::size_t>(p)].add(products(p, column + 1));
        }
        contractions->resize(
            1 + static_cast<Eigen::Index>(derivative_indices->size()));
        (*contractions)(0) = sums[0].value();
        for (std::size_t k = 0; k < derivative_indices->size(); ++k) {
            const Eigen::Index parameter = (*derivative_indices)[k];
            (*contractions)(static_cast<Eigen::Index>(k) + 1) =
                sums[static_cast<std::size_t>(parameter)].value();
        }
        return contractions->allFinite();
    }
    if (placement != nullptr &&
        placement->size() != static_cast<std::size_t>(n))
        return false;
    Ktemp.setZero(n, n);
    std::vector<Eigen::Index> derivative_parameters;
    if (covariance_derivatives != nullptr) {
        if (derivative_indices == nullptr) return false;
        derivative_parameters = *derivative_indices;
        const Eigen::Index parameter_count =
            pairlocal::TileEvaluator(local, weights).parameterCount();
        for (const auto parameter: derivative_parameters)
            if (parameter <= 0 || parameter >= parameter_count) return false;
        covariance_derivatives->assign(1 + derivative_parameters.size(),
                                       EigenMatrix::Zero(n, n));
    }
    const int thread_budget =
        std::max(1, std::max(workspace.local().concurrency(),
                             linalg::tileThreadCount().load()));
    const std::size_t workers =
        std::min(owned, static_cast<std::size_t>(thread_budget));
    const auto run_tile_worker = [&](long worker) {
        pairlocal::TileEvaluator evaluator(local, weights);
        Eigen::MatrixXd block;
        // Row r of the channel-major layout lands at placement[r]; the
        // writes and their order are those of the unplaced assembly.
        const auto at = [&](Index_t row) {
            return placement != nullptr
                       ? (*placement)[static_cast<std::size_t>(row)]
                       : row;
        };
        const auto scatter = [&](const Eigen::MatrixXd& values,
                                 EigenMatrix& destination, Index_t i,
                                 Index_t j) {
            for (Index_t c = 0; c < tile; ++c) {
                for (Index_t cc = 0; cc < tile; ++cc) {
                    destination(at(c * n_conf + i), at(cc * n_conf + j)) =
                        values(c, cc);
                    destination(at(cc * n_conf + j), at(c * n_conf + i)) =
                        values(c, cc);
                }
            }
        };
        for (std::size_t position = static_cast<std::size_t>(worker);
             position < owned; position += workers) {
            const std::size_t index = rank + position * ranks;
            Index_t i = 0, j = 0;
            tile_pair(index, i, j);
            evaluator.prepare(i, j);
            evaluator.tile(0, block);
            scatter(block, Ktemp, i, j);
            for (std::size_t k = 0; k < derivative_parameters.size(); ++k) {
                const Eigen::Index parameter = derivative_parameters[k];
                evaluator.tile(parameter, block);
                scatter(block, (*covariance_derivatives)[k + 1], i, j);
            }
        }
    };
    if (workers > 1) {
        const linalg::ScopedSerialProducts serial_products;
        linalg::TilePool::instance().runWith(static_cast<int>(workers),
                                             static_cast<long>(workers),
                                             run_tile_worker);
    } else if (workers == 1) {
        run_tile_worker(0);
    }
    if (do_reduce) {
        // One rank owns each tile and its transpose. Summing zero-filled
        // partial matrices preserves every computed covariance value.
        const auto gather = [&](EigenMatrix& matrix) {
            for (Eigen::Index offset = 0; offset < matrix.size();) {
                const int count = static_cast<int>(std::min<Eigen::Index>(
                    matrix.size() - offset, std::numeric_limits<int>::max()));
                linalg::disjoint_sum_bcast(matrix.data() + offset, count,
                                           context);
                offset += count;
            }
        };
        gather(Ktemp);
        if (covariance_derivatives != nullptr)
            for (std::size_t k = 1; k < covariance_derivatives->size(); ++k)
                gather((*covariance_derivatives)[k]);
    }
    if (covariance_derivatives != nullptr)
        covariance_derivatives->front() = Ktemp;
    return true;
}

[[nodiscard]] bool assembleSexpatCovFromGeometry(
    GaussianProcessRegression& gpr, linalg::BackendContext& workspace,
    const TrainingKernelGeometry& geom, SexpatCF& sexpat_cf,
    const Eigen::VectorXd& ind_Ddim, EigenMatrix& Ktemp, bool do_reduce,
    bool serial_per_rank, const Eigen::VectorXd* supplied_theta = nullptr,
    std::vector<EigenMatrix>* covariance_derivatives = nullptr,
    const std::vector<Eigen::Index>* derivative_indices = nullptr,
    const EigenMatrix* contraction_weight = nullptr,
    Eigen::VectorXd* contractions = nullptr, bool* replicated = nullptr,
    const std::vector<Index_t>* placement = nullptr)
{
    const Index_t n = static_cast<Index_t>(geom.n);
    const bool contract_only = contractions != nullptr;
    if (placement != nullptr && contract_only) return false;
    if (replicated != nullptr) *replicated = false;
    // Validity belongs to the training geometry, independent of the
    // representation used to assemble it. Every participating rank rejects
    // a block invalidated by any member of the fitting communicator.
    bool invalid_geometry = std::any_of(
        geom.blocks.begin(), geom.blocks.end(), [&](const auto& block) {
            return !trainingBlockGeometryUsable(geom, block);
        });
    if (do_reduce && !serial_per_rank)
        invalid_geometry = linalg::any_rank(invalid_geometry, workspace.mpi());
    if (invalid_geometry) return false;
    pairlocal::Weights pair_weights;
    const bool pair_local_candidate =
        pairLocalCoversGeometry(geom) && !sexpat_cf.usesManifoldChart();
    if (pair_local_candidate) {
        const Eigen::VectorXd theta_local = supplied_theta != nullptr
                                                ? *supplied_theta
                                                : sexpat_cf.combineParameters();
        pair_weights = pairlocal::weightsFromLogParameters(
            theta_local, geom.pair_local.n_pt);
        if (!pair_weights.valid && std::getenv("GPR_GEOM_DEBUG"))
            std::fprintf(stderr,
                         "[geom] pair-local weights rejected: theta=%lld "
                         "n_pt=%lld\n",
                         static_cast<long long>(theta_local.size()),
                         static_cast<long long>(geom.pair_local.n_pt));
    } else if (std::getenv("GPR_GEOM_DEBUG")) {
        std::fprintf(stderr,
                     "[geom] pair-local skipped: valid=%d n=%lld rep=%lld "
                     "udim=%lld n_conf=%lld dof=%lld n_pt=%lld chart=%d\n",
                     geom.pair_local.valid ? 1 : 0,
                     static_cast<long long>(geom.n),
                     static_cast<long long>(geom.num_repetitive_indices),
                     static_cast<long long>(geom.uDdim.size()),
                     static_cast<long long>(geom.pair_local.n_conf),
                     static_cast<long long>(geom.pair_local.dof),
                     static_cast<long long>(geom.pair_local.n_pt),
                     sexpat_cf.usesManifoldChart() ? 1 : 0);
    }
    // Block usability was already reduced. Pair-local eligibility is a
    // second per-rank predicate (weights, coincident atoms). One rank
    // entering the tile collectives while another enters the block
    // reduction deadlocks, so agree before either path runs.
    bool reject_pair_local = (!pair_local_candidate || !pair_weights.valid);
    if (do_reduce && !serial_per_rank)
        reject_pair_local =
            linalg::any_rank(reject_pair_local, workspace.mpi());
    if (!reject_pair_local) {
        if (replicated != nullptr) *replicated = do_reduce;
        ++gpr.pair_local_assemblies_for_testing_;
        return assemblePairLocalCovariance(
            workspace, geom.pair_local, pair_weights, Ktemp,
            covariance_derivatives, derivative_indices, contraction_weight,
            contractions, do_reduce, serial_per_rank, placement);
    }
    if (placement != nullptr) return false;
    if (contract_only) {
        if (contraction_weight == nullptr || derivative_indices == nullptr ||
            covariance_derivatives != nullptr)
            return false;
        Ktemp.resize(0, 0);
    } else {
        Ktemp.setZero(n, n);
    }
    const bool geom_dbg = std::getenv("GPR_GEOM_DEBUG") != nullptr;
    if (geom_dbg)
        std::fprintf(stderr, "[geom]   ktemp n=%lld rss_mb=%.0f\n",
                     static_cast<long long>(n),
                     PhaseTimers::residentMegabytes());

    const Eigen::VectorXd theta = supplied_theta != nullptr
                                      ? *supplied_theta
                                      : sexpat_cf.combineParameters();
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

    if (covariance_derivatives != nullptr) {
        if (derivative_indices == nullptr) return false;
        covariance_derivatives->assign(1 + derivative_indices->size(),
                                       EigenMatrix::Zero(n, n));
    }
    EigenMatrix block_products;
    if (contract_only)
        block_products.setZero(geom.blocks.size(),
                               1 + derivative_indices->size());
    int mpi_rank = 0;
    int mpi_np = 1;
#ifdef GPR_LINALG_SCALAPACK
    // A rank-local caller owns every block, and creating the process grid is
    // collective.
    if (!serial_per_rank) {
        auto& mpi_st = workspace.distributed();
        mpi_st.initialize();
        mpi_rank = mpi_st.myrank();
        mpi_np = mpi_st.nprocs();
    }
#endif
    std::vector<std::size_t> owned;
    owned.reserve(geom.blocks.size());
    for (std::size_t index = 0; index < geom.blocks.size(); ++index)
        if (ownsBlock(index, mpi_rank, mpi_np, serial_per_rank))
            owned.push_back(index);
    const std::size_t workers =
        std::min(owned.size(),
                 static_cast<std::size_t>(workspace.local().concurrency()));
    std::vector<uint8_t> valid_workers(workers, 1);
    // A channel block and its transpose have one owner. Scratch is bounded
    // by worker count; shared matrices are allocated before workers enter.
    workspace.local().forEach(workers, [&](std::size_t worker) {
        FieldMatrixd block_out;
        FieldMatrixd block_kernel;
        std::vector<FieldMatrixd> block_derivatives;
        SexpatCF::CrossBlockGeometry streamed_scratch;
        for (std::size_t task = worker; task < owned.size(); task += workers) {
            const std::size_t index = owned[task];
            const auto& block = geom.blocks[index];
            if (geom_dbg && (index % 64 == 0))
                std::fprintf(stderr, "[geom]   block %zu/%zu rss_mb=%.0f\n",
                             index, geom.blocks.size(),
                             PhaseTimers::residentMegabytes());

            const bool energy_block = block.derivative_options == 0;
            const SexpatCF::CrossBlockGeometry* block_geometry = nullptr;
            const FieldMatrixd* kernel = &shared_kernel;
            const std::vector<FieldMatrixd>* distances =
                &geom.shared_distance_neg_per_pt;
            if (energy_block) {
                block_out = shared_kernel;
            } else {
                block_geometry = resolveTrainingBlockGeometry(
                    sexpat_cf, geom, block, streamed_scratch);
                if (block_geometry == nullptr) {
                    valid_workers[worker] = 0;
                    return;
                }
                if (!geom.shared_coordinates) {
                    distances = &block_geometry->distance;
                    if (!sexpat_cf.buildSharedKernel(*distances, theta,
                                                     block_kernel)) {
                        valid_workers[worker] = 0;
                        return;
                    }
                    kernel = &block_kernel;
                }
                if (!sexpat_cf.evaluateCrossBlockGeometryWithSharedKernel(
                        *block_geometry, *kernel, theta, block_out)) {
                    valid_workers[worker] = 0;
                    return;
                }
            }
            const auto assign = [&](const FieldMatrixd& values,
                                    EigenMatrix& destination) {
                gpr.assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_n,
                                        block.block_m, values, destination);
                if (block.block_n != block.block_m)
                    gpr.assignBlockToMatrix(ind_Ddim, ind_Ddim, block.block_m,
                                            block.block_n, values, destination,
                                            /*transpose=*/true);
            };
            if (!contract_only) assign(block_out, Ktemp);
            if ((covariance_derivatives != nullptr || contract_only) &&
                !derivative_indices->empty()) {
                bool valid = false;
                if (energy_block) {
                    valid = sexpat_cf.calculateGradOfCovMatrixFromGeometry(
                        *kernel, *distances, theta, block_derivatives,
                        derivative_indices);
                } else if (block.derivative_options ==
                           OptionsForGradCalculation::D1) {
                    valid =
                        sexpat_cf
                            .calculateGradOfCovMatrixWithDerivativesFromGeometry(
                                *block_geometry, *kernel, *distances, theta,
                                block_derivatives, derivative_indices);
                } else {
                    valid =
                        sexpat_cf
                            .calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                                *block_geometry, *kernel, *distances, theta,
                                block_derivatives, derivative_indices);
                }
                if (!valid ||
                    block_derivatives.size() != derivative_indices->size()) {
                    valid_workers[worker] = 0;
                    return;
                }
                if (!contract_only)
                    for (std::size_t i = 0; i < block_derivatives.size(); ++i)
                        assign(block_derivatives[i],
                               (*covariance_derivatives)[i + 1]);
            }
            if (contract_only) {
                const Eigen::Index rows = block_out.rows();
                const Eigen::Index row =
                    observationChannelBlock(ind_Ddim, block.block_n).start;
                const Eigen::Index col =
                    observationChannelBlock(ind_Ddim, block.block_m).start;
                const auto product = [&](const FieldMatrixd& values) {
                    const double direct =
                        (contraction_weight->block(row, col, rows, rows)
                             .array() *
                         values.array())
                            .sum();
                    if (row == col) return direct;
                    return direct +
                           (contraction_weight->block(col, row, rows, rows)
                                .array() *
                            values.transpose().array())
                               .sum();
                };
                block_products(index, 0) = product(block_out);
                for (std::size_t i = 0; i < derivative_indices->size(); ++i)
                    block_products(index, i + 1) =
                        product(block_derivatives[i]);
            }
        }
    });
    bool failed = std::find(valid_workers.begin(), valid_workers.end(), 0) !=
                  valid_workers.end();
#ifdef GPR_LINALG_SCALAPACK
    // All owners agree on failure before entering covariance collectives.
    if (do_reduce && !serial_per_rank && mpi_np > 1)
        failed = linalg::any_rank(failed, workspace.mpi());
#endif
    if (failed) return false;

    if (contract_only) {
#ifdef GPR_LINALG_SCALAPACK
        // One owner writes each block product. Collectives occur only after
        // host workers join, and the final sum uses the same block order.
        if (do_reduce && !serial_per_rank && mpi_np > 1) {
            // MPI counts are int. A wrapped count is <= 0 and the
            // reduction returns without sending, leaving rank-local sums.
            for (Eigen::Index offset = 0; offset < block_products.size();) {
                const int count = static_cast<int>(
                    std::min<Eigen::Index>(block_products.size() - offset,
                                           std::numeric_limits<int>::max()));
                workspace.disjoint_sum_bcast(block_products.data() + offset,
                                             count);
                offset += count;
            }
        }
#endif
        contractions->resize(block_products.cols());
        for (Eigen::Index parameter = 0; parameter < block_products.cols();
             ++parameter) {
            linalg::CompensatedSum sum;
            for (Eigen::Index block = 0; block < block_products.rows(); ++block)
                sum.add(block_products(block, parameter));
            (*contractions)(parameter) = sum.value();
        }
        return contractions->allFinite();
    }

#ifdef GPR_LINALG_SCALAPACK
    // One owner per (block, transpose-partner) pair: disjoint support,
    // exact under Allreduce (see disjoint_sum_bcast).
    if (do_reduce && !serial_per_rank && mpi_np > 1) {
        // Same chunking as assemblePairLocalCovariance. n >= 46341 makes
        // n * n exceed INT_MAX, and static_cast<int> then drops the Allreduce.
        const auto gather = [&](EigenMatrix& matrix) {
            for (Eigen::Index offset = 0; offset < matrix.size();) {
                const int count = static_cast<int>(std::min<Eigen::Index>(
                    matrix.size() - offset, std::numeric_limits<int>::max()));
                workspace.disjoint_sum_bcast(matrix.data() + offset, count);
                offset += count;
            }
        };
        gather(Ktemp);
        if (covariance_derivatives != nullptr)
            for (std::size_t i = 1; i < covariance_derivatives->size(); ++i)
                gather((*covariance_derivatives)[i]);
    }
#else
    (void)do_reduce;
#endif
    if (covariance_derivatives != nullptr)
        covariance_derivatives->front() = Ktemp;
    return true;
}

/// One operand of the composite (chart) kernel: the distinct geometries it
/// contains and, per row, which geometry and channel (0 = energy, d = the
/// d-th gradient component) that row is. Every geometry must carry its
/// complete joint record -- energy plus all D gradient components, each
/// exactly once -- because energy and gradient are one observation; the row
/// ORDER is bookkeeping (training permutations, distributed layouts) and
/// is honoured on output instead of being demanded on input.
struct JointOperand {
    Coord positions;                     // geometry rows for this operand
    std::vector<Eigen::Index> geometry;  // per input row
    std::vector<Eigen::Index> channel;   // per input row
};

[[nodiscard]] bool extractCompleteJointPositions(const EigenMatrix& rows,
                                                 const Eigen::VectorXd& indices,
                                                 Eigen::Index dimensions,
                                                 JointOperand& operand)
{
    const Eigen::Index channels = dimensions + 1;
    if (dimensions <= 0 || rows.rows() <= 0 || rows.cols() < dimensions ||
        indices.size() != rows.rows() || rows.rows() % channels != 0 ||
        !rows.leftCols(dimensions).allFinite())
        return false;
    const Eigen::Index count = rows.rows() / channels;
    for (const bool observation_major: {false, true}) {
        const auto row_index = [&](Eigen::Index image, Eigen::Index channel) {
            return observation_major ? image * channels + channel
                                     : channel * count + image;
        };
        bool complete = true;
        for (Eigen::Index image = 0; image < count && complete; ++image) {
            const auto position =
                rows.row(row_index(image, 0)).head(dimensions);
            for (Eigen::Index channel = 0; channel < channels; ++channel) {
                const Eigen::Index row = row_index(image, channel);
                if (indices(row) != channel ||
                    !(rows.row(row).head(dimensions).array() ==
                      position.array())
                         .all()) {
                    complete = false;
                    break;
                }
            }
        }
        if (!complete) continue;
        operand.positions.resize(count, dimensions);
        operand.geometry.resize(static_cast<std::size_t>(rows.rows()));
        operand.channel.resize(static_cast<std::size_t>(rows.rows()));
        for (Eigen::Index image = 0; image < count; ++image) {
            operand.positions.row(image) =
                rows.row(row_index(image, 0)).head(dimensions);
            for (Eigen::Index channel = 0; channel < channels; ++channel) {
                const auto row =
                    static_cast<std::size_t>(row_index(image, channel));
                operand.geometry[row] = image;
                operand.channel[row] = channel;
            }
        }
        return true;
    }
    return false;
}

[[nodiscard]] JointOperand extractJointPositions(const EigenMatrix& rows,
                                                 const Eigen::VectorXd& indices,
                                                 Eigen::Index dimensions)
{
    auto reject = [&](const char* why) {
        throw std::invalid_argument(
            std::string("composite covariance requires complete joint "
                        "observation rows: ") +
            why + " (rows=" + std::to_string(rows.rows()) +
            ", cols=" + std::to_string(rows.cols()) +
            ", indices=" + std::to_string(indices.size()) +
            ", manifold dimensions=" + std::to_string(dimensions) + ")");
    };
    if (rows.rows() != indices.rows() || dimensions <= 0 ||
        rows.cols() < dimensions || indices.size() == 0) {
        reject("operand shape");
    }
    const Eigen::Index n_rows = rows.rows();
    JointOperand out;
    out.geometry.resize(static_cast<std::size_t>(n_rows));
    out.channel.resize(static_cast<std::size_t>(n_rows));
    std::vector<Eigen::Index> first_row;  // first row of each geometry
    for (Eigen::Index r = 0; r < n_rows; ++r) {
        const double raw_channel = indices(r);
        // Reject NaN and Inf before the cast. Converting a non-finite
        // value to an integer is undefined, so the range test never runs.
        if (!std::isfinite(raw_channel) || raw_channel < 0.0 ||
            raw_channel > static_cast<double>(dimensions)) {
            throw std::invalid_argument(
                "composite covariance rows carry an invalid channel index");
        }
        const Eigen::Index channel = static_cast<Eigen::Index>(raw_channel);
        if (raw_channel != static_cast<double>(channel)) {
            throw std::invalid_argument(
                "composite covariance rows carry an invalid channel index");
        }
        Eigen::Index g = -1;
        for (Eigen::Index k = 0;
             k < static_cast<Eigen::Index>(first_row.size()); ++k) {
            if ((rows.row(first_row[static_cast<std::size_t>(k)])
                     .head(dimensions)
                     .array() == rows.row(r).head(dimensions).array())
                    .all()) {
                g = k;
                break;
            }
        }
        if (g < 0) {
            g = static_cast<Eigen::Index>(first_row.size());
            first_row.push_back(r);
        }
        out.geometry[static_cast<std::size_t>(r)] = g;
        out.channel[static_cast<std::size_t>(r)] = channel;
    }
    const Eigen::Index n_geom = static_cast<Eigen::Index>(first_row.size());
    // Completeness: each geometry has channels 0..D exactly once.
    std::vector<Eigen::Index> seen(
        static_cast<std::size_t>(n_geom * (dimensions + 1)), 0);
    for (Eigen::Index r = 0; r < n_rows; ++r) {
        const std::size_t slot = static_cast<std::size_t>(
            out.geometry[static_cast<std::size_t>(r)] * (dimensions + 1) +
            out.channel[static_cast<std::size_t>(r)]);
        if (++seen[slot] != 1) reject("duplicate channel for a geometry");
    }
    if (n_rows != n_geom * (dimensions + 1)) {
        reject((std::string("a geometry is missing channels; distinct "
                            "geometries=") +
                std::to_string(n_geom) + ", finite=" +
                (rows.leftCols(dimensions).allFinite() ? "yes" : "no") +
                ", first-column range=[" +
                std::to_string(rows.col(0).minCoeff()) + ", " +
                std::to_string(rows.col(0).maxCoeff()) + "]")
                   .c_str());
    }
    out.positions.resize(n_geom, dimensions);
    for (Eigen::Index g = 0; g < n_geom; ++g) {
        out.positions.row(g) =
            rows.row(first_row[static_cast<std::size_t>(g)]).head(dimensions);
    }
    if (!out.positions.allFinite()) {
        throw std::invalid_argument(
            "composite covariance geometry contains non-finite values");
    }
    return out;
}

/// Scatter a channel-major joint block (row index channel * n_geom + geometry)
/// into the operand's own row order.
[[nodiscard]] EigenMatrix scatterJointBlock(const EigenMatrix& joint,
                                            const JointOperand& left,
                                            const JointOperand& right)
{
    const Eigen::Index nl = left.positions.rows();
    const Eigen::Index nr = right.positions.rows();
    EigenMatrix out(static_cast<Eigen::Index>(left.geometry.size()),
                    static_cast<Eigen::Index>(right.geometry.size()));
    for (Eigen::Index i = 0; i < out.rows(); ++i) {
        const Eigen::Index li = left.channel[static_cast<std::size_t>(i)] * nl +
                                left.geometry[static_cast<std::size_t>(i)];
        for (Eigen::Index j = 0; j < out.cols(); ++j) {
            const Eigen::Index rj =
                right.channel[static_cast<std::size_t>(j)] * nr +
                right.geometry[static_cast<std::size_t>(j)];
            out(i, j) = joint(li, rj);
        }
    }
    return out;
}

/// scatterJointBlock with each left row r written to row_placement[r].
/// The channel-major path adds every entry to a zeroed matrix; adding it to
/// 0.0 here keeps the sign of a zero entry the same.
[[nodiscard]] EigenMatrix scatterJointBlockToRows(
    const EigenMatrix& joint, const JointOperand& left,
    const JointOperand& right, const std::vector<Index_t>& row_placement)
{
    const Eigen::Index nl = left.positions.rows();
    const Eigen::Index nr = right.positions.rows();
    EigenMatrix out(static_cast<Eigen::Index>(left.geometry.size()),
                    static_cast<Eigen::Index>(right.geometry.size()));
    for (Eigen::Index j = 0; j < out.cols(); ++j) {
        const Eigen::Index rj =
            right.channel[static_cast<std::size_t>(j)] * nr +
            right.geometry[static_cast<std::size_t>(j)];
        for (Eigen::Index i = 0; i < out.rows(); ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const Eigen::Index li = left.channel[ui] * nl + left.geometry[ui];
            out(row_placement[ui], j) = 0.0 + joint(li, rj);
        }
    }
    return out;
}

}  // namespace

std::optional<bool>
GaussianProcessRegression::tryPairLocalDirectionalCovariance(
    const TrainingKernelGeometry& geom, const Eigen::VectorXd& indices,
    const Eigen::VectorXd& direction, EigenMatrix& first, EigenMatrix& second,
    int rank, int ranks) const
{
    if (!use_pair_local_directional_tiles_ || !use_pair_local_tiles_)
        return std::nullopt;
    if (!geom.valid || ranks < 1 || rank < 0 || rank >= ranks) return false;
    if (!pairLocalCoversGeometry(geom) || sexpat_cov_func == nullptr ||
        sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel())
        return std::nullopt;
    const Eigen::Index configurations = geom.pair_local.n_conf;
    const Eigen::Index tile = geom.pair_local.dof + 1;
    if (indices.size() != geom.n) return false;
    for (Eigen::Index channel = 0; channel < tile; ++channel)
        for (Eigen::Index i = 0; i < configurations; ++i)
            if (indices(channel * configurations + i) != channel)
                return std::nullopt;
    if (std::any_of(geom.blocks.begin(), geom.blocks.end(),
                    [&](const auto& block) {
                        return !trainingBlockGeometryUsable(geom, block);
                    }))
        return false;
    const Eigen::VectorXd theta = sexpat_cov_func->combineParameters();
    const auto weights =
        pairlocal::weightsFromLogParameters(theta, geom.pair_local.n_pt);
    if (!weights.valid || direction.size() < theta.size() ||
        !direction.allFinite())
        return false;
    // Weights and the probe direction are read here. The cached geometry
    // holds coordinates only; these matrices are not stored.
    const Eigen::VectorXd kernel_direction = direction.head(theta.size());
    first.setZero(geom.n, geom.n);
    second.setZero(geom.n, geom.n);
    std::vector<std::pair<Eigen::Index, Eigen::Index>> owned_pairs;
    owned_pairs.reserve(static_cast<std::size_t>(configurations) *
                        static_cast<std::size_t>(configurations + 1) / 2);
    std::size_t tile_index = 0;
    for (Eigen::Index i = 0; i < configurations; ++i)
        for (Eigen::Index j = 0; j <= i; ++j) {
            if (tile_index++ % static_cast<std::size_t>(ranks) !=
                static_cast<std::size_t>(rank))
                continue;
            owned_pairs.emplace_back(i, j);
        }
    // One configuration pair writes a disjoint (D+1)^2 tile. n = 10 has
    // 55 pairs, below the fine-grain team threshold, and each pair is the
    // whole probe, so the coarse grain is what scales the team.
    std::atomic<int> failed{0};
    backend().local().forEach(
        owned_pairs.size(),
        [&](std::size_t task) {
            if (failed.load(std::memory_order_relaxed) != 0) return;
            const auto [i, j] = owned_pairs[task];
            pairlocal::TileEvaluator evaluator(geom.pair_local, weights);
            Eigen::MatrixXd block_first, block_second;
            evaluator.prepare(i, j);
            evaluator.directional(kernel_direction, block_first, block_second);
            if (!block_first.allFinite() || !block_second.allFinite()) {
                failed.store(1, std::memory_order_relaxed);
                return;
            }
            for (Eigen::Index r = 0; r < tile; ++r)
                for (Eigen::Index c = 0; c < tile; ++c) {
                    const Eigen::Index row = r * configurations + i;
                    const Eigen::Index column = c * configurations + j;
                    first(row, column) = block_first(r, c);
                    second(row, column) = block_second(r, c);
                    if (i != j) {
                        first(column, row) = block_first(r, c);
                        second(column, row) = block_second(r, c);
                    }
                }
        },
        linalg::LocalExecutor::Grain::Coarse);
    if (failed.load(std::memory_order_relaxed) != 0) return false;
    pair_local_directional_tiles_for_testing_ += owned_pairs.size();
    return true;
}

bool GaussianProcessRegression::assembleCompositeJointCovariance(
    const EigenMatrix& x, const Eigen::VectorXd& indices, SexpatCF& covariance,
    EigenMatrix& result) const
{
    const auto kernel = covariance.assembledOperator();
    if (!kernel) return false;
    JointOperand operand;
    if (covariance.usesManifoldChart()) {
        operand =
            extractJointPositions(x, indices, covariance.manifoldDimensions());
    } else if (!extractCompleteJointPositions(
                   x, indices, covariance.geodesicHeatKernel()->dimensions(),
                   operand)) {
        return false;
    }
    result = scatterJointBlock(
        kernel->jointEnergyGradientCovariance(operand.positions), operand,
        operand);
    if (covariance.usesManifoldChart())
        covariance.addManifoldGeometryRowsEvaluatedForTesting(
            operand.positions.rows(), 0);
    return true;
}

bool GaussianProcessRegression::assembleCompositeJointCrossCovariance(
    const EigenMatrix& left, const EigenMatrix& right,
    const Eigen::VectorXd& left_indices, const Eigen::VectorXd& right_indices,
    SexpatCF& covariance, EigenMatrix& result) const
{
    if (!covariance.usesManifoldChart()) {
        const Eigen::Index dimensions = 3 * atoms_config.atoms_mov.type.size();
        JointOperand left_operand, right_operand;
        if (!extractCompleteJointPositions(left, left_indices, dimensions,
                                           left_operand) ||
            !extractCompleteJointPositions(right, right_indices, dimensions,
                                           right_operand))
            return false;
        const auto kernel = covariance.assembledOperator();
        const EigenMatrix joint =
            kernel ? kernel->jointEnergyGradientCrossCovariance(
                         left_operand.positions, right_operand.positions)
                   : Sexpat(covariance)
                         .jointEnergyGradientCrossCovariance(
                             left_operand.positions, right_operand.positions);
        result = scatterJointBlock(joint, left_operand, right_operand);
        return true;
    }
    const Eigen::Index dimensions = covariance.manifoldDimensions();
    const JointOperand left_operand =
        extractJointPositions(left, left_indices, dimensions);
    const JointOperand right_operand =
        extractJointPositions(right, right_indices, dimensions);
    const auto kernel = covariance.assembledOperator();
    result =
        scatterJointBlock(kernel->jointEnergyGradientCrossCovariance(
                              left_operand.positions, right_operand.positions),
                          left_operand, right_operand);
    covariance.addManifoldGeometryRowsEvaluatedForTesting(
        left_operand.positions.rows(), right_operand.positions.rows());
    return true;
}

bool GaussianProcessRegression::assembleCompositeJointCovarianceDerivatives(
    const EigenMatrix& x, const Eigen::VectorXd& indices, SexpatCF& covariance,
    std::vector<EigenMatrix>& derivatives) const
{
    derivatives.clear();
    if (!covariance.usesManifoldChart()) return false;
    const JointOperand operand =
        extractJointPositions(x, indices, covariance.manifoldDimensions());
    const auto derivative_block =
        [&](ManifoldEnergyForceKernel::Derivative mode) {
            auto kernel = std::make_shared<ManifoldEnergyForceKernel>(
                covariance.manifoldChart(), covariance.getMagnSigma2(),
                covariance.getLengthScaleRef()(0, 0));
            kernel->setDerivative(mode);
            const Pullback pullback{
                std::shared_ptr<const ManifoldEnergyForceKernel>(kernel)};
            return scatterJointBlock(
                pullback.jointEnergyGradientCovariance(operand.positions),
                operand, operand);
        };
    // d/d log s^2: the joint block is linear in s^2, so the derivative is the
    // block itself. d/d log l: the chart kernel derivative (k a r^2 and its
    // energy/gradient images) evaluated by the same operator algebra.
    derivatives.push_back(derivative_block(
        ManifoldEnergyForceKernel::Derivative::LogMagnitudeVariance));
    derivatives.push_back(derivative_block(
        ManifoldEnergyForceKernel::Derivative::LogLengthScale));
    const Eigen::Index n_length = covariance.getLengthScaleRef().size();
    for (Eigen::Index k = 1; k < n_length; ++k) {
        derivatives.emplace_back(EigenMatrix::Zero(derivatives.front().rows(),
                                                   derivatives.front().cols()));
    }
    for (auto& derivative: derivatives)
        applyKernelNugget(derivative, x.rows());
    return true;
}

bool GaussianProcessRegression::
    assembleCompositeJointCovarianceSecondDerivative(
        const EigenMatrix& x, const Eigen::VectorXd& indices,
        SexpatCF& covariance, const Eigen::VectorXd& direction,
        EigenMatrix& second) const
{
    if (!covariance.usesManifoldChart() || direction.size() < 2) return false;
    const JointOperand operand =
        extractJointPositions(x, indices, covariance.manifoldDimensions());
    const auto block = [&](ManifoldEnergyForceKernel::Derivative mode) {
        auto kernel = std::make_shared<ManifoldEnergyForceKernel>(
            covariance.manifoldChart(), covariance.getMagnSigma2(),
            covariance.getLengthScaleRef()(0, 0));
        kernel->setDerivative(mode);
        const Pullback pullback{
            std::shared_ptr<const ManifoldEnergyForceKernel>(kernel)};
        return scatterJointBlock(
            pullback.jointEnergyGradientCovariance(operand.positions), operand,
            operand);
    };
    const double pu = direction(0);
    const double pv = direction(1);
    second = pu * pu * block(ManifoldEnergyForceKernel::Derivative::Value);
    if (pv != 0.0) {
        second.noalias() +=
            (2.0 * pu * pv) *
            block(ManifoldEnergyForceKernel::Derivative::LogLengthScale);
        second.noalias() +=
            (pv * pv) *
            block(ManifoldEnergyForceKernel::Derivative::LogLengthScale2);
    }
    applyKernelNugget(second, x.rows());
    return true;
}

bool GaussianProcessRegression::prepareTrainingKernelGeometry(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    TrainingKernelGeometry& out, bool reused, bool rank_local) const
{
    ++PhaseTimers::geometry_builds;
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
    struct PrepReport {
        const TrainingKernelGeometry& g;
        double rss0 = PhaseTimers::residentMegabytes();
        ~PrepReport()
        {
            if (std::getenv("GPR_GEOM_DEBUG"))
                std::fprintf(
                    stderr,
                    "[geom] prepare n=%lld dims=%lld blocks=%zu streamed=%d "
                    "rss_mb %.0f -> %.0f\n",
                    static_cast<long long>(g.n),
                    static_cast<long long>(g.x_loc_by_dim.size()),
                    g.blocks.size(), g.streamed ? 1 : 0, rss0,
                    PhaseTimers::residentMegabytes());
        }
    } prep_report{out};

    out.clear();
    if (sexpat_cov_func == nullptr) return false;
    // The pair-distance geometry evaluates the ambient Sexpat operator; a
    // charted composite is not a function of pair distances.
    if (sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel())
        return false;
    if (x.cols() < 2) {
        // The 1D path in applyCovarianceFunction takes a different code path
        // (blocked [Kff Kdf; Kdf D] layout). Skip the geometry cache there;
        // CuH2/PETMAD do not hit this branch.
        if (std::getenv("GPR_GEOM_DEBUG"))
            std::fprintf(stderr, "[geom] fallback at prepare line %d\n",
                         __LINE__);
        return false;
    }
    const detail::ObservationChannelLayout channels(x_ind);
    if (!channels.valid())
        throw std::invalid_argument(
            "observation channels must be grouped in order");
    if (x_ind.size() != x.rows() || channels.rowsPerChannel() <= 0 ||
        channels.block(0).count == 0)
        return false;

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

    const Eigen::Index coordinate_dimensions =
        3 * sexpat_cov_func->getConfInfo().atoms_mov.type.size();
    if (coordinate_dimensions <= 0 || x.cols() < coordinate_dimensions)
        return false;
    out.shared_coordinates =
        channels.repeatsCoordinates(x, coordinate_dimensions);

    // The energy block supplies the base distance at unit lengthscale.
    // Repeated Cartesian positions share it across every channel block;
    // distinct positions require each derivative block's own distance.
    if (!sexpat_cov_func->buildSharedDistanceForTrainingGeometry(
            x_loc_0, out.shared_distance_neg_per_pt)) {
        if (std::getenv("GPR_GEOM_DEBUG"))
            std::fprintf(
                stderr,
                "[geom] fallback: shared distance (n_pt=%d rows=%lld)\n",
                static_cast<int>(atoms_config.n_pt),
                static_cast<long long>(x.rows()));
        if (std::getenv("GPR_GEOM_DEBUG"))
            std::fprintf(stderr, "[geom] fallback at prepare line %d\n",
                         __LINE__);
        return false;
    }

    // The pair-local tiles serve every assembly and gradient that can use
    // them; the block geometry below remains for the others.
    if (use_pair_local_tiles_ && out.shared_coordinates)
        (void)pairlocal::buildGeometry(sexpat_cov_func->getConfInfo(),
                                       Eigen::MatrixXd(x_loc_0), out.pair_local,
                                       sexpat_cov_func->farFieldRadius());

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
            if (std::getenv("GPR_GEOM_DEBUG"))
                std::fprintf(stderr, "[geom] fallback at prepare line %d\n",
                             __LINE__);
            return false;
        }
        out.blocks.push_back(std::move(b));
    }

    const uint8_t full_grad = OptionsForGradCalculation::D1 |
                              OptionsForGradCalculation::D2 |
                              OptionsForGradCalculation::D12;
    {
        // Footprint of the cached derivative tensors: one per-pair-type
        // n_conf x n_conf field for each D1 block and three for each of
        // the D(D+1)/2 full blocks.
        // Measured, not modelled: build one full block and count its
        // bytes (the walked builder stores more than the three per-pair-type
        // fields its interface names), then scale by the block count.
        const double D = static_cast<double>(out.uDdim.size());
        double bytes = 0.0;
        if (out.uDdim.size() > 0) {
            FieldMatrixIdx d1(1, 1), d2(1, 1);
            d1(0, 0) = static_cast<Index_t>(out.uDdim[0]);
            d2(0, 0) = d1(0, 0);
            FieldMatrixd x_probe = x_loc_0;
            x_probe.setZero();
            extractCoordinatesByIndex(x, x_ind, d1(0, 0), x_probe);
            SexpatCF::CrossBlockGeometry probe;
            if (sexpat_cov_func->buildCrossBlockDerivativesOnly(
                    x_probe, x_probe,
                    OptionsForGradCalculation::D1 |
                        OptionsForGradCalculation::D2 |
                        OptionsForGradCalculation::D12,
                    d1, d2, probe)) {
                auto field_bytes = [](const std::vector<FieldMatrixd>& v) {
                    double b = 0.0;
                    for (const auto& m: v)
                        b += static_cast<double>(m.size()) * sizeof(double);
                    return b;
                };
                const double per_full_block =
                    field_bytes(probe.d1) + field_bytes(probe.d2) +
                    field_bytes(probe.d12) + field_bytes(probe.distance);
                const double per_d1_block = field_bytes(probe.d1);
                bytes = per_full_block * D * (D + 1.0) / 2.0 + per_d1_block * D;
            }
        }
        // The derivative cache competes with dense fit workspaces. Large
        // workloads use factored derivatives; smaller caches may spill as
        // allocation headroom decreases.
        const double n_joint = static_cast<double>(x.rows());
        const double working_set = 4.0 * n_joint * n_joint * sizeof(double);
        // With the pair-local tiles no consumer reads the cached block
        // tensors on the fit path; the streamed factors serve the rest.
        // Workload size chooses the derivative arithmetic. Memory pressure
        // changes only storage: a cache that spills uses the same walked
        // derivatives, so ranks with different headroom produce the same bits.
        const bool force_streamed =
            std::getenv("GPR_GEOM_FORCE_STREAM") != nullptr;
        // Explicit streaming of one-use geometry requests the factored
        // builder. A reusable cache keeps its arithmetic when it spills.
        const bool factored_derivatives =
            out.shared_coordinates &&
            (out.pair_local.valid ||
             (!reused && (bytes > working_set || force_streamed)));
        const auto budget =
            factored_derivatives
                ? linalg::AvailableMemory{}
                : geometryCacheBudgetBytes(backend().memorySharingRanks());
        out.streamed = !out.shared_coordinates || factored_derivatives ||
                       (budget && bytes > static_cast<double>(*budget)) ||
                       force_streamed;
        if (out.streamed) {
            const Index_t max_dim =
                out.uDdim.size() > 0
                    ? static_cast<Index_t>(out.uDdim.maxCoeff())
                    : 0;
            out.x_loc_by_dim.assign(static_cast<std::size_t>(max_dim) + 1,
                                    FieldMatrixd());
            out.x_loc_by_dim[0] = x_loc_0;
            if (pairLocalCoversGeometry(out)) {
                out.lazy_factors =
                    std::make_shared<LazyFactoredTrainingGeometry>(
                        sexpat_cov_func->getConfInfo(), x_loc_0,
                        sexpat_cov_func->farFieldRadius());
            } else if (factored_derivatives) {
                (void)buildFactoredTrainingGeometry(
                    sexpat_cov_func->getConfInfo(), x_loc_0, out.factors,
                    sexpat_cov_func->farFieldRadius());
            }
            if (std::getenv("GPR_GEOM_DEBUG"))
                std::fprintf(
                    stderr,
                    "[geom] streamed geometry: cache would be %.2f GB "
                    "against a %.2f GB budget\n",
                    bytes / 1e9,
                    budget ? static_cast<double>(*budget) / 1e9 : -1.0);
        }
    }
    auto build_derivative_geometry =
        [&](const FieldMatrixd& x1_block, const FieldMatrixd& x2_block,
            const uint8_t derivative_options, const FieldMatrixIdx& block_dims1,
            const FieldMatrixIdx& block_dims2,
            SexpatCF::CrossBlockGeometry& geometry) -> bool {
        if (out.streamed) {
            // Descriptor only; the consumer rebuilds the tensors per block.
            geometry = SexpatCF::CrossBlockGeometry{};
            geometry.derivative_options = derivative_options;
            geometry.valid = true;
            return true;
        }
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
        if (out.streamed &&
            dims1(0, 0) < static_cast<Index_t>(out.x_loc_by_dim.size())) {
            out.x_loc_by_dim[static_cast<std::size_t>(dims1(0, 0))] = x_loc_1;
        }

        // Kdf at (block_n, 0): D1 only. ginput4 equivalent.
        {
            TrainingKernelGeometryBlock b;
            b.block_n = dims1(0, 0);
            b.block_m = 0;
            b.derivative_options = OptionsForGradCalculation::D1;
            if (!build_derivative_geometry(x_loc_1, x_loc_0,
                                           OptionsForGradCalculation::D1, dims1,
                                           dims2, b.geometry)) {
                if (std::getenv("GPR_GEOM_DEBUG"))
                    std::fprintf(stderr, "[geom] fallback at prepare line %d\n",
                                 __LINE__);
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
                if (std::getenv("GPR_GEOM_DEBUG"))
                    std::fprintf(stderr, "[geom] fallback at prepare line %d\n",
                                 __LINE__);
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
                if (std::getenv("GPR_GEOM_DEBUG"))
                    std::fprintf(stderr, "[geom] fallback at prepare line %d\n",
                                 __LINE__);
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
    if (rank_local && backend().mpi().nprocs > 1) {
        // The subsets are for the distributed gradient walk, and the ranks
        // agree on them in collective calls. A rank that evaluates alone
        // takes no part in either.
        out.valid = true;
        return true;
    }
    // Streamed follows per-rank memory headroom. initialize() is collective
    // while the grid is cold, so every rank enters it, then all ranks agree.
    // One streaming rank would otherwise return while the others block.
    auto& _mpi_st_subset = backend().distributed();
    _mpi_st_subset.initialize();
    if (linalg::any_rank(out.streamed, backend().mpi())) {
        // The per-rank subsets copy the cached tensors; a streamed geometry
        // has none and its consumers take the full-block path.
        out.has_per_rank_subset = false;
        out.valid = true;
        return true;
    }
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
        const Eigen::Index start =
            observationChannelBlock(x_ind, dim_ind).start;
        for (std::size_t local_idx = 0; local_idx < obs_inds.size();
             ++local_idx) {
            x_loc_subset.block(static_cast<Index_t>(local_idx), 0, 1,
                               x.cols()) =
                x.block(start + obs_inds[local_idx], 0, 1, x.cols());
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
            if (static_cast<Index_t>(inds.size()) !=
                out.num_repetitive_indices) {
                if (std::getenv("GPR_GEOM_DEBUG"))
                    std::fprintf(
                        stderr,
                        "[geom] subset contains %zu of %lld observations\n",
                        inds.size(),
                        static_cast<long long>(out.num_repetitive_indices));
                return false;
            }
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
            distance_calc.setFarFieldRadius(sexpat_cov_func->farFieldRadius());
            std::vector<FieldMatrixd> dist_pt;
            distance_calc.dist_at_vec(x_loc_0_rows, x_loc_0_cols,
                                      sexpat_cov_func->getConfInfo(),
                                      unit_length_scale, dist_pt);
            if (dist_pt.size() !=
                static_cast<std::size_t>(sexpat_cov_func->getConfInfo().n_pt)) {
                if (std::getenv("GPR_GEOM_DEBUG"))
                    std::fprintf(stderr, "[geom] fallback at prepare line %d\n",
                                 __LINE__);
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
                if (std::getenv("GPR_GEOM_DEBUG"))
                    std::fprintf(stderr, "[geom] fallback at prepare line %d\n",
                                 __LINE__);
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
                    if (std::getenv("GPR_GEOM_DEBUG"))
                        std::fprintf(stderr,
                                     "[geom] fallback at prepare line %d\n",
                                     __LINE__);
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
                    if (std::getenv("GPR_GEOM_DEBUG"))
                        std::fprintf(stderr,
                                     "[geom] fallback at prepare line %d\n",
                                     __LINE__);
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
                        if (std::getenv("GPR_GEOM_DEBUG"))
                            std::fprintf(stderr,
                                         "[geom] fallback at prepare line %d\n",
                                         __LINE__);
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
                        if (std::getenv("GPR_GEOM_DEBUG"))
                            std::fprintf(stderr,
                                         "[geom] fallback at prepare line %d\n",
                                         __LINE__);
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
    bool subset_failed = false;
    if (!fill_subset(out.rows_cols, owned_obs_rows, owned_obs_cols) ||
        !fill_subset(out.cols_rows, owned_obs_cols, owned_obs_rows)) {
        if (std::getenv("GPR_GEOM_DEBUG"))
            std::fprintf(stderr, "[geom] fallback at prepare line %d\n",
                         __LINE__);
        subset_failed = true;
    }
    // Ranks that reach here all skipped streaming. A subset failure on one
    // rank has to fail the others before any of them enters a later reduction.
    if (linalg::any_rank(subset_failed, backend().mpi())) return false;
    out.has_per_rank_subset = true;
#else
    (void)rank_local;
#endif

    out.valid = true;
    return true;
}

const TrainingKernelGeometry* GaussianProcessRegression::fitGeometryFor(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind, bool rank_local) const
{
#ifdef GPR_LINALG_SCALAPACK
    // A single rank has nobody to agree with. One entry serves both callers.
    rank_local = rank_local && backend().mpi().nprocs > 1;
#else
    rank_local = false;
#endif
    const auto release = [&] {
        if (rank_local)
            rank_fit_geometry_ = {};
        else
            releaseFitGeometry();
    };
    if (sexpat_cov_func == nullptr || sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel()) {
        release();
        return nullptr;
    }
    const auto holds = [&](const FitGeometry& entry) {
        return entry.geometry.valid &&
               entry.pair_local == use_pair_local_tiles_ &&
               entry.rows.rows() == x.rows() && entry.rows.cols() == x.cols() &&
               entry.rows == x && entry.indices.size() == x_ind.size() &&
               entry.indices == x_ind &&
               detail::sameSexpatGeometry(
                   entry.conf, sexpat_cov_func->getConfInfo(),
                   entry.far_field_radius, sexpat_cov_func->farFieldRadius());
    };
    bool same_layout = true;
#ifdef GPR_LINALG_SCALAPACK
    // Only the distributed walk reads the subsets, which follow the grid.
    if (!rank_local && fit_geometry_.geometry.valid &&
        fit_geometry_.geometry.has_per_rank_subset) {
        auto& distributed = backend().distributed();
        distributed.initialize();
        same_layout =
            fit_geometry_.grid ==
            std::array<int, 4>{distributed.nprow(), distributed.npcol(),
                               distributed.myrow(), distributed.mycol()};
    }
#endif
    if (same_layout && holds(fit_geometry_)) return &fit_geometry_.geometry;
    if (rank_local && holds(rank_fit_geometry_))
        return &rank_fit_geometry_.geometry;
    release();
    FitGeometry& entry = rank_local ? rank_fit_geometry_ : fit_geometry_;
    if (!prepareTrainingKernelGeometry(x, x_ind, entry.geometry,
                                       /*reused=*/true, rank_local)) {
        entry.geometry.clear();
        return nullptr;
    }
    ++fit_geometry_builds_for_testing_;
    entry.rows = x;
    entry.indices = x_ind;
    entry.conf = sexpat_cov_func->getConfInfo();
    entry.pair_local = use_pair_local_tiles_;
    entry.far_field_radius = sexpat_cov_func->farFieldRadius();
#ifdef GPR_LINALG_SCALAPACK
    if (entry.geometry.has_per_rank_subset) {
        const auto& distributed = backend().distributed();
        entry.grid = {distributed.nprow(), distributed.npcol(),
                      distributed.myrow(), distributed.mycol()};
    }
#endif
    return &entry.geometry;
}

void GaussianProcessRegression::releaseFitGeometry() const noexcept
{
    fit_geometry_ = {};
    rank_fit_geometry_ = {};
}

double GaussianProcessRegression::kernelNuggetCoefficient(
    Eigen::Index observations) const
{
    if (!principled_nugget_) return 0.0;
    if (frozen_nugget_coefficient_ >= 0.0) return frozen_nugget_coefficient_;
    const double kappa =
        kappa_max_ > 1.0 ? kappa_max_ : detail::principledKappaMaxDefault();
    return detail::computePrincipledNugget(observations, 0, kappa, false);
}

void GaussianProcessRegression::applyKernelNugget(
    EigenMatrix& kernel, Eigen::Index observations) const
{
    const double eta = kernelNuggetCoefficient(observations);
    if (eta > 0.0) kernel.diagonal().array() += eta * kernel.diagonal().array();
}

void GaussianProcessRegression::evaluateTrainingCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix,
    bool serial_per_rank, bool include_constant, bool include_noise)
{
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
    const TrainingKernelGeometry* shared = nullptr;
    if (sexpat_cov_func != nullptr) {
        ScopedPhaseTimer preparation_timer(PhaseTimers::assembly_seconds);
        // The cached blocks serve every later evaluation at this design,
        // including the gradient at the same theta.
        shared = fitGeometryFor(x, x_ind, serial_per_rank);
        if (shared == nullptr &&
            prepareTrainingKernelGeometry(x, x_ind, shared_geometry,
                                          /*reused=*/false, serial_per_rank)) {
            shared = &shared_geometry;
        }
    }
    // Geometry can fail on one rank (a spilled cache, a subset build) while
    // another still holds it. The geometry apply and the legacy apply enter
    // different reductions, so agree before either one starts. Rank-local
    // callers keep their own result and do not enter the agreement.
    bool geometry_missing = shared == nullptr;
    if (!serial_per_rank)
        geometry_missing = linalg::any_rank(geometry_missing, backend().mpi());
    if (!geometry_missing && evaluateTrainingCovarianceMatrixFromGeometry(
                                 *shared, x, x_ind, cov_matrix, serial_per_rank,
                                 include_constant, include_noise)) {
        return;
    }
    ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
    if (std::getenv("GPR_GEOM_DEBUG"))
        std::fprintf(stderr, "[geom] legacy assembly n=%lld\n",
                     static_cast<long long>(n));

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
        addConstantCovarianceBlock(
            include_constant ? const_cov_fun.get() : nullptr, x_ind, x_ind,
            cov_matrix);
        applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp,
                                /*do_reduce=*/false, /*serial_per_rank=*/true);
        cov_matrix.noalias() += Ktemp;
        applyKernelNugget(cov_matrix, n);
        if (!include_constant)
            detail::addSeparatedConstantNugget(const_cov_fun.get(), x_ind,
                                               kernelNuggetCoefficient(n),
                                               cov_matrix);
        if (include_noise)
            cov_matrix.diagonal() += lik_gaussian->evaluateTrainingVariance(x);
    } else {
        // Public dense assembly contract: every rank receives the same
        // covariance matrix. The direct Cholesky path uses
        // decomposeCovarianceMatrixScalapack and bypasses this dense API.
        auto& _st = backend().distributed();
        const int tile_size =
            static_cast<int>(detail::storedObservationChannelCount(x_ind));
        _st.initialize(tile_size);
        const auto ownership = applyCovarianceFunction(
            x, x_ind, uDdim, *sexpat_cov_func, Ktemp, false /* no reduce */);

        // Reduce the one-owner-per-block sexpat partials BEFORE the
        // constant block and noise diagonal: every Ktemp entry then has
        // exactly one contributor, so the disjoint Allreduce is exact
        // and the subsequent rank-local const + lik adds reproduce the
        // single-rank assembly order (const, sexpat, lik) bit-for-bit
        // at every rank count.
        if (_st.nprocs() > 1 &&
            ownership == CovarianceAssemblyOwnership::Disjoint) {
            for (Eigen::Index offset = 0; offset < Ktemp.size();) {
                const int count = static_cast<int>(std::min<Eigen::Index>(
                    Ktemp.size() - offset, std::numeric_limits<int>::max()));
                backend().disjoint_sum_bcast(Ktemp.data() + offset, count);
                offset += count;
            }
            ++distributed_training_covariance_assemblies_for_testing_;
        }
        addConstantCovarianceBlock(
            include_constant ? const_cov_fun.get() : nullptr, x_ind, x_ind,
            cov_matrix);
        cov_matrix.noalias() += Ktemp;
        applyKernelNugget(cov_matrix, n);
        if (!include_constant)
            detail::addSeparatedConstantNugget(const_cov_fun.get(), x_ind,
                                               kernelNuggetCoefficient(n),
                                               cov_matrix);
        if (include_noise)
            cov_matrix.diagonal() += lik_gaussian->evaluateTrainingVariance(x);
    }
#else
    (void)serial_per_rank;
    // Non-MPI path: sequential dense assembly.
    addConstantCovarianceBlock(include_constant ? const_cov_fun.get() : nullptr,
                               x_ind, x_ind, cov_matrix);

    applyCovarianceFunction(x, x_ind, uDdim, *sexpat_cov_func, Ktemp);
    cov_matrix.noalias() += Ktemp;
    applyKernelNugget(cov_matrix, n);
    if (!include_constant)
        detail::addSeparatedConstantNugget(
            const_cov_fun.get(), x_ind, kernelNuggetCoefficient(n), cov_matrix);

#ifndef NDEBUG
    gpr::assertMsg(lik_gaussian != nullptr,
                   "Object of Gausian likelihood is not allocated!");
#endif
    if (include_noise)
        cov_matrix.diagonal() += lik_gaussian->evaluateTrainingVariance(x);
#endif

    // log_man << "Training covariance matrix is " << cov_matrix.size() << "
    // over ( " << cov_matrix.rows() << ", " << cov_matrix.cols() << " )" <<
    // "\n";
    is_training_cov_matrix_evaluated = true;
}

bool GaussianProcessRegression::evaluateActiveCovarianceFromGeometry(
    const TrainingKernelGeometry& geom, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& theta, const std::vector<bool>& active_lengths,
    EigenMatrix& covariance, bool serial_per_rank,
    std::vector<EigenMatrix>* covariance_derivatives)
{
    std::vector<Eigen::Index> derivative_lengths;
    for (std::size_t index = 0; index < active_lengths.size(); ++index)
        if (active_lengths[index]) derivative_lengths.push_back(index + 1);
    return evaluateActiveCovarianceFromGeometry(
        geom, x_ind, theta, active_lengths, covariance, serial_per_rank,
        covariance_derivatives, derivative_lengths);
}

bool GaussianProcessRegression::evaluateActiveCovarianceFromGeometry(
    const TrainingKernelGeometry& geom, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& theta, const std::vector<bool>& active_lengths,
    EigenMatrix& covariance, bool serial_per_rank,
    std::vector<EigenMatrix>* covariance_derivatives,
    const std::vector<Eigen::Index>& derivative_lengths)
{
    const auto fail = [&]() {
        covariance.resize(0, 0);
        if (covariance_derivatives != nullptr) covariance_derivatives->clear();
        return false;
    };
    Eigen::VectorXd active_theta;
    const bool parameters_ok =
        x_ind.allFinite() &&
        activeLogParameters(sexpat_cov_func.get(), theta, active_lengths,
                            derivative_lengths, active_theta);
    // assembleSexpatCovFromGeometry reduces when serial_per_rank is false.
    // A rank that returns before that call leaves the others blocked in it.
    bool rejected = (!geom.valid || geom.n <= 0 || geom.n != x_ind.size() ||
                     sexpat_cov_func == nullptr ||
                     sexpat_cov_func->usesManifoldChart() || !parameters_ok);
    if (!serial_per_rank)
        rejected = linalg::any_rank(rejected, backend().mpi());
    if (rejected) return fail();
    if (!assembleSexpatCovFromGeometry(
            *this, backend(), geom, *sexpat_cov_func, x_ind, covariance,
            /*do_reduce=*/true, serial_per_rank, &active_theta,
            covariance_derivatives, &derivative_lengths, nullptr, nullptr) ||
        !covariance.allFinite())
        return fail();
    if (covariance_derivatives != nullptr)
        for (const auto& derivative: *covariance_derivatives)
            if (!derivative.allFinite()) return fail();
    return true;
}

bool GaussianProcessRegression::contractActiveCovarianceDerivatives(
    const TrainingKernelGeometry& geom, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& theta, const std::vector<bool>& active_lengths,
    const EigenMatrix& weight,
    const std::vector<Eigen::Index>& derivative_lengths,
    Eigen::VectorXd& contractions, bool serial_per_rank)
{
    contractions.resize(0);
    Eigen::VectorXd active_theta;
    const bool parameters_ok =
        x_ind.allFinite() && weight.rows() == geom.n &&
        weight.cols() == geom.n && weight.allFinite() &&
        activeLogParameters(sexpat_cov_func.get(), theta, active_lengths,
                            derivative_lengths, active_theta);
    // The contraction assembly reduces on the non-serial path. Agree on a
    // rejected precondition before any rank enters that reduction.
    bool rejected = (!geom.valid || geom.n <= 0 || geom.n != x_ind.size() ||
                     !parameters_ok);
    if (!serial_per_rank)
        rejected = linalg::any_rank(rejected, backend().mpi());
    if (rejected) return false;
    EigenMatrix unused;
    if (!assembleSexpatCovFromGeometry(
            *this, backend(), geom, *sexpat_cov_func, x_ind, unused,
            /*do_reduce=*/true, serial_per_rank, &active_theta, nullptr,
            &derivative_lengths, &weight, &contractions)) {
        contractions.resize(0);
        return false;
    }
    return true;
}

#ifdef GPR_LINALG_SCALAPACK
GaussianProcessRegression::DistributedCovarianceStatus
GaussianProcessRegression::assembleTrainingCovarianceDistributedFromGeometry(
    const TrainingKernelGeometry& geom, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, std::vector<double>& covariance,
    int* descriptor)
{
    ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
    const bool invalid =
        !geom.valid || geom.n != x.rows() || x.rows() <= 0 ||
        x.rows() > std::numeric_limits<int>::max() ||
        x_ind.size() != x.rows() || sexpat_cov_func == nullptr ||
        lik_gaussian == nullptr ||
        std::any_of(geom.blocks.begin(), geom.blocks.end(),
                    [&](const auto& block) {
                        return !trainingBlockGeometryUsable(geom, block);
                    });
    bool usable =
        !invalid && pairLocalCoversGeometry(geom) && hasTrainingPermutation();
    pairlocal::Weights weights;
    if (usable) {
        usable = !sexpat_cov_func->usesManifoldChart() &&
                 !sexpat_cov_func->usesGeodesicHeatKernel();
        weights = pairlocal::weightsFromLogParameters(
            sexpat_cov_func->combineParameters(), geom.pair_local.n_pt);
        usable = usable && weights.valid &&
                 training_permutation_.perm.size() ==
                     static_cast<std::size_t>(x.rows());
    }
    const Eigen::Index tile = geom.pair_local.dof + 1;
    const Eigen::Index configurations = geom.pair_local.n_conf;
    if (usable) {
        for (Eigen::Index i = 0; i < configurations && usable; ++i)
            for (Eigen::Index channel = 0; channel < tile; ++channel)
                if (training_permutation_.perm[i * tile + channel] !=
                        channel * configurations + i ||
                    x_ind(channel * configurations + i) != channel) {
                    usable = false;
                    break;
                }
    }
    // Assembled writes noise and jitter into the factor. The energy caller
    // treats that status as final and skips rigid-null deflation and the
    // diagonal correction, so either request has to take the other path.
    if (use_rigid_null_deflation_ || use_correction_) usable = false;
    // Every rank takes the same assembly path, including a rank whose
    // geometry has been invalidated independently of its peers.
    constexpr unsigned invalid_bit = 1u, unsupported_bit = 2u;
    const unsigned flags = linalg::rank_flags(
        (invalid ? invalid_bit : 0u) | (usable ? 0u : unsupported_bit),
        backend().mpi());
    if (flags & invalid_bit) return DistributedCovarianceStatus::Invalid;
    if (flags & unsupported_bit)
        return DistributedCovarianceStatus::Unsupported;

    auto& state = backend().distributed();
    const int n = static_cast<int>(x.rows());
    state.make_desc(n, n, descriptor);
    const int leading = descriptor[8];
    covariance.assign(static_cast<std::size_t>(leading) * state.local_cols(n),
                      0.0);
    const Eigen::VectorXd noise =
        permuteTrainingVector(lik_gaussian->evaluateTrainingVariance(x));
    std::vector<std::pair<Eigen::Index, Eigen::Index>> owned;
    const bool aligned = state.block_size() == tile;
    // A rectangle intersects this rank when both of its index intervals
    // contain a block owned by the corresponding process coordinate.
    const auto intersects = [&](Eigen::Index configuration, int coordinate,
                                int processes) {
        const Eigen::Index first = configuration * tile / state.block_size();
        const Eigen::Index last =
            ((configuration + 1) * tile - 1) / state.block_size();
        const Eigen::Index next =
            first + (coordinate - first % processes + processes) % processes;
        return next <= last;
    };
    std::vector<bool> owned_rows(configurations), owned_columns(configurations);
    for (Eigen::Index i = 0; i < configurations; ++i) {
        owned_rows[i] = intersects(i, state.myrow(), state.nprow());
        owned_columns[i] = intersects(i, state.mycol(), state.npcol());
    }
    for (Eigen::Index i = 0; i < configurations; ++i) {
        if (!owned_rows[i]) continue;
        for (Eigen::Index j = 0; j <= i; ++j)
            if (owned_columns[j]) owned.emplace_back(i, j);
    }
    const Eigen::VectorXd channels =
        Eigen::VectorXd::LinSpaced(tile, 0.0, static_cast<double>(tile - 1));
    const int thread_budget =
        std::max(1, std::max(backend().local().concurrency(),
                             linalg::tileThreadCount().load()));
    const std::size_t workers =
        std::min(owned.size(), static_cast<std::size_t>(thread_budget));
    const auto run_distributed_worker = [&](long worker) {
        pairlocal::TileEvaluator evaluator(geom.pair_local, weights);
        Eigen::MatrixXd block;
        EigenMatrix values(tile, tile);
        for (std::size_t k = static_cast<std::size_t>(worker); k < owned.size();
             k += workers) {
            const auto [i, j] = owned[k];
            evaluator.prepare(i, j);
            evaluator.tile(0, block);
            values.setZero();
            values.noalias() += block;
            if (i == j) {
                applyKernelNugget(values, n);
                detail::addSeparatedConstantNugget(
                    const_cov_fun.get(), channels, kernelNuggetCoefficient(n),
                    values);
                values.diagonal() += noise.segment(i * tile, tile);
                if (jitter_sigma2 > 0.0)
                    values.diagonal().array() += jitter_sigma2;
            }
            const auto local_offset = [&](int row, int column) {
                const int local_row = state.local_index_for_global(
                    row, state.block_size(), state.myrow(), state.nprow());
                const int local_column = state.local_index_for_global(
                    column, state.block_size(), state.mycol(), state.npcol());
                return static_cast<std::size_t>(local_row) +
                       static_cast<std::size_t>(local_column) * leading;
            };
            if (aligned) {
                Eigen::Map<EigenMatrix, 0, Eigen::OuterStride<>> destination(
                    covariance.data() + local_offset(i * tile, j * tile), tile,
                    tile, Eigen::OuterStride<>(leading));
                destination = values;
            } else {
                for (Eigen::Index c = 0; c < tile; ++c)
                    for (Eigen::Index r = 0; r < tile; ++r)
                        if (state.owns_global_entry(i * tile + r, j * tile + c))
                            covariance[local_offset(
                                i * tile + r, j * tile + c)] = values(r, c);
            }
        }
    };
    if (workers > 1) {
        const linalg::ScopedSerialProducts serial_products;
        linalg::TilePool::instance().runWith(static_cast<int>(workers),
                                             static_cast<long>(workers),
                                             run_distributed_worker);
    } else if (workers == 1) {
        run_distributed_worker(0);
    }
    ++distributed_training_covariance_assemblies_for_testing_;
    ++pair_local_assemblies_for_testing_;
    ++training_geometry_apply_calls_for_testing_;
    is_training_cov_matrix_evaluated = true;
    return DistributedCovarianceStatus::Assembled;
}
#endif

bool GaussianProcessRegression::evaluateTrainingCovarianceMatrixFromGeometry(
    const TrainingKernelGeometry& geom, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix, bool serial_per_rank,
    bool include_constant, bool include_noise)
{
    ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
    const auto asm_t0 = std::chrono::steady_clock::now();
    struct AsmReport {
        const std::chrono::steady_clock::time_point& t0;
        Eigen::Index rows;
        std::size_t blocks;
        ~AsmReport()
        {
            if (std::getenv("GPR_GEOM_DEBUG")) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
                std::fprintf(
                    stderr,
                    "[geom] apply n=%lld blocks=%zu ms=%.1f rss_mb=%.0f\n",
                    static_cast<long long>(rows), blocks, ms,
                    PhaseTimers::residentMegabytes());
            }
        }
    } asm_report{asm_t0, x.rows(), geom.blocks.size()};
    bool invalid_geometry =
        !geom.valid || geom.n != x.rows() || x.rows() <= 0 ||
        x.rows() > std::numeric_limits<int>::max() ||
        x_ind.size() != x.rows() || !x_ind.allFinite() ||
        sexpat_cov_func == nullptr || lik_gaussian == nullptr ||
        std::any_of(geom.blocks.begin(), geom.blocks.end(),
                    [&](const auto& block) {
                        return !trainingBlockGeometryUsable(geom, block);
                    });
    // All participants reject invalid geometry before any rank enters the
    // matrix reduction. Rank-local queries leave the factor's grid intact.
    if (!serial_per_rank)
        invalid_geometry = linalg::any_rank(invalid_geometry, backend().mpi());
    if (invalid_geometry) {
        if (std::getenv("GPR_GEOM_DEBUG"))
            std::fprintf(stderr, "[geom] fallback at apply line %d\n",
                         __LINE__);
        return false;
    }
    const Index_t n = static_cast<Index_t>(x.rows());
    if (std::getenv("GPR_GEOM_DEBUG"))
        std::fprintf(stderr, "[geom]   apply entry rss_mb=%.0f\n",
                     PhaseTimers::residentMegabytes());
    cov_matrix.resize(n, n);
    cov_matrix.setZero();

    EigenMatrix Ktemp;
#ifdef GPR_LINALG_SCALAPACK
    auto& _st = backend().distributed();
    // serial_per_rank callers assemble rank-locally and must not touch
    // BLACS: initialize() rebuilds the grid whenever the requested block
    // size differs from the live one, and that drops the cached Cholesky
    // factor. A query side carries one channel per configuration, so it
    // requests a block size of 1 against a training grid tiled by D+1 and
    // would destroy a factor the caller still needs.
    if (!serial_per_rank) {
        const int tile_size =
            static_cast<int>(detail::storedObservationChannelCount(x_ind));
        _st.initialize(tile_size);
    }
    if (std::getenv("GPR_GEOM_DEBUG"))
        std::fprintf(stderr, "[geom]   after st.init rss_mb=%.0f\n",
                     PhaseTimers::residentMegabytes());
    bool replicated = false;
    const bool assembled = assembleSexpatCovFromGeometry(
        *this, backend(), geom, *sexpat_cov_func, x_ind, Ktemp,
        /*do_reduce=*/false, serial_per_rank, nullptr, nullptr, nullptr,
        nullptr, nullptr, &replicated);
    if (!assembled && std::getenv("GPR_GEOM_DEBUG"))
        std::fprintf(stderr, "[geom] fallback at apply line %d\n", __LINE__);
    // do_reduce is false, so a worker failure is not reduced inside
    // assembleSexpatCovFromGeometry. Agree before the disjoint sum below;
    // a serial caller never enters either collective.
    bool assembly_failed = !assembled;
    if (!serial_per_rank)
        assembly_failed = linalg::any_rank(assembly_failed, backend().mpi());
    if (assembly_failed) return false;
    // Reduce the one-owner-per-block sexpat partials BEFORE the
    // constant block and noise diagonal: disjoint support keeps the
    // Allreduce exact, and the rank-local const + lik adds reproduce
    // the single-rank assembly order bit-for-bit at every rank count.
    if (!replicated && !serial_per_rank && _st.nprocs() > 1) {
        for (Eigen::Index offset = 0; offset < Ktemp.size();) {
            const int count = static_cast<int>(std::min<Eigen::Index>(
                Ktemp.size() - offset, std::numeric_limits<int>::max()));
            backend().disjoint_sum_bcast(Ktemp.data() + offset, count);
            offset += count;
        }
        ++distributed_training_covariance_assemblies_for_testing_;
    }
    addConstantCovarianceBlock(include_constant ? const_cov_fun.get() : nullptr,
                               x_ind, x_ind, cov_matrix);
    cov_matrix.noalias() += Ktemp;
    applyKernelNugget(cov_matrix, n);
    if (!include_constant)
        detail::addSeparatedConstantNugget(
            const_cov_fun.get(), x_ind, kernelNuggetCoefficient(n), cov_matrix);
    if (std::getenv("GPR_GEOM_DEBUG"))
        std::fprintf(stderr, "[geom]   after sexpat rss_mb=%.0f\n",
                     PhaseTimers::residentMegabytes());
    if (include_noise)
        cov_matrix.diagonal() += lik_gaussian->evaluateTrainingVariance(x);
    if (std::getenv("GPR_GEOM_DEBUG"))
        std::fprintf(stderr, "[geom]   after lik rss_mb=%.0f\n",
                     PhaseTimers::residentMegabytes());
#else
    addConstantCovarianceBlock(include_constant ? const_cov_fun.get() : nullptr,
                               x_ind, x_ind, cov_matrix);
    if (!assembleSexpatCovFromGeometry(
            *this, backend(), geom, *sexpat_cov_func, x_ind, Ktemp,
            /*do_reduce=*/!serial_per_rank, serial_per_rank)) {
        if (std::getenv("GPR_GEOM_DEBUG"))
            std::fprintf(stderr, "[geom] fallback at apply line %d\n",
                         __LINE__);
        return false;
    }
    cov_matrix.noalias() += Ktemp;
    applyKernelNugget(cov_matrix, n);
    if (!include_constant)
        detail::addSeparatedConstantNugget(
            const_cov_fun.get(), x_ind, kernelNuggetCoefficient(n), cov_matrix);
    if (include_noise)
        cov_matrix.diagonal() += lik_gaussian->evaluateTrainingVariance(x);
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

bool GaussianProcessRegression::evaluateTrainingCovarianceInFactorOrder(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix,
    bool include_noise)
{
#ifdef GPR_LINALG_SCALAPACK
    (void)x;
    (void)x_ind;
    (void)cov_matrix;
    (void)include_noise;
    return false;
#else
    if (!hasTrainingPermutation() || sexpat_cov_func == nullptr ||
        lik_gaussian == nullptr)
        return false;
    TrainingKernelGeometry local_geometry;
    const TrainingKernelGeometry* geom = nullptr;
    {
        ScopedPhaseTimer preparation_timer(PhaseTimers::assembly_seconds);
        geom = fitGeometryFor(x, x_ind);
        if (geom == nullptr &&
            prepareTrainingKernelGeometry(x, x_ind, local_geometry))
            geom = &local_geometry;
    }
    return geom != nullptr &&
           evaluateTrainingCovarianceInFactorOrderFromGeometry(
               *geom, x, x_ind, cov_matrix, include_noise);
#endif
}

bool GaussianProcessRegression::
    evaluateTrainingCovarianceInFactorOrderFromGeometry(
        const TrainingKernelGeometry& geom, const EigenMatrix& x,
        const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix,
        bool include_noise)
{
#ifdef GPR_LINALG_SCALAPACK
    (void)geom;
    (void)x;
    (void)x_ind;
    (void)cov_matrix;
    (void)include_noise;
    return false;
#else
    const Index_t n = static_cast<Index_t>(x.rows());
    if (!hasTrainingPermutation() || sexpat_cov_func == nullptr ||
        lik_gaussian == nullptr || n <= 0 ||
        x.rows() > std::numeric_limits<int>::max() || x_ind.size() != n ||
        !x_ind.allFinite() ||
        training_permutation_.inv_perm.size() != static_cast<std::size_t>(n) ||
        !geom.valid || geom.n != n ||
        std::any_of(geom.blocks.begin(), geom.blocks.end(),
                    [&](const auto& block) {
                        return !trainingBlockGeometryUsable(geom, block);
                    }))
        return false;
    ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
    const auto& placement = training_permutation_.inv_perm;
    EigenMatrix Ktemp;
    if (!assembleSexpatCovFromGeometry(
            *this, backend(), geom, *sexpat_cov_func, x_ind, Ktemp,
            /*do_reduce=*/true, /*serial_per_rank=*/false, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, &placement))
        return false;
    // The same sequence as the channel-major assembly with the constant
    // excluded, each diagonal entry moved to its factor position.
    cov_matrix.resize(n, n);
    cov_matrix.setZero();
    cov_matrix.noalias() += Ktemp;
    Ktemp.resize(0, 0);
    applyKernelNugget(cov_matrix, n);
    if (const_cov_fun != nullptr) {
        const double eta = kernelNuggetCoefficient(n);
        if (eta != 0.0) {
            const Eigen::Index count =
                detail::leadingDerivativeBlockSize(x_ind, 0.0);
            for (Eigen::Index row = 0; row < count; ++row) {
                const auto at = placement[static_cast<std::size_t>(row)];
                cov_matrix(at, at) += eta * const_cov_fun->getConstSigma2();
            }
        }
    }
    if (include_noise) {
        const Eigen::VectorXd noise = lik_gaussian->evaluateTrainingVariance(x);
        for (Eigen::Index row = 0; row < n; ++row) {
            const auto at = placement[static_cast<std::size_t>(row)];
            cov_matrix(at, at) += noise(row);
        }
    }
    is_training_cov_matrix_evaluated = true;
    ++training_geometry_apply_calls_for_testing_;
    ++factor_order_assemblies_for_testing_;
    return true;
#endif
}

bool GaussianProcessRegression::evaluateTrainingCrossCovarianceInFactorOrder(
    const EigenMatrix& query, const Eigen::VectorXd& query_ind,
    EigenMatrix& cross) const
{
#ifdef GPR_LINALG_SCALAPACK
    (void)query;
    (void)query_ind;
    (void)cross;
    return false;
#else
    const auto& placement = training_permutation_.inv_perm;
    if (!hasTrainingPermutation() || sexpat_cov_func == nullptr ||
        sexpat_cov_func->usesManifoldChart() ||
        placement.size() != static_cast<std::size_t>(R_matrix.rows()))
        return false;
    const Eigen::Index dimensions = 3 * atoms_config.atoms_mov.type.size();
    JointOperand left, right;
    if (!extractCompleteJointPositions(R_matrix, R_indices, dimensions, left) ||
        !extractCompleteJointPositions(query, query_ind, dimensions, right))
        return false;
    const auto kernel = sexpat_cov_func->assembledOperator();
    const EigenMatrix joint = kernel
                                  ? kernel->jointEnergyGradientCrossCovariance(
                                        left.positions, right.positions)
                                  : Sexpat(*sexpat_cov_func)
                                        .jointEnergyGradientCrossCovariance(
                                            left.positions, right.positions);
    cross = scatterJointBlockToRows(joint, left, right, placement);
    if (const_cov_fun != nullptr && const_cov_fun->getConstSigma2() != 0.0) {
        const double const_sigma2 = const_cov_fun->getConstSigma2();
        const Eigen::Index row_block =
            detail::leadingDerivativeBlockSize(R_indices, 0.0);
        const Eigen::Index col_block =
            detail::leadingDerivativeBlockSize(query_ind, 0.0);
        if (row_block > 0 && col_block > 0 && row_block <= cross.rows() &&
            col_block <= cross.cols()) {
            for (Eigen::Index col = 0; col < col_block; ++col)
                for (Eigen::Index row = 0; row < row_block; ++row)
                    cross(placement[static_cast<std::size_t>(row)], col) +=
                        const_sigma2;
        }
    }
    ++factor_order_cross_assemblies_for_testing_;
    return true;
#endif
}

EigenMatrix GaussianProcessRegression::trainingCrossCovarianceInFactorRows(
    const EigenMatrix& query, const Eigen::VectorXd& query_ind,
    bool serial_per_rank) const
{
    EigenMatrix cross;
    if (evaluateTrainingCrossCovarianceInFactorOrder(query, query_ind, cross))
        return cross;
    evaluateCovarianceMatrix(R_matrix, query, R_indices, query_ind, cross,
                             serial_per_rank);
    return permuteTrainingRows(cross);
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
    const Eigen::VectorXd& x2_ind, std::vector<double>& cov_dist, int* desc,
    linalg::BackendContext* workspace, bool lower_only)
{
    if (x1.rows() == 0 || x2.rows() == 0 || x1_ind.size() == 0 ||
        x2_ind.size() == 0 || x1.rows() > std::numeric_limits<int>::max() ||
        x2.rows() > std::numeric_limits<int>::max()) {
        cov_dist.clear();
        if (desc != nullptr) std::fill(desc, desc + 9, 0);
        return;
    }

    auto& st = (workspace ? *workspace : backend()).distributed();
    const Index_t obs_tile_size1 =
        static_cast<Index_t>(detail::storedObservationChannelCount(x1_ind));
    const Index_t obs_tile_size2 =
        static_cast<Index_t>(detail::storedObservationChannelCount(x2_ind));
    st.initialize(static_cast<int>(obs_tile_size1));

    const int m = static_cast<int>(x1.rows());
    const int n = static_cast<int>(x2.rows());
    const auto rectangular_tiles = [](const Eigen::VectorXd& indices,
                                      Index_t tile_size) {
        if (tile_size == 0 || indices.size() % tile_size != 0) return false;
        for (Eigen::Index row = tile_size; row < indices.size(); ++row)
            if (indices(row) != indices(row % tile_size)) return false;
        return true;
    };
    if (!rectangular_tiles(x1_ind, obs_tile_size1) ||
        !rectangular_tiles(x2_ind, obs_tile_size2)) {
        const auto rows = buildStructuredPermutation(x1_ind);
        const auto columns = buildStructuredPermutation(x2_ind);
        const EigenMatrix grouped_x1 = permuteMatrixRows(x1, rows);
        const EigenMatrix grouped_x2 = permuteMatrixRows(x2, columns);
        const Eigen::VectorXd grouped_ind1 = permuteVector(x1_ind, rows);
        const Eigen::VectorXd grouped_ind2 = permuteVector(x2_ind, columns);
        Eigen::VectorXd derivatives1, derivatives2;
        extractUniqueIndices(grouped_ind1, derivatives1);
        extractUniqueIndices(grouped_ind2, derivatives2);
        EigenMatrix covariance;
        applyCrossCovarianceFunction(
            grouped_x1, grouped_x2, grouped_ind1, derivatives1, grouped_ind2,
            derivatives2, *sexpat_cov_func, covariance, /*do_reduce=*/false);
        addConstantCovarianceBlock(const_cov_fun.get(), grouped_ind1,
                                   grouped_ind2, covariance);
        st.make_desc(m, n, desc);
        const int leading = desc[8];
        cov_dist.assign(static_cast<std::size_t>(leading) * st.local_cols(n),
                        0.0);
        for (int column = 0; column < n; ++column) {
            const int global_column = columns.perm[column];
            for (int row = 0; row < m; ++row) {
                const int global_row = rows.perm[row];
                if ((lower_only && global_row < global_column) ||
                    !st.owns_global_entry(global_row, global_column))
                    continue;
                const int local_row = st.local_index_for_global(
                    global_row, st.block_size(), st.myrow(), st.nprow());
                const int local_column = st.local_index_for_global(
                    global_column, st.block_size(), st.mycol(), st.npcol());
                cov_dist[local_row + static_cast<std::size_t>(local_column) *
                                         leading] = covariance(row, column);
            }
        }
        return;
    }
    gpr::assertMsg(
        obs_tile_size1 > 0 && obs_tile_size2 > 0 && m % obs_tile_size1 == 0 &&
            n % obs_tile_size2 == 0,
        "ScaLAPACK cross-covariance assembly requires observation blocks");

    st.make_desc(m, n, desc);
    // desc[8] is the ScaLAPACK leading dimension. It is at least 1 when
    // this rank owns no rows, so the buffer is LLD times local columns.
    const int leading = desc[8];
    cov_dist.assign(static_cast<size_t>(leading) * st.local_cols(n), 0.0);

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
    pairlocal::TiledLayoutSource tiles;
    if (use_pair_local_tiles_ && !sexpat_cov_func->usesManifoldChart() &&
        !sexpat_cov_func->usesGeodesicHeatKernel())
        (void)tiles.prepare(sexpat_cov_func->getConfInfo(),
                            sexpat_cov_func->combineParameters(), x1,
                            obs_tile_size1, tile_ind1, x2, obs_tile_size2,
                            tile_ind2, sexpat_cov_func->farFieldRadius());
    // With both tiles equal to the block size every tile has one owner and
    // contiguous local storage.
    const bool whole_tiles =
        st.block_size() == obs_tile_size1 && obs_tile_size1 == obs_tile_size2;
    const auto scatter_cross_tile = [&](Index_t obs_i, Index_t obs_j,
                                        const EigenMatrix& tile_cov) {
        const int row_start = static_cast<int>(obs_i * obs_tile_size1);
        const int col_start = static_cast<int>(obs_j * obs_tile_size2);
        if (whole_tiles) {
            const int dist_i = st.local_index_for_global(
                row_start, st.block_size(), st.myrow(), st.nprow());
            const int dist_j = st.local_index_for_global(
                col_start, st.block_size(), st.mycol(), st.npcol());
            Eigen::Map<EigenMatrix, 0, Eigen::OuterStride<>> target(
                cov_dist.data() + static_cast<size_t>(dist_i) +
                    static_cast<size_t>(dist_j) * leading,
                obs_tile_size1, obs_tile_size2, Eigen::OuterStride<>(leading));
            target = tile_cov;
            return;
        }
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
                         static_cast<size_t>(dist_j) * leading] =
                    tile_cov(local_i, local_j);
            }
        }
    };
    const int thread_budget =
        std::max(1, std::max(backend().local().concurrency(),
                             linalg::tileThreadCount().load()));
    if (tiles.ready() && thread_budget > 1) {
        std::vector<std::pair<Index_t, Index_t>> owned_tiles;
        for (Index_t obs_i = 0; obs_i < n_obs1; ++obs_i) {
            const int row_start = static_cast<int>(obs_i * obs_tile_size1);
            for (Index_t obs_j = 0; obs_j < n_obs2; ++obs_j) {
                if (lower_only && obs_j > obs_i) break;
                const int col_start = static_cast<int>(obs_j * obs_tile_size2);
                if (whole_tiles ? !st.owns_global_entry(row_start, col_start)
                                : !owns_any_entry(row_start, obs_tile_size1,
                                                  col_start, obs_tile_size2))
                    continue;
                owned_tiles.emplace_back(obs_i, obs_j);
            }
        }
        const std::size_t workers = std::min(
            owned_tiles.size(), static_cast<std::size_t>(thread_budget));
        const auto run_cross_worker = [&](long worker) {
            pairlocal::TileEvaluator evaluator = tiles.makeEvaluator();
            EigenMatrix local_cov(obs_tile_size1, obs_tile_size2);
            EigenMatrix local_temp;
            EigenMatrix scratch;
            for (std::size_t k = static_cast<std::size_t>(worker);
                 k < owned_tiles.size(); k += workers) {
                const auto [obs_i, obs_j] = owned_tiles[k];
                tiles.tileWith(obs_i, obs_j, evaluator, scratch, local_temp);
                local_cov = (local_temp.array() + 0.0).matrix();
                addConstantCovarianceBlock(const_cov_fun.get(), tile_ind1,
                                           tile_ind2, local_cov);
                scatter_cross_tile(obs_i, obs_j, local_cov);
            }
        };
        if (workers > 1) {
            const linalg::ScopedSerialProducts serial_products;
            linalg::TilePool::instance().runWith(static_cast<int>(workers),
                                                 static_cast<long>(workers),
                                                 run_cross_worker);
        } else if (workers == 1) {
            run_cross_worker(0);
        }
        return;
    }
    tile_cov.resize(obs_tile_size1, obs_tile_size2);
    for (Index_t obs_i = 0; obs_i < n_obs1; ++obs_i) {
        const int row_start = static_cast<int>(obs_i * obs_tile_size1);
        const EigenMatrix x_tile_i = x1.middleRows(row_start, obs_tile_size1);

        for (Index_t obs_j = 0; obs_j < n_obs2; ++obs_j) {
            if (lower_only && obs_j > obs_i) break;
            const int col_start = static_cast<int>(obs_j * obs_tile_size2);
            if (whole_tiles ? !st.owns_global_entry(row_start, col_start)
                            : !owns_any_entry(row_start, obs_tile_size1,
                                              col_start, obs_tile_size2))
                continue;

            if (tiles.ready()) {
                tiles.tile(obs_i, obs_j, tile_temp);
            } else {
                const EigenMatrix x_tile_j =
                    x2.middleRows(col_start, obs_tile_size2);
                applyCrossCovarianceFunction(
                    x_tile_i, x_tile_j, tile_ind1, tile_uDdim1, tile_ind2,
                    tile_uDdim2, *sexpat_cov_func, tile_temp, false);
            }
            // The serial assembly adds the kernel to a block of zeros and
            // constants. The same sum turns a negative zero into +0.
            tile_cov = (tile_temp.array() + 0.0).matrix();
            addConstantCovarianceBlock(const_cov_fun.get(), tile_ind1,
                                       tile_ind2, tile_cov);
            scatter_cross_tile(obs_i, obs_j, tile_cov);
        }
    }
}
#endif

void GaussianProcessRegression::assignBlockToMatrix(
    const Eigen::VectorXd& ind_Ddim1, const Eigen::VectorXd& ind_Ddim2,
    const Index_t row_val, const Index_t col_val, const FieldMatrixd& field,
    EigenMatrix& matrix, bool transpose_field) const
{
    const auto row_block = observationChannelBlock(ind_Ddim1, row_val);
    const auto col_block = observationChannelBlock(ind_Ddim2, col_val);
    const Eigen::Index i_start = row_block.start;
    const Eigen::Index j_start = col_block.start;
    const Eigen::Index block_rows = row_block.count;
    const Eigen::Index block_cols = col_block.count;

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
    double& quad_accum, bool transpose_field, bool accumulate_quad,
    double diagonal_nugget, EigenMatrix* trace_sink)
{
    const EigenMatrix* trace_probe_W = hutch_trace_W_;
    const EigenMatrix* trace_probe_Z = hutch_trace_Z_;
    const EigenMatrix* hssvd_trace_basis = hssvd_trace_basis_;
    const EigenMatrix* hssvd_trace_weighted_basis = hssvd_trace_weighted_basis_;
    const auto row_block = observationChannelBlock(ind_Ddim1, row_val);
    const auto col_block = observationChannelBlock(ind_Ddim2, col_val);
    const Eigen::Index i_start = row_block.start;
    const Eigen::Index j_start = col_block.start;
    const Eigen::Index block_rows = row_block.count;
    const Eigen::Index block_cols = col_block.count;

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

    auto contract_block = [&](const auto& field_block) {
        if (trace_sink != nullptr) {
            trace_sink->block(i_start, j_start, block_rows, block_cols) =
                field_block;
        } else if (hssvd_trace) {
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

    auto accumulate_from_block = [&](const auto& field_block) {
        if (diagonal_nugget > 0.0 && i_start == j_start &&
            block_rows == block_cols) {
            EigenMatrix regularized = field_block;
            regularized.diagonal().array() +=
                diagonal_nugget * field_block.diagonal().array();
            contract_block(regularized);
            if (!accumulate_quad) {
                quad_accum += diagonal_nugget *
                              (b.segment(i_start, block_rows).array().square() *
                               field_block.diagonal().array())
                                  .sum();
            }
        } else {
            contract_block(field_block);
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
    const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim, const Index_t ind,
    FieldMatrixd& x_loc) const
{
    const auto block = observationChannelBlock(ind_Ddim, ind);
    const Eigen::Index n_cols = x.cols();
    if (ind_Ddim.size() != x.rows() || x_loc.cols() < n_cols)
        throw std::invalid_argument(
            "coordinate channel block has invalid shape");
    if (block.count != x_loc.rows()) {
        x_loc.resize(block.count, x_loc.cols());
        x_loc.setZero();
    }
    x_loc.block(0, 0, block.count, n_cols) =
        x.block(block.start, 0, block.count, n_cols);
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

    // Drop non-finite and non-positive values. NaN compares false against
    // zero, and casting NaN or Inf to Index_t is undefined.
    auto it = std::remove_if(unique_ind_loc.begin(), unique_ind_loc.end(),
                             [](const double value) {
                                 return !std::isfinite(value) || value <= 0.0;
                             });
    unique_ind_loc.erase(it, unique_ind_loc.end());

    // erase all duplicates and sort
    sort(unique_ind_loc.begin(), unique_ind_loc.end());
    unique_ind_loc.erase(unique(unique_ind_loc.begin(), unique_ind_loc.end()),
                         unique_ind_loc.end());

    Eigen::Map<Eigen::VectorXd> map(unique_ind_loc.data(),
                                    unique_ind_loc.size());
    output_ind = map;
}

bool GaussianProcessRegression::tryDeflateFactorSignalCovariance(
    const EigenMatrix& x_ordered, const Eigen::VectorXd& ind_ordered,
    const Eigen::VectorXd& noise_ordered, double extra_uniform_noise,
    EigenMatrix& signal_cov, const Eigen::VectorXd& constant_update,
    Eigen::VectorXd& factor_constant, bool factor_order)
{
    const bool unsupported =
        !supportsRigidNullDeflation() || sexpat_cov_func == nullptr ||
        lik_gaussian == nullptr || sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel() || principled_nugget_;
    const AtomsConfiguration& effective_conf =
        (sexpat_cov_func != nullptr &&
         sexpat_cov_func->getConfInfo().atoms_mov.type.size() > 0)
            ? sexpat_cov_func->getConfInfo()
            : atoms_config;

    if (!detail::prepareRigidDeflationState(
            use_rigid_null_deflation_, factor_order, effective_conf, x_ordered,
            ind_ordered, noise_ordered, extra_uniform_noise, unsupported,
            rigid_deflation_, rigid_deflation_diag_)) {
        rigid_deflation_.reset();
        if (report_level >= 2) {
            log_man << "Rigid-null deflation skipped: reason="
                    << rigid_deflation_diag_.reason
                    << " full_rows=" << rigid_deflation_diag_.full_rows
                    << ".\n";
        }
        return false;
    }

    if (!detail::verifySignalKernelRigidNullspace(signal_cov, rigid_deflation_,
                                                  rigid_deflation_diag_)) {
        rigid_deflation_.reset();
        if (report_level >= 2) {
            log_man << "Rigid-null deflation skipped: reason="
                    << rigid_deflation_diag_.reason << " kr_rel="
                    << rigid_deflation_diag_.kernel_relative_null_norm << ".\n";
        }
        return false;
    }

    signal_cov = rigid_deflation_.projectSymmetric(signal_cov);
    if (factor_order) {
        for (Eigen::Index i = 0; i < rigid_deflation_.num_geometries; ++i) {
            const auto& blk =
                rigid_deflation_.blocks[static_cast<std::size_t>(i)];
            signal_cov(blk.deflated_row_offset, blk.deflated_row_offset) +=
                noise_ordered(blk.full_row_offset) + extra_uniform_noise;
            if (blk.deflated_grad_dim > 0) {
                signal_cov.diagonal()
                    .segment(blk.deflated_row_offset + 1, blk.deflated_grad_dim)
                    .array() += blk.grad_noise_variance;
            }
        }
        if (constant_update.size() == x_ordered.rows()) {
            factor_constant = rigid_deflation_.projectVector(constant_update);
        }
    }
    rigid_deflation_.active = true;
    if (report_level >= 2) {
        log_man << "Rigid-null deflation applied: reason="
                << rigid_deflation_diag_.reason
                << " rows=" << rigid_deflation_diag_.full_rows << "->"
                << rigid_deflation_diag_.deflated_rows
                << " rigid_modes=" << rigid_deflation_diag_.rigid_modes
                << " kr_rel=" << rigid_deflation_diag_.kernel_relative_null_norm
                << ".\n";
    }
    return true;
}

}  // namespace gpr
