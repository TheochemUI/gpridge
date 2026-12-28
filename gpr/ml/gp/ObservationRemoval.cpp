// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../linalg/SafeMath.h"
#include "../../linalg/TeamFactor.h"
#include "../../linalg/TileParallel.h"
#include "../GaussianProcessRegression.h"
#include "../PermutationUtils.h"
#include "Helpers.h"
#include "KernelGeometryIdentity.h"
#ifdef GPR_LINALG_KOKKOS
#include "../../linalg/KokkosMolecularPosterior.h"
#endif
#ifdef GPR_LINALG_SCALAPACK
#include "../../linalg/CanonicalTriangular.h"
#include "../../linalg/DistributedState.h"
#include "ScalapackState.h"
#endif

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace gpr {
namespace {

constexpr double unavailable = std::numeric_limits<double>::infinity();

// Rows for geometry j in the energy-first, channel-major training layout.
Eigen::VectorXi geometryRows(Eigen::Index j, Eigen::Index n_obs,
                             Eigen::Index block)
{
    Eigen::VectorXi rows(block);
    for (Eigen::Index r = 0; r < block; ++r)
        rows(r) = static_cast<int>(j + r * n_obs);
    return rows;
}

struct RemovalPivot {
    EigenMatrix column;
    Eigen::LDLT<EigenMatrix> diagonal;
};

// W = K_qt P. Removing geometry j shifts the posterior mean at query i
// by w_i u and increases its variance by w_i G^-1 w_i^T. Both can affect
// acquisition. Compare them in target units for every force and energy.
double worstBandChange(const EigenMatrix& W, const Eigen::VectorXi& rows,
                       const Eigen::LDLT<EigenMatrix>& solver,
                       const Eigen::VectorXd& u)
{
    double worst = 0.0;
    Eigen::VectorXd w(rows.size());
    for (Eigen::Index i = 0; i < W.rows(); ++i) {
        for (Eigen::Index r = 0; r < rows.size(); ++r)
            w(r) = W(i, rows(r));
        const double shift = safemath::reproDot(w, u);
        const Eigen::VectorXd projected = solver.solve(w);
        const double gain = safemath::reproDot(w, projected);
        if (!std::isfinite(shift) || !std::isfinite(gain)) return unavailable;
        worst = std::max(worst, std::abs(shift));
        if (gain > 0.0) worst = std::max(worst, std::sqrt(gain));
    }
    return worst;
}

}  // namespace

struct GaussianProcessRegression::RemovalScores {
    const Coord* band = nullptr;
    Eigen::Index count = 0;
    Eigen::VectorXd norms;
    Eigen::VectorXd influence;
    std::vector<Eigen::Index> evicted;
};

bool GaussianProcessRegression::observationBandInfluence(
    const Observation& observation, const Coord& band_positions,
    Eigen::VectorXd& influence, bool collective)
{
    return observationBandInfluence(observation, band_positions, influence,
                                    collective, {});
}

bool GaussianProcessRegression::observationBandInfluence(
    const Observation& observation, const Coord& band_positions,
    Eigen::VectorXd& influence, bool collective,
    const std::vector<char>& protected_rows, Eigen::VectorXd* removal_norm)
{
    if (band_positions.rows() == 0 ||
        band_positions.cols() != observation.R.cols())
        return false;
    RemovalScores scores;
    scores.band = &band_positions;
    if (!scoreObservationRemoval(observation, protected_rows, collective,
                                 scores))
        return false;
    influence = std::move(scores.influence);
    if (removal_norm) *removal_norm = std::move(scores.norms);
    return true;
}

bool GaussianProcessRegression::selectCeilingEvictions(
    const Observation& observation, Eigen::Index count,
    const std::vector<char>& protected_rows,
    std::vector<Eigen::Index>& evicted_rows, bool collective)
{
    evicted_rows.clear();
    if (count <= 0) return true;
    const auto n_obs = observation.R.rows();
    if (count == 1 || !principled_nugget_ || principledNuggetFrozen()) {
        RemovalScores scores;
        scores.count = count;
        if (!scoreObservationRemoval(observation, protected_rows, collective,
                                     scores))
            return false;
        evicted_rows = std::move(scores.evicted);
        return true;
    }

    // Each deletion changes the nugget on every remaining diagonal.
    // Score the new covariance and map the chosen row back to the input.
    Observation working = observation;
    auto mask = protected_rows;
    std::vector<Eigen::Index> original(static_cast<std::size_t>(n_obs));
    std::iota(original.begin(), original.end(), Eigen::Index{0});
    for (Eigen::Index step = 0; step < count; ++step) {
        RemovalScores scores;
        scores.count = 1;
        if (!scoreObservationRemoval(working, mask, collective, scores))
            return !evicted_rows.empty();
        if (scores.evicted.empty()) break;
        const auto row = scores.evicted.front();
        evicted_rows.push_back(original[row]);
        if (step + 1 >= count || working.R.rows() == 1) break;
        working.eraseRow(row);
        if (!mask.empty()) mask.erase(mask.begin() + row);
        original.erase(original.begin() + row);
    }
    return true;
}

bool GaussianProcessRegression::scoreObservationRemoval(
    const Observation& observation, const std::vector<char>& protected_rows,
    bool collective, RemovalScores& scores)
{
    const Eigen::Index n_obs = observation.R.rows();
    const Eigen::Index dim = observation.R.cols();
    if (n_obs == 0 || dim == 0 || !observation.hasSurfaceShape(n_obs, dim) ||
        n_obs > std::numeric_limits<int>::max() / (dim + 1) ||
        (!protected_rows.empty() &&
         protected_rows.size() != static_cast<std::size_t>(n_obs))) {
        return false;
    }
    const Eigen::Index block = dim + 1;
    Eigen::VectorXi excluded = Eigen::VectorXi::Zero(n_obs);
    for (std::size_t row = 0; row < protected_rows.size(); ++row)
        excluded(static_cast<Eigen::Index>(row)) = protected_rows[row] != 0;
    bool collective_assembly = false;
#ifdef GPR_LINALG_SCALAPACK
    collective_assembly = collective && backend().mpi().is_distributed();
    if (collective_assembly)
        MPI_Allreduce(MPI_IN_PLACE, excluded.data(), static_cast<int>(n_obs),
                      MPI_INT, MPI_MIN, backend().mpi().comm);
#endif
    scores.norms = Eigen::VectorXd::Constant(n_obs, unavailable);
    if (scores.band) scores.influence = scores.norms;
    const Eigen::Index available = n_obs - excluded.count();

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix x;
    Eigen::VectorXd x_ind;
    aux_func.assembleMatrixOfRepetitiveCoordinates(observation.R, x, x_ind);

    const Eigen::Index order = x.rows();
    // A count-dependent nugget prevents appending to a factor, but a factor
    // at this exact order already contains the required regularization.
    bool reuse_factor = !use_hssvd_backend_ && !active_posterior_ &&
                        !use_correction_ && sexpat_cov_func != nullptr &&
                        lik_gaussian != nullptr &&
                        !sexpat_cov_func->usesManifoldChart() &&
                        !sexpat_cov_func->usesGeodesicHeatKernel() &&
                        hasTrainingCholeskyFactor(order);
    if (reuse_factor) {
        const EigenMatrix ordered_rows = permuteTrainingRows(x);
#ifdef GPR_LINALG_KOKKOS
        if (hasDevicePosterior()) {
            const auto& lengths = sexpat_cov_func->getLengthScaleRef();
            reuse_factor = device_posterior_->matchesTraining(
                ordered_rows, permuteTrainingVector(x_ind),
                lik_gaussian->evaluateTrainingVariance(ordered_rows),
                Eigen::Map<const Eigen::VectorXd>(lengths.data(),
                                                  lengths.size()),
                sexpat_cov_func->getMagnSigma2(),
                const_cov_fun->getConstSigma2(), kernelNuggetCoefficient(order),
                jitter_sigma2);
        } else {
#endif
#ifdef GPR_LINALG_SCALAPACK
            const auto& signature =
                scalapack_state_->distributed_factor_signature;
            reuse_factor =
                (collective || !backend().mpi().is_distributed()) &&
                signature.jitter == 0.0 &&
                signature.configured_jitter == jitter_sigma2 &&
                detail::sameSexpatGeometry(signature.kernel_configuration,
                                           sexpat_cov_func->getConfInfo(),
                                           signature.far_field_radius,
                                           sexpat_cov_func->farFieldRadius());
#else
        const auto& signature = serial_factor_signature_;
        reuse_factor =
            signature.valid && signature.indices.size() == x_ind.size() &&
            signature.jitter_sigma2 == jitter_sigma2 &&
            !signature.manifold_chart && !signature.geodesic_heat &&
            signature.indices == permuteTrainingVector(x_ind) &&
            detail::sameSexpatGeometry(
                signature.kernel_geometry, sexpat_cov_func->getConfInfo(),
                signature.far_field_radius, sexpat_cov_func->farFieldRadius());
#endif
            reuse_factor =
                reuse_factor && signature.valid &&
                signature.nugget_coefficient ==
                    kernelNuggetCoefficient(order) &&
                signature.theta == sexpat_cov_func->combineParameters() &&
                signature.rows.rows() == order &&
                signature.rows.cols() == ordered_rows.cols() &&
                signature.rows == ordered_rows;
            if (reuse_factor) {
                const Eigen::VectorXd noise = permuteTrainingVector(
                    lik_gaussian->evaluateTrainingVariance(x));
                const Eigen::VectorXd constant =
                    permuteTrainingVector(detail::constantCovarianceUpdate(
                        const_cov_fun.get(), x_ind));
                reuse_factor =
                    noise == signature.noise && constant == signature.constant;
            }
#ifdef GPR_LINALG_KOKKOS
        }
#endif
    }
#ifdef GPR_LINALG_SCALAPACK
    if (collective_assembly) {
        int reusable = reuse_factor ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &reusable, 1, MPI_INT, MPI_MIN,
                      backend().mpi().comm);
        reuse_factor = reusable != 0;
    }
#endif
    if (reuse_factor) ++band_influence_factor_reuses_for_testing_;
    if (available == 0) return true;
    const Eigen::Index target = std::min(available, scores.count);

    Eigen::VectorXd y;
    aux_func.assembleVectorFromEnergyAndGradient(observation, y);
    subtractPriorMeanFromTargets(observation.R, observation.E.size(), y);
    // updateModelWithFullData standardizes these targets before the
    // factorization, and the likelihood noise is stored in the same units.
    // The mean shift and the variance inflation are scored against that
    // noise, so they have to be computed from the standardized targets.
    standardizeTargets(y, observation.E.size());

    // The local factor is taken in observation-major order, so that the
    // rows of geometry j are the contiguous block [j b, (j + 1) b),
    // b = dim + 1. With C' = Q C Q^T = L' L'^T the precision block is
    //   E_j^T C^-1 E_j = V_j^T V_j,   L'[s:, s:] V_j = [I_b; 0],  s = j b,
    // because L'^-1 e_c vanishes above row c. Each block then costs a
    // solve on the trailing (order - s) rows instead of all of them, and
    // the blocks together cost order^3 / 3 rather than order^3.
    // (scripts/derive_band_influence_trailing_blocks.py checks the identity.)
    EigenMatrix local_lower;
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int>
        observation_major;
    if (!reuse_factor) {
        if (order != n_obs * block) return false;
        EigenMatrix covariance;
        evaluateTrainingCovarianceMatrix(
            x, x_ind, covariance, /*serial_per_rank=*/!collective_assembly);
        if (covariance.rows() != order || covariance.cols() != order)
            return false;
        // Channel-major j + b * n_obs maps to j * block + b.
        const auto layout = buildObservationTiledPermutation(x_ind);
        if (layout.perm.size() != static_cast<std::size_t>(order)) return false;
        observation_major.resize(order);
        for (Eigen::Index row = 0; row < order; ++row)
            observation_major.indices()(row) =
                static_cast<int>(layout.inv_perm[row]);
        // Q C Q^T, lower triangle only (the factorization and every solve
        // read no other entry). Each target column gathers contiguous
        // channel segments of one source column.
        local_lower = EigenMatrix::Zero(order, order);
        for (Eigen::Index j = 0; j < n_obs; ++j) {
            for (Eigen::Index b = 0; b < block; ++b) {
                const Eigen::Index dest = j * block + b;
                const double* source = covariance.col(j + b * n_obs).data();
                double* column = local_lower.col(dest).data();
                for (Eigen::Index channel = 0; channel < block; ++channel) {
                    const double* segment = source + channel * n_obs;
                    // Rows j' block + channel at or below the diagonal.
                    const Eigen::Index first =
                        dest > channel ? (dest - channel + block - 1) / block
                                       : 0;
                    for (Eigen::Index row = first; row < n_obs; ++row)
                        column[row * block + channel] = segment[row];
                }
            }
        }
        covariance.resize(0, 0);
        if (jitter_sigma2 > 0.0)
            local_lower.diagonal().array() += jitter_sigma2;
        if (!backend().factorReplicatedLower(local_lower, collective))
            return false;
    }
    const auto whiten = [&](EigenMatrix rhs) -> EigenMatrix {
        if (reuse_factor) {
            EigenMatrix rhs_perm = permuteTrainingRows(rhs);
            if (rigid_deflation_.isActiveForFullOrder(rhs_perm.rows()))
                rhs_perm = rigid_deflation_.projectRows(rhs_perm);
            return trainingSolver().whitenColumns(rhs_perm);
        }
        rhs = observation_major * rhs;
        linalg::teamSolveLower(local_lower, true, rhs);
        return rhs;
    };
    const auto solve = [&](const EigenMatrix& rhs) -> EigenMatrix {
        if (reuse_factor && rigid_deflation_.isActiveForFullOrder(rhs.rows())) {
            EigenMatrix rhs_perm = permuteTrainingRows(rhs);
            EigenMatrix rhs_proj = rigid_deflation_.projectRows(rhs_perm);
            EigenMatrix solved_r = trainingSolver().solveColumns(rhs_proj);
            EigenMatrix result =
                rigid_deflation_.liftSolvedColumns(rhs_perm, solved_r);
            if (hasTrainingPermutation())
                result =
                    gpr::unpermuteMatrixRows(result, training_permutation_);
            return result;
        }
        EigenMatrix result = whiten(rhs);
        if (reuse_factor) {
            result = trainingSolver().unwhitenColumns(result);
            if (hasTrainingPermutation())
                result =
                    gpr::unpermuteMatrixRows(result, training_permutation_);
        } else {
            linalg::teamSolveLower(local_lower, false, result);
            result = observation_major.transpose() * result;
        }
        return result;
    };
    Eigen::VectorXd alpha = solve(y);
    EigenMatrix W;
    if (scores.band) {
        EigenMatrix xq, K_qt;
        Eigen::VectorXd xq_ind;
        aux_func.assembleMatrixOfRepetitiveCoordinates(*scores.band, xq,
                                                       xq_ind);
        evaluateCovarianceMatrix(xq, x, xq_ind, x_ind, K_qt,
                                 /*serial_per_rank=*/true);
        if (K_qt.rows() != xq.rows() || K_qt.cols() != order) return false;
        W = solve(K_qt.transpose()).transpose();
    }
    // The local factor is replicated, so the geometries can be shared out:
    // each one's precision block, and everything derived from it, is
    // computed whole by a single rank, and a minimum against +inf on the
    // others hands the values back unchanged. The distributed factor's
    // solves are collective and stay on every rank.
    int owner_rank = 0, owners = 1;
#ifdef GPR_LINALG_SCALAPACK
    const bool share_geometries = !reuse_factor && collective_assembly;
    if (share_geometries) {
        owner_rank = backend().mpi().rank;
        owners = backend().mpi().nprocs;
    }
#endif

    const auto diagonalBlock = [&](Eigen::Index j, const Eigen::VectorXi& idx) {
        EigenMatrix columns, block_whitened;
        if (reuse_factor) {
            columns = EigenMatrix::Zero(order, block);
            for (Eigen::Index r = 0; r < block; ++r)
                columns(idx(r), r) = 1.0;
            block_whitened = whiten(columns);
        } else {
            const Eigen::Index first = j * block;
            const Eigen::Index trailing = order - first;
            block_whitened = EigenMatrix::Zero(trailing, block);
            block_whitened.topRows(block).setIdentity();
            linalg::teamSolveLower(
                local_lower.bottomRightCorner(trailing, trailing), true,
                block_whitened);
        }
        EigenMatrix gram = block_whitened.transpose() * block_whitened;
        if (reuse_factor && rigid_deflation_.isActiveForFullOrder(order)) {
            const EigenMatrix cols_perm = permuteTrainingRows(columns);
            for (Eigen::Index i = 0; i < rigid_deflation_.num_geometries; ++i) {
                const auto& blk =
                    rigid_deflation_.blocks[static_cast<std::size_t>(i)];
                if (blk.rigid_modes <= 0) continue;
                const auto g_block = cols_perm.middleRows(
                    blk.full_row_offset + 1, blk.full_grad_dim);
                if (g_block.isZero(0.0)) continue;
                const EigenMatrix r_proj = blk.R.transpose() * g_block;
                gram.noalias() += (1.0 / blk.grad_noise_variance) *
                                  (r_proj.transpose() * r_proj);
            }
        }
        return gram;
    };

    // For several removals keep only G_i = P[I,I] and the columns of
    // already removed blocks. A pivot J changes P by -P[:,J] G_J^-1 P[J,:].
    // A single removal streams the diagonal blocks without storing them.
    std::vector<EigenMatrix> grams(target > 1 ? n_obs : 0);
    std::vector<RemovalPivot> pivots;
    const auto score = [&](Eigen::Index j) {
        if (excluded(j)) return;
        const Eigen::VectorXi idx = geometryRows(j, n_obs, block);
        EigenMatrix temporary;
        EigenMatrix& gram = target > 1 ? grams[j] : temporary;
        if (pivots.empty()) {
            gram = diagonalBlock(j, idx);
        } else {
            const auto& last = pivots.back();
            const EigenMatrix cross = last.column(idx, Eigen::all);
            gram.noalias() -= cross * last.diagonal.solve(cross.transpose());
        }
        const Eigen::LDLT<EigenMatrix> solver(gram);
        if (solver.info() != Eigen::Success) return;
        const Eigen::VectorXd a = alpha(idx);
        const Eigen::VectorXd u = solver.solve(a);
        const double squared = safemath::reproDot(a, u);
        if (!std::isfinite(squared)) return;
        scores.norms(j) = std::sqrt(std::max(squared, 0.0));
        if (scores.band)
            scores.influence(j) = worstBandChange(W, idx, solver, u);
    };

    for (;;) {
        scores.norms.setConstant(unavailable);
        if (reuse_factor) {
            // The training solver can enter MPI. Call it on the main thread
            // in the same geometry order on every participating rank.
            for (Eigen::Index j = 0; j < n_obs; ++j)
                score(j);
        } else {
            const auto owned = (n_obs + owners - 1 - owner_rank) / owners;
            linalg::parallelFor(static_cast<long>(owned), [&](long i) {
                score(owner_rank + i * owners);
            });
        }
#ifdef GPR_LINALG_SCALAPACK
        if (share_geometries) {
            const auto gather = [&](Eigen::VectorXd& values) {
                MPI_Allreduce(MPI_IN_PLACE, values.data(),
                              static_cast<int>(n_obs), MPI_DOUBLE, MPI_MIN,
                              backend().mpi().comm);
            };
            gather(scores.norms);
            if (scores.band) gather(scores.influence);
        }
#endif
        if (target == 0) return true;
        Eigen::Index j = 0;
        if (!std::isfinite(scores.norms.minCoeff(&j)))
            return !scores.evicted.empty();
        scores.evicted.push_back(j);
        if (static_cast<Eigen::Index>(scores.evicted.size()) == target)
            return true;
        excluded(j) = 1;

        // The owner supplies the same diagonal that won the comparison.
        // Build just the selected column of the original precision, then
        // apply preceding pivots in order to recover its current value.
        EigenMatrix& diagonal = grams[j];
#ifdef GPR_LINALG_SCALAPACK
        if (share_geometries) {
            diagonal.resize(block, block);
            linalg::canonical::broadcastDoubles(
                diagonal.data(), diagonal.size(), static_cast<int>(j % owners),
                backend().mpi().comm);
        }
#endif
        const Eigen::VectorXi idx = geometryRows(j, n_obs, block);
        EigenMatrix rhs = EigenMatrix::Zero(order, block);
        for (Eigen::Index r = 0; r < block; ++r)
            rhs(idx(r), r) = 1.0;
        EigenMatrix column = solve(rhs);
        for (const auto& pivot: pivots) {
            const EigenMatrix cross = pivot.column(idx, Eigen::all);
            column.noalias() -=
                pivot.column * pivot.diagonal.solve(cross.transpose());
        }
        pivots.push_back(
            {std::move(column), Eigen::LDLT<EigenMatrix>(diagonal)});
        const auto& pivot = pivots.back();
        const Eigen::VectorXd selected = alpha(idx);
        const Eigen::VectorXd correction = pivot.diagonal.solve(selected);
        alpha.noalias() -= pivot.column * correction;
    }
}

}  // namespace gpr
