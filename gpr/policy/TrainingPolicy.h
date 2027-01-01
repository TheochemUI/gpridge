// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file TrainingPolicy.h
 * @brief Decisions a search asks before it calls the oracle, admits a row,
 *        refits hyperparameters, or rebuilds a factor.
 *
 * A null policy pointer is the default. The search then keeps the decision
 * it already made and does not call into this header. Passing
 * DefaultTrainingPolicy asks the same questions and returns the engine's
 * own answers, so the search outputs match the null policy.
 */

#ifndef GPR_POLICY_TRAININGPOLICY_H_
#define GPR_POLICY_TRAININGPOLICY_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../linalg/SafeMath.h"

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
#include <mpi.h>
#endif

namespace gpr {
class GaussianProcessRegression;
}

namespace gpr {
namespace policy {

enum class SearchKind : int {
    Minimize = 0,
    Neb = 1,
    OciNeb = 2,
    Dimer = 3,
};

enum class OracleRole : int {
    Unspecified = 0,
    InitialDesign = 1,
    Acquisition = 2,
    TrustExit = 3,
    ConvergenceCheck = 4,
    DimerMidpoint = 5,
};

/// Read-only view of one decision. Pointers are valid only for the call.
struct SearchState {
    SearchKind kind = SearchKind::Minimize;
    OracleRole role = OracleRole::Unspecified;
    /// Outer iteration index for NEB/Dimer; inner surrogate steps taken so far
    /// for Minimize (shared across oracle and hyperparameter-retraining hooks).
    int iteration = 0;
    int oracle_calls = 0;
    int training_size = 0;
    int hyperparameter_refits = 0;
    int image_index = -1;
    int n_coords = 0;
    double posterior_variance = std::numeric_limits<double>::quiet_NaN();
    double force_variance = std::numeric_limits<double>::quiet_NaN();
    double trust_radius = std::numeric_limits<double>::quiet_NaN();
    double distance_to_training = std::numeric_limits<double>::quiet_NaN();
    bool engine_would_call_oracle = true;
    bool engine_would_retrain = true;
    bool engine_would_rebuild_factor = true;
    bool within_trust = false;
    bool surrogate_proposes_stop = false;
    const double* positions = nullptr;
    const GaussianProcessRegression* gp = nullptr;
};

struct CandidatePoint {
    Eigen::VectorXd positions;
    double energy = 0.0;
    Eigen::VectorXd gradient;
    double posterior_variance = std::numeric_limits<double>::quiet_NaN();
};

class TrainingPolicy {
public:
    virtual ~TrainingPolicy() = default;

    /// True asks the engine to make the call it was about to make.
    virtual bool should_call_oracle(const SearchState& state) const
    {
        return state.engine_would_call_oracle;
    }

    /// Indices of @p candidates to append, in ascending order. The default
    /// keeps every candidate.
    virtual std::vector<int> select_training_points(
        const std::vector<CandidatePoint>& candidates,
        const std::vector<Eigen::VectorXd>& current_set) const
    {
        (void)current_set;
        std::vector<int> indices(candidates.size());
        for (int i = 0; i < static_cast<int>(candidates.size()); ++i)
            indices[static_cast<std::size_t>(i)] = i;
        return indices;
    }

    /// True runs hyperparameter optimisation. False keeps the current
    /// hyperparameters and still updates the factor.
    virtual bool should_retrain_hyperparameters(const SearchState& state) const
    {
        return state.engine_would_retrain;
    }

    /// Consulted when hyperparameters are not refit. True rebuilds the
    /// factor. False appends when the stored factor is a prefix of the
    /// new rows, and rebuilds when it is not.
    virtual bool should_rebuild_factor(const SearchState& state) const
    {
        return state.engine_would_rebuild_factor;
    }

    /// Indices of @p rows to keep after admission, in ascending order.
    /// The default keeps every row. A list that is not 0..n-1 replaces
    /// the stored rows.
    virtual std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>& rows) const
    {
        std::vector<int> indices(rows.size());
        for (int i = 0; i < static_cast<int>(rows.size()); ++i)
            indices[static_cast<std::size_t>(i)] = i;
        return indices;
    }
};

class DefaultTrainingPolicy : public TrainingPolicy { };

/// Progress a long search publishes for the policy. ActiveLearningSession
/// owns the active context through its RAII PolicyScope guard, restoring
/// any enclosing scope automatically when a nested phase returns or unwinds.
struct PolicyContext {
    const TrainingPolicy* policy = nullptr;
    SearchKind kind = SearchKind::Neb;
    int iteration = 0;
    int oracle_calls = 0;
    int hyperparameter_refits = 0;
    int training_size = 0;
};

inline void publishPolicyProgress(PolicyContext* context, int iteration,
                                  int oracle_calls, int refits,
                                  int training_size) noexcept
{
    if (context == nullptr) return;
    context->iteration = iteration;
    context->oracle_calls = oracle_calls;
    context->hyperparameter_refits = refits;
    context->training_size = training_size;
}

namespace detail {

[[nodiscard]] inline bool activeMpiWorld(int& rank, int& nprocs) noexcept
{
    rank = 0;
    nprocs = 1;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int initialized = 0;
    if (MPI_Initialized(&initialized) != MPI_SUCCESS || !initialized)
        return false;
    int finalized = 0;
    if (MPI_Finalized(&finalized) != MPI_SUCCESS || finalized) return false;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    return nprocs > 1;
#else
    return false;
#endif
}

template <typename Fn>
[[nodiscard]] inline bool consensusBool(Fn&& evaluate_root)
{
    int rank = 0;
    int nprocs = 1;
    if (!activeMpiWorld(rank, nprocs)) {
        return evaluate_root();
    }
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int header[2] = {0, 0};
    std::string error_msg;
    if (rank == 0) {
        try {
            header[1] = evaluate_root() ? 1 : 0;
        } catch (const std::invalid_argument& e) {
            error_msg = e.what();
            header[0] = 1;
            header[1] = static_cast<int>(error_msg.size());
        } catch (const std::exception& e) {
            error_msg = e.what();
            header[0] = 2;
            header[1] = static_cast<int>(error_msg.size());
        } catch (...) {
            error_msg = "TrainingPolicy callback threw a non-std exception";
            header[0] = 3;
            header[1] = static_cast<int>(error_msg.size());
        }
    }
    MPI_Bcast(header, 2, MPI_INT, 0, MPI_COMM_WORLD);
    if (header[0] != 0) {
        if (header[1] > 0) {
            if (rank != 0)
                error_msg.resize(static_cast<std::size_t>(header[1]));
            MPI_Bcast(error_msg.data(), header[1], MPI_CHAR, 0, MPI_COMM_WORLD);
        }
        if (header[0] == 1) throw std::invalid_argument(error_msg);
        throw std::runtime_error(error_msg);
    }
    return header[1] != 0;
#else
    return evaluate_root();
#endif
}

template <typename Fn>
[[nodiscard]] inline std::vector<int> consensusIntVector(Fn&& evaluate_root)
{
    int rank = 0;
    int nprocs = 1;
    if (!activeMpiWorld(rank, nprocs)) {
        return evaluate_root();
    }
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int header[2] = {0, 0};
    std::vector<int> values;
    std::string error_msg;
    if (rank == 0) {
        try {
            values = evaluate_root();
            header[1] = static_cast<int>(values.size());
        } catch (const std::invalid_argument& e) {
            error_msg = e.what();
            header[0] = 1;
            header[1] = static_cast<int>(error_msg.size());
        } catch (const std::exception& e) {
            error_msg = e.what();
            header[0] = 2;
            header[1] = static_cast<int>(error_msg.size());
        } catch (...) {
            error_msg = "TrainingPolicy callback threw a non-std exception";
            header[0] = 3;
            header[1] = static_cast<int>(error_msg.size());
        }
    }
    MPI_Bcast(header, 2, MPI_INT, 0, MPI_COMM_WORLD);
    if (header[0] != 0) {
        if (header[1] > 0) {
            if (rank != 0)
                error_msg.resize(static_cast<std::size_t>(header[1]));
            MPI_Bcast(error_msg.data(), header[1], MPI_CHAR, 0, MPI_COMM_WORLD);
        }
        if (header[0] == 1) throw std::invalid_argument(error_msg);
        throw std::runtime_error(error_msg);
    }
    if (header[1] > 0) {
        if (rank != 0) values.resize(static_cast<std::size_t>(header[1]));
        MPI_Bcast(values.data(), header[1], MPI_INT, 0, MPI_COMM_WORLD);
    }
    return values;
#else
    return evaluate_root();
#endif
}

}  // namespace detail

/// Rank-consistent policy dispatch: rank 0 evaluates the policy hook and
/// broadcasts the decision across MPI_COMM_WORLD when MPI is active with
/// multiple ranks, keeping all ranks synchronized before collective GP/oracle
/// operations. Single-rank and non-MPI builds invoke the policy directly.
[[nodiscard]] inline bool consensusShouldCallOracle(
    const TrainingPolicy& policy, const SearchState& state)
{
    return detail::consensusBool(
        [&]() { return policy.should_call_oracle(state); });
}

[[nodiscard]] inline std::vector<int> consensusSelectTrainingPoints(
    const TrainingPolicy& policy, const std::vector<CandidatePoint>& candidates,
    const std::vector<Eigen::VectorXd>& current_set)
{
    return detail::consensusIntVector([&]() {
        return policy.select_training_points(candidates, current_set);
    });
}

[[nodiscard]] inline bool consensusShouldRetrainHyperparameters(
    const TrainingPolicy& policy, const SearchState& state)
{
    return detail::consensusBool(
        [&]() { return policy.should_retrain_hyperparameters(state); });
}

[[nodiscard]] inline bool consensusShouldRebuildFactor(
    const TrainingPolicy& policy, const SearchState& state)
{
    return detail::consensusBool(
        [&]() { return policy.should_rebuild_factor(state); });
}

[[nodiscard]] inline std::vector<int> consensusRetainTrainingRows(
    const TrainingPolicy& policy, const std::vector<Eigen::VectorXd>& rows)
{
    return detail::consensusIntVector(
        [&]() { return policy.retain_training_rows(rows); });
}

[[nodiscard]] inline bool admitsFirstCandidate(const std::vector<int>& indices)
{
    for (const int index: indices) {
        if (index == 0) return true;
    }
    return false;
}

[[nodiscard]] inline bool indexListIsIdentity(const std::vector<int>& indices,
                                              int n)
{
    if (static_cast<int>(indices.size()) != n) return false;
    for (int i = 0; i < n; ++i) {
        if (indices[static_cast<std::size_t>(i)] != i) return false;
    }
    return true;
}

/// Filter out-of-bounds indices and deterministically drop later duplicates,
/// preserving the order of first appearance in @p keep.
[[nodiscard]] inline std::vector<int> canonicalizeRetainedIndices(
    const std::vector<int>& keep, int n)
{
    if (n <= 0) return {};
    const std::size_t max_unique = static_cast<std::size_t>(n);
    std::vector<int> accepted;
    accepted.reserve(keep.size() < max_unique ? keep.size() : max_unique);
    std::vector<char> seen(max_unique, 0);
    for (const int index: keep) {
        if (index < 0 || index >= n) continue;
        if (seen[static_cast<std::size_t>(index)] != 0) continue;
        seen[static_cast<std::size_t>(index)] = 1;
        accepted.push_back(index);
    }
    return accepted;
}

[[nodiscard]] inline double squaredDistance(const Eigen::VectorXd& a,
                                            const Eigen::VectorXd& b)
{
    if (a.size() != b.size() || a.size() == 0)
        return std::numeric_limits<double>::infinity();
    return (a - b).squaredNorm();
}

/// Keep at most @p max_size rows. Row 0 stays. Each later row is the one
/// whose Euclidean distance to the nearest kept row is largest. Ties take
/// the lowest index. The returned indices are sorted, so the kept rows
/// stay in their original order.
[[nodiscard]] inline std::vector<int> farthestPointIndices(
    const std::vector<Eigen::VectorXd>& rows, int max_size)
{
    const int n = static_cast<int>(rows.size());
    if (max_size >= n) {
        std::vector<int> all(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            all[static_cast<std::size_t>(i)] = i;
        return all;
    }
    if (n == 0 || max_size <= 0) return {};
    std::vector<char> chosen(static_cast<std::size_t>(n), 0);
    std::vector<double> nearest(static_cast<std::size_t>(n),
                                std::numeric_limits<double>::infinity());
    chosen[0] = 1;
    std::vector<int> kept;
    kept.reserve(static_cast<std::size_t>(max_size));
    kept.push_back(0);
    for (int i = 1; i < n; ++i) {
        nearest[static_cast<std::size_t>(i)] =
            squaredDistance(rows[static_cast<std::size_t>(i)], rows[0]);
    }
    while (static_cast<int>(kept.size()) < max_size) {
        int best = -1;
        double best_distance = -1.0;
        for (int i = 1; i < n; ++i) {
            if (chosen[static_cast<std::size_t>(i)]) continue;
            if (!rows[static_cast<std::size_t>(i)].allFinite()) continue;
            const double distance = nearest[static_cast<std::size_t>(i)];
            if (std::isnan(distance)) continue;
            if (best < 0 || distance > best_distance) {
                best = i;
                best_distance = distance;
            }
        }
        if (best < 0) break;
        chosen[static_cast<std::size_t>(best)] = 1;
        kept.push_back(best);
        for (int i = 1; i < n; ++i) {
            if (chosen[static_cast<std::size_t>(i)]) continue;
            const double distance =
                squaredDistance(rows[static_cast<std::size_t>(i)],
                                rows[static_cast<std::size_t>(best)]);
            if (distance < nearest[static_cast<std::size_t>(i)])
                nearest[static_cast<std::size_t>(i)] = distance;
        }
    }
    std::vector<int> ordered = kept;
    for (std::size_t i = 1; i < ordered.size(); ++i) {
        const int value = ordered[i];
        std::size_t j = i;
        while (j > 0 && ordered[j - 1] > value) {
            ordered[j] = ordered[j - 1];
            --j;
        }
        ordered[j] = value;
    }
    return ordered;
}

/// Training-set cap. New rows are admitted, then the stored set is reduced
/// to @p max_size by farthest-point selection. @p max_size is at least 1.
class SizeCapPolicy : public TrainingPolicy {
public:
    explicit SizeCapPolicy(int max_size) : max_size_(max_size)
    {
        if (max_size < 1) {
            throw std::invalid_argument(
                "SizeCapPolicy max_size must be at least 1");
        }
    }

    [[nodiscard]] int max_size() const noexcept
    {
        return max_size_;
    }

    std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>& rows) const override
    {
        return farthestPointIndices(rows, max_size_);
    }

private:
    int max_size_;
};

/// @brief Keep at most @p max_size rows by certified greedy MAP-DPP selection
/// on an isotropic squared-exponential RBF kernel of length scale
/// @p length_scale. Row 0 is retained when finite; remaining rows maximize
/// `log det(K_SS)` via `rgsafemath` certified rank-1 Schur residual updates,
/// stopping early once the largest residual is `<= min_gain`. Returned
/// indices are sorted ascending.
[[nodiscard]] inline std::vector<int> dppRbfIndices(
    const std::vector<Eigen::VectorXd>& rows, int max_size,
    double length_scale = 1.0, double min_gain = 0.0)
{
    if (!(std::isfinite(length_scale) && length_scale > 0.0)) {
        throw std::invalid_argument(
            "dppRbfIndices length_scale must be finite and positive");
    }
    if (!(std::isfinite(min_gain) && min_gain >= 0.0)) {
        throw std::invalid_argument(
            "dppRbfIndices min_gain must be finite and non-negative");
    }
    const int n = static_cast<int>(rows.size());
    if (n == 0 || max_size <= 0) return {};
    if (max_size >= n && min_gain == 0.0) {
        std::vector<int> all(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            all[static_cast<std::size_t>(i)] = i;
        return all;
    }

    const double inv2 = 1.0 / (length_scale * length_scale);
    std::vector<char> valid(static_cast<std::size_t>(n), 0);
    Eigen::Index ref_dim = 0;
    for (int i = 0; i < n; ++i) {
        const auto& r = rows[static_cast<std::size_t>(i)];
        if (r.size() > 0 && r.allFinite()) {
            if (ref_dim == 0) ref_dim = r.size();
            if (r.size() == ref_dim) valid[static_cast<std::size_t>(i)] = 1;
        }
    }

    Eigen::MatrixXd kernel = Eigen::MatrixXd::Zero(n, n);
    for (int i = 0; i < n; ++i) {
        if (!valid[static_cast<std::size_t>(i)]) continue;
        kernel(i, i) = 1.0;
        for (int j = 0; j < i; ++j) {
            if (!valid[static_cast<std::size_t>(j)]) continue;
            const double d2 = squaredDistance(rows[static_cast<std::size_t>(i)],
                                              rows[static_cast<std::size_t>(j)]);
            const double k = std::isfinite(d2)
                                 ? safemath::expScalar(-0.5 * d2 * inv2)
                                 : 0.0;
            kernel(i, j) = k;
            kernel(j, i) = k;
        }
    }

    std::vector<std::size_t> required;
    if (valid[0]) required.push_back(0u);
    const safemath::DppMapResult dpp =
        safemath::dppConditionedGreedyMapCertified(
            kernel, required, static_cast<std::size_t>(max_size), min_gain);
    std::vector<int> ordered;
    ordered.reserve(dpp.selected.size());
    for (const std::size_t idx: dpp.selected) {
        ordered.push_back(static_cast<int>(idx));
    }
    std::sort(ordered.begin(), ordered.end());
    return ordered;
}

/// @brief Training-set cap using certified greedy MAP-DPP diversity selection
/// on an RBF kernel of length scale @p length_scale.
class DppDiversityPolicy : public TrainingPolicy {
public:
    explicit DppDiversityPolicy(int max_size, double length_scale = 1.0,
                                double min_gain = 0.0)
        : max_size_(max_size), length_scale_(length_scale), min_gain_(min_gain)
    {
        if (max_size < 1) {
            throw std::invalid_argument(
                "DppDiversityPolicy max_size must be at least 1");
        }
        if (!(std::isfinite(length_scale) && length_scale > 0.0)) {
            throw std::invalid_argument(
                "DppDiversityPolicy length_scale must be finite and positive");
        }
        if (!(std::isfinite(min_gain) && min_gain >= 0.0)) {
            throw std::invalid_argument(
                "DppDiversityPolicy min_gain must be finite and non-negative");
        }
    }

    [[nodiscard]] int max_size() const noexcept
    {
        return max_size_;
    }
    [[nodiscard]] double length_scale() const noexcept
    {
        return length_scale_;
    }
    [[nodiscard]] double min_gain() const noexcept
    {
        return min_gain_;
    }

    std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>& rows) const override
    {
        return dppRbfIndices(rows, max_size_, length_scale_, min_gain_);
    }

private:
    int max_size_;
    double length_scale_;
    double min_gain_;
};

/// Drop a candidate whose Euclidean distance to a retained point is
/// strictly below @p min_distance. The distance is the norm of the flat
/// position difference, in the same length unit as the coordinates.
class DistanceDedupPolicy : public TrainingPolicy {
public:
    explicit DistanceDedupPolicy(double min_distance)
        : min_distance_(min_distance)
    {
        const double squared = min_distance * min_distance;
        if (!(std::isfinite(min_distance) && min_distance > 0.0 &&
              std::isfinite(squared) && squared > 0.0)) {
            throw std::invalid_argument(
                "DistanceDedupPolicy min_distance must be finite and "
                "positive");
        }
    }

    [[nodiscard]] double min_distance() const noexcept
    {
        return min_distance_;
    }

    std::vector<int> select_training_points(
        const std::vector<CandidatePoint>& candidates,
        const std::vector<Eigen::VectorXd>& current_set) const override
    {
        const double limit = min_distance_ * min_distance_;
        std::vector<Eigen::VectorXd> accepted = current_set;
        std::vector<int> indices;
        indices.reserve(candidates.size());
        for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
            const Eigen::VectorXd& point =
                candidates[static_cast<std::size_t>(i)].positions;
            if (!point.allFinite()) continue;
            bool close = false;
            for (const Eigen::VectorXd& kept: accepted) {
                if (squaredDistance(point, kept) < limit) {
                    close = true;
                    break;
                }
            }
            if (close) continue;
            indices.push_back(i);
            accepted.push_back(point);
        }
        return indices;
    }

private:
    double min_distance_;
};

/// Call the oracle only when the posterior energy variance is strictly
/// above @p variance_threshold (eV^2). A non-finite variance means the
/// engine has no posterior yet, and the engine's own decision stands.
class VarianceThresholdPolicy : public TrainingPolicy {
public:
    explicit VarianceThresholdPolicy(double variance_threshold)
        : variance_threshold_(variance_threshold)
    {
        if (!(std::isfinite(variance_threshold) && variance_threshold >= 0.0)) {
            throw std::invalid_argument(
                "VarianceThresholdPolicy variance_threshold must be finite "
                "and non-negative");
        }
    }

    [[nodiscard]] double variance_threshold() const noexcept
    {
        return variance_threshold_;
    }

    bool should_call_oracle(const SearchState& state) const override
    {
        if (!state.engine_would_call_oracle) return false;
        if (!std::isfinite(state.posterior_variance)) return true;
        return state.posterior_variance > variance_threshold_;
    }

private:
    double variance_threshold_;
};

/// Skip hyperparameter optimisation once @p freeze_after_oracle_calls
/// oracle calls have been made. The factor is still updated. A negative
/// count is rejected. Zero freezes before the first fit and leaves the
/// seeded hyperparameters in place.
class FreezeHyperparametersPolicy : public TrainingPolicy {
public:
    explicit FreezeHyperparametersPolicy(int freeze_after_oracle_calls)
        : freeze_after_oracle_calls_(freeze_after_oracle_calls)
    {
        if (freeze_after_oracle_calls < 0) {
            throw std::invalid_argument(
                "FreezeHyperparametersPolicy freeze_after_oracle_calls "
                "must be non-negative");
        }
    }

    [[nodiscard]] int freeze_after_oracle_calls() const noexcept
    {
        return freeze_after_oracle_calls_;
    }

    bool should_retrain_hyperparameters(const SearchState& state) const override
    {
        if (!state.engine_would_retrain) return false;
        return state.oracle_calls < freeze_after_oracle_calls_;
    }

private:
    int freeze_after_oracle_calls_;
};

}  // namespace policy
}  // namespace gpr

#endif  // GPR_POLICY_TRAININGPOLICY_H_
