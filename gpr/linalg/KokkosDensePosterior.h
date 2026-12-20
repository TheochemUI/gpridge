// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#ifndef GPR_LINALG_KOKKOS_DENSE_POSTERIOR_H_
#define GPR_LINALG_KOKKOS_DENSE_POSTERIOR_H_

#include <KokkosBlas3_gemm.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "KokkosAuditedCopy.h"
#include "KokkosPow2Scale.h"

namespace gpr::linalg::detail {

/// A failed device allocation: std::bad_alloc from older Kokkos releases,
/// Kokkos::Experimental::BadAlloc (a std::runtime_error) from 5.x. The
/// message test covers both without naming a version-specific type.
inline bool is_device_allocation_failure(const std::exception& error) noexcept
{
    if (dynamic_cast<const std::bad_alloc*>(&error) != nullptr) return true;
    const std::string_view what = error.what();
    return what.find("memory space failed to allocate") !=
           std::string_view::npos;
}

struct TransferCounters {
    std::size_t bulk_host_to_device = 0;
    std::size_t bulk_device_to_host = 0;
    std::size_t scalar_device_to_host_bytes = 0;
};

template <class ExecutionSpace, class Scalar = double>
/// @brief Dense conditioning and prediction with device-owned intermediates.
class KokkosDensePosterior {
public:
    using execution_space = ExecutionSpace;
    using scalar_type = Scalar;
    using memory_space = typename execution_space::memory_space;
    using device_type = Kokkos::Device<execution_space, memory_space>;
    using matrix_type =
        Kokkos::View<scalar_type**, Kokkos::LayoutLeft, device_type>;
    using const_matrix_type =
        Kokkos::View<const scalar_type**, Kokkos::LayoutLeft, device_type>;
    using vector_type = Kokkos::View<scalar_type*, device_type>;
    using const_vector_type = Kokkos::View<const scalar_type*, device_type>;

    using Factorize =
        std::function<bool(const execution_space&, const matrix_type&)>;
    using SolveLower =
        std::function<void(const execution_space&, const matrix_type&,
                           const matrix_type&, bool transpose)>;

private:
    struct DeviceState {
        /// The factor is the leading block of this allocation, which may
        /// have room for more rows: an append borders the factor in place.
        matrix_type storage;
        matrix_type factor;
        vector_type alpha;
        vector_type whitened_targets;
        vector_type scale;
        vector_type inverse_diagonal;
        matrix_type rhs;
        vector_type mean;
        vector_type variance;
        const_matrix_type prediction_cross;
        const_vector_type prediction_prior;
        matrix_type objective;
        Kokkos::View<scalar_type*, device_type> scalar_workspace;
        Kokkos::View<int, device_type> status_workspace;
        std::vector<matrix_type> retired_matrices;
        std::vector<vector_type> retired_vectors;
        std::vector<Kokkos::View<int, device_type>> retired_status;
        bool valid = false;
        bool objective_valid = false;
        scalar_type objective_data_term_scale = scalar_type(1);
        std::size_t rows = 0;

        void invalidate_preserving_allocations()
        {
            valid = false;
            objective_valid = false;
            rows = 0;
            retire(storage);
            retire(factor);
            retire(alpha);
            retire(whitened_targets);
            retire(scale);
            retire(inverse_diagonal);
            retire(rhs);
            retire(mean);
            retire(variance);
            retire(objective);
            retire(scalar_workspace);
            if (status_workspace.data()) {
                retired_status.push_back(status_workspace);
                status_workspace = Kokkos::View<int, device_type>();
            }
        }

        void retire_prediction_storage()
        {
            prediction_cross = const_matrix_type();
            prediction_prior = const_vector_type();
            retire(rhs);
            retire(mean);
            retire(variance);
        }

        void retire_objective_storage()
        {
            retire(objective);
        }

        void clear_retired()
        {
            retired_matrices.clear();
            retired_vectors.clear();
            retired_status.clear();
        }

        void release() noexcept
        {
            valid = false;
            objective_valid = false;
            rows = 0;
            storage = matrix_type();
            factor = matrix_type();
            alpha = vector_type();
            whitened_targets = vector_type();
            scale = vector_type();
            inverse_diagonal = vector_type();
            rhs = matrix_type();
            mean = vector_type();
            variance = vector_type();
            prediction_cross = const_matrix_type();
            prediction_prior = const_vector_type();
            objective = matrix_type();
            scalar_workspace = Kokkos::View<scalar_type*, device_type>();
            status_workspace = Kokkos::View<int, device_type>();
            retired_matrices.clear();
            retired_vectors.clear();
            retired_status.clear();
        }

    private:
        void retire(matrix_type& view)
        {
            if (view.data()) retired_matrices.push_back(view);
            view = matrix_type();
        }
        void retire(vector_type& view)
        {
            if (view.data()) retired_vectors.push_back(view);
            view = vector_type();
        }
    };

public:
    KokkosDensePosterior(execution_space exec, Factorize factorize,
                         SolveLower solve_lower,
                         TransferCounters* counters = nullptr)
        : exec_(std::move(exec)),
          factorize_(std::move(factorize)),
          solve_lower_(std::move(solve_lower)),
          counters_(counters),
          state_(std::make_shared<DeviceState>())
    {
        if (!runtime_alive()) {
            throw std::runtime_error(
                "KokkosDensePosterior requires an initialized Kokkos runtime");
        }
        if (!factorize_ || !solve_lower_) {
            throw std::invalid_argument(
                "KokkosDensePosterior requires factorize and solve_lower");
        }

        std::weak_ptr<DeviceState> weak = state_;
        Kokkos::push_finalize_hook([weak, execution = exec_]() noexcept {
            execution.fence("gpr finalize resident posterior");
            if (auto state = weak.lock()) state->release();
        });
    }

    KokkosDensePosterior(const KokkosDensePosterior&) = delete;
    KokkosDensePosterior& operator=(const KokkosDensePosterior&) = delete;
    KokkosDensePosterior(KokkosDensePosterior&&) noexcept = default;
    KokkosDensePosterior& operator=(KokkosDensePosterior&&) = delete;
    ~KokkosDensePosterior()
    {
        if (state_ && runtime_alive()) {
            exec_.fence("gpr destroy resident posterior");
            state_->release();
        }
    }

    /// Rows of storage reserved for a factor of order n: a quarter more,
    /// and at least 256, so a walk that appends row by row borders the factor
    /// in place many times before the storage has to grow.
    static std::size_t capacity_for(std::size_t n) noexcept
    {
        return n + std::max<std::size_t>(n / 4, 256);
    }

    /// Device storage for a covariance of order n in an allocation of order
    /// `capacity` (at least n; without room for both, exactly n). condition()
    /// factorizes a covariance assembled into the returned block where it
    /// lies, and append() borders that factor inside the allocation while it
    /// has room. The device then holds one matrix, where a separate
    /// covariance, factor and bordered copy held three. The current
    /// posterior is released first.
    matrix_type reserve(std::size_t n, std::size_t capacity)
    {
        if (!runtime_alive())
            throw std::runtime_error(
                "reserve called after Kokkos finalization");
        exec_.fence("gpr reserve resident factor storage");
        state_->clear_retired();
        state_->invalidate_preserving_allocations();
        // Nothing reads the retired views after the fence.
        state_->clear_retired();
        const std::size_t order = std::max(n, capacity);
        try {
            state_->storage = allocate_storage(order);
        } catch (const std::exception& error) {
            if (order == n || !is_device_allocation_failure(error)) throw;
            state_->storage = allocate_storage(n);
        }
        return leading_block(state_->storage, n);
    }

    /// Order of the allocation holding the factor.
    std::size_t capacity() const noexcept
    {
        return state_ ? state_->storage.extent(0) : 0;
    }

    scalar_type condition(
        const const_matrix_type& covariance, const const_vector_type& targets,
        const const_vector_type& noise_variance,
        const const_vector_type& constant_vector = const_vector_type(),
        scalar_type jitter = scalar_type(0))
    {
        if (!runtime_alive()) {
            state_->valid = false;
            return infinity();
        }

        // A covariance assembled into the storage of reserve() is factorized
        // where it lies; the storage outlives the invalidation below.
        const matrix_type storage =
            state_->storage.data() != nullptr &&
                    covariance.data() == state_->storage.data() &&
                    covariance.stride(1) == state_->storage.stride(1)
                ? state_->storage
                : matrix_type();
        // A failed attempt must not leave an earlier posterior usable.
        exec_.fence("gpr recycle resident conditioning buffers");
        state_->clear_retired();
        state_->invalidate_preserving_allocations();
        // The fence above ends every read of the retired factor; freeing it
        // here keeps it from coexisting with the new one.
        state_->clear_retired();

        const std::size_t n = covariance.extent(0);
        const bool have_u = constant_vector.extent(0) != 0;
        if (covariance.extent(1) != n || targets.extent(0) != n ||
            noise_variance.extent(0) != n ||
            (have_u && constant_vector.extent(0) != n) || n == 0 ||
            !finite_nonnegative(jitter)) {
            return infinity();
        }

        try {
            allocate_condition_workspace(
                n, storage.data() ? leading_block(storage, n) : matrix_type());
            state_->storage = storage.data() ? storage : state_->factor;

            const auto factor = state_->factor;
            const auto scale = state_->scale;

            Kokkos::parallel_for(
                "resident_gp_form_covariance",
                Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                    exec_, {0, 0}, {n, n}),
                KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                    scalar_type value = covariance(i, j);
                    if (have_u)
                        value += constant_vector(i) * constant_vector(j);
                    if (i == j) value += noise_variance(i) + jitter;
                    factor(i, j) = value;
                });

            const auto status = state_->status_workspace;
            Kokkos::parallel_reduce(
                "resident_gp_check_diagonal",
                Kokkos::RangePolicy<execution_space>(exec_, 0, n),
                KOKKOS_LAMBDA(const std::size_t i, int& bad) {
                    const scalar_type d = factor(i, i);
                    const scalar_type v = noise_variance(i);
                    const bool finite =
                        (d == d) &&
                        (d < std::numeric_limits<scalar_type>::infinity());
                    const bool variance_valid =
                        (v == v) && (v >= scalar_type(0)) &&
                        (v < std::numeric_limits<scalar_type>::infinity());
                    if (!(d > scalar_type(0)) || !finite || !variance_valid) {
                        bad += 1;
                        scale(i) = scalar_type(1);
                    } else {
                        const int exponent = pow2::ilogb(d);
                        const int half = exponent >= 0 ? exponent / 2
                                                       : -((-exponent + 1) / 2);
                        scale(i) = pow2::scalbn(scalar_type(1), half);
                    }
                },
                status);

            int bad_diagonal = 0;
            copy_scalar_to_host(status, bad_diagonal);
            if (bad_diagonal != 0) {
                state_->release();
                return infinity();
            }

            Kokkos::parallel_for(
                "resident_gp_equilibrate",
                Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                    exec_, {0, 0}, {n, n}),
                KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                    factor(i, j) =
                        pow2::scalbn(factor(i, j), -pow2::ilogb(scale(i)) -
                                                       pow2::ilogb(scale(j)));
                });

            if (!factorize_(exec_, factor)) {
                state_->release();
                return infinity();
            }

            Kokkos::parallel_for(
                "resident_gp_restore_physical_factor",
                Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                    exec_, {0, 0}, {n, n}),
                KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                    factor(i, j) =
                        (j <= i) ? scale(i) * factor(i, j) : scalar_type(0);
                });

            auto rhs = state_->rhs;
            Kokkos::parallel_for(
                "resident_gp_copy_targets",
                Kokkos::RangePolicy<execution_space>(exec_, 0, n),
                KOKKOS_LAMBDA(const std::size_t i) { rhs(i, 0) = targets(i); });

            solve_lower_(exec_, factor, rhs, false);
            const auto whitened = state_->whitened_targets;
            Kokkos::parallel_for(
                "resident_gp_save_whitened_targets",
                Kokkos::RangePolicy<execution_space>(exec_, 0, n),
                KOKKOS_LAMBDA(const std::size_t i) {
                    whitened(i) = rhs(i, 0);
                });

            solve_lower_(exec_, factor, rhs, true);
            const auto alpha = state_->alpha;
            Kokkos::parallel_for(
                "resident_gp_save_alpha",
                Kokkos::RangePolicy<execution_space>(exec_, 0, n),
                KOKKOS_LAMBDA(const std::size_t i) { alpha(i) = rhs(i, 0); });

            const auto stats = state_->scalar_workspace;
            reduce_objective_stats(factor, whitened, n, stats);

            scalar_type host_stats[2] = {};
            using host_unmanaged =
                Kokkos::View<scalar_type*, Kokkos::HostSpace,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            host_unmanaged host_view(host_stats, 2);
            audited_deep_copy(exec_, host_view, stats, CopyRole::ToHost);
            if (counters_)
                counters_->scalar_device_to_host_bytes +=
                    2 * sizeof(scalar_type);
            exec_.fence("resident_gp_condition_scalar_results");

            const scalar_type pi = std::acos(scalar_type(-1));
            const scalar_type nll = host_stats[0] +
                                    scalar_type(0.5) * host_stats[1] +
                                    scalar_type(0.5) * scalar_type(n) *
                                        std::log(scalar_type(2) * pi);
            if (!std::isfinite(nll)) {
                state_->release();
                return infinity();
            }
            state_->clear_retired();
            state_->valid = true;
            state_->rows = n;
            return nll;
        } catch (...) {
            if (runtime_alive()) state_->release();
            throw;
        }
    }

    // Convenience for homoscedastic noise.  The temporary is a device View and
    // is filled on the supplied execution-space instance.
    scalar_type condition(
        const const_matrix_type& covariance, const const_vector_type& targets,
        scalar_type noise_variance,
        const const_vector_type& constant_vector = const_vector_type(),
        scalar_type jitter = scalar_type(0))
    {
        if (!runtime_alive()) {
            state_->valid = false;
            return infinity();
        }
        if (!finite_nonnegative(noise_variance)) {
            exec_.fence("gpr recycle resident conditioning buffers");
            state_->clear_retired();
            state_->invalidate_preserving_allocations();
            return infinity();
        }
        const std::size_t n = covariance.extent(0);
        vector_type variance("resident_gp_constant_noise", n);
        audited_deep_copy(exec_, variance, noise_variance);
        return condition(covariance, targets, const_vector_type(variance),
                         constant_vector, jitter);
    }

    std::array<scalar_type, 2> objective_parts()
    {
        require_valid("objective_parts");
        const auto factor = state_->factor;
        const auto whitened = state_->whitened_targets;
        const auto stats = state_->scalar_workspace;
        const std::size_t n = state_->rows;
        reduce_objective_stats(factor, whitened, n, stats);
        std::array<scalar_type, 2> result{};
        Kokkos::View<scalar_type*, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            host(result.data(), 2);
        audited_deep_copy(exec_, host, stats, CopyRole::ToHost);
        exec_.fence("gpr resident objective report");
        if (counters_)
            counters_->scalar_device_to_host_bytes += 2 * sizeof(scalar_type);
        return result;
    }

    vector_type inverse_diagonal()
    {
        if (!state_->objective_valid) objective_weight();
        return state_->inverse_diagonal;
    }

    // Border a physical factor through a device Schur complement. Numerical
    // rejection preserves the owned factor and its posterior coefficients.
    // The border is written into the factor's storage when it has room; the
    // leading block, which every earlier factor handle sees, is unchanged.
    scalar_type append(const const_matrix_type& cross,
                       const const_matrix_type& diagonal,
                       const const_vector_type& targets)
    {
        require_valid("append");
        const std::size_t old = state_->rows, extra = diagonal.extent(0);
        if (extra == 0 || diagonal.extent(1) != extra ||
            cross.extent(0) != old || cross.extent(1) != extra ||
            targets.extent(0) != old + extra)
            throw std::invalid_argument(
                "append extents do not match posterior");
        exec_.fence("gpr prepare resident border");
        // Drop what the device no longer reads before the border: the
        // factors retired by the previous operation and the objective
        // matrix, recomputed on demand.
        state_->retire_objective_storage();
        state_->objective_valid = false;
        state_->clear_retired();
        matrix_type projected("resident_gp_projected_border", old, extra);
        matrix_type schur("resident_gp_schur", extra, extra);
        audited_deep_copy(exec_, projected, cross, CopyRole::Internal);
        audited_deep_copy(exec_, schur, diagonal, CopyRole::Internal);
        solve_lower_(exec_, state_->factor, projected, false);
        {
            const KokkosCopyScope kernels(KokkosCopyContext::ThirdParty);
            KokkosBlas::gemm(exec_, "T", "N", scalar_type(-1), projected,
                             projected, scalar_type(1), schur);
        }
        KokkosDensePosterior border(exec_, factorize_, solve_lower_, counters_);
        vector_type zero("resident_gp_border_zero", extra);
        const scalar_type accepted =
            border.condition(schur, zero, scalar_type(0));
        if (!std::isfinite(accepted)) return infinity();
        schur = matrix_type();
        const std::size_t n = old + extra;
        const bool fits = state_->storage.data() != nullptr &&
                          state_->storage.data() == state_->factor.data() &&
                          state_->storage.extent(0) >= n;
        const matrix_type storage = fits ? state_->storage : grow_storage(n);
        const matrix_type combined = leading_block(storage, n);
        const auto tail = border.factor();
        Kokkos::parallel_for(
            "resident_gp_border_rows",
            Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                exec_, {old, std::size_t(0)}, {n, n}),
            KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                combined(i, j) = j < old  ? projected(j, i - old)
                                 : j <= i ? tail(i - old, j - old)
                                          : scalar_type(0);
            });
        if (old > 0)
            Kokkos::parallel_for(
                "resident_gp_border_upper",
                Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                    exec_, {std::size_t(0), old}, {old, n}),
                KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                    combined(i, j) = scalar_type(0);
                });
        exec_.fence("gpr commit resident bordered factor");
        state_->clear_retired();
        state_->invalidate_preserving_allocations();
        state_->clear_retired();
        allocate_condition_workspace(n, combined);
        state_->storage = storage;
        state_->rows = n;
        state_->valid = true;
        set_targets(targets);
        const auto parts = objective_parts();
        return parts[0] + scalar_type(.5) * parts[1] +
               scalar_type(.5) * n *
                   std::log(scalar_type(2) * std::acos(scalar_type(-1)));
    }

    void set_targets(const const_vector_type& targets)
    {
        require_valid("set_targets");
        const std::size_t n = state_->rows;
        if (targets.extent(0) != n)
            throw std::invalid_argument(
                "target extent does not match posterior");
        exec_.fence("gpr refresh resident targets");
        state_->objective_valid = false;
        // Mean and variance were contracted with the previous alpha.
        state_->mean = vector_type();
        state_->variance = vector_type();
        state_->rhs = matrix_type("resident_gp_target_rhs", n, 1);
        const auto rhs = state_->rhs;
        const auto whitened = state_->whitened_targets;
        const auto alpha = state_->alpha;
        Kokkos::parallel_for(
            "resident_gp_copy_targets",
            Kokkos::RangePolicy<execution_space>(exec_, 0, n),
            KOKKOS_LAMBDA(const std::size_t row) {
                rhs(row, 0) = targets(row);
            });
        solve_lower_(exec_, state_->factor, rhs, false);
        Kokkos::parallel_for(
            "resident_gp_save_whitened_targets",
            Kokkos::RangePolicy<execution_space>(exec_, 0, n),
            KOKKOS_LAMBDA(const std::size_t row) {
                whitened(row) = rhs(row, 0);
            });
        solve_lower_(exec_, state_->factor, rhs, true);
        Kokkos::parallel_for(
            "resident_gp_save_coefficients",
            Kokkos::RangePolicy<execution_space>(exec_, 0, n),
            KOKKOS_LAMBDA(const std::size_t row) { alpha(row) = rhs(row, 0); });
    }

    /// Posterior mean, and the variance when `with_variance`. The variance
    /// needs a triangular solve of the whole cross block; a mean does not,
    /// so a caller that reads only the mean skips the copy and the solve.
    /// The mean is the same compensated sum either way. `stable_variance`
    /// subtracts the solved squares from the prior as it goes; it is read
    /// only when the variance itself is requested.
    void predict(const const_matrix_type& cross_covariance,
                 const const_vector_type& prior_diagonal,
                 bool with_variance = true, bool stable_variance = false)
    {
        require_valid("predict");
        const std::size_t n = state_->rows;
        const std::size_t q = cross_covariance.extent(1);
        if (cross_covariance.extent(0) != n || prior_diagonal.extent(0) != q) {
            throw std::invalid_argument("predict input extents do not match");
        }

        exec_.fence("gpr recycle resident prediction buffers");
        state_->clear_retired();
        state_->retire_prediction_storage();
        state_->prediction_cross = cross_covariance;
        state_->prediction_prior = prior_diagonal;
        state_->mean = vector_type("resident_gp_predict_mean", q);
        if (!with_variance) {
            state_->rhs = matrix_type();
            state_->variance = vector_type();
            const auto alpha = state_->alpha;
            const auto mean = state_->mean;
            Kokkos::parallel_for(
                "resident_gp_prediction_mean",
                Kokkos::RangePolicy<execution_space>(exec_, 0, q),
                KOKKOS_LAMBDA(const std::size_t j) {
                    scalar_type m = 0, correction = 0;
                    for (std::size_t i = 0; i < n; ++i) {
                        const scalar_type value =
                            cross_covariance(i, j) * alpha(i);
                        const scalar_type sum = m + value;
                        correction += Kokkos::abs(m) >= Kokkos::abs(value)
                                          ? (m - sum) + value
                                          : (value - sum) + m;
                        m = sum;
                    }
                    mean(j) = m + correction;
                });
            return;
        }
        state_->rhs = matrix_type("resident_gp_predict_rhs", n, q);
        state_->variance = vector_type("resident_gp_predict_variance", q);

        const auto rhs = state_->rhs;
        audited_deep_copy(exec_, rhs, cross_covariance, CopyRole::Internal);
        solve_lower_(exec_, state_->factor, rhs, false);

        const auto alpha = state_->alpha;
        const auto mean = state_->mean;
        const auto variance = state_->variance;
        Kokkos::parallel_for(
            "resident_gp_prediction",
            Kokkos::RangePolicy<execution_space>(exec_, 0, q),
            KOKKOS_LAMBDA(const std::size_t j) {
                scalar_type m = 0, correction = 0;
                scalar_type reduction = 0, norm_correction = 0;
                scalar_type pivot = prior_diagonal(j), pivot_correction = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const scalar_type value = cross_covariance(i, j) * alpha(i);
                    const scalar_type sum = m + value;
                    correction += Kokkos::abs(m) >= Kokkos::abs(value)
                                      ? (m - sum) + value
                                      : (value - sum) + m;
                    m = sum;
                    const scalar_type square = rhs(i, j) * rhs(i, j);
                    const scalar_type norm_sum = reduction + square;
                    norm_correction +=
                        Kokkos::abs(reduction) >= Kokkos::abs(square)
                            ? (reduction - norm_sum) + square
                            : (square - norm_sum) + reduction;
                    reduction = norm_sum;
                    if (stable_variance) {
                        const scalar_type negative_square = -square;
                        const scalar_type pivot_sum = pivot + negative_square;
                        pivot_correction +=
                            Kokkos::abs(pivot) >= Kokkos::abs(negative_square)
                                ? (pivot - pivot_sum) + negative_square
                                : (negative_square - pivot_sum) + pivot;
                        pivot_correction -=
                            Kokkos::fma(rhs(i, j), rhs(i, j), -square);
                        pivot = pivot_sum;
                    }
                }
                mean(j) = m + correction;
                variance(j) =
                    stable_variance
                        ? pivot + pivot_correction
                        : prior_diagonal(j) - (reduction + norm_correction);
            });
    }

    matrix_type objective_weight(scalar_type data_term_scale = scalar_type(1))
    {
        require_valid("objective_weight");
        const std::size_t n = state_->rows;
        if (state_->objective_valid &&
            state_->objective_data_term_scale == data_term_scale)
            return state_->objective;
        exec_.fence("gpr recycle resident objective buffers");
        state_->clear_retired();
        state_->retire_objective_storage();
        state_->objective = matrix_type("resident_gp_objective_weight", n, n);
        auto weight = state_->objective;

        Kokkos::parallel_for(
            "resident_gp_identity",
            Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                exec_, {0, 0}, {n, n}),
            KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                weight(i, j) = (i == j) ? scalar_type(1) : scalar_type(0);
            });
        solve_lower_(exec_, state_->factor, weight, false);
        solve_lower_(exec_, state_->factor, weight, true);

        const auto alpha = state_->alpha;
        state_->inverse_diagonal =
            vector_type("resident_gp_inverse_diagonal", n);
        const auto inverse_diagonal = state_->inverse_diagonal;
        Kokkos::parallel_for(
            "resident_gp_finish_objective_weight",
            Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                exec_, {0, 0}, {n, n}),
            KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                if (i == j) inverse_diagonal(i) = weight(i, j);
                weight(i, j) =
                    scalar_type(0.5) *
                    (weight(i, j) - data_term_scale * alpha(i) * alpha(j));
            });
        state_->objective_data_term_scale = data_term_scale;
        state_->objective_valid = true;
        return weight;
    }

    bool valid() const noexcept
    {
        return runtime_alive() && state_ && state_->valid;
    }
    std::size_t rows() const noexcept
    {
        return valid() ? state_->rows : 0;
    }

    matrix_type factor() const noexcept
    {
        return state_ ? state_->factor : matrix_type();
    }
    vector_type alpha() const noexcept
    {
        return state_ ? state_->alpha : vector_type();
    }
    vector_type whitened_targets() const noexcept
    {
        return state_ ? state_->whitened_targets : vector_type();
    }
    vector_type mean() const noexcept
    {
        return state_ ? state_->mean : vector_type();
    }
    vector_type variance() const noexcept
    {
        return state_ ? state_->variance : vector_type();
    }

    TransferCounters transfer_counters() const noexcept
    {
        return counters_ ? *counters_ : TransferCounters{};
    }

    // CUDA refuses an extended __host__ __device__ lambda whose enclosing
    // function has private or protected access, so this helper, whose
    // reductions are such lambdas, is a public member. It is not part of
    // the interface: only condition() and objective_parts() call it.
    void reduce_objective_stats(
        const matrix_type& factor, const vector_type& whitened, std::size_t n,
        const Kokkos::View<scalar_type*, device_type>& stats)
    {
        if (n == 0) {
            audited_deep_copy(exec_, stats, scalar_type(0));
            return;
        }
        constexpr std::size_t kTile = 256;
        const std::size_t n_tiles = (n + kTile - 1) / kTile;
        matrix_type tiles(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing,
                                             "resident_gp_objective_tiles"),
                          n_tiles, 2);
        Kokkos::parallel_for(
            "resident_gp_objective_tiles",
            Kokkos::RangePolicy<execution_space>(exec_, 0, n_tiles),
            KOKKOS_LAMBDA(const std::size_t t) {
                const std::size_t begin = t * kTile;
                const std::size_t end =
                    (begin + kTile < n) ? (begin + kTile) : n;
                scalar_type ld_sum = 0, ld_corr = 0;
                scalar_type q_sum = 0, q_corr = 0;
                for (std::size_t i = begin; i < end; ++i) {
                    const scalar_type ld = Kokkos::log(factor(i, i));
                    const scalar_type ld_next = ld_sum + ld;
                    ld_corr += Kokkos::abs(ld_sum) >= Kokkos::abs(ld)
                                   ? (ld_sum - ld_next) + ld
                                   : (ld - ld_next) + ld_sum;
                    ld_sum = ld_next;

                    const scalar_type w = whitened(i);
                    const scalar_type q = w * w;
                    const scalar_type q_next = q_sum + q;
                    q_corr += Kokkos::abs(q_sum) >= Kokkos::abs(q)
                                  ? (q_sum - q_next) + q
                                  : (q - q_next) + q_sum;
                    q_sum = q_next;
                }
                tiles(t, 0) = ld_sum + ld_corr;
                tiles(t, 1) = q_sum + q_corr;
            });
        Kokkos::parallel_for(
            "resident_gp_objective_fold",
            Kokkos::RangePolicy<execution_space>(exec_, 0, 2),
            KOKKOS_LAMBDA(const std::size_t col) {
                scalar_type sum = 0, corr = 0;
                for (std::size_t t = 0; t < n_tiles; ++t) {
                    const scalar_type term = tiles(t, col);
                    const scalar_type next = sum + term;
                    corr += Kokkos::abs(sum) >= Kokkos::abs(term)
                                ? (sum - next) + term
                                : (term - next) + sum;
                    sum = next;
                }
                stats(col) = sum + corr;
            });
    }

    // Public for the same reason as reduce_objective_stats; only append()
    // calls it. Storage of capacity_for(n) holding the current factor in its
    // leading block. With room for the old storage and the new one, the factor
    // is copied on the device. Without it, the old storage goes to the host, is
    // freed, and its factor is copied into the new storage column by column:
    // slower, but a factor that fits once still fits.
    matrix_type grow_storage(std::size_t n)
    {
        const std::size_t old = state_->rows;
        const std::size_t capacity = capacity_for(n);
        matrix_type storage;
        try {
            storage = allocate_storage(capacity);
        } catch (const std::exception& error) {
            if (!is_device_allocation_failure(error)) throw;
        }
        if (storage.data() != nullptr) {
            const matrix_type block = leading_block(storage, old);
            const matrix_type lower = state_->factor;
            Kokkos::parallel_for(
                "resident_gp_grow_factor_storage",
                Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                    exec_, {std::size_t(0), std::size_t(0)}, {old, old}),
                KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                    block(i, j) = j <= i ? lower(i, j) : scalar_type(0);
                });
            return storage;
        }
        matrix_type source = state_->storage.data() == state_->factor.data()
                                 ? state_->storage
                                 : state_->factor;
        const std::size_t stride = source.stride(1);
        const std::size_t span = source.span();
        if (!source.span_is_contiguous() || stride < old)
            throw std::runtime_error(
                "resident factor storage is not contiguous");
        std::vector<scalar_type> host(span);
        audited_deep_copy(exec_,
                          Kokkos::View<scalar_type*, Kokkos::HostSpace,
                                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                              host.data(), span),
                          Kokkos::View<scalar_type*, device_type,
                                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                              source.data(), span),
                          CopyRole::ToHost);
        exec_.fence("gpr stage resident factor on the host");
        if (counters_) counters_->bulk_device_to_host += 1;
        // The posterior is not usable until the bordered factor is in place.
        source = matrix_type();
        state_->valid = false;
        state_->invalidate_preserving_allocations();
        state_->clear_retired();
        storage = allocate_storage(capacity);
        for (std::size_t j = 0; j < old; ++j)
            audited_deep_copy(
                exec_, Kokkos::subview(storage, std::make_pair(j, old), j),
                Kokkos::View<const scalar_type*, Kokkos::HostSpace,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                    host.data() + j * stride + j, old - j),
                CopyRole::ToExecution);
        Kokkos::parallel_for(
            "resident_gp_zero_staged_upper",
            Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                exec_, {std::size_t(0), std::size_t(0)}, {old, old}),
            KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                if (i < j) storage(i, j) = scalar_type(0);
            });
        exec_.fence("gpr restore staged resident factor");
        if (counters_) counters_->bulk_host_to_device += 1;
        return storage;
    }

private:
    bool runtime_alive() const noexcept
    {
        return Kokkos::is_initialized() && !Kokkos::is_finalized();
    }

    static scalar_type infinity() noexcept
    {
        return std::numeric_limits<scalar_type>::infinity();
    }

    static bool finite_nonnegative(scalar_type value) noexcept
    {
        return std::isfinite(value) && value >= scalar_type(0);
    }

    void require_valid(const char* operation) const
    {
        if (!runtime_alive()) {
            throw std::runtime_error(std::string(operation) +
                                     " called after Kokkos finalization");
        }
        if (!state_->valid) {
            throw std::logic_error(std::string(operation) +
                                   " requires a conditioned posterior");
        }
    }

    matrix_type allocate_storage(std::size_t order) const
    {
        return matrix_type(
            Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing,
                               "resident_gp_factor_storage"),
            order, order);
    }

    static matrix_type leading_block(const matrix_type& storage, std::size_t n)
    {
        const auto range = std::make_pair(std::size_t(0), n);
        return Kokkos::subview(storage, range, range);
    }

    void allocate_condition_workspace(std::size_t n,
                                      matrix_type factor = matrix_type())
    {
        state_->factor =
            factor.data() ? factor : matrix_type("resident_gp_factor", n, n);
        state_->alpha = vector_type("resident_gp_alpha", n);
        state_->whitened_targets =
            vector_type("resident_gp_whitened_targets", n);
        state_->scale = vector_type("resident_gp_scale", n);
        state_->rhs = matrix_type("resident_gp_rhs", n, 1);
        state_->scalar_workspace = Kokkos::View<scalar_type*, device_type>(
            "resident_gp_scalar_workspace", 2);
        state_->status_workspace =
            Kokkos::View<int, device_type>("resident_gp_status_workspace");
    }

    template <class DeviceScalarView, class HostScalar>
    void copy_scalar_to_host(const DeviceScalarView& source,
                             HostScalar& destination)
    {
        using host_scalar_view =
            Kokkos::View<HostScalar, Kokkos::HostSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        host_scalar_view host_view(&destination);
        audited_deep_copy(exec_, host_view, source, CopyRole::ToHost);
        if (counters_)
            counters_->scalar_device_to_host_bytes += sizeof(HostScalar);
        exec_.fence("resident_gp_scalar_validation");
    }

    execution_space exec_;
    Factorize factorize_;
    SolveLower solve_lower_;
    TransferCounters* counters_ = nullptr;
    std::shared_ptr<DeviceState> state_;
};

}  // namespace gpr::linalg::detail

#endif
