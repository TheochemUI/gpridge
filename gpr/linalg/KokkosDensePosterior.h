// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#ifndef GPR_LINALG_KOKKOS_DENSE_POSTERIOR_H_
#define GPR_LINALG_KOKKOS_DENSE_POSTERIOR_H_

#include <KokkosBlas3_gemm.hpp>
#include <Kokkos_Core.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "CholeskyUpdate.h"
#include "KokkosDeviceOps.h"
#include "KokkosPow2Scale.h"

namespace gpr::linalg::detail {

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
        std::size_t rows = 0;

        void invalidate_preserving_allocations()
        {
            valid = false;
            objective_valid = false;
            rows = 0;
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

    scalar_type condition(
        const const_matrix_type& covariance, const const_vector_type& targets,
        const const_vector_type& noise_variance,
        const const_vector_type& constant_vector = const_vector_type(),
        scalar_type jitter = scalar_type(0), bool publish_scalars = true)
    {
        if (!runtime_alive()) {
            state_->valid = false;
            return infinity();
        }

        // A failed attempt must not leave an earlier posterior usable.
        exec_.fence("gpr recycle resident conditioning buffers");
        state_->clear_retired();
        state_->invalidate_preserving_allocations();

        const std::size_t n = covariance.extent(0);
        const bool have_u = constant_vector.extent(0) != 0;
        if (covariance.extent(1) != n || targets.extent(0) != n ||
            noise_variance.extent(0) != n ||
            (have_u && constant_vector.extent(0) != n) || n == 0 ||
            !finite_nonnegative(jitter)) {
            return infinity();
        }

        try {
            allocate_condition_workspace(n);

            const auto factor = state_->factor;
            const auto scale = state_->scale;

            Kokkos::parallel_for(
                "resident_gp_form_covariance",
                Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                    exec_, {0, 0}, {n, n}),
                KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                    scalar_type value = covariance(i, j);
                    if (i == j) value += noise_variance(i) + jitter;
                    factor(i, j) = value;
                });

            const auto status = state_->status_workspace;
            if constexpr (is_host_space_v<memory_space>) {
                // The diagonal lives in execution memory. On a host-memory
                // backend that memory is the host, so the check is not a
                // transfer. A device reduction's scalar result would be.
                exec_.fence("gpr resident diagonal");
                for (std::size_t i = 0; i < n; ++i) {
                    const scalar_type d = factor(i, i);
                    const scalar_type v = noise_variance(i);
                    const bool finite =
                        (d == d) &&
                        (d < std::numeric_limits<scalar_type>::infinity());
                    const bool variance_valid =
                        (v == v) && (v >= scalar_type(0)) &&
                        (v < std::numeric_limits<scalar_type>::infinity());
                    if (!(d > scalar_type(0)) || !finite || !variance_valid) {
                        state_->release();
                        return infinity();
                    }
                    const int exponent = pow2::ilogb(d);
                    const int half =
                        exponent >= 0 ? exponent / 2 : -((-exponent + 1) / 2);
                    scale(i) = pow2::scalbn(scalar_type(1), half);
                }
            } else {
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
                        if (!(d > scalar_type(0)) || !finite ||
                            !variance_valid) {
                            bad += 1;
                            scale(i) = scalar_type(1);
                        } else {
                            const int exponent = pow2::ilogb(d);
                            const int half = exponent >= 0
                                                 ? exponent / 2
                                                 : -((-exponent + 1) / 2);
                            scale(i) = pow2::scalbn(scalar_type(1), half);
                        }
                    },
                    status);
                // A bad diagonal fails inside the factorization. Reading the
                // flag here would be a scalar download that the caller did
                // not request; the returned objective is the only host result.
                Kokkos::parallel_for(
                    "resident_gp_reject_bad_diagonal",
                    Kokkos::RangePolicy<execution_space>(exec_, 0, 1),
                    KOKKOS_LAMBDA(const int) {
                        if (status() != 0) factor(0, 0) = -scalar_type(1);
                    });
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

            // Host factorization applies the constant kernel after potrf,
            // as L L^T + u u^T. Folding u u^T into the matrix first is a
            // different rounding of that product.
            if (have_u && !rank_one_update_factor(factor, constant_vector, n)) {
                state_->release();
                return infinity();
            }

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
            const auto logdet_half = Kokkos::subview(stats, 0);
            const auto quadratic = Kokkos::subview(stats, 1);
            ordered_sum(
                "resident_gp_logdet_half", n,
                KOKKOS_LAMBDA(const std::size_t i, scalar_type& sum) {
                    sum += Kokkos::log(factor(i, i));
                },
                logdet_half);
            ordered_sum(
                "resident_gp_quadratic", n,
                KOKKOS_LAMBDA(const std::size_t i, scalar_type& sum) {
                    sum += whitened(i) * whitened(i);
                },
                quadratic);

            const scalar_type pi = std::acos(scalar_type(-1));
            const scalar_type half_n_log = scalar_type(0.5) * scalar_type(n) *
                                           std::log(scalar_type(2) * pi);
            if (!publish_scalars) {
                Kokkos::parallel_for(
                    "resident_gp_store_nll",
                    Kokkos::RangePolicy<execution_space>(exec_, 0, 1),
                    KOKKOS_LAMBDA(const int) {
                        stats(0) =
                            stats(0) + scalar_type(0.5) * stats(1) + half_n_log;
                    });
                state_->clear_retired();
                state_->valid = true;
                state_->rows = n;
                return scalar_type(0);
            }
            scalar_type host_stats[2] = {};
            using host_unmanaged =
                Kokkos::View<scalar_type*, Kokkos::HostSpace,
                             Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            host_unmanaged host_view(host_stats, 2);
            audited_deep_copy(exec_, host_view, stats, 2 * sizeof(scalar_type),
                              CopyRole::ToHost);
            if (counters_)
                counters_->scalar_device_to_host_bytes +=
                    2 * sizeof(scalar_type);
            exec_.fence("resident_gp_condition_scalar_results");

            const scalar_type nll =
                host_stats[0] + scalar_type(0.5) * host_stats[1] + half_n_log;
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
        scalar_type jitter = scalar_type(0), bool publish_scalars = true)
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
        Kokkos::parallel_for(
            "resident_gp_fill_noise",
            Kokkos::RangePolicy<execution_space>(exec_, 0, n),
            KOKKOS_LAMBDA(const std::size_t i) {
                variance(i) = noise_variance;
            });
        return condition(covariance, targets, const_vector_type(variance),
                         constant_vector, jitter, publish_scalars);
    }

    std::array<scalar_type, 2> objective_parts()
    {
        require_valid("objective_parts");
        refresh_scalar_parts();
        const auto stats = state_->scalar_workspace;
        std::array<scalar_type, 2> result{};
        Kokkos::View<scalar_type*, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            host(result.data(), 2);
        audited_deep_copy(exec_, host, stats, 2 * sizeof(scalar_type),
                          CopyRole::ToHost);
        exec_.fence("gpr resident objective report");
        if (counters_)
            counters_->scalar_device_to_host_bytes += 2 * sizeof(scalar_type);
        return result;
    }

    vector_type inverse_diagonal()
    {
        objective_weight();
        return state_->inverse_diagonal;
    }

    // Border a physical factor through a device Schur complement. Numerical
    // rejection preserves the owned factor and its posterior coefficients.
    scalar_type append(const const_matrix_type& cross,
                       const const_matrix_type& diagonal,
                       const const_vector_type& targets,
                       bool publish_nll = true)
    {
        require_valid("append");
        const std::size_t old = state_->rows, extra = diagonal.extent(0);
        if (extra == 0 || diagonal.extent(1) != extra ||
            cross.extent(0) != old || cross.extent(1) != extra ||
            targets.extent(0) != old + extra)
            throw std::invalid_argument(
                "append extents do not match posterior");
        exec_.fence("gpr prepare resident border");
        matrix_type projected("resident_gp_projected_border", old, extra);
        matrix_type schur("resident_gp_schur", extra, extra);
        audited_deep_copy(exec_, projected, cross,
                          cross.size() * sizeof(scalar_type),
                          CopyRole::Internal);
        audited_deep_copy(exec_, schur, diagonal,
                          diagonal.size() * sizeof(scalar_type),
                          CopyRole::Internal);
        solve_lower_(exec_, state_->factor, projected, false);
        if constexpr (is_host_space_v<memory_space>) {
            // schur -= projected^T projected, one product order.
            const int old_n = static_cast<int>(old);
            const int extra_n = static_cast<int>(extra);
            for (int j = 0; j < extra_n; ++j) {
                for (int i = 0; i < extra_n; ++i) {
                    scalar_type sum = schur(i, j);
                    for (int k = 0; k < old_n; ++k)
                        sum -= projected(k, i) * projected(k, j);
                    schur(i, j) = sum;
                }
            }
        } else {
            KokkosBlas::gemm(exec_, "T", "N", scalar_type(-1), projected,
                             projected, scalar_type(1), schur);
        }
        KokkosDensePosterior border(exec_, factorize_, solve_lower_, counters_);
        vector_type zero("resident_gp_border_zero", extra);
        border.condition(schur, zero, scalar_type(0), const_vector_type(),
                         scalar_type(0), false);
        if (!border.valid()) return infinity();
        const std::size_t n = old + extra;
        matrix_type combined("resident_gp_bordered_factor", n, n);
        const auto lower = state_->factor, tail = border.factor();
        Kokkos::parallel_for(
            "resident_gp_join_factor",
            Kokkos::MDRangePolicy<execution_space, Kokkos::Rank<2>>(
                exec_, {0, 0}, {n, n}),
            KOKKOS_LAMBDA(const std::size_t i, const std::size_t j) {
                combined(i, j) = j > i     ? scalar_type(0)
                                 : i < old ? lower(i, j)
                                 : j < old ? projected(j, i - old)
                                           : tail(i - old, j - old);
            });
        exec_.fence("gpr commit resident bordered factor");
        state_->clear_retired();
        state_->invalidate_preserving_allocations();
        allocate_condition_workspace(n, combined);
        state_->rows = n;
        state_->valid = true;
        set_targets(targets);
        refresh_scalar_parts();
        const scalar_type half_n_log =
            scalar_type(0.5) * scalar_type(n) *
            std::log(scalar_type(2) * std::acos(scalar_type(-1)));
        const auto stats = state_->scalar_workspace;
        Kokkos::parallel_for(
            "resident_gp_store_appended_nll",
            Kokkos::RangePolicy<execution_space>(exec_, 0, 1),
            KOKKOS_LAMBDA(const int) {
                stats(0) = stats(0) + scalar_type(0.5) * stats(1) + half_n_log;
            });
        if (!publish_nll) return scalar_type(0);
        scalar_type host_nll = 0;
        copy_scalar_to_host(Kokkos::subview(stats, 0), host_nll);
        if (!std::isfinite(host_nll)) {
            state_->release();
            return infinity();
        }
        return host_nll;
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

    void predict(const const_matrix_type& cross_covariance,
                 const const_vector_type& prior_diagonal)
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
        state_->rhs = matrix_type("resident_gp_predict_rhs", n, q);
        state_->mean = vector_type("resident_gp_predict_mean", q);
        state_->variance = vector_type("resident_gp_predict_variance", q);

        const auto rhs = state_->rhs;
        audited_deep_copy(exec_, rhs, cross_covariance,
                          cross_covariance.size() * sizeof(scalar_type),
                          CopyRole::Internal);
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
                }
                mean(j) = m + correction;
                variance(j) = prior_diagonal(j) - (reduction + norm_correction);
            });
    }

    matrix_type objective_weight()
    {
        require_valid("objective_weight");
        const std::size_t n = state_->rows;
        if (state_->objective_valid) return state_->objective;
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
                    scalar_type(0.5) * (weight(i, j) - alpha(i) * alpha(j));
            });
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
    /// Two device scalars. After condition(..., publish_scalars = false) or
    /// append(..., publish_nll = false), entry 0 is the negative log
    /// marginal likelihood and entry 1 is still available for the caller
    /// to overwrite before the single result download.
    Kokkos::View<scalar_type*, device_type> scalar_workspace() const
    {
        return state_ ? state_->scalar_workspace
                      : Kokkos::View<scalar_type*, device_type>();
    }

    /// Writes the negative log marginal likelihood into scalar_workspace()(0)
    /// and leaves it there. No host copy.
    void refresh_objective_on_device()
    {
        require_valid("refresh_objective_on_device");
        refresh_scalar_parts();
        const std::size_t n = state_->rows;
        const scalar_type half_n_log =
            scalar_type(0.5) * scalar_type(n) *
            std::log(scalar_type(2) * std::acos(scalar_type(-1)));
        const auto stats = state_->scalar_workspace;
        Kokkos::parallel_for(
            "resident_gp_store_nll",
            Kokkos::RangePolicy<execution_space>(exec_, 0, 1),
            KOKKOS_LAMBDA(const int) {
                stats(0) = stats(0) + scalar_type(0.5) * stats(1) + half_n_log;
            });
    }

    TransferCounters transfer_counters() const noexcept
    {
        return counters_ ? *counters_ : TransferCounters{};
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

    void refresh_scalar_parts()
    {
        const auto factor = state_->factor;
        const auto whitened = state_->whitened_targets;
        const auto stats = state_->scalar_workspace;
        const std::size_t n = state_->rows;
        ordered_sum(
            "resident_gp_logdet_half", n,
            KOKKOS_LAMBDA(const std::size_t i, scalar_type& sum) {
                sum += Kokkos::log(factor(i, i));
            },
            Kokkos::subview(stats, 0));
        ordered_sum(
            "resident_gp_whitened_quadratic", n,
            KOKKOS_LAMBDA(const std::size_t i, scalar_type& sum) {
                sum += whitened(i) * whitened(i);
            },
            Kokkos::subview(stats, 1));
    }

    template <class Functor, class Result>
    void ordered_sum(const char* label, std::size_t n, Functor functor,
                     Result result)
    {
        if constexpr (is_host_space_v<memory_space>) {
            // A Serial reduction into a device scalar is not reliable on a
            // host-memory build whose default space is OpenMP, and an OpenMP
            // reduction changes bits with the thread count. One loop does not.
            exec_.fence(label);
            scalar_type sum = scalar_type(0);
            for (std::size_t i = 0; i < n; ++i)
                functor(i, sum);
            result() = sum;
        } else {
            Kokkos::parallel_reduce(
                label, Kokkos::RangePolicy<execution_space>(exec_, 0, n),
                functor, result);
        }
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

    // L := chol(K) then L L^T += u u^T, on the factor's own memory.
    // A host-memory backend runs the host rotation in place. A device
    // backend runs that rotation as one serial kernel and reports the
    // pivot status with the conditioning download.
    bool rank_one_update_factor(const matrix_type& factor,
                                const const_vector_type& update, std::size_t n)
    {
        if constexpr (is_host_space_v<memory_space>) {
            exec_.fence("gpr resident rank-one update");
            if (factor.stride(0) != 1) return false;
            Eigen::VectorXd host(static_cast<Eigen::Index>(n));
            for (std::size_t row = 0; row < n; ++row)
                host(static_cast<Eigen::Index>(row)) = update(row);
            return gpr::linalg::rank_one_update_lower(
                factor.data(), static_cast<Eigen::Index>(factor.stride(1)),
                host.data(), static_cast<Eigen::Index>(n));
        } else {
            vector_type scratch("resident_gp_rank_one", n);
            Kokkos::parallel_for(
                "resident_gp_copy_rank_one",
                Kokkos::RangePolicy<execution_space>(exec_, 0, n),
                KOKKOS_LAMBDA(const std::size_t row) {
                    scratch(row) = update(row);
                });
            Kokkos::View<int, device_type> flag("resident_gp_rank_one_flag");
            const auto lower = factor;
            Kokkos::parallel_for(
                "resident_gp_rank_one_update",
                Kokkos::RangePolicy<execution_space>(exec_, 0, 1),
                KOKKOS_LAMBDA(const int) {
                    bool any = false;
                    for (std::size_t row = 0; row < n; ++row) {
                        const scalar_type value = scratch(row);
                        if (!Kokkos::isfinite(value)) {
                            flag() = 1;
                            return;
                        }
                        if (value != scalar_type(0)) any = true;
                    }
                    if (!any) {
                        flag() = 0;
                        return;
                    }
                    for (std::size_t column = 0; column < n; ++column) {
                        const scalar_type diagonal = lower(column, column);
                        const scalar_type radius =
                            Kokkos::hypot(diagonal, scratch(column));
                        if (!(diagonal > scalar_type(0)) ||
                            !Kokkos::isfinite(radius)) {
                            flag() = 1;
                            return;
                        }
                        const scalar_type cosine = diagonal / radius;
                        const scalar_type sine = scratch(column) / radius;
                        lower(column, column) = radius;
                        for (std::size_t row = column + 1; row < n; ++row) {
                            const scalar_type value = lower(row, column);
                            const scalar_type tail = scratch(row);
                            lower(row, column) =
                                Kokkos::fma(sine, tail, cosine * value);
                            scratch(row) =
                                Kokkos::fma(-sine, value, cosine * tail);
                        }
                    }
                    flag() = 0;
                });
            int host_flag = 1;
            Kokkos::View<int, Kokkos::HostSpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                host(&host_flag);
            audited_deep_copy(exec_, host, flag, sizeof(int), CopyRole::ToHost);
            exec_.fence("gpr resident rank-one status");
            return host_flag == 0;
        }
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
        audited_deep_copy(exec_, host_view, source, sizeof(HostScalar),
                          CopyRole::ToHost);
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
