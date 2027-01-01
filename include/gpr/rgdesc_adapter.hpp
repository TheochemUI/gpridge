// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

/**
 * @file rgdesc_adapter.hpp
 * @brief Optional `rgdesc` C++20 RAII descriptor adapter for `gpr_optim`
 * (`gpridge`).
 *
 * Activated when Meson configures with `-Duse_rgdesc=enabled` (or `auto` when
 * `pkg-config` resolves `rgdesc`). Zero `featomic`/`libtorch`/CMake overhead.
 */

#ifdef GPR_HAS_RGDESC

#include <cstddef>
#include <cstdint>
#include <rgdesc.hpp>
#include <span>
#include <vector>

namespace gpr {
namespace desc {

struct EvalWithJacobian {
    std::vector<double> values;
    std::vector<double> jacobian_row_major;
    std::size_t dim{0};
    std::size_t n_dof{0};
};

/// @brief Evaluate SOAP power spectrum and dense analytic Jacobian
/// `[D, 3*n_moving]` via `rgdesc`.
inline EvalWithJacobian eval_soap(std::span<const double> positions,
                                  std::span<const std::uint32_t> atomic_numbers,
                                  std::span<const std::uint8_t> moving_mask,
                                  double cutoff = 5.0,
                                  std::uint32_t max_radial = 6,
                                  std::uint32_t max_angular = 4,
                                  double sigma = 0.35)
{
    auto cfg = rgdesc_soap_config_default();
    cfg.cutoff = cutoff;
    cfg.max_radial = max_radial;
    cfg.max_angular = max_angular;
    cfg.gaussian_width = sigma;
    cfg.aggregation = RGDESC_AGG_PER_ATOM;

    auto plan = rgdesc::Plan::soap(cfg);
    auto sys = rgdesc::SystemView::free(positions, atomic_numbers, moving_mask);
    auto res = plan.eval_with_jacobian(sys);
    return EvalWithJacobian{
        std::move(res.values),
        std::move(res.jacobian),
        res.dim,
        res.n_dof,
    };
}

/// @brief Evaluate ACE (nu = 3) bispectrum and dense analytic Jacobian
/// `[D, 3*n_moving]` via `rgdesc`.
inline EvalWithJacobian eval_ace(std::span<const double> positions,
                                 std::span<const std::uint32_t> atomic_numbers,
                                 std::span<const std::uint8_t> moving_mask,
                                 double cutoff = 4.0,
                                 std::uint32_t max_radial = 4,
                                 std::uint32_t max_angular = 4,
                                 double sigma = 0.35)
{
    auto cfg = rgdesc_ace_config_default();
    cfg.cutoff = cutoff;
    cfg.max_radial = max_radial;
    cfg.max_angular = max_angular;
    cfg.gaussian_width = sigma;
    cfg.aggregation = RGDESC_AGG_PER_ATOM;

    auto plan = rgdesc::Plan::ace(cfg);
    auto sys = rgdesc::SystemView::free(positions, atomic_numbers, moving_mask);
    auto res = plan.eval_with_jacobian(sys);
    return EvalWithJacobian{
        std::move(res.values),
        std::move(res.jacobian),
        res.dim,
        res.n_dof,
    };
}

/// @brief Evaluate inverse-distance pairs and exact analytic Jacobian via
/// `rgdesc`.
inline EvalWithJacobian eval_invdist(std::span<const double> positions,
                                     std::span<const std::uint8_t> moving_mask,
                                     bool include_moving_frozen = true)
{
    auto cfg = rgdesc_pair_config_default();
    cfg.include_moving_frozen = include_moving_frozen ? 1u : 0u;
    auto plan = rgdesc::Plan::invdist(cfg);
    auto sys = rgdesc::SystemView::free(positions, {}, moving_mask);
    auto res = plan.eval_with_jacobian(sys);
    return EvalWithJacobian{
        std::move(res.values),
        std::move(res.jacobian),
        res.dim,
        res.n_dof,
    };
}

}  // namespace desc
}  // namespace gpr

#endif  // GPR_HAS_RGDESC
