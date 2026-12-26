// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>

namespace gpr::numerics {

/// @brief Reproduce the same sample stream on every rank.
class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) { }

    static constexpr std::uint64_t increment = 0x9e3779b97f4a7c15ULL;

    static constexpr std::uint64_t mix(std::uint64_t value) noexcept
    {
        value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31U);
    }

    static std::uint64_t advance(std::uint64_t& state) noexcept
    {
        return mix(state += increment);
    }

    std::uint64_t next() noexcept
    {
        return advance(state_);
    }

    /// @brief Convert the upper 53 bits to an open-interval uniform.
    static double unitOpen(std::uint64_t bits) noexcept
    {
        // The top midpoint rounds to 1 in binary64. Keep both endpoints
        // out of inverse distribution and logarithm calls.
        const double u = (static_cast<double>(bits >> 11U) + 0.5) * 0x1.0p-53;
        return std::min(u, 0x1.fffffffffffffp-1);
    }

    double uniformOpen() noexcept
    {
        return unitOpen(next());
    }

private:
    std::uint64_t state_;
};

/// @brief Posterior draws and Krylov probes consume both Box-Muller outputs.
inline void fillStandardNormal(SplitMix64& generator,
                               Eigen::Ref<Eigen::VectorXd> normal)
{
    for (Eigen::Index i = 0; i < normal.size(); i += 2) {
        const double radius =
            std::sqrt(-2.0 * std::log(generator.uniformOpen()));
        const double angle = 2.0 * std::numbers::pi * generator.uniformOpen();
        normal[i] = radius * std::cos(angle);
        if (i + 1 < normal.size()) normal[i + 1] = radius * std::sin(angle);
    }
}

/// @brief Hessian sketches use one cosine per pair of 32-bit uniforms.
/// Each column consumes two words per coordinate, even at odd dimension.
inline void fillSketchNormal(SplitMix64& generator,
                             Eigen::Ref<Eigen::VectorXd> normal)
{
    for (Eigen::Index i = 0; i < normal.size(); ++i) {
        const double u = static_cast<double>(generator.next() & 0xffffffffULL) *
                             0x1.0p-32 +
                         1e-12;
        const double v = static_cast<double>(generator.next() >> 32U) * 0x1.0p-32;
        normal[i] = std::sqrt(-2.0 * std::log(u)) *
                    std::cos(2.0 * std::numbers::pi * v);
    }
}

}  // namespace gpr::numerics
