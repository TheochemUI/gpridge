// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file SplitMix64.h
 * @brief Seeded SplitMix64 stream and the Box-Muller normals drawn from it.
 *
 * Posterior samplers that promise a reproducible draw for a given seed use
 * this stream, so the same seed gives the same draws on every platform.
 */

#ifndef GPR_BO_SPLITMIX64_H_
#define GPR_BO_SPLITMIX64_H_

#include <Eigen/Core>
#include <cmath>
#include <cstdint>

namespace gpr::bo {

class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) { }

    std::uint64_t next()
    {
        std::uint64_t value = (state_ += 0x9e3779b97f4a7c15ULL);
        value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31U);
    }

    /// Uniform on the open interval (0, 1).
    double uniformOpen()
    {
        constexpr double inverse =
            1.0 / static_cast<double>(std::uint64_t{1} << 53U);
        return (static_cast<double>(next() >> 11U) + 0.5) * inverse;
    }

private:
    std::uint64_t state_;
};

/// Independent standard normals, two per pair of uniforms (Box-Muller).
inline void fillStandardNormal(SplitMix64& generator, Eigen::VectorXd& normal)
{
    const double two_pi = 2.0 * std::acos(-1.0);
    for (Eigen::Index index = 0; index < normal.size(); index += 2) {
        const double radius =
            std::sqrt(-2.0 * std::log(generator.uniformOpen()));
        const double angle = two_pi * generator.uniformOpen();
        normal[index] = radius * std::cos(angle);
        if (index + 1 < normal.size()) {
            normal[index + 1] = radius * std::sin(angle);
        }
    }
}

}  // namespace gpr::bo

#endif  // GPR_BO_SPLITMIX64_H_
