// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#pragma once

#include <cstdint>
#include <random>

namespace gpr::neb {

/// Seed of the continuation sampler. The offset is the restart count
/// the driver already threads in. The stream is that offset plus one,
/// which is the stream the search has used, so a fixed offset replays.
inline std::uint64_t continuationRngSeed(int offset)
{
    return static_cast<std::uint64_t>(offset) + 1U;
}

/// One draw of the continuation reward. Two Gamma variates, success
/// then failure, in that order. A second engine with the same seed
/// and the same pull counts reproduces the bits.
inline double drawContinuationReward(int pulls, double reward_sum,
                                    std::mt19937_64& rng)
{
    std::gamma_distribution<double> success(1.0 + reward_sum, 1.0);
    std::gamma_distribution<double> failure(
        1.0 + static_cast<double>(pulls) - reward_sum, 1.0);
    const double x = success(rng);
    const double y = failure(rng);
    return x / (x + y);
}

}  // namespace gpr::neb
