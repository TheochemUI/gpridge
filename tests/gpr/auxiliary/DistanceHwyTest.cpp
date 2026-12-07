// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifdef USE_HIGHWAY

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "../../../gpr/auxiliary/DistanceHwy.h"

namespace {

// The two-rounding reference: exactly the expression the scalar tail of
// AccumulateInvrDiffSq and the non-Highway branch in Distance.cpp evaluate.
// The build pins -ffp-contract=off, so this TU does not fuse it either.
void accumulate_reference(double* dist, const double* src,
                          const double broadcast_val, const double scale,
                          const int64_t count)
{
    for (int64_t i = 0; i < count; ++i) {
        const double diff = broadcast_val - src[i];
        dist[i] += scale * diff * diff;
    }
}

std::vector<double> ramp(const int64_t size, const double offset)
{
    std::vector<double> values(static_cast<size_t>(size));
    for (int64_t i = 0; i < size; ++i) {
        // Values that do not land on exact binary fractions, so a fused
        // multiply-add and a pair of separately rounded operations disagree in
        // the last bit rather than coinciding by luck.
        values[static_cast<size_t>(i)] =
            offset + 1.0 / (3.0 + static_cast<double>(i % 17));
    }
    return values;
}

}  // namespace

// The vector body must round the same way as the scalar tail. A fused
// multiply-add rounds a*b+c once; the scalar path rounds twice. meson.build
// pins -ffp-contract=off precisely because an FMA-level difference here moves
// the posterior variance by percent on the ill-conditioned GP solve and flips
// borderline NEB convergence verdicts, so an intrinsic that reintroduces
// contraction defeats the flag.
//
// Bit-exact equality is the assertion: anything looser would pass with the
// contraction back in place.
TEST(DistanceHwyTest, VectorBodyMatchesScalarReferenceBitExactly)
{
    const double broadcast_val = 0.318309886183790671;
    const double scale = 2.0 * 1.7320508075688772;

    // Sweep lengths across the vector-width boundary so both the vectorised
    // body and the scalar tail are exercised, including counts below the
    // width where only the tail runs.
    for (int64_t count = 1; count <= 64; ++count) {
        const std::vector<double> src = ramp(count, 0.25);
        const std::vector<double> seed = ramp(count, 5.0);

        std::vector<double> got = seed;
        std::vector<double> want = seed;

        gpr::hwy_kernels::accumulate_invr_diff_sq(got.data(), src.data(),
                                                  broadcast_val, scale, count);
        accumulate_reference(want.data(), src.data(), broadcast_val, scale,
                             count);

        for (int64_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            EXPECT_DOUBLE_EQ(got[idx], want[idx])
                << "count=" << count << " lane=" << i;
            EXPECT_EQ(got[idx], want[idx])
                << "count=" << count << " lane=" << i
                << ": vector body and scalar reference differ in the last bit, "
                   "which is what a fused multiply-add does";
        }
    }
}

// Accumulation is additive: running the kernel twice must equal running the
// reference twice, so a caller that folds many pairtypes into one buffer sees
// the same value as the scalar path.
TEST(DistanceHwyTest, RepeatedAccumulationMatchesScalarReference)
{
    const double scale = 0.5;
    const int64_t count = 37;
    const std::vector<double> src = ramp(count, 0.75);

    std::vector<double> got(static_cast<size_t>(count), 0.0);
    std::vector<double> want(static_cast<size_t>(count), 0.0);

    for (int pass = 0; pass < 5; ++pass) {
        const double broadcast_val = 0.1 + 0.37 * static_cast<double>(pass);
        gpr::hwy_kernels::accumulate_invr_diff_sq(got.data(), src.data(),
                                                  broadcast_val, scale, count);
        accumulate_reference(want.data(), src.data(), broadcast_val, scale,
                             count);
    }

    for (int64_t i = 0; i < count; ++i) {
        const size_t idx = static_cast<size_t>(i);
        EXPECT_EQ(got[idx], want[idx]) << "lane=" << i;
    }
}

TEST(DistanceHwyTest, RecipSqrtClampsCoincidentZeroAndPreservesNormalValues)
{
    for (int64_t count = 1; count <= 64; ++count) {
        std::vector<double> input(static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) {
            if (i % 7 == 0) {
                input[static_cast<size_t>(i)] = 0.0;
            } else if (i % 7 == 1) {
                input[static_cast<size_t>(i)] =
                    0.25 * gpr::hwy_kernels::kMinPairDistanceSq;
            } else {
                input[static_cast<size_t>(i)] =
                    0.5 + 0.31 * static_cast<double>(i);
            }
        }
        std::vector<double> got = input;
        gpr::hwy_kernels::recip_sqrt_inplace(got.data(), count);
        for (int64_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const double r2 = input[idx] < gpr::hwy_kernels::kMinPairDistanceSq
                                  ? gpr::hwy_kernels::kMinPairDistanceSq
                                  : input[idx];
            const double want = 1.0 / std::sqrt(r2);
            EXPECT_TRUE(std::isfinite(got[idx]))
                << "count=" << count << " lane=" << i;
            EXPECT_EQ(got[idx], want) << "count=" << count << " lane=" << i;
        }
    }
}

#endif  // USE_HIGHWAY
