// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>

#include "../../../gpr/neb/ContinuationDraw.h"

namespace {

int g_fails = 0;

void expect(bool ok, const char* name)
{
    if (ok) {
        std::cout << "PASS " << name << "\n";
    } else {
        std::cout << "FAIL " << name << "\n";
        ++g_fails;
    }
}

}  // namespace

int main()
{
    using gpr::neb::continuationRngSeed;
    using gpr::neb::drawContinuationReward;

    const std::uint64_t seed = continuationRngSeed(0);
    std::mt19937_64 first(seed);
    std::mt19937_64 second(seed);
    bool match = true;
    bool moved = false;
    double previous = 0.0;
    for (int i = 0; i < 32; ++i) {
        const double a = drawContinuationReward(4, 1.25, first);
        const double b = drawContinuationReward(4, 1.25, second);
        if (i == 0) previous = a;
        else if (a != previous) moved = true;
        if (a != b) match = false;
    }
    expect(match, "same offset twice matches bit for bit");
    expect(moved, "the stream is not a constant");
    expect(continuationRngSeed(0) == continuationRngSeed(0),
           "the seed function is pure");
    std::cout << "failures=" << g_fails << "\n";
    return g_fails == 0 ? 0 : 1;
}
