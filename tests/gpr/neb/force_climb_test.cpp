// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <chrono>
#include <iostream>

#include "../../../gpr/neb/SearchGuards.h"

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
    using gpr::neb::shouldRejectLargeForceClimb;

    // Oxirane seed 1, as recorded: about 3.68 eV/A rising to about 21.
    expect(shouldRejectLargeForceClimb(3.68, 21.02),
           "oxirane 3.68 to 21.02 is rejected");
    expect(!shouldRejectLargeForceClimb(0.39, 0.80),
           "a sub-eV rise is not this rejection");
    expect(!shouldRejectLargeForceClimb(0.065, 0.20),
           "the tolerance-edge rise is not this rejection");
    expect(!shouldRejectLargeForceClimb(2.70, 2.89),
           "a creep from 2.70 to 2.89 is not this rejection");
    expect(!shouldRejectLargeForceClimb(5.0, 3.0),
           "a falling force is not a climb");
    expect(!shouldRejectLargeForceClimb(1.2, 1.5),
           "a factor below two is not this rejection");

    constexpr int kCalls = 1000000;
    int sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalls; ++i)
        sink += shouldRejectLargeForceClimb(3.68, 21.02) ? 1 : 0;
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    std::cout << "climb_calls=" << kCalls << " sink=" << sink
              << " wall_s=" << seconds
              << " ns_per_call=" << (seconds * 1e9 / kCalls) << "\n";
    if (sink == -1) std::cout << "unreachable\n";
    std::cout << "failures=" << g_fails << "\n";
    return g_fails == 0 ? 0 : 1;
}
