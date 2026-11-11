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
    using gpr::neb::ContactAcquisition;
    using gpr::neb::contactAcquisitionDecision;

    expect(contactAcquisitionDecision(false, true, false) ==
               ContactAcquisition::EvaluateAsProposed,
           "an admissible proposal is evaluated as proposed");
    expect(contactAcquisitionDecision(true, true, true) ==
               ContactAcquisition::EvaluateProjected,
           "a violated proposal with a moved interior projection is kept");
    expect(contactAcquisitionDecision(true, true, false) ==
               ContactAcquisition::Reject,
           "a projection that does not move is not bought again");
    expect(contactAcquisitionDecision(true, false, true) ==
               ContactAcquisition::Reject,
           "a projection that stays outside the floor is rejected");

    constexpr int kCalls = 1000000;
    int sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalls; ++i) {
        sink += static_cast<int>(
            contactAcquisitionDecision(true, true, true));
    }
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    std::cout << "contact_calls=" << kCalls << " sink=" << sink
              << " wall_s=" << seconds
              << " ns_per_call=" << (seconds * 1e9 / kCalls) << "\n";
    if (sink == -1) std::cout << "unreachable\n";
    std::cout << "failures=" << g_fails << "\n";
    return g_fails == 0 ? 0 : 1;
}
