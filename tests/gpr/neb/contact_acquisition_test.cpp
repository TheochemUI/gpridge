// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <array>
#include <chrono>
#include <iostream>
#include <vector>

#include <Eigen/Core>

#include "../../../gpr/auxiliary/ElementPairContactFloor.h"
#include "../../../gpr/neb/SearchGuards.h"
#include "../../../gpr/potentials/AnalyticalPotentials.h"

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

    // Reject, project with the contact bisection, then one extra
    // oracle call on the projected geometry. The proposal changes on
    // every repetition. The sink is volatile.
    gpr::geometry::ElementPairContactFloor floor(0.8, {6, 6});
    const std::array<double, 9> cell{};
    Eigen::VectorXd origin(6);
    origin << 0.0, 0.0, 0.0, 1.5, 0.0, 0.0;
    volatile double sink = 0.0;
    constexpr int kReps = 2000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < kReps; ++rep) {
        Eigen::VectorXd proposed = origin;
        proposed(3) = 0.2 + 1.0e-4 * static_cast<double>(rep % 40);
        const bool violated = floor.violated(proposed, cell);
        const Eigen::VectorXd projected =
            floor.limitStep(origin, proposed, cell);
        const bool inside = projected.allFinite() &&
                            !floor.violated(projected, cell);
        const bool moved = (projected - origin).norm() > 1.0e-12;
        if (contactAcquisitionDecision(violated, inside, moved) ==
            ContactAcquisition::EvaluateProjected) {
            std::vector<double> coords(projected.data(),
                                       projected.data() + projected.size());
            const auto evaluated =
                gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
            sink = sink + evaluated.first + projected(3);
        } else {
            sink = sink + 1.0;
        }
    }
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    std::cout << "project_oracle reps=" << kReps << " wall_s=" << seconds
              << " us_per_rep=" << (seconds * 1e6 / kReps) << "\n";
    if (sink < 0.0) std::cout << "unreachable\n";
    std::cout << "failures=" << g_fails << "\n";
    return g_fails == 0 ? 0 : 1;
}
