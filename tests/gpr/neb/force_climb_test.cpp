// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <iostream>

#include "../../../gpr/neb/GPNEB.h"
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

    Eigen::VectorXd start(6), finish(6), mid(6);
    start << 0, 0, 0, 0, 0, 4;
    finish << 0, 0, 0, 0, 0, 5;
    mid << 1, 0, 0, 0, 0, 4.5;
    gpr::neb::NEBPath path(start, finish, 1);
    path.image(1).positions = mid;
    path.image(1).evaluated = true;
    Eigen::VectorXd previous_position = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd previous_force = Eigen::VectorXd::Zero(6);
    Eigen::VectorXd current_force = Eigen::VectorXd::Zero(6);
    current_force(0) = -2.0;
    const bool stepped = gpr::neb::detail::applyOieBbForceCorrection(
        path, 1, previous_position, previous_force, current_force, 0.05, 1.0);
    expect(stepped, "the BB block accepts the step");
    expect((path.image(1).positions - mid).norm() > 1.0e-8,
           "the BB block moves the image");
    expect(!path.image(1).evaluated, "the BB block clears the evaluated flag");

    path.image(1).positions = mid;
    path.image(1).evaluated = true;
    const bool held_step =
        gpr::neb::detail::applyOieBbForceCorrectionUnlessClimbHeld(
            true, path, 1, previous_position, previous_force, current_force,
            0.05, 1.0);
    expect(!held_step, "a held climb does not take the BB step");
    expect((path.image(1).positions - mid).norm() < 1.0e-12,
           "a held climb keeps its geometry");
    expect(path.image(1).evaluated, "a held climb stays evaluated");
    expect(gpr::neb::keepPreviousCiRecord(true),
           "a held climb keeps the previous record");
    expect(!gpr::neb::keepPreviousCiRecord(false),
           "an ordinary step may replace the previous record");

    std::cout << "failures=" << g_fails << "\n";
    return g_fails == 0 ? 0 : 1;
}
