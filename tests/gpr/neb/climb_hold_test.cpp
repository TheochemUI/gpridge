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
    Eigen::VectorXd start(3);
    Eigen::VectorXd finish(3);
    start << 0.0, 0.0, 0.0;
    finish << 1.0, 0.0, 0.0;
    gpr::neb::NEBPath path(start, finish, 1);
    std::vector<Eigen::VectorXd> kept;
    kept.reserve(static_cast<std::size_t>(path.numImages()));
    for (int i = 0; i < path.numImages(); ++i)
        kept.push_back(path.image(i).positions);
    kept[1](0) = 0.25;
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(3);
    gradient(0) = 0.5;
    const double energy = 1.25;
    const bool restored = gpr::neb::detail::restoreRejectedClimbImage(
        path, 1, kept, energy, gradient);
    const bool held = gpr::neb::holdRejectedClimb(restored);
    expect(restored, "a complete snapshot restores");
    expect(held, "a successful restore holds the climb");
    expect(!gpr::neb::bbCorrectionAllowedAfterClimb(held),
           "a held climb refuses the Barzilai-Borwein step");
    expect((path.image(1).positions - kept[1]).norm() < 1.0e-12,
           "the climb image keeps the restored geometry");
    expect(path.image(1).energy == energy,
           "the climb energy is the kept energy");
    expect(path.image(1).evaluated, "the restored climb stays evaluated");
    expect((path.image(1).gradient - gradient).norm() < 1.0e-12,
           "the climb gradient is the kept gradient");
    expect((path.image(0).positions - kept[0]).norm() < 1.0e-12,
           "the restored band keeps the other images");

    const bool stepped =
        gpr::neb::detail::applyOieBbForceCorrectionUnlessClimbHeld(
            held, path, 1, Eigen::VectorXd::Zero(3), Eigen::VectorXd::Zero(3),
            gradient, 0.05, 1.0);
    expect(!stepped, "the held climb does not take the step");
    expect((path.image(1).positions - kept[1]).norm() < 1.0e-12,
           "the held climb does not move");
    expect(path.image(1).evaluated, "the held climb stays evaluated");

    gpr::neb::NEBPath untouched(start, finish, 1);
    const Eigen::VectorXd before = untouched.image(0).positions;
    const bool failed = gpr::neb::detail::restoreRejectedClimbImage(
        untouched, 0, kept, energy, gradient);
    const bool failed_hold = gpr::neb::holdRejectedClimb(failed);
    expect(!failed, "an endpoint is not a climb restore");
    expect(!failed_hold, "a failed restore does not hold the climb");
    expect(gpr::neb::bbCorrectionAllowedAfterClimb(failed_hold),
           "a failed restore still allows the Barzilai-Borwein step");
    expect((untouched.image(0).positions - before).norm() < 1.0e-12,
           "a failed restore leaves the band");

    std::cout << "failures=" << g_fails << "\n";
    return g_fails == 0 ? 0 : 1;
}
