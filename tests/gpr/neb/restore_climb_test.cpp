// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <iostream>
#include <vector>

#include "../../../gpr/neb/GPNEB.h"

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
    finish << 3.0, 0.0, 0.0;
    gpr::neb::NEBPath path(start, finish, 2);
    const Eigen::VectorXd image0 = path.image(0).positions;
    const Eigen::VectorXd image1 = path.image(1).positions;
    const double energy_before = path.image(1).energy;
    std::vector<Eigen::VectorXd> kept;
    kept.reserve(static_cast<std::size_t>(path.numImages()));
    for (int i = 0; i < path.numImages(); ++i)
        kept.push_back(path.image(i).positions);
    kept[0](0) = 0.4;
    kept[1](0) = 0.8;
    kept[2] = Eigen::VectorXd::Zero(1);
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(3);
    const bool restored = gpr::neb::detail::restoreRejectedClimbImage(
        path, 1, kept, 4.5, gradient);
    expect(!restored, "a short later image does not restore");
    expect((path.image(0).positions - image0).norm() < 1.0e-12,
           "the first image stays put");
    expect((path.image(1).positions - image1).norm() < 1.0e-12,
           "the climb image stays put");
    expect(path.image(1).energy == energy_before,
           "the climb energy stays put");
    expect(!path.image(1).evaluated, "the climb is not marked evaluated");

    std::cout << "failures=" << g_fails << "\n";
    return g_fails == 0 ? 0 : 1;
}
