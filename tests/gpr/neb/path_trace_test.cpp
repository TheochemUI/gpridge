// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <iostream>
#include <vector>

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
    {
        // The search calls projectViolatedAcquisition with the image
        // the proposal replaces. A neighbour is a different origin and
        // must not reproduce the same point.
        gpr::geometry::ElementPairContactFloor floor(2.0, {});
        const std::array<double, 9> cell = {30, 0, 0, 0, 30, 0, 0, 0, 30};
        Eigen::VectorXd image(6), neighbour(6), proposed(6);
        image << 0, 0, 0, 0, 0, 4;
        neighbour << 0, 0, 0, 5, 0, 0;
        proposed << 0, 0, 0, 0, 0, 0.4;
        const auto from_image = gpr::neb::projectViolatedAcquisition(
            floor, image, proposed, cell);
        const auto from_neighbour = gpr::neb::projectViolatedAcquisition(
            floor, neighbour, proposed, cell);
        expect(from_image.decision ==
                   gpr::neb::ContactAcquisition::EvaluateProjected,
               "a step from the image that crosses the floor is kept");
        expect(from_neighbour.decision ==
                   gpr::neb::ContactAcquisition::EvaluateProjected,
               "a step from a neighbour can also be projected");
        expect(from_image.geometry.size() == image.size() &&
                   (from_image.geometry - from_neighbour.geometry).norm() >
                       1.0e-6,
               "the image origin and a neighbour origin differ");
        const double image_gap = (from_image.geometry - image).norm();
        const double proposed_gap = (from_image.geometry - proposed).norm();
        expect(image_gap + 1.0e-8 < (proposed - image).norm() &&
                   proposed_gap > 1.0e-6,
               "the kept point lies on the segment from the image");
        std::cout << "contact_origin_gap=" << image_gap << "\n";
    }
    {
        // The large-force block calls restoreRejectedClimbImage. This
        // is that call, with the oxirane forces on the gradient of the
        // image the walk had just rejected.
        const Eigen::VectorXd reactant(6), product(6);
        Eigen::VectorXd kept_mid(6), rejected_mid(6);
        kept_mid << 0, 0, 0, 0, 0, 4.2;
        rejected_mid << 0, 0, 0, 0, 0, 2.1;
        Eigen::VectorXd start = kept_mid;
        start(5) = 5.0;
        Eigen::VectorXd finish = kept_mid;
        finish(5) = 3.4;
        gpr::neb::NEBPath path(start, finish, 1);
        path.image(1).positions = rejected_mid;
        Eigen::VectorXd rejected_gradient = Eigen::VectorXd::Zero(6);
        rejected_gradient(5) = 21.02;
        path.image(1).gradient = rejected_gradient;
        path.image(1).energy = 9.0;
        path.image(1).evaluated = true;
        std::vector<Eigen::VectorXd> kept = {start, kept_mid, finish};
        Eigen::VectorXd kept_gradient = Eigen::VectorXd::Zero(6);
        kept_gradient(5) = 3.68;
        const bool restored = gpr::neb::detail::restoreRejectedClimbImage(
            path, 1, kept, 4.0, kept_gradient);
        expect(restored, "the oxirane restore call returns");
        expect((path.image(1).positions - kept_mid).norm() < 1.0e-12,
               "the restored image is the kept climb");
        expect((path.image(1).positions - rejected_mid).norm() > 1.0,
               "the rejected geometry did not stay");
        expect((path.image(1).gradient - kept_gradient).norm() < 1.0e-12,
               "the kept gradient replaced the 21 eV/A force");
        expect(path.image(1).energy == 4.0, "the kept energy was written");
        std::cout << "restore_kept=1\n";
    }
    std::cout << "failures=" << g_fails << "\n";
    return g_fails == 0 ? 0 : 1;
}
