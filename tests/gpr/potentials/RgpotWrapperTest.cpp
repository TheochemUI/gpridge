//
//  RgpotWrapperTest.cpp
//  gpr_dimer
//
//  Tests wrapping rgpot LJPot via PotentialWrapper::from_rgpot().
//

#include <gtest/gtest.h>

#include <cmath>
#include <memory>

#include "../../../gpr/potentials/PotentialWrapper.h"
#include "rgpot/LennardJones/LJPot.hpp"

namespace gpr {
namespace tests {

TEST(RgpotWrapperTest, WrapLJPot)
{
    rgpot::LJPot lj;
    pot::PotentialWrapper wrapped = pot::PotentialWrapper::from_rgpot(lj);

    // 2-atom system: atoms along z-axis separated by ~1.12 (near LJ minimum)
    const long N = 2;
    double R[6] = {0., 0., 0., 0., 0., 1.12};
    int atomicNrs[2] = {1, 1};
    double F[6] = {};
    double U = 0.;
    double box[9] = {20., 0., 0., 0., 20., 0., 0., 0., 20.};

    wrapped.force(N, R, atomicNrs, F, &U, nullptr, box);

    // LJ potential should give a finite energy for r ~ 1.12
    EXPECT_TRUE(std::isfinite(U)) << "Energy should be finite";

    // Forces should be finite and non-zero
    bool any_nonzero = false;
    for (int i = 0; i < 6; ++i) {
        EXPECT_TRUE(std::isfinite(F[i]))
            << "Force component " << i << " should be finite";
        if (std::abs(F[i]) > 1e-15) any_nonzero = true;
    }
    EXPECT_TRUE(any_nonzero)
        << "At least one force component should be non-zero";

    // Newton's third law: F[atom0] = -F[atom1]
    EXPECT_NEAR(F[0], -F[3], 1e-12);
    EXPECT_NEAR(F[1], -F[4], 1e-12);
    EXPECT_NEAR(F[2], -F[5], 1e-12);
}

TEST(RgpotWrapperTest, LJPotConsistencyWithDirect)
{
    rgpot::LJPot lj;

    // Call rgpot directly
    rgpot::types::AtomMatrix positions(2, 3);
    positions(0, 0) = 0.;
    positions(0, 1) = 0.;
    positions(0, 2) = 0.;
    positions(1, 0) = 0.;
    positions(1, 1) = 0.;
    positions(1, 2) = 2.0;
    std::vector<int> atmtypes = {1, 1};
    std::array<std::array<double, 3>, 3> cell = {
        {{20., 0., 0.}, {0., 20., 0.}, {0., 0., 20.}}};

    auto [energy_direct, forces_direct, variance_direct] =
        lj(positions, atmtypes, cell);
    (void)variance_direct;

    // Call via wrapper
    pot::PotentialWrapper wrapped = pot::PotentialWrapper::from_rgpot(lj);
    const long N = 2;
    double R[6] = {0., 0., 0., 0., 0., 2.0};
    int atomicNrs[2] = {1, 1};
    double F[6] = {};
    double U = 0.;
    double box[9] = {20., 0., 0., 0., 20., 0., 0., 0., 20.};

    wrapped.force(N, R, atomicNrs, F, &U, nullptr, box);

    EXPECT_DOUBLE_EQ(U, energy_direct);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_DOUBLE_EQ(
                F[3 * i + j],
                forces_direct(static_cast<size_t>(i), static_cast<size_t>(j)))
                << "Force mismatch at atom " << i << " component " << j;
        }
    }
}

TEST(RgpotWrapperTest, OwnedRgpotWrapperKeepsPotentialAlive)
{
    pot::PotentialWrapper wrapped =
        pot::PotentialWrapper::from_rgpot(std::make_shared<rgpot::LJPot>());

    const long N = 2;
    double R[6] = {0., 0., 0., 0., 0., 1.5};
    int atomicNrs[2] = {1, 1};
    double F[6] = {};
    double U = 0.;
    double box[9] = {20., 0., 0., 0., 20., 0., 0., 0., 20.};

    wrapped.force(N, R, atomicNrs, F, &U, nullptr, box);

    EXPECT_TRUE(std::isfinite(U));
    for (double component: F) {
        EXPECT_TRUE(std::isfinite(component));
    }
}

} /* namespace tests */
} /* namespace gpr */
