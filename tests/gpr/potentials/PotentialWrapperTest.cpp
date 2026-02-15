//
//  PotentialWrapperTest.cpp
//  gpr_dimer
//

#include <gtest/gtest.h>
#include <cmath>

#include "../../../gpr/potentials/PotentialWrapper.h"
#include "../EONPotential/Morse.h"

namespace gpr {
namespace tests {

TEST(PotentialWrapperTest, WrapMorsePotential)
{
    Morse morse;

    // Wrap Morse via lambda
    pot::PotentialWrapper wrapped([&morse](long N, const double* R,
                                           const int* atomicNrs, double* F,
                                           double* U, double* variance,
                                           const double* box) {
        morse.force(N, R, atomicNrs, F, U, variance, box);
    });

    // Set up a 2-atom system
    const long N = 2;
    double R[6] = {0., 0., 0.40150089545845091,
                   0., 0., 3.29849910454155237};
    int atomicNrs[2] = {0, 0};
    double F_direct[6] = {};
    double F_wrapped[6] = {};
    double U_direct = 0., U_wrapped = 0.;
    double box[9] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};

    // Call directly
    morse.force(N, R, atomicNrs, F_direct, &U_direct, nullptr, box);

    // Call via wrapper
    wrapped.force(N, R, atomicNrs, F_wrapped, &U_wrapped, nullptr, box);

    EXPECT_DOUBLE_EQ(U_direct, U_wrapped);
    for (int i = 0; i < 6; ++i) {
        EXPECT_DOUBLE_EQ(F_direct[i], F_wrapped[i])
            << "Force component " << i << " differs";
    }
}

TEST(PotentialWrapperTest, WrapLambdaPotential)
{
    // A trivial lambda potential: E = sum(R_i), F_i = -1
    pot::PotentialWrapper wrapped(
        [](long N, const double* R, const int* /*atomicNrs*/, double* F,
           double* U, double* /*variance*/, const double* /*box*/) {
            double energy = 0.;
            for (long i = 0; i < 3 * N; ++i) {
                energy += R[i];
                F[i] = -1.0;
            }
            *U = energy;
        });

    const long N = 2;
    double R[6] = {1., 2., 3., 4., 5., 6.};
    int atomicNrs[2] = {1, 1};
    double F[6] = {};
    double U = 0.;
    double box[9] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};

    wrapped.force(N, R, atomicNrs, F, &U, nullptr, box);

    EXPECT_DOUBLE_EQ(U, 21.0);  // 1+2+3+4+5+6
    for (int i = 0; i < 6; ++i) {
        EXPECT_DOUBLE_EQ(F[i], -1.0);
    }
}

TEST(PotentialWrapperTest, NullFunctionThrows)
{
    EXPECT_THROW(pot::PotentialWrapper(nullptr), std::invalid_argument);
}

} /* namespace tests */
} /* namespace gpr */
