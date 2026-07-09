//
//  PotentialWrapperTest.cpp
//  gpr_dimer
//

#include <gtest/gtest.h>

#include <cmath>
#include <tuple>

#include "../../../gpr/potentials/PotentialWrapper.h"
#include "../EONPotential/Morse.h"

namespace gpr {
namespace tests {

namespace {

struct PairRgPot {
    std::pair<double, rgpot::types::AtomMatrix> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        rgpot::types::AtomMatrix forces(positions.rows(), 3);
        forces.setConstant(2.0);
        return {3.5, forces};
    }
};

struct TupleRgPot {
    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        rgpot::types::AtomMatrix forces(positions.rows(), 3);
        forces.setConstant(-4.0);
        return {7.25, forces, 0.125};
    }
};

struct QuadRgPot {
    std::tuple<double, rgpot::types::AtomMatrix, double, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        rgpot::types::AtomMatrix forces(positions.rows(), 3);
        forces.setConstant(1.5);
        return {2.5, forces, 0.03, 0.07};
    }
};

}  // namespace

TEST(PotentialWrapperTest, WrapMorsePotential)
{
    Morse morse;

    // Wrap Morse via lambda
    pot::PotentialWrapper wrapped(
        [&morse](long N, const double* R, const int* atomicNrs, double* F,
                 double* U, double* variance, const double* box) {
            morse.force(N, R, atomicNrs, F, U, variance, box);
        });

    // Set up a 2-atom system
    const long N = 2;
    double R[6] = {0., 0., 0.40150089545845091, 0., 0., 3.29849910454155237};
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

TEST(PotentialWrapperTest, RgpotPairReturnDefaultsVariance)
{
    PairRgPot pot;
    auto wrapped = pot::PotentialWrapper::from_rgpot(pot);

    const long N = 2;
    double R[6] = {1., 2., 3., 4., 5., 6.};
    int atomicNrs[2] = {1, 1};
    double F[6] = {};
    double U = 0.;
    double variance = -1.;
    double box[9] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};

    wrapped.force(N, R, atomicNrs, F, &U, &variance, box);

    EXPECT_DOUBLE_EQ(U, 3.5);
    EXPECT_DOUBLE_EQ(variance, 0.0);
    for (double value : F) {
        EXPECT_DOUBLE_EQ(value, 2.0);
    }
}

TEST(PotentialWrapperTest, RgpotTupleReturnPreservesVariance)
{
    TupleRgPot pot;
    auto wrapped = pot::PotentialWrapper::from_rgpot(pot);

    const long N = 2;
    double R[6] = {1., 2., 3., 4., 5., 6.};
    int atomicNrs[2] = {1, 1};
    double F[6] = {};
    double U = 0.;
    double variance = -1.;
    double box[9] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};

    wrapped.force(N, R, atomicNrs, F, &U, &variance, box);

    EXPECT_DOUBLE_EQ(U, 7.25);
    EXPECT_DOUBLE_EQ(variance, 0.125);
    for (double value : F) {
        EXPECT_DOUBLE_EQ(value, -4.0);
    }
}

TEST(PotentialWrapperTest, RgpotQuadReturnPreservesEnergyAndForceNoise)
{
    QuadRgPot pot;
    auto wrapped = pot::PotentialWrapper::from_rgpot(pot);

    const long N = 2;
    double R[6] = {1., 2., 3., 4., 5., 6.};
    int atomicNrs[2] = {1, 1};
    double F[6] = {};
    double U = 0.;
    double energy_noise_rms = -1.;
    double force_noise_rms = -1.;
    double legacy_variance = -1.;
    double box[9] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};

    wrapped.forceWithUncertainty(N, R, atomicNrs, F, &U, &energy_noise_rms,
                                 &force_noise_rms, box);

    EXPECT_DOUBLE_EQ(U, 2.5);
    EXPECT_DOUBLE_EQ(energy_noise_rms, 0.03);
    EXPECT_DOUBLE_EQ(force_noise_rms, 0.07);
    for (double value : F) {
        EXPECT_DOUBLE_EQ(value, 1.5);
    }

    wrapped.force(N, R, atomicNrs, F, &U, &legacy_variance, box);
    EXPECT_DOUBLE_EQ(legacy_variance, 0.03);
}

} /* namespace tests */
} /* namespace gpr */
