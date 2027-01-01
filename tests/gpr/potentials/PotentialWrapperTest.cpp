//
//  PotentialWrapperTest.cpp
//  gpr_dimer
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <tuple>

#include "../../../gpr/potentials/ActiveGPPotential.h"
#include "../../../gpr/potentials/PotentialWrapper.h"
#include "../EONPotential/Morse.h"
#include "rgpot/Potential.hpp"

namespace gpr {
namespace tests {

namespace {

rgpot::types::AtomMatrix constantForces(const size_t rows, const double value)
{
    rgpot::types::AtomMatrix forces(rows, 3);
    std::fill(forces.data(), forces.data() + forces.size(), value);
    return forces;
}

struct PairRgPot {
    std::pair<double, rgpot::types::AtomMatrix> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        return {3.5, constantForces(positions.rows(), 2.0)};
    }
};

struct TupleRgPot {
    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        return {7.25, constantForces(positions.rows(), -4.0), 0.125};
    }
};

// Reports the variance of an SO(3) force-component RMS of 0.005 eV/A.
// One square root is 0.005; a second square root is about 0.0707.
struct ScatterVarianceRgPot {
    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        return {1.0, constantForces(positions.rows(), 0.25), 0.005 * 0.005};
    }
};

// Unmarked PotentialBase: the third element is a variance, per the rgpot
// contract. One square root is the RMS. A second root is not.
class VarianceChannelPot final : public rgpot::PotentialBase {
public:
    VarianceChannelPot() : rgpot::PotentialBase(rgpot::PotType::UNKNOWN) { }

    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) override
    {
        return {1.5, constantForces(positions.rows(), -1.0), 0.04};
    }
};

struct QuadRgPot {
    std::tuple<double, rgpot::types::AtomMatrix, double, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        return {2.5, constantForces(positions.rows(), 1.5), 0.03, 0.07};
    }
};

struct InvalidForceNoiseRgPot {
    explicit InvalidForceNoiseRgPot(const double force_noise)
        : force_noise(force_noise)
    {
    }

    std::tuple<double, rgpot::types::AtomMatrix, double, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        return {1.0, constantForces(positions.rows(), 0.0), 0.25, force_noise};
    }

    double force_noise;
};

struct LaterImageThrowCallable {
    std::pair<double, rgpot::types::AtomMatrix> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        if (positions.rows() > 0 && positions(0, 0) > 10.0)
            throw std::runtime_error("later image");
        return {4.0, constantForces(positions.rows(), 2.0)};
    }
};

// A callable with no forceBatch. `calls` counts entries so a rejected
// count can be shown not to evaluate.
struct CallCountRgPot {
    int* calls = nullptr;

    std::pair<double, rgpot::types::AtomMatrix> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        if (calls != nullptr) ++(*calls);
        return {3.5, constantForces(positions.rows(), 2.0)};
    }
};

struct InvalidVarianceRgPot {
    explicit InvalidVarianceRgPot(const double variance)
        : variance(variance) { }

    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        return {1.0, constantForces(positions.rows(), 0.0), variance};
    }

    double variance;
};

// System 0 reports a finite variance. A later system reports -1.
struct LaterInvalidBatchRgPot {
    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) const
    {
        return {1.0, constantForces(positions.rows(), 0.0), 0.25};
    }

    void forceBatch(rgpot::ForceBatch& batch)
    {
        for (std::size_t b = 0; b < batch.nSystems; ++b) {
            const auto& input = batch.in[b];
            batch.out[b].energy = 1.0;
            std::fill_n(batch.out[b].F, input.nAtoms * 3, 0.0);
            batch.out[b].variance = b == 0 ? 0.25 : -1.0;
        }
    }
};

template <typename Base>
struct NativeBatchRgPot : Base {
    using Base::Base;

    int batches = 0;
    void forceBatch(rgpot::ForceBatch& batch)
    {
        ++batches;
        for (std::size_t b = 0; b < batch.nSystems; ++b) {
            const auto& input = batch.in[b];
            rgpot::types::AtomMatrix positions(input.nAtoms, 3);
            std::copy_n(input.pos, positions.size(), positions.data());
            const auto result = Base::operator()(positions, {}, {});
            batch.out[b].energy = std::get<0>(result);
            std::copy_n(std::get<1>(result).data(), positions.size(),
                        batch.out[b].F);
            batch.out[b].variance = 99.0;
            if constexpr (std::tuple_size<decltype(result)>::value >= 3)
                batch.out[b].variance = std::get<2>(result);
        }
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
    for (double value: F) {
        EXPECT_DOUBLE_EQ(value, 2.0);
    }
}

TEST(PotentialWrapperTest, RgpotTupleReturnConvertsVarianceToRms)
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
    EXPECT_DOUBLE_EQ(variance, std::sqrt(0.125));
    for (double value: F) {
        EXPECT_DOUBLE_EQ(value, -4.0);
    }
}

TEST(PotentialWrapperTest, RgpotQuadReturnConvertsEnergyVarianceToRms)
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
    EXPECT_DOUBLE_EQ(energy_noise_rms, std::sqrt(0.03));
    EXPECT_DOUBLE_EQ(force_noise_rms, 0.07);
    for (double value: F) {
        EXPECT_DOUBLE_EQ(value, 1.5);
    }

    wrapped.force(N, R, atomicNrs, F, &U, &legacy_variance, box);
    EXPECT_DOUBLE_EQ(legacy_variance, std::sqrt(0.03));
}

TEST(PotentialWrapperTest, RgpotVarianceIsSquareRootedOnce)
{
    constexpr double kVariance = 0.005 * 0.005;
    ScatterVarianceRgPot pot;
    auto wrapped = pot::PotentialWrapper::from_rgpot(pot);

    const long N = 1;
    double R[3] = {1., 2., 3.};
    int atomicNrs[1] = {1};
    double F[3] = {};
    double U = 0.;
    double energy_noise = -1.;
    double box[9] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};

    wrapped.force(N, R, atomicNrs, F, &U, &energy_noise, box);

    EXPECT_DOUBLE_EQ(U, 1.0);
    EXPECT_DOUBLE_EQ(energy_noise, std::sqrt(kVariance));
    EXPECT_GT(std::abs(energy_noise - std::sqrt(0.005)), 0.05);
    for (double value: F) {
        EXPECT_DOUBLE_EQ(value, 0.25);
    }

    auto batched = std::make_shared<NativeBatchRgPot<ScatterVarianceRgPot>>();
    auto batch_wrapped = pot::PotentialWrapper::from_rgpot(batched);
    double batch_forces[3]{}, batch_energy[1]{}, batch_noise[1]{};
    batch_wrapped.forceBatchWithUncertainty(1, 1, R, atomicNrs, batch_forces,
                                            batch_energy, batch_noise, nullptr,
                                            box);
    EXPECT_DOUBLE_EQ(batch_noise[0], std::sqrt(kVariance));
    EXPECT_GT(std::abs(batch_noise[0] - std::sqrt(0.005)), 0.05);
}

TEST(PotentialWrapperTest, TinyNegativeEnergyVarianceClampsToZero)
{
    const double positions[3] = {};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    double forces[3]{}, energy = 0.0, energy_noise = -1.0;

    // The cutoff is kEnergyVarianceNegativeRtol. That value is still
    // cancellation. The next more-negative value is an error and must
    // leave the caller buffers untouched.
    EXPECT_DOUBLE_EQ(pot::kEnergyVarianceNegativeRtol, 1.0e-8);
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -3.0;
    std::fill_n(forces, 3, kForce);
    energy = kEnergy;
    energy_noise = kNoise;
    const double at_cutoff = -pot::kEnergyVarianceNegativeRtol;
    InvalidVarianceRgPot tiny(at_cutoff);
    auto wrapped = pot::PotentialWrapper::from_rgpot(tiny);
    wrapped.force(1, positions, types, forces, &energy, &energy_noise, box);
    EXPECT_DOUBLE_EQ(energy, 1.0);
    EXPECT_DOUBLE_EQ(energy_noise, 0.0);

    std::fill_n(forces, 3, kForce);
    energy = kEnergy;
    energy_noise = kNoise;
    const double below = std::nextafter(at_cutoff, -1.0);
    InvalidVarianceRgPot genuine(below);
    auto rejected = pot::PotentialWrapper::from_rgpot(genuine);
    EXPECT_THROW(rejected.force(1, positions, types, forces, &energy,
                                &energy_noise, box),
                 std::domain_error);
    EXPECT_DOUBLE_EQ(energy, kEnergy);
    EXPECT_DOUBLE_EQ(energy_noise, kNoise);
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, kForce);
}

TEST(PotentialWrapperTest, RgpotRejectsInvalidEnergyVariance)
{
    const double positions[3] = {};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -3.0;
    for (const double invalid: {-1.0, std::numeric_limits<double>::quiet_NaN(),
                                std::numeric_limits<double>::infinity()}) {
        double forces[3];
        double energy = kEnergy;
        double energy_noise = kNoise;
        std::fill_n(forces, 3, kForce);
        InvalidVarianceRgPot source(invalid);
        auto wrapper = pot::PotentialWrapper::from_rgpot(source);
        EXPECT_THROW(wrapper.force(1, positions, types, forces, &energy,
                                   &energy_noise, box),
                     std::domain_error);
        EXPECT_DOUBLE_EQ(energy, kEnergy);
        EXPECT_DOUBLE_EQ(energy_noise, kNoise);
        for (const double value: forces)
            EXPECT_DOUBLE_EQ(value, kForce);
    }
}

TEST(PotentialWrapperTest, RgpotRejectsInvalidForceNoiseRms)
{
    const double positions[3] = {};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -3.0;
    for (const double invalid:
         {-0.2, std::numeric_limits<double>::quiet_NaN()}) {
        double forces[3];
        double energy = kEnergy;
        double energy_noise = kNoise;
        double force_noise = kNoise;
        std::fill_n(forces, 3, kForce);
        InvalidForceNoiseRgPot source(invalid);
        auto wrapper = pot::PotentialWrapper::from_rgpot(source);
        EXPECT_THROW(
            wrapper.forceWithUncertainty(1, positions, types, forces, &energy,
                                         &energy_noise, &force_noise, box),
            std::domain_error);
        EXPECT_DOUBLE_EQ(energy, kEnergy);
        EXPECT_DOUBLE_EQ(energy_noise, kNoise);
        EXPECT_DOUBLE_EQ(force_noise, kNoise);
        for (const double value: forces)
            EXPECT_DOUBLE_EQ(value, kForce);
    }
}

TEST(PotentialWrapperTest, LaterCallableImageThrowLeavesBatchOutputsUntouched)
{
    auto source = std::make_shared<LaterImageThrowCallable>();
    auto wrapper = pot::PotentialWrapper::from_rgpot(source);
    ASSERT_TRUE(wrapper.hasForceBatch());
    ASSERT_FALSE(wrapper.hasForceBatchWithUncertainty());
    const double positions[6] = {0, 0, 0, 20, 0, 0};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    double forces[6];
    double energy[2];
    std::fill_n(forces, 6, kForce);
    std::fill_n(energy, 2, kEnergy);
    EXPECT_THROW(
        wrapper.forceBatch(1, 2, positions, types, forces, energy, box),
        std::runtime_error);
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, kForce);
    for (const double value: energy)
        EXPECT_DOUBLE_EQ(value, kEnergy);
}

TEST(PotentialWrapperTest, CallableBatchNullEnergyLeavesForcesPublished)
{
    auto wrapper =
        pot::PotentialWrapper::from_rgpot(std::make_shared<PairRgPot>());
    ASSERT_TRUE(wrapper.hasForceBatch());
    ASSERT_FALSE(wrapper.hasForceBatchWithUncertainty());
    const double positions[6] = {1, 2, 3, 4, 5, 6};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    double forces[6];
    std::fill_n(forces, 6, -17.0);
    EXPECT_NO_THROW(
        wrapper.forceBatch(1, 2, positions, types, forces, nullptr, box));
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, 2.0);
}

TEST(PotentialWrapperTest, CallableBatchNullForcesLeavesEnergiesPublished)
{
    auto wrapper =
        pot::PotentialWrapper::from_rgpot(std::make_shared<PairRgPot>());
    ASSERT_TRUE(wrapper.hasForceBatch());
    const double positions[6] = {1, 2, 3, 4, 5, 6};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    double energy[2];
    std::fill_n(energy, 2, 41.0);
    EXPECT_NO_THROW(
        wrapper.forceBatch(1, 2, positions, types, nullptr, energy, box));
    for (const double value: energy)
        EXPECT_DOUBLE_EQ(value, 3.5);
}

TEST(PotentialWrapperTest, CallableBatchRejectsNonPositiveAtomCount)
{
    int calls = 0;
    auto source = std::make_shared<CallCountRgPot>();
    source->calls = &calls;
    auto wrapper = pot::PotentialWrapper::from_rgpot(source);
    ASSERT_TRUE(wrapper.hasForceBatch());
    ASSERT_FALSE(wrapper.hasForceBatchWithUncertainty());
    const double positions[3] = {1, 0, 0};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    for (const long n: {0L, -1L}) {
        double forces[3];
        double energy = kEnergy;
        std::fill_n(forces, 3, kForce);
        const int before = calls;
        EXPECT_THROW(
            wrapper.forceBatch(n, 1, positions, types, forces, &energy, box),
            std::invalid_argument);
        EXPECT_EQ(calls, before);
        EXPECT_DOUBLE_EQ(energy, kEnergy);
        for (const double value: forces)
            EXPECT_DOUBLE_EQ(value, kForce);
    }
}

TEST(PotentialWrapperTest, CallableImageWalkRejectsNonPositiveAtomCount)
{
    int calls = 0;
    auto source = std::make_shared<CallCountRgPot>();
    source->calls = &calls;
    auto wrapper = pot::PotentialWrapper::from_rgpot(source);
    ASSERT_FALSE(wrapper.hasForceBatchWithUncertainty());
    const double positions[3] = {1, 0, 0};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -3.0;
    for (const long n: {0L, -1L}) {
        double forces[3];
        double energy = kEnergy;
        double energy_noise = kNoise;
        double force_noise = kNoise;
        std::fill_n(forces, 3, kForce);
        const int before = calls;
        EXPECT_THROW(wrapper.forceBatchWithUncertainty(
                         n, 1, positions, types, forces, &energy, &energy_noise,
                         &force_noise, box),
                     std::invalid_argument);
        EXPECT_EQ(calls, before);
        EXPECT_DOUBLE_EQ(energy, kEnergy);
        EXPECT_DOUBLE_EQ(energy_noise, kNoise);
        EXPECT_DOUBLE_EQ(force_noise, kNoise);
        for (const double value: forces)
            EXPECT_DOUBLE_EQ(value, kForce);
    }
}

TEST(PotentialWrapperTest, NativeBatchRejectsNonPositiveAtomCount)
{
    auto source = std::make_shared<LaterInvalidBatchRgPot>();
    auto wrapper = pot::PotentialWrapper::from_rgpot(source);
    ASSERT_TRUE(wrapper.hasForceBatchWithUncertainty());
    const double positions[3] = {};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -3.0;
    double forces[3];
    double energy = kEnergy;
    double energy_noise = kNoise;
    double force_noise = kNoise;
    std::fill_n(forces, 3, kForce);
    EXPECT_THROW(wrapper.forceBatchWithUncertainty(
                     0, 1, positions, types, forces, &energy, &energy_noise,
                     &force_noise, box),
                 std::invalid_argument);
    EXPECT_DOUBLE_EQ(energy, kEnergy);
    EXPECT_DOUBLE_EQ(energy_noise, kNoise);
    EXPECT_DOUBLE_EQ(force_noise, kNoise);
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, kForce);
}

TEST(PotentialWrapperTest, NativeBatchNullEnergyLeavesForcesPublished)
{
    auto source = std::make_shared<LaterInvalidBatchRgPot>();
    auto wrapper = pot::PotentialWrapper::from_rgpot(source);
    const double positions[3] = {1, 0, 0};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    double forces[3];
    std::fill_n(forces, 3, -17.0);
    double energy_noise = -3.0;
    double force_noise = -3.0;
    EXPECT_NO_THROW(wrapper.forceBatchWithUncertainty(
        1, 1, positions, types, forces, nullptr, &energy_noise, &force_noise,
        box));
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, 0.0);
    EXPECT_DOUBLE_EQ(energy_noise, 0.5);
    EXPECT_DOUBLE_EQ(force_noise, 0.0);
}

TEST(PotentialWrapperTest, NativeBatchRejectsInvalidEnergyVariance)
{
    const double positions[3] = {};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -3.0;
    for (const double invalid: {-1.0, std::numeric_limits<double>::quiet_NaN(),
                                std::numeric_limits<double>::infinity()}) {
        double forces[3];
        double energy[1] = {kEnergy};
        double energy_noise[1] = {kNoise};
        double force_noise[1] = {kNoise};
        std::fill_n(forces, 3, kForce);
        auto source =
            std::make_shared<NativeBatchRgPot<InvalidVarianceRgPot>>(invalid);
        auto wrapper = pot::PotentialWrapper::from_rgpot(source);
        EXPECT_THROW(wrapper.forceBatchWithUncertainty(
                         1, 1, positions, types, forces, energy, energy_noise,
                         force_noise, box),
                     std::domain_error);
        EXPECT_DOUBLE_EQ(energy[0], kEnergy);
        EXPECT_DOUBLE_EQ(energy_noise[0], kNoise);
        EXPECT_DOUBLE_EQ(force_noise[0], kNoise);
        for (const double value: forces)
            EXPECT_DOUBLE_EQ(value, kForce);
    }
}

TEST(PotentialWrapperTest,
     LaterSystemInvalidEnergyVarianceLeavesBatchOutputsUntouched)
{
    auto source = std::make_shared<LaterInvalidBatchRgPot>();
    auto wrapper = pot::PotentialWrapper::from_rgpot(source);
    ASSERT_TRUE(wrapper.hasForceBatchWithUncertainty());
    const double positions[6] = {0, 0, 0, 1, 0, 0};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -3.0;
    double forces[6];
    double energy[2];
    double energy_noise[2];
    double force_noise[2];
    std::fill_n(forces, 6, kForce);
    std::fill_n(energy, 2, kEnergy);
    std::fill_n(energy_noise, 2, kNoise);
    std::fill_n(force_noise, 2, kNoise);
    EXPECT_THROW(wrapper.forceBatchWithUncertainty(1, 2, positions, types,
                                                   forces, energy, energy_noise,
                                                   force_noise, box),
                 std::domain_error);
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, kForce);
    for (const double value: energy)
        EXPECT_DOUBLE_EQ(value, kEnergy);
    for (const double value: energy_noise)
        EXPECT_DOUBLE_EQ(value, kNoise);
    for (const double value: force_noise)
        EXPECT_DOUBLE_EQ(value, kNoise);
}

TEST(PotentialWrapperTest, SharedCallableBatchPreservesOptionalNoiseChannels)
{
    auto triple =
        pot::PotentialWrapper::from_rgpot(std::make_shared<TupleRgPot>());
    auto quad =
        pot::PotentialWrapper::from_rgpot(std::make_shared<QuadRgPot>());
    const double positions[6] = {1, 2, 3, 4, 5, 6};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    for (auto* wrapper: {&triple, &quad}) {
        double forces[6]{}, energy[2]{}, energy_noise[2]{}, force_noise[2]{};
        ASSERT_TRUE(wrapper->hasForceBatch());
        wrapper->forceBatchWithUncertainty(1, 2, positions, types, forces,
                                           energy, energy_noise, force_noise,
                                           box);
        for (int b = 0; b < 2; ++b) {
            double ref_force[3]{}, ref_energy = 0, ref_en = 0, ref_fn = 0;
            wrapper->forceWithUncertainty(1, positions + 3 * b, types,
                                          ref_force, &ref_energy, &ref_en,
                                          &ref_fn, box);
            EXPECT_EQ(energy[b], ref_energy);
            EXPECT_EQ(energy_noise[b], ref_en);
            EXPECT_EQ(force_noise[b], ref_fn);
            for (int j = 0; j < 3; ++j)
                EXPECT_EQ(forces[3 * b + j], ref_force[j]);
        }
    }
}

TEST(PotentialWrapperTest, NativeBatchNoiseMatchesTheCallableContract)
{
    const auto pair = std::make_shared<NativeBatchRgPot<PairRgPot>>();
    const auto triple = std::make_shared<NativeBatchRgPot<TupleRgPot>>();
    const auto quad = std::make_shared<NativeBatchRgPot<QuadRgPot>>();
    auto pair_wrapper = pot::PotentialWrapper::from_rgpot(pair);
    auto triple_wrapper = pot::PotentialWrapper::from_rgpot(triple);
    auto quad_wrapper = pot::PotentialWrapper::from_rgpot(quad);
    const double positions[6] = {1, 2, 3, 4, 5, 6};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    double forces[6]{}, energy[2]{}, en[2]{}, fn[2]{};
    pair_wrapper.forceBatchWithUncertainty(1, 2, positions, types, forces,
                                           energy, en, fn, box);
    EXPECT_EQ(pair->batches, 1);
    for (int b = 0; b < 2; ++b) {
        EXPECT_EQ(energy[b], 3.5);
        EXPECT_EQ(en[b], 0.0);
        EXPECT_EQ(fn[b], 0.0);
        for (int j = 0; j < 3; ++j)
            EXPECT_EQ(forces[3 * b + j], 2.0);
    }
    triple_wrapper.forceBatchWithUncertainty(1, 2, positions, types, forces,
                                             energy, en, fn, box);
    EXPECT_EQ(triple->batches, 1);
    for (int b = 0; b < 2; ++b) {
        EXPECT_EQ(energy[b], 7.25);
        EXPECT_EQ(en[b], std::sqrt(0.125));
        EXPECT_EQ(fn[b], 0.0);
        for (int j = 0; j < 3; ++j)
            EXPECT_EQ(forces[3 * b + j], -4.0);
    }
    quad_wrapper.forceBatchWithUncertainty(1, 2, positions, types, forces,
                                           energy, en, fn, box);
    EXPECT_EQ(quad->batches, 0);
    for (int b = 0; b < 2; ++b) {
        EXPECT_EQ(energy[b], 2.5);
        EXPECT_EQ(en[b], std::sqrt(0.03));
        EXPECT_EQ(fn[b], 0.07);
        for (int j = 0; j < 3; ++j)
            EXPECT_EQ(forces[3 * b + j], 1.5);
    }

    auto rms_batch_wrapper = pot::PotentialWrapper::from_force_with_uncertainty(
        [](long N, const double*, const int*, double* F, double* U,
           double* energy_noise_rms, double* force_noise_rms, const double*) {
            std::fill_n(F, 3 * N, 1.0);
            *U = 1.0;
            if (energy_noise_rms) *energy_noise_rms = 0.04;
            if (force_noise_rms) *force_noise_rms = 0.12;
        });
    rms_batch_wrapper.setForceBatchWithUncertainty(
        [](long N, std::size_t B, const double*, const int*, double* F,
           double* U, double* energy_noise_rms, double* force_noise_rms,
           const double*) {
            std::fill_n(F, 3 * N * B, 1.0);
            std::fill_n(U, B, 1.0);
            if (energy_noise_rms) std::fill_n(energy_noise_rms, B, 0.04);
            if (force_noise_rms) std::fill_n(force_noise_rms, B, 0.12);
        });
    rms_batch_wrapper.forceBatchWithUncertainty(1, 2, positions, types, forces,
                                                energy, en, fn, box);
    for (int b = 0; b < 2; ++b) {
        EXPECT_DOUBLE_EQ(en[b], 0.04);
        EXPECT_DOUBLE_EQ(fn[b], 0.12);
    }
}

TEST(PotentialWrapperTest, LegacyBatchMeansDoNotReplaceSingleCallUncertainty)
{
    auto wrapper =
        pot::PotentialWrapper::from_rgpot(std::make_shared<QuadRgPot>());
    int batches = 0;
    pot::PotentialWrapper::ForceBatchFn means =
        [&](long N, std::size_t B, const double*, const int*, double* F,
            double* U, const double*) {
            ++batches;
            std::fill_n(F, 3 * N * B, 1.5);
            std::fill_n(U, B, 2.5);
        };
    wrapper.setForceBatch(means);
    EXPECT_FALSE(wrapper.hasForceBatchWithUncertainty());
    const double positions[6] = {1, 2, 3, 4, 5, 6};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    double forces[6]{}, energy[2]{}, en[2]{}, fn[2]{};
    wrapper.forceBatch(1, 2, positions, types, forces, energy, box);
    EXPECT_EQ(batches, 1);
    wrapper.forceBatchWithUncertainty(1, 2, positions, types, forces, energy,
                                      en, fn, box);
    EXPECT_EQ(batches, 1);
    for (int b = 0; b < 2; ++b) {
        EXPECT_EQ(energy[b], 2.5);
        EXPECT_EQ(en[b], std::sqrt(0.03));
        EXPECT_EQ(fn[b], 0.07);
        for (int j = 0; j < 3; ++j)
            EXPECT_EQ(forces[3 * b + j], 1.5);
    }
    wrapper.setForceBatch(nullptr);
    EXPECT_FALSE(wrapper.hasForceBatch());
    EXPECT_THROW(
        wrapper.forceBatch(1, 2, positions, types, forces, energy, box),
        std::logic_error);
}

TEST(PotentialWrapperTest, ComposeGeometryAndEnergyUncertaintyKeepsChannels)
{
    int geometry_calls = 0;
    int uncertainty_calls = 0;
    auto geometry = pot::PotentialWrapper::from_force_with_uncertainty(
        [&geometry_calls](long N, const double*, const int*, double* F,
                          double* U, double* energy_noise, double* force_noise,
                          const double*) {
            ++geometry_calls;
            for (long i = 0; i < 3 * N; ++i)
                F[i] = 2.0;
            *U = 4.0;
            *energy_noise = 0.01;
            *force_noise = 0.08;
        });
    auto uncertainty = pot::PotentialWrapper::from_force_with_uncertainty(
        [&uncertainty_calls](long N, const double*, const int*, double* F,
                             double* U, double* energy_noise,
                             double* force_noise, const double*) {
            ++uncertainty_calls;
            for (long i = 0; i < 3 * N; ++i)
                F[i] = -7.0;
            *U = 9.0;
            *energy_noise = 0.2;
            *force_noise = 0.3;
        });
    auto composed = pot::PotentialWrapper::composeGeometryAndEnergyUncertainty(
        std::move(geometry), std::move(uncertainty));

    const long N = 1;
    double R[3] = {1.0, 2.0, 3.0};
    int atomic_numbers[1] = {1};
    double forces[3] = {};
    double energy = 0.0;
    double energy_noise = 0.0;
    double force_noise = 0.0;
    double box[9] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};

    composed.forceWithUncertainty(N, R, atomic_numbers, forces, &energy,
                                  &energy_noise, &force_noise, box);

    EXPECT_EQ(geometry_calls, 1);
    EXPECT_EQ(uncertainty_calls, 1);
    EXPECT_DOUBLE_EQ(energy, 4.0);
    EXPECT_DOUBLE_EQ(energy_noise, 0.2);
    EXPECT_DOUBLE_EQ(force_noise, 0.08);
    for (double value: forces)
        EXPECT_DOUBLE_EQ(value, 2.0);
}

TEST(PotentialWrapperTest, ComposedUncertaintyRejectLeavesEnergyNoiseUntouched)
{
    auto geometry = pot::PotentialWrapper::from_force_with_uncertainty(
        [](long N, const double*, const int*, double* F, double* U,
           double* energy_noise, double* force_noise, const double*) {
            for (long i = 0; i < 3 * N; ++i)
                F[i] = 2.0;
            *U = 4.0;
            if (energy_noise) *energy_noise = 0.01;
            if (force_noise) *force_noise = 0.08;
        });
    InvalidVarianceRgPot source(std::numeric_limits<double>::quiet_NaN());
    auto uncertainty = pot::PotentialWrapper::from_rgpot(source);
    auto composed = pot::PotentialWrapper::composeGeometryAndEnergyUncertainty(
        std::move(geometry), std::move(uncertainty));

    const double positions[3] = {1.0, 2.0, 3.0};
    const int types[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    constexpr double kNoise = -3.0;
    double forces[3];
    double energy = 41.0;
    double energy_noise = kNoise;
    double force_noise = kNoise;
    std::fill_n(forces, 3, -17.0);
    EXPECT_THROW(
        composed.forceWithUncertainty(1, positions, types, forces, &energy,
                                      &energy_noise, &force_noise, box),
        std::domain_error);
    EXPECT_DOUBLE_EQ(energy_noise, kNoise);
    EXPECT_DOUBLE_EQ(energy, 4.0);
    EXPECT_DOUBLE_EQ(force_noise, 0.08);
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, 2.0);
}

TEST(PotentialWrapperTest, RouteEnergyUncertaintyToForceChannel)
{
    auto source = pot::PotentialWrapper::from_force_with_uncertainty(
        [](long N, const double*, const int*, double* F, double* U,
           double* energy_noise, double* force_noise, const double*) {
            for (long i = 0; i < 3 * N; ++i)
                F[i] = 5.0;
            *U = 6.0;
            *energy_noise = 0.14;
            *force_noise = 0.02;
        });
    auto routed = pot::PotentialWrapper::routeEnergyUncertaintyToForceChannel(
        std::move(source));

    const long N = 1;
    double R[3] = {1.0, 2.0, 3.0};
    int atomic_numbers[1] = {1};
    double forces[3] = {};
    double energy = 0.0;
    double energy_noise = -1.0;
    double force_noise = -1.0;
    double box[9] = {10., 0., 0., 0., 10., 0., 0., 0., 10.};

    routed.forceWithUncertainty(N, R, atomic_numbers, forces, &energy,
                                &energy_noise, &force_noise, box);

    EXPECT_DOUBLE_EQ(energy, 6.0);
    EXPECT_DOUBLE_EQ(energy_noise, 0.0);
    EXPECT_DOUBLE_EQ(force_noise, 0.14);
    for (double value: forces)
        EXPECT_DOUBLE_EQ(value, 5.0);
}

// An unmarked surface keeps the variance contract: exactly one square
// root. The fourth root of 0.04 is a different number.
TEST(PotentialWrapperTest, UnmarkedSurfaceVarianceTakesOneRoot)
{
    const double positions[3] = {1.0, 2.0, 3.0};
    const int types[1] = {8};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    const double once = std::sqrt(0.04);
    const double twice = std::sqrt(once);
    ASSERT_GT(std::abs(once - twice), 1e-3);

    auto rms_of = [&](pot::PotentialWrapper& wrapper) {
        double forces[3] = {};
        double energy = 0.0;
        double energy_noise = -1.0;
        wrapper.force(1, positions, types, forces, &energy, &energy_noise, box);
        EXPECT_DOUBLE_EQ(energy, 1.5);
        EXPECT_DOUBLE_EQ(forces[0], -1.0);
        return energy_noise;
    };

    VarianceChannelPot variance;
    auto direct = pot::PotentialWrapper::from_rgpot(variance);
    EXPECT_DOUBLE_EQ(rms_of(direct), once);
    EXPECT_GT(std::abs(rms_of(direct) - twice), 1e-3);

    auto held = std::make_shared<VarianceChannelPot>();
    auto owning = pot::PotentialWrapper::from_rgpot(held);
    EXPECT_DOUBLE_EQ(rms_of(owning), once);

    auto erased = pot::PotentialWrapper::from_rgpot(
        std::static_pointer_cast<rgpot::PotentialBase>(held));
    EXPECT_DOUBLE_EQ(rms_of(erased), once);
    ASSERT_TRUE(erased.hasForceBatchWithUncertainty());
    double batch_forces[3] = {};
    double batch_energy = 0.0;
    double batch_rms = -1.0;
    double batch_force_noise = -1.0;
    erased.forceBatchWithUncertainty(1, 1, positions, types, batch_forces,
                                     &batch_energy, &batch_rms,
                                     &batch_force_noise, box);
    EXPECT_DOUBLE_EQ(batch_energy, 1.5);
    EXPECT_DOUBLE_EQ(batch_rms, once);
    EXPECT_GT(std::abs(batch_rms - twice), 1e-3);
    EXPECT_DOUBLE_EQ(batch_force_noise, 0.0);

    rgpot::PotentialBase& as_base = variance;
    auto via_base = pot::PotentialWrapper::from_rgpot(as_base);
    EXPECT_DOUBLE_EQ(rms_of(via_base), once);
    EXPECT_GT(std::abs(rms_of(via_base) - twice), 1e-3);
}

TEST(PotentialWrapperTest, AnalyticHvpForwardingAndComposition)
{
    auto base = pot::PotentialWrapper::from_force_with_uncertainty(
        [](long N, const double*, const int*, double* F, double* U,
           double* energy_noise, double* force_noise, const double*) {
            std::fill_n(F, 3 * N, 1.0);
            *U = 2.0;
            if (energy_noise) *energy_noise = 0.05;
            if (force_noise) *force_noise = 0.01;
        });
    EXPECT_FALSE(base.hasHvp());
    const double positions[3] = {1.0, 2.0, 3.0};
    const double direction[3] = {0.5, -1.0, 2.0};
    const int types[1] = {6};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    double hv[3] = {};
    EXPECT_THROW(base.hvp(1, positions, types, direction, hv, box),
                 std::logic_error);

    int hvp_calls = 0;
    base.setHvp([&hvp_calls](long N, const double*, const int*,
                             const double* dir, double* hv_out, const double*) {
        ++hvp_calls;
        for (long i = 0; i < 3 * N; ++i)
            hv_out[i] = 3.0 * dir[i];
    });
    ASSERT_TRUE(base.hasHvp());
    EXPECT_THROW(base.hvp(0, positions, types, direction, hv, box),
                 std::invalid_argument);
    EXPECT_THROW(base.hvp(1, nullptr, types, direction, hv, box),
                 std::invalid_argument);
    EXPECT_THROW(base.hvp(1, positions, types, nullptr, hv, box),
                 std::invalid_argument);
    EXPECT_THROW(base.hvp(1, positions, types, direction, nullptr, box),
                 std::invalid_argument);
    EXPECT_EQ(hvp_calls, 0);

    pot::resetOracleEvaluations();
    base.hvp(1, positions, types, direction, hv, box);
    EXPECT_EQ(hvp_calls, 1);
    EXPECT_EQ(pot::oracleEvaluations(), 1u);
    EXPECT_DOUBLE_EQ(hv[0], 1.5);
    EXPECT_DOUBLE_EQ(hv[1], -3.0);
    EXPECT_DOUBLE_EQ(hv[2], 6.0);

    auto routed = pot::PotentialWrapper::routeEnergyUncertaintyToForceChannel(
        base);
    ASSERT_TRUE(routed.hasHvp());
    std::fill_n(hv, 3, 0.0);
    routed.hvp(1, positions, types, direction, hv, box);
    EXPECT_EQ(hvp_calls, 2);
    EXPECT_DOUBLE_EQ(hv[0], 1.5);
    EXPECT_DOUBLE_EQ(hv[1], -3.0);
    EXPECT_DOUBLE_EQ(hv[2], 6.0);

    auto uncertainty = pot::PotentialWrapper::from_force_with_uncertainty(
        [](long N, const double*, const int*, double* F, double* U,
           double* energy_noise, double*, const double*) {
            std::fill_n(F, 3 * N, 0.0);
            *U = 0.0;
            if (energy_noise) *energy_noise = 0.2;
        });
    auto composed = pot::PotentialWrapper::composeGeometryAndEnergyUncertainty(
        base, std::move(uncertainty));
    ASSERT_TRUE(composed.hasHvp());
    std::fill_n(hv, 3, 0.0);
    composed.hvp(1, positions, types, direction, hv, box);
    EXPECT_EQ(hvp_calls, 3);
    EXPECT_DOUBLE_EQ(hv[2], 6.0);

    base.setHvp(nullptr);
    EXPECT_FALSE(base.hasHvp());
    EXPECT_THROW(base.hvp(1, positions, types, direction, hv, box),
                 std::logic_error);
}

} /* namespace tests */
} /* namespace gpr */
