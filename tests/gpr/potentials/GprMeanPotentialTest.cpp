// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../gpr/covariance_functions/KernelOperator.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/potentials/GprMeanPotential.h"
#include "../support/CuH2TwoPoint.h"
#include "gpr/neb/Session.h"

namespace {

gpr::Observation twoPoint()
{
    return gpr::tests::twoPointCuH2();
}

void fitCholesky(gpr::GaussianProcessRegression& model,
                 const gpr::Observation& train)
{
    gpr::tests::fitCuH2Cholesky(model, train);
}

template <typename Callable>
void expectInvalidArgumentFrom(const std::string& caller, Callable&& callable)
{
    try {
        callable();
        FAIL() << "expected std::invalid_argument from " << caller;
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(
            std::string(error.what()).find("GprMeanPotential::" + caller + ":"),
            std::string::npos)
            << error.what();
    }
}

// The preparation exists, so the kernel is exact, and every action returns
// false. That is a refusal, not a request for the gradient stencil.
class RefusingMapHessian final : public gpr::Sexpat {
public:
    using gpr::Sexpat::Sexpat;

    [[nodiscard]] gpr::KernelOperator::MeanHessianPreparation
    prepareMeanHessian(const Eigen::MatrixXd&,
                       const Eigen::VectorXd&) const override
    {
        return
            [](const Eigen::VectorXd&) -> gpr::KernelOperator::HessianAction {
                return [](const Eigen::VectorXd&, Eigen::VectorXd&) {
                    return false;
                };
            };
    }
};

}  // namespace

TEST(GprMeanPotentialTest, ForceReproducesTrainingEnergies)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);
    const long N = 2;
    std::vector<double> R(6), F(6), U(1);
    const std::array<int, 2> atomic_numbers{1, 1};
    const std::array<double, 9> box{};
    for (int row = 0; row < 2; ++row) {
        for (int i = 0; i < 6; ++i)
            R[static_cast<std::size_t>(i)] = train.R(row, i);
        surface.force(N, R.data(), atomic_numbers.data(), F.data(), U.data(),
                      nullptr, box.data());
        EXPECT_NEAR(U[0], train.E(0, row), 1e-6) << "training row " << row;
    }
}

TEST(GprMeanPotentialTest, ForceMatchesDispatchedPotential)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    ASSERT_GE(model.factorEpoch(), 1u);

    gpr::Observation probe;
    probe.R = train.R.row(0);
    model.calculatePotentialDispatched(probe);

    pot::GprMeanPotential surface(model);
    EXPECT_GE(surface.surfaceEpoch(), 1u);

    const long N = 2;
    std::vector<double> R(6), F(6), U(1), var(1);
    const std::array<int, 2> atomic_numbers{1, 1};
    const std::array<double, 9> box{};
    for (int i = 0; i < 6; ++i)
        R[i] = train.R(0, i);
    surface.force(N, R.data(), atomic_numbers.data(), F.data(), U.data(),
                  var.data(), box.data());
    ASSERT_EQ(probe.E.cols(), 1);
    EXPECT_NEAR(U[0], probe.E(0, 0), 1e-9);
    ASSERT_EQ(probe.G.cols(), 6);
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(F[i], -probe.G(0, i), 1e-9);

    Eigen::RowVectorXd gate;
    ASSERT_TRUE(model.tryGateEnergyVariance(probe, gate));
    EXPECT_NEAR(var[0], gate(0), 1e-9);
}

TEST(GprMeanPotentialTest, ImplementsRgpotPotentialBase)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);
    rgpot::PotentialBase& rgpot_surface = surface;

    rgpot::types::AtomMatrix positions(2, 3);
    for (int i = 0; i < 6; ++i)
        positions.data()[i] = train.R(0, i);
    const std::vector<int> atomic_numbers{1, 1};
    const std::array<std::array<double, 3>, 3> box{};
    const std::array<double, 9> box_flat{};
    const auto [energy, forces, variance] =
        rgpot_surface(positions, atomic_numbers, box);

    std::vector<double> direct_forces(6);
    double direct_energy = 0.0;
    double direct_variance = 0.0;
    surface.force(2, train.R.row(0).data(), atomic_numbers.data(),
                  direct_forces.data(), &direct_energy, &direct_variance,
                  box_flat.data());
    EXPECT_DOUBLE_EQ(energy, direct_energy);
    EXPECT_DOUBLE_EQ(variance, direct_variance);
    for (int i = 0; i < 6; ++i)
        EXPECT_DOUBLE_EQ(forces.data()[i], direct_forces[i]);
}

TEST(GprMeanPotentialTest, ExposesRgpotAnalyticHessianAction)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);
    const std::vector<int> atomic_numbers{1, 1};
    const std::array<double, 9> box{};
    const std::array<double, 6> direction{1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
    std::array<double, 6> action{};
    const Eigen::RowVectorXd positions = train.R.row(0);
    const rgpot::ForceInput input{.nAtoms = 2,
                                  .pos = positions.data(),
                                  .atmnrs = atomic_numbers.data(),
                                  .box = box.data()};

    surface.hessianVectorImpl(input, direction.data(), action.data());
    const auto apply = model.prepareMeanHessian(positions);
    ASSERT_TRUE(apply);
    Eigen::VectorXd expected;
    ASSERT_TRUE(apply(Eigen::Map<const Eigen::VectorXd>(direction.data(), 6),
                      expected));
    ASSERT_EQ(expected.size(), 6);
    for (int i = 0; i < 6; ++i)
        EXPECT_DOUBLE_EQ(action[static_cast<std::size_t>(i)], expected(i));
}

TEST(GprMeanPotentialTest,
     MapHessianVectorRefusesExactKernelInsteadOfStenciling)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    model.setMapMeanKernelForTesting(std::make_shared<RefusingMapHessian>(
        model.getSexpAtCovarianceFunction()));
    model.setMapMeanKernelOverridesHssvdForTesting(true);
    const Eigen::RowVectorXd positions = train.R.row(0);
    Eigen::VectorXd direction(6);
    direction << 1.0, -2.0, 3.0, -4.0, 5.0, -6.0;

    const auto prepared = model.prepareMeanHessian(positions);
    ASSERT_TRUE(prepared);
    Eigen::VectorXd refused;
    EXPECT_FALSE(prepared(direction, refused));
    EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(
        positions, direction, refused));

    gpr::Observation plus, minus;
    const double step = 1e-5;
    plus.R = positions + step * direction.transpose();
    minus.R = positions - step * direction.transpose();
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    const Eigen::VectorXd stencil =
        (plus.G - minus.G).transpose() / (2.0 * step);
    ASSERT_TRUE(stencil.allFinite());
    ASSERT_GT(stencil.norm(), 0.0);

    pot::GprMeanPotential surface(model);
    // cuH2Config stores the two moving atoms as hydrogen. The surface
    // rejects any other species before the Hessian action runs.
    const std::vector<int> atomic_numbers{1, 1};
    const std::array<double, 9> box{};
    std::array<double, 6> action{};
    const rgpot::ForceInput input{.nAtoms = 2,
                                  .pos = positions.data(),
                                  .atmnrs = atomic_numbers.data(),
                                  .box = box.data()};
    bool refused_by_surface = false;
    try {
        surface.hessianVectorImpl(input, direction.data(), action.data());
    } catch (const std::runtime_error& error) {
        refused_by_surface = true;
        EXPECT_NE(std::string(error.what()).find("unavailable"),
                  std::string::npos);
    }
    if (!refused_by_surface) {
        const Eigen::Map<const Eigen::VectorXd> got(action.data(), 6);
        EXPECT_DOUBLE_EQ((got - stencil).norm(), 0.0);
        ADD_FAILURE() << "MAP HVP returned the dispatched finite-difference "
                         "stencil after an exact refusal; ||Hv - stencil|| = "
                      << (got - stencil).norm();
    }
    EXPECT_TRUE(refused_by_surface);
}

TEST(GprMeanPotentialTest, ForceBatchMatchesTwoSequentialForces)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);

    pot::GprMeanPotential surface(model);
    const long N = 2;
    std::vector<double> R(12), F(12), U(2);
    for (int i = 0; i < 6; ++i) {
        R[i] = train.R(0, i);
        R[6 + i] = train.R(1, i);
    }
    const std::array<int, 2> atomic_numbers{1, 1};
    const std::array<double, 9> box{};
    surface.forceBatch(N, 2, R.data(), atomic_numbers.data(), F.data(),
                       U.data(), box.data());

    std::vector<double> F0(6), F1(6), U0(1), U1(1);
    surface.force(N, R.data(), atomic_numbers.data(), F0.data(), U0.data(),
                  nullptr, box.data());
    surface.force(N, R.data() + 6, atomic_numbers.data(), F1.data(), U1.data(),
                  nullptr, box.data());
    EXPECT_NEAR(U[0], U0[0], 1e-9);
    EXPECT_NEAR(U[1], U1[0], 1e-9);
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(F[i], F0[i], 1e-9);
        EXPECT_NEAR(F[6 + i], F1[i], 1e-9);
    }
}

TEST(GprMeanPotentialTest, WrapperExposesBatchSurface)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);
    pot::PotentialWrapper wrapper = surface.asWrapper();
    EXPECT_TRUE(wrapper.hasForceBatch());

    std::array<double, 6> midpoint{};
    for (int i = 0; i < 6; ++i)
        midpoint[static_cast<std::size_t>(i)] =
            0.5 * (train.R(0, i) + train.R(1, i)) + 0.1;
    const std::array<int, 2> species{1, 1};
    const std::array<double, 9> box{};
    std::array<double, 6> direct_forces{};
    double direct_energy = 0.0;
    double direct_variance = 0.0;
    surface.force(2, midpoint.data(), species.data(), direct_forces.data(),
                  &direct_energy, &direct_variance, box.data());
    ASSERT_GT(direct_variance, 0.0);

    std::array<double, 6> wrapped_forces{};
    double wrapped_energy = 0.0;
    double energy_rms = -1.0;
    double force_rms = -1.0;
    wrapper.forceWithUncertainty(2, midpoint.data(), species.data(),
                                 wrapped_forces.data(), &wrapped_energy,
                                 &energy_rms, &force_rms, box.data());
    EXPECT_DOUBLE_EQ(wrapped_energy, direct_energy);
    EXPECT_DOUBLE_EQ(energy_rms, std::sqrt(direct_variance));
    EXPECT_DOUBLE_EQ(force_rms, 0.0);

    std::array<double, 12> batch_pos{};
    std::copy(midpoint.begin(), midpoint.end(), batch_pos.begin());
    std::copy(midpoint.begin(), midpoint.end(), batch_pos.begin() + 6);
    std::array<double, 12> batch_forces{};
    std::array<double, 2> batch_energy{};
    std::array<double, 2> batch_energy_rms{-1.0, -1.0};
    std::array<double, 2> batch_force_rms{-1.0, -1.0};
    wrapper.forceBatchWithUncertainty(2, 2, batch_pos.data(), species.data(),
                                      batch_forces.data(), batch_energy.data(),
                                      batch_energy_rms.data(),
                                      batch_force_rms.data(), box.data());
    for (std::size_t b = 0; b < 2; ++b) {
        EXPECT_DOUBLE_EQ(batch_energy[b], direct_energy);
        EXPECT_DOUBLE_EQ(batch_energy_rms[b], std::sqrt(direct_variance));
        EXPECT_DOUBLE_EQ(batch_force_rms[b], 0.0);
    }
}

TEST(GprMeanPotentialTest, InvalidEnergyVarianceLeavesWrapperOutputsUntouched)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    model.setHssvdVarianceCalibrationFactorForTesting(
        std::numeric_limits<double>::quiet_NaN());
    pot::GprMeanPotential surface(model);
    auto wrapper = surface.asWrapper();

    std::array<double, 6> positions{};
    for (int i = 0; i < 6; ++i)
        positions[static_cast<std::size_t>(i)] = train.R(0, i);
    const std::array<int, 2> species{1, 1};
    const std::array<double, 9> box{};
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -9.0;
    std::array<double, 6> forces;
    forces.fill(kForce);
    double energy = kEnergy;
    double energy_noise = kNoise;
    double force_noise = kNoise;
    EXPECT_THROW(wrapper.forceWithUncertainty(
                     2, positions.data(), species.data(), forces.data(),
                     &energy, &energy_noise, &force_noise, box.data()),
                 std::domain_error);
    EXPECT_DOUBLE_EQ(energy, kEnergy);
    EXPECT_DOUBLE_EQ(energy_noise, kNoise);
    EXPECT_DOUBLE_EQ(force_noise, kNoise);
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, kForce);
}

TEST(GprMeanPotentialTest, LaterImageInvalidVarianceLeavesBatchOutputsUntouched)
{
    // asWrapper() installs a means batch and no uncertainty batch, so a
    // batch with noise evaluates one image at a time. A non-finite
    // variance on a later image must leave every earlier image unwritten.
    bool means_batch_called = false;
    auto wrapper = pot::PotentialWrapper(
        [](long N, const double* R, const int*, double* F, double* U,
           double* energy_noise, const double*) {
            if (R[0] > 1.0e5)
                (void)pot::energyVarianceToRms(
                    std::numeric_limits<double>::quiet_NaN());
            for (long i = 0; i < 3 * N; ++i)
                F[i] = 1.25;
            *U = 3.5;
            if (energy_noise != nullptr) *energy_noise = 0.5;
        });
    wrapper.setForceBatch(
        [&means_batch_called](long, std::size_t, const double*, const int*,
                              double*, double*,
                              const double*) { means_batch_called = true; });
    ASSERT_TRUE(wrapper.hasForceBatch());
    ASSERT_FALSE(wrapper.hasForceBatchWithUncertainty());

    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -9.0;
    const std::array<double, 12> positions{0.0,   0.0, 0.0, 1.0, 0.0, 0.0,
                                           2.0e5, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::array<int, 2> species{1, 1};
    const std::array<double, 9> box{};
    std::array<double, 12> forces;
    std::array<double, 2> energy;
    std::array<double, 2> energy_noise;
    std::array<double, 2> force_noise;
    forces.fill(kForce);
    energy.fill(kEnergy);
    energy_noise.fill(kNoise);
    force_noise.fill(kNoise);
    EXPECT_THROW(
        wrapper.forceBatchWithUncertainty(
            2, 2, positions.data(), species.data(), forces.data(),
            energy.data(), energy_noise.data(), force_noise.data(), box.data()),
        std::domain_error);
    EXPECT_FALSE(means_batch_called);
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, kForce);
    for (const double value: energy)
        EXPECT_DOUBLE_EQ(value, kEnergy);
    for (const double value: energy_noise)
        EXPECT_DOUBLE_EQ(value, kNoise);
    for (const double value: force_noise)
        EXPECT_DOUBLE_EQ(value, kNoise);
}

TEST(GprMeanPotentialTest, RejectsWrongSpeciesAndCell)
{
    const gpr::Observation train = twoPoint();
    gpr::InputParameters params;
    gpr::AtomsConfiguration cfg = gpr::tests::cuH2Config(train);
    const std::array<double, 9> box{12.0, 0.0, 0.0, 0.0, 12.0,
                                    0.0,  0.0, 0.0, 12.0};
    std::copy(box.begin(), box.end(), cfg.cell);

    gpr::GaussianProcessRegression model;
    model.initialize(params, cfg);
    model.setHssvdBackend(false);
    model.setDisableOutputNormalization(true);
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    model.setParameters(setup);
    gpr::tests::configureCuH2Kernel(model, model.getAtomsConfig());
    model.updateModelWithFullData(train);

    pot::GprMeanPotential surface(model);
    std::vector<double> forces(6);
    double energy = 0.0;
    const std::array<int, 2> wrong_species{1, 29};

    expectInvalidArgumentFrom("force", [&] {
        surface.force(2, train.R.row(0).data(), wrong_species.data(),
                      forces.data(), &energy, nullptr, box.data());
    });

    const std::array<int, 2> species{1, 1};
    auto wrong_box = box;
    wrong_box[0] += 2.0e-11;
    EXPECT_THROW(
        surface.force(2, train.R.row(0).data(), species.data(), forces.data(),
                      &energy, nullptr, wrong_box.data()),
        std::invalid_argument);

    std::array<double, 12> batch_positions{};
    std::copy_n(train.R.row(0).data(), 6, batch_positions.data());
    std::copy_n(train.R.row(1).data(), 6, batch_positions.data() + 6);
    std::array<double, 12> batch_forces{};
    std::array<double, 2> batch_energies{};
    expectInvalidArgumentFrom("forceBatch", [&] {
        surface.forceBatch(2, 2, batch_positions.data(), wrong_species.data(),
                           batch_forces.data(), batch_energies.data(),
                           box.data());
    });

    const std::array<double, 6> direction{1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
    std::array<double, 6> action{};
    const Eigen::RowVectorXd positions = train.R.row(0);
    expectInvalidArgumentFrom("hessianVectorImpl", [&] {
        surface.hessianVectorImpl(rgpot::ForceInput{.nAtoms = 2,
                                                    .pos = positions.data(),
                                                    .atmnrs = nullptr,
                                                    .box = box.data()},
                                  direction.data(), action.data());
    });
    EXPECT_THROW(surface.hessianVectorImpl(
                     rgpot::ForceInput{.nAtoms = 2,
                                       .pos = positions.data(),
                                       .atmnrs = wrong_species.data(),
                                       .box = box.data()},
                     direction.data(), action.data()),
                 std::invalid_argument);
    EXPECT_THROW(
        surface.hessianVectorImpl(rgpot::ForceInput{.nAtoms = 2,
                                                    .pos = positions.data(),
                                                    .atmnrs = species.data(),
                                                    .box = wrong_box.data()},
                                  direction.data(), action.data()),
        std::invalid_argument);
}

TEST(GprMeanPotentialTest, AcceptsNonperiodicAndMixedPeriodicSlabBoxes)
{
    const gpr::Observation train = twoPoint();
    const std::array<int, 2> species{1, 1};
    const std::array<double, 9> slab_box{12.0, 0.0, 0.0, 0.0, 12.0,
                                         0.0,  0.0, 0.0, 20.0};

    {
        gpr::InputParameters params;
        params.gp_nonperiodic.value = 1;
        gpr::AtomsConfiguration cfg = gpr::tests::cuH2Config(train);
        std::copy(slab_box.begin(), slab_box.end(), cfg.cell);

        gpr::GaussianProcessRegression model;
        model.initialize(params, cfg);
        model.setHssvdBackend(false);
        model.setDisableOutputNormalization(true);
        gpr::GPRSetup setup;
        setup.jitter_sigma2 = 0.0;
        model.setParameters(setup);
        gpr::tests::configureCuH2Kernel(model, model.getAtomsConfig());
        model.updateModelWithFullData(train);

        pot::GprMeanPotential surface(model);
        std::vector<double> forces(6);
        double energy = 0.0;
        surface.force(2, train.R.row(0).data(), species.data(), forces.data(),
                      &energy, nullptr, slab_box.data());
        EXPECT_NEAR(energy, train.E(0, 0), 1e-6);
    }

    {
        gpr::InputParameters params;
        params.cell_periodic.value[0] = 1;
        params.cell_periodic.value[1] = 1;
        params.cell_periodic.value[2] = 0;
        gpr::AtomsConfiguration cfg = gpr::tests::cuH2Config(train);
        std::copy(slab_box.begin(), slab_box.end(), cfg.cell);

        gpr::GaussianProcessRegression model;
        model.initialize(params, cfg);
        model.setHssvdBackend(false);
        model.setDisableOutputNormalization(true);
        gpr::GPRSetup setup;
        setup.jitter_sigma2 = 0.0;
        model.setParameters(setup);
        gpr::tests::configureCuH2Kernel(model, model.getAtomsConfig());
        model.updateModelWithFullData(train);

        pot::GprMeanPotential surface(model);
        std::vector<double> forces(6);
        double energy = 0.0;
        std::array<double, 9> query_box{
            12.0 + 5.0e-12, 0.0, 0.0, 0.0, 12.0 - 5.0e-12, 0.0, 0.0, 0.0, 35.0};
        surface.force(2, train.R.row(0).data(), species.data(), forces.data(),
                      &energy, nullptr, query_box.data());
        EXPECT_NEAR(energy, train.E(0, 0), 1e-6);

        auto wrong_periodic_box = slab_box;
        // 1e-10 of the 12 Å periodic length. The previous 2e-11 probe sat on
        // the tolerance boundary and was accepted or rejected by rounding.
        wrong_periodic_box[0] += 1.2e-9;
        EXPECT_THROW(surface.force(2, train.R.row(0).data(), species.data(),
                                   forces.data(), &energy, nullptr,
                                   wrong_periodic_box.data()),
                     std::invalid_argument);
    }
}

TEST(GprMeanPotentialTest, LongVacuumDoesNotLoosenPeriodicTolerance)
{
    const gpr::Observation train = twoPoint();
    const std::array<int, 2> species{1, 1};
    // 3 Å periodic, 30 Å vacuum. The periodic tolerance is 3e-12: 1e-12 is
    // inside it and 1e-11 is outside it. The vacuum length is not part of
    // the scale and is not compared.
    const std::array<double, 9> slab_box{3.0, 0.0, 0.0, 0.0, 3.0,
                                         0.0, 0.0, 0.0, 30.0};

    gpr::InputParameters params;
    params.cell_periodic.value[0] = 1;
    params.cell_periodic.value[1] = 1;
    params.cell_periodic.value[2] = 0;
    gpr::AtomsConfiguration cfg = gpr::tests::cuH2Config(train);
    std::copy(slab_box.begin(), slab_box.end(), cfg.cell);

    gpr::GaussianProcessRegression model;
    model.initialize(params, cfg);
    model.setHssvdBackend(false);
    model.setDisableOutputNormalization(true);
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    model.setParameters(setup);
    gpr::tests::configureCuH2Kernel(model, model.getAtomsConfig());
    model.updateModelWithFullData(train);

    gpr::Observation probe;
    probe.R = train.R.row(0);
    model.calculatePotentialDispatched(probe);

    pot::GprMeanPotential surface(model);
    std::vector<double> forces(6);
    double energy = 0.0;
    std::array<double, 9> query_box{3.0 + 1.0e-12, 0.0, 0.0, 0.0, 3.0 - 1.0e-12,
                                    0.0,           0.0, 0.0, 90.0};
    surface.force(2, train.R.row(0).data(), species.data(), forces.data(),
                  &energy, nullptr, query_box.data());
    EXPECT_NEAR(energy, probe.E(0, 0), 1e-9);

    auto wrong_periodic_box = slab_box;
    wrong_periodic_box[0] += 1.0e-11;
    EXPECT_THROW(
        surface.force(2, train.R.row(0).data(), species.data(), forces.data(),
                      &energy, nullptr, wrong_periodic_box.data()),
        std::invalid_argument);
}

TEST(GprMeanPotentialTest, FrozenSlabQueryUsesMovingHydrogen)
{
    const gpr::Observation train = twoPoint();
    gpr::GaussianProcessRegression model;
    fitCholesky(model, train);

    gpr::AtomsConfiguration full = model.getAtomsConfig();
    gpr::tests::setCuH2FullSlabSpecies(full);
    model.updateConfiguration(full);

    pot::GprMeanPotential surface(model);
    const std::array<int, 2> moving_hydrogen{1, 1};
    std::vector<double> forces(6);
    double energy = 0.0;
    const std::array<double, 9> box{};
    surface.force(2, train.R.row(0).data(), moving_hydrogen.data(),
                  forces.data(), &energy, nullptr, box.data());
    EXPECT_NEAR(energy, train.E(0, 0), 1e-6);

    const std::array<int, 2> copper_prefix{29, 29};
    EXPECT_THROW(surface.force(2, train.R.row(0).data(), copper_prefix.data(),
                               forces.data(), &energy, nullptr, box.data()),
                 std::invalid_argument);
}

TEST(GprMeanPotentialTest, ResetModelRejectsNullAndMonotonicallyAdvancesEpoch)
{
    const gpr::Observation train = twoPoint();
    auto first = std::make_shared<gpr::GaussianProcessRegression>();
    auto second = std::make_shared<gpr::GaussianProcessRegression>();
    fitCholesky(*first, train);
    fitCholesky(*second, train);
    pot::GprMeanPotential surface(first);

    std::vector<std::uint64_t> epochs{surface.surfaceEpoch()};
    for (int refit = 0; refit < 3; ++refit) {
        first->updateModelWithFullData(train);
        epochs.push_back(surface.surfaceEpoch());
        EXPECT_GT(epochs.back(), epochs[epochs.size() - 2]);
    }
    ASSERT_GT(first->factorEpoch(), second->factorEpoch() + 1);

    EXPECT_THROW(surface.resetModel(nullptr), std::invalid_argument);
    EXPECT_EQ(surface.surfaceEpoch(), epochs.back());

    surface.resetModel(second);
    epochs.push_back(surface.surfaceEpoch());
    EXPECT_GT(epochs.back(), epochs[epochs.size() - 2]);
    EXPECT_EQ(surface.paramsKey(), surface.surfaceEpoch());

    second->updateModelWithFullData(train);
    epochs.push_back(surface.surfaceEpoch());
    EXPECT_GT(epochs.back(), epochs[epochs.size() - 2]);
}

TEST(GprMeanPotentialTest, SessionEpochFollowsFactorEpoch)
{
    gpr::neb::ActiveLearningSession session;
    EXPECT_EQ(session.surfaceEpoch(), 0u);
    session.setRefitTrainingRevisions(2);
    EXPECT_EQ(session.refitTrainingRevisions(), 2u);
}

// An appended row leaves the fitted factor where it was. Energy and
// gradient acquire the global model and condition on every retained row.
// The Hessian action has to do the same: the factor still sitting on
// session.gp is the posterior of the rows that were fit, not of the row
// that arrived afterwards.
TEST(GprMeanPotentialTest, ParkedGlobalModelHessianUsesTheAcquiredPosterior)
{
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [](gpr::InputParameters& params,
                          gpr::AtomsConfiguration& atoms) {
        params.gp_sigma2.value = 1e-5;
        params.jitter_sigma2.value = 1e-4;
        params.sigma2.value = 1e-7;
        params.magnSigma2.value = 0.0;
        params.constSigma2.value = 0.0;
        params.prior_mu.value = 0;
        params.prior_nu.value = 20;
        params.prior_s2.value = 1;
        params.optimization_alg.value = "SCG_opt";
        params.max_iter.value = 1;
        params.tolerance_func.value = 1e-3;
        params.tolerance_sol.value = 1e-3;
        params.lambda_limit.value = 1e16;
        params.lambda.value = 100.0;
        params.check_derivative.value = "false";
        params.report_level.value = 0;
        const gpr::Index_t n_atoms = 2;
        atoms.positions.resize(1, 3 * n_atoms);
        atoms.positions << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0;
        atoms.is_frozen.resize(1, n_atoms);
        atoms.is_frozen.setConstant(MOVING_ATOM);
        atoms.id.resize(1, n_atoms);
        atoms.id << 0, 1;
        atoms.atomicNrs.resize(1, n_atoms);
        atoms.atomicNrs.setConstant(1);
        atoms.type.resize(1, n_atoms);
        atoms.type.setZero();
        atoms.atoms_mov.resize(n_atoms);
        atoms.atoms_mov.type.resize(1, n_atoms);
        atoms.atoms_mov.type.setZero();
        atoms.atoms_mov.positions = atoms.positions;
        atoms.pairtype.resize(1, 1);
        atoms.pairtype(0, 0) = 0;
        atoms.n_pt = 1;
    };
    session.initialise();
    session.gp.setHssvdBackend(false);
    session.gp.setDisableOutputNormalization(true);
    for (int i = 0; i < 4; ++i) {
        const double bond = 0.70 + 0.15 * i;
        Eigen::VectorXd position(6);
        position << 0.0, 0.0, 0.0, bond, 0.0, 0.0;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(6);
        gradient(3) = bond - 1.10;
        session.appendObservation(position, 0.5 * gradient(3) * gradient(3),
                                  gradient);
    }
    ASSERT_TRUE(session.refitGP(true));
    ASSERT_TRUE(session.gp.hasBeenOptimized());
    ASSERT_TRUE(session.gp.activateMaterializedPosterior());

    Eigen::VectorXd extra(6);
    extra << 0.05, -0.02, 0.01, 1.65, 0.04, -0.03;
    Eigen::VectorXd extra_gradient(6);
    extra_gradient << 0.2, -0.4, 0.1, -1.5, 0.3, 0.6;
    session.appendObservation(extra, 1.7, extra_gradient);
    ASSERT_TRUE(session.hyperparametersNeedRefit());
    ASSERT_TRUE(session.gp.activateMaterializedPosterior());

    const Eigen::RowVectorXd query = session.training_obs.R.row(0);
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.1, 0.3, -0.4, 0.5, -0.2;
    const auto stale_apply = session.gp.prepareMeanHessian(query);
    ASSERT_TRUE(stale_apply);
    Eigen::VectorXd stale;
    ASSERT_TRUE(stale_apply(direction, stale));

    gpr::GaussianProcessRegression reference;
    reference.initialize(session.input_parameters, session.atoms_config);
    reference.setHssvdBackend(false);
    reference.setDisableOutputNormalization(true);
    reference.setHyperparameters(session.training_obs, session.atoms_config,
                                 true, true, true);
    reference.restoreLengthScaleFitState(session.gp.lengthScaleFitState());
    reference.synchronizeOutputTransformFrom(session.gp);
    reference.setParameters(session.gp.packInlaHyperparameters());
    reference.getConstantCovarianceFunction().setConstSigma2(
        session.gp.getConstantCovarianceFunction().getConstSigma2());
    (void)reference.setLikelihoodNoiseVariance(
        session.gp.outputScale() * session.gp.outputScale() *
        session.gp.likelihoodNoiseVariance());
    reference.updateModelWithFullData(session.training_obs);
    ASSERT_TRUE(reference.activateMaterializedPosterior());
    const auto expected_apply = reference.prepareMeanHessian(query);
    ASSERT_TRUE(expected_apply);
    Eigen::VectorXd expected;
    ASSERT_TRUE(expected_apply(direction, expected));
    ASSERT_GT((expected - stale).norm(), 1e-4);

    pot::GprMeanPotential surface(session);
    const std::vector<int> atomic_numbers{1, 1};
    const std::array<double, 9> box{};
    std::array<double, 6> action{};
    const rgpot::ForceInput input{.nAtoms = 2,
                                  .pos = query.data(),
                                  .atmnrs = atomic_numbers.data(),
                                  .box = box.data()};
    surface.hessianVectorImpl(input, direction.data(), action.data());
    const Eigen::Map<const Eigen::VectorXd> got(action.data(), 6);
    const double scale = std::max(1.0, expected.norm());
    EXPECT_LT((got - expected).norm() / scale, 1e-8);
    EXPECT_GT((got - stale).norm(), 1e-4);
}
