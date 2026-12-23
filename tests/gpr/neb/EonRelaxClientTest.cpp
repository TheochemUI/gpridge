// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <dlfcn.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/neb/EonRelaxClient.h"
#include "../../../gpr/potentials/GprMeanPotential.h"
#include "../support/CuH2TwoPoint.h"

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

}  // namespace

TEST(EonRelaxClientTest, LoadRefusesWithoutPath)
{
    // Deterministic regardless of the environment: an explicit bogus
    // path must fail with a message, never fall back silently.
    gpr::neb::EonRelaxClient client;
    EXPECT_FALSE(client.load("/nonexistent/libeon_relax_engine.so"));
    EXPECT_FALSE(client.lastMessage().empty());
    EXPECT_FALSE(client.loaded());
}

TEST(EonRelaxClientTest, ReloadDestroysALiveEngine)
{
    const char* dest = std::getenv("GPR_EON_RELAX_ENGINE");
    if (dest == nullptr) GTEST_SKIP() << "GPR_EON_RELAX_ENGINE not set";
    gpr::neb::EonRelaxClient client;
    ASSERT_TRUE(client.load(dest)) << client.lastMessage();
    ASSERT_TRUE(client.create()) << client.lastMessage();
    EXPECT_TRUE(client.created());
    ASSERT_TRUE(client.load(dest)) << client.lastMessage();
    EXPECT_FALSE(client.created());
    EXPECT_TRUE(client.loaded());
}

TEST(EonRelaxClientTest, LoadRefusesANonPluginAndCanRetry)
{
    // The C library this process runs on, by its soname. A path can name the
    // C library of another installation, and two of them in one process crash.
    const char* libc = "libc.so.6";
    void* in_use = dlopen(libc, RTLD_NOW | RTLD_NOLOAD);
    if (in_use == nullptr) GTEST_SKIP() << "the process has no " << libc;
    dlclose(in_use);
    gpr::neb::EonRelaxClient client;
    EXPECT_FALSE(client.load(libc));
    EXPECT_FALSE(client.lastMessage().empty());
    EXPECT_FALSE(client.loaded());
    const char* dest = std::getenv("GPR_EON_RELAX_ENGINE");
    if (dest == nullptr) GTEST_SKIP() << "GPR_EON_RELAX_ENGINE not set";
    EXPECT_TRUE(client.load(dest)) << client.lastMessage();
    EXPECT_TRUE(client.loaded());
}

TEST(EonRelaxClientTest, SurfaceCallbackServesFrozenGp)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);

    const long n_images = 3;
    const long n_atoms = 2;
    std::vector<double> positions(3 * n_atoms * n_images);
    for (long i = 0; i < n_images; ++i) {
        const double t = static_cast<double>(i) / (n_images - 1);
        for (long c = 0; c < 6; ++c) {
            positions[i * 6 + c] =
                (1.0 - t) * train.R(0, c) + t * train.R(1, c);
        }
    }
    const std::int32_t atomic_nrs[2] = {1, 1};
    std::vector<double> boxes(9 * n_images, 0.0);
    for (long i = 0; i < n_images; ++i) {
        for (int entry = 0; entry < 9; ++entry)
            boxes[i * 9 + entry] = model.getAtomsConfig().cell[entry];
    }
    std::vector<double> energies(n_images, 0.0);
    std::vector<double> forces(3 * n_atoms * n_images, 0.0);
    std::vector<double> variances(n_images, -1.0);
    std::uint64_t epoch = 0;

    eon_relax_surface_request_t req{};
    req.version.major = EON_RELAX_ABI_MAJOR;
    req.version.minor = EON_RELAX_ABI_MINOR;
    req.n_images = n_images;
    req.n_atoms = n_atoms;
    req.positions = positions.data();
    req.atomic_nrs = atomic_nrs;
    req.boxes = boxes.data();
    req.energies = energies.data();
    req.forces = forces.data();
    req.variances = variances.data();
    req.epoch_out = &epoch;
    const int rc = gpr::neb::gprMeanSurfaceCallback(&surface, &req);
    ASSERT_EQ(rc, 0);
    EXPECT_EQ(epoch, surface.surfaceEpoch());
    for (long i = 0; i < n_images; ++i) {
        EXPECT_TRUE(std::isfinite(energies[i]));
        EXPECT_GE(variances[i], 0.0);
    }
    // Training endpoints reproduce the fitted data on the mean surface.
    EXPECT_NEAR(energies[0], train.E(0, 0), 1e-6);
    EXPECT_NEAR(energies[n_images - 1], train.E(0, 1), 1e-6);
    for (long c = 0; c < 6; ++c) {
        EXPECT_TRUE(std::isfinite(forces[c]));
    }
}

TEST(EonRelaxClientTest, SurfaceCallbackAcceptsFrozenCopperSlab)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    gpr::AtomsConfiguration full = model.getAtomsConfig();
    gpr::tests::setCuH2FullSlabSpecies(full);
    model.updateConfiguration(full);
    pot::GprMeanPotential surface(model);

    const long n_atoms = 2;
    std::vector<double> positions(6);
    for (long c = 0; c < 6; ++c)
        positions[static_cast<std::size_t>(c)] = train.R(0, c);
    const std::int32_t atomic_nrs[2] = {1, 1};
    std::vector<double> boxes(9, 0.0);
    for (int entry = 0; entry < 9; ++entry)
        boxes[static_cast<std::size_t>(entry)] =
            model.getAtomsConfig().cell[entry];
    std::vector<double> energies(1, 0.0);
    std::vector<double> forces(6, 0.0);
    std::uint64_t epoch = 0;

    eon_relax_surface_request_t req{};
    req.version.major = EON_RELAX_ABI_MAJOR;
    req.version.minor = EON_RELAX_ABI_MINOR;
    req.n_images = 1;
    req.n_atoms = n_atoms;
    req.positions = positions.data();
    req.atomic_nrs = atomic_nrs;
    req.boxes = boxes.data();
    req.energies = energies.data();
    req.forces = forces.data();
    req.variances = nullptr;
    req.epoch_out = &epoch;

    const int rc = gpr::neb::gprMeanSurfaceCallback(&surface, &req);
    EXPECT_EQ(rc, 0);
    EXPECT_NEAR(energies[0], train.E(0, 0), 1e-6);
}

TEST(EonRelaxClientTest, SurfaceCallbackConvertsExceptionsToErrorStatus)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);

    const long n_images = 1;
    const long n_atoms = 2;
    std::vector<double> positions(6);
    for (long c = 0; c < 6; ++c)
        positions[c] = train.R(0, c);
    const std::int32_t wrong_atomic_nrs[2] = {29, 1};
    std::vector<double> boxes(9, 0.0);
    for (int entry = 0; entry < 9; ++entry)
        boxes[entry] = model.getAtomsConfig().cell[entry];
    std::vector<double> energies(1, 0.0);
    std::vector<double> forces(6, 0.0);
    std::uint64_t epoch = 99;

    eon_relax_surface_request_t req{};
    req.version.major = EON_RELAX_ABI_MAJOR;
    req.version.minor = EON_RELAX_ABI_MINOR;
    req.n_images = n_images;
    req.n_atoms = n_atoms;
    req.positions = positions.data();
    req.atomic_nrs = wrong_atomic_nrs;
    req.boxes = boxes.data();
    req.energies = energies.data();
    req.forces = forces.data();
    req.epoch_out = &epoch;

    int rc = 0;
    EXPECT_NO_THROW(rc = gpr::neb::gprMeanSurfaceCallback(&surface, &req));
    EXPECT_EQ(rc, -1);
    EXPECT_EQ(epoch, 99u);
}

TEST(EonRelaxClientTest, LaterImageFailureLeavesOutputsUntouched)
{
    const gpr::Observation train = twoPoint();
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
    pot::GprMeanPotential surface(model);

    const long n_images = 2;
    const long n_atoms = 2;
    const long dof = 3 * n_atoms;
    std::vector<double> positions(static_cast<std::size_t>(dof * n_images));
    for (long c = 0; c < dof; ++c) {
        positions[static_cast<std::size_t>(c)] = train.R(0, c);
        positions[static_cast<std::size_t>(dof + c)] = train.R(0, c);
    }
    const std::int32_t atomic_nrs[2] = {1, 1};
    const auto& cell = model.getAtomsConfig().cell;
    std::vector<double> boxes(static_cast<std::size_t>(9 * n_images));
    for (int entry = 0; entry < 9; ++entry) {
        boxes[static_cast<std::size_t>(entry)] = cell[entry];
        boxes[static_cast<std::size_t>(9 + entry)] = cell[entry];
    }
    // Image 0 matches the fitted periodic axes. Image 1 does not.
    boxes[9] += 1.0;

    constexpr double kEnergy = 41.0;
    constexpr double kForce = -17.0;
    constexpr double kVariance = -3.0;
    std::vector<double> energies(static_cast<std::size_t>(n_images), kEnergy);
    std::vector<double> forces(static_cast<std::size_t>(dof * n_images),
                               kForce);
    std::vector<double> variances(static_cast<std::size_t>(n_images),
                                  kVariance);
    std::uint64_t epoch = 99;

    eon_relax_surface_request_t req{};
    req.version.major = EON_RELAX_ABI_MAJOR;
    req.version.minor = EON_RELAX_ABI_MINOR;
    req.n_images = n_images;
    req.n_atoms = n_atoms;
    req.positions = positions.data();
    req.atomic_nrs = atomic_nrs;
    req.boxes = boxes.data();
    req.energies = energies.data();
    req.forces = forces.data();
    req.variances = variances.data();
    req.epoch_out = &epoch;

    int rc = 0;
    EXPECT_NO_THROW(rc = gpr::neb::gprMeanSurfaceCallback(&surface, &req));
    EXPECT_EQ(rc, -1);
    EXPECT_EQ(epoch, 99u);
    for (double energy: energies)
        EXPECT_DOUBLE_EQ(energy, kEnergy);
    for (double force: forces)
        EXPECT_DOUBLE_EQ(force, kForce);
    for (double variance: variances)
        EXPECT_DOUBLE_EQ(variance, kVariance);
}

TEST(EonRelaxClientTest, InvalidEnergyVarianceLeavesEonOutputsUntouched)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    model.setHssvdVarianceCalibrationFactorForTesting(
        std::numeric_limits<double>::quiet_NaN());
    pot::GprMeanPotential surface(model);

    const long n_images = 2;
    const long n_atoms = 2;
    const long dof = 3 * n_atoms;
    std::vector<double> positions(static_cast<std::size_t>(dof * n_images));
    for (long c = 0; c < dof; ++c) {
        positions[static_cast<std::size_t>(c)] = train.R(0, c);
        positions[static_cast<std::size_t>(dof + c)] = train.R(1, c);
    }
    const std::int32_t atomic_nrs[2] = {1, 1};
    std::vector<double> boxes(static_cast<std::size_t>(9 * n_images), 0.0);
    constexpr double kEnergy = 41.0;
    constexpr double kForce = -17.0;
    constexpr double kVariance = -3.0;
    std::vector<double> energies(static_cast<std::size_t>(n_images), kEnergy);
    std::vector<double> forces(static_cast<std::size_t>(dof * n_images),
                               kForce);
    std::vector<double> variances(static_cast<std::size_t>(n_images),
                                  kVariance);
    std::uint64_t epoch = 99;

    eon_relax_surface_request_t req{};
    req.version.major = EON_RELAX_ABI_MAJOR;
    req.version.minor = EON_RELAX_ABI_MINOR;
    req.n_images = n_images;
    req.n_atoms = n_atoms;
    req.positions = positions.data();
    req.atomic_nrs = atomic_nrs;
    req.boxes = boxes.data();
    req.energies = energies.data();
    req.forces = forces.data();
    req.variances = variances.data();
    req.epoch_out = &epoch;

    int rc = 0;
    EXPECT_NO_THROW(rc = gpr::neb::gprMeanSurfaceCallback(&surface, &req));
    EXPECT_EQ(rc, -1);
    EXPECT_EQ(epoch, 99u);
    for (double energy: energies)
        EXPECT_DOUBLE_EQ(energy, kEnergy);
    for (double force: forces)
        EXPECT_DOUBLE_EQ(force, kForce);
    for (double variance: variances)
        EXPECT_DOUBLE_EQ(variance, kVariance);
}

TEST(EonRelaxClientTest, EonNebRelaxesFrozenGpBand)
{
    const char* engine_path = std::getenv("GPR_EON_RELAX_ENGINE");
    if (engine_path == nullptr) {
        GTEST_SKIP() << "GPR_EON_RELAX_ENGINE not set; the eOn relax "
                        "engine plugin is an external artifact";
    }

    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);
    const std::uint64_t epoch_before = surface.surfaceEpoch();

    gpr::neb::EonRelaxClient client;
    ASSERT_TRUE(client.load(engine_path)) << client.lastMessage();
    ASSERT_TRUE(client.create()) << client.lastMessage();

    const long n_images = 7;
    const long n_atoms = 2;
    std::vector<double> positions(3 * n_atoms * n_images);
    for (long i = 0; i < n_images; ++i) {
        const double t = static_cast<double>(i) / (n_images - 1);
        for (long c = 0; c < 6; ++c) {
            positions[i * 6 + c] =
                (1.0 - t) * train.R(0, c) + t * train.R(1, c);
        }
    }
    const std::vector<double> endpoints_before = {
        positions[0],  positions[1],  positions[2],  positions[3],
        positions[4],  positions[5],  positions[36], positions[37],
        positions[38], positions[39], positions[40], positions[41]};
    const auto& config = model.getAtomsConfig();
    ASSERT_EQ(config.atomicNrs.size(), n_atoms);
    const std::int32_t atomic_nrs[2] = {
        static_cast<std::int32_t>(config.atomicNrs(0, 0)),
        static_cast<std::int32_t>(config.atomicNrs(0, 1))};
    std::vector<double> boxes(9 * n_images, 0.0);
    for (long i = 0; i < n_images; ++i) {
        for (int entry = 0; entry < 9; ++entry)
            boxes[i * 9 + entry] = config.cell[entry];
    }

    eon_relax_band_t band{};
    band.version.major = EON_RELAX_ABI_MAJOR;
    band.version.minor = EON_RELAX_ABI_MINOR;
    band.n_images = n_images;
    band.n_atoms = n_atoms;
    band.positions = positions.data();
    band.atomic_nrs = atomic_nrs;
    band.boxes = boxes.data();

    eon_relax_outcome_t outcome{};
    const int rc =
        client.run(band, gpr::neb::gprMeanSurfaceCallback, &surface, outcome);
    ASSERT_EQ(rc, EON_RELAX_OK) << client.lastMessage();
    EXPECT_EQ(outcome.kind, EON_RELAX_KIND_NEB);
    EXPECT_TRUE(outcome.status == EON_RELAX_NEB_GOOD ||
                outcome.status == EON_RELAX_NEB_BAD_MAX_ITERATIONS)
        << "status=" << outcome.status;
    EXPECT_TRUE(std::isfinite(outcome.max_force));
    // The frozen surface never refit under the external driver.
    EXPECT_EQ(surface.surfaceEpoch(), epoch_before);
    EXPECT_EQ(outcome.surface_epoch, epoch_before);
    // Endpoints are the caller's: eOn's compute() must not move them.
    for (int c = 0; c < 6; ++c) {
        EXPECT_DOUBLE_EQ(positions[c], endpoints_before[c]);
        EXPECT_DOUBLE_EQ(positions[36 + c], endpoints_before[6 + c]);
    }
    for (double p: positions) {
        EXPECT_TRUE(std::isfinite(p));
    }
}
