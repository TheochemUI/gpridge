// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/neb/EonRelaxClient.h"
#include "../../../gpr/potentials/GprMeanPotential.h"

namespace {

gpr::Observation twoPoint()
{
    gpr::Observation train;
    train.R.resize(2, 6);
    train.E.resize(1, 2);
    train.G.resize(2, 6);
    train.R << 8.98237316483057, 9.93723083577204, 7.89441632385049,
        7.65248322727496, 9.95590549457398, 7.87787958998366,
        8.97856277303058, 9.93211628067229, 7.89882761414426,
        7.64888749663556, 9.95517051512886, 7.87274215046670;
    train.E << 0.0, 370.498489473903e-6;
    train.G << 22.2174753484639e-3, -22.2402530044595e-3, 18.5353722102027e-3,
        -17.3837548235882e-3, 21.9137885404279e-3, -25.8161071576406e-3,
        21.4452456338877e-3, -33.1231900862804e-3, 28.3157675762483e-3,
        -15.8030003032378e-3, 20.8628464314946e-3, -38.3251019392285e-3;
    return train;
}

gpr::AtomsConfiguration twoAtomConfig()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 2;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    cfg.atoms_mov.positions.resize(1, 6);
    cfg.atoms_mov.positions = cfg.positions;
    return cfg;
}

void fitCholesky(gpr::GaussianProcessRegression& model,
                 const gpr::Observation& train)
{
    gpr::InputParameters params;
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    cfg.atoms_mov.positions = train.R.topRows(1);
    model.initialize(params, cfg);
    model.setHssvdBackend(false);
    model.setDisableOutputNormalization(true);
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    model.setParameters(setup);
    model.getLikGaussian().setSigma2(1.0e-8);
    model.getConstantCovarianceFunction().setConstSigma2(1.0);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0155;
    model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.03182;
    model.getSexpAtCovarianceFunction().setMagnSigma2(8.17e-6);
    model.getSexpAtCovarianceFunction().setConfInfo(cfg);
    model.setJitterSigma2(0.0);
    model.updateModelWithFullData(train);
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
        boxes[i * 9 + 0] = boxes[i * 9 + 4] = boxes[i * 9 + 8] = 25.0;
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
        positions[0],     positions[1],     positions[2],
        positions[3],     positions[4],     positions[5],
        positions[36],    positions[37],    positions[38],
        positions[39],    positions[40],    positions[41]};
    const std::int32_t atomic_nrs[2] = {1, 1};
    std::vector<double> boxes(9 * n_images, 0.0);
    for (long i = 0; i < n_images; ++i) {
        boxes[i * 9 + 0] = boxes[i * 9 + 4] = boxes[i * 9 + 8] = 25.0;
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
    const int rc = client.run(band, gpr::neb::gprMeanSurfaceCallback,
                              &surface, outcome);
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
