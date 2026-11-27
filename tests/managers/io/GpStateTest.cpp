// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/neb/Session.h"
#include "../../../managers/io/GpState.h"

namespace {

gpr::AtomsConfiguration atomsWithCutoff(double cutoff, double width)
{
    gpr::AtomsConfiguration atoms;
    atoms.positions.resize(1, 6);
    atoms.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    atoms.atomicNrs = gpr::FieldMatrixi::Ones(1, 2);
    atoms.type = gpr::FieldMatrixIdx::Zero(1, 2);
    atoms.is_frozen = gpr::FieldMatrixU8::Zero(1, 2);
    atoms.atoms_mov.positions = atoms.positions;
    atoms.atoms_mov.type = atoms.type;
    atoms.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    atoms.n_pt = 1;
    atoms.pair_cutoff = cutoff;
    atoms.pair_cutoff_width = width;
    return atoms;
}

void initialize(gpr::GaussianProcessRegression& gp,
                gpr::AtomsConfiguration& atoms)
{
    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 2.0;
    parameters.constSigma2.value = 0.3;
    parameters.sigma2.value = 0.1;
    parameters.gp_sigma2.value = 0.1;
    gp.initialize(parameters, atoms);
    gp.getSexpAtCovarianceFunction().setMagnSigma2(2.0);
    gp.getConstantCovarianceFunction().setConstSigma2(0.3);
    gp.getLikGaussian().setSigma2(0.1);
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.4);
    gp.restoreOutputTransform(0.25, 1.5, true);
    gp.markHyperparametersFitted();
}

gpr::Observation twoRows()
{
    gpr::Observation observations;
    observations.R.resize(2, 6);
    observations.R << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 0.0,
        0.0;
    observations.E.resize(2, 1);
    observations.E << -1.25, -0.5;
    observations.G.resize(2, 6);
    observations.G.setConstant(0.01);
    observations.G(1, 3) = -0.02;
    return observations;
}

bool sameBytes(const gpr::FieldMatrixd& left, const gpr::FieldMatrixd& right)
{
    return left.rows() == right.rows() && left.cols() == right.cols() &&
           std::memcmp(
               left.data(), right.data(),
               static_cast<std::size_t>(left.size()) * sizeof(double)) == 0;
}

std::vector<unsigned char> fileBytes(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in),
            std::istreambuf_iterator<char>()};
}

}  // namespace

TEST(GpState, RoundTripIsBitIdentical)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    const auto observations = twoRows();
    const auto directory =
        std::filesystem::path(::testing::TempDir()) / "gp-state-roundtrip";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "gp-state.npz";
    gpr::io::saveTrainedGpState(path.string(), gp, observations, atoms);
    gpr::io::saveTrainedGpState((directory / "again.npz").string(), gp,
                                observations, atoms);
    EXPECT_EQ(fileBytes(path), fileBytes(directory / "again.npz"));

    const auto loaded = gpr::io::loadTrainedGpState(path.string());
    EXPECT_TRUE(sameBytes(loaded.observations.R, observations.R));
    EXPECT_TRUE(sameBytes(loaded.observations.E, observations.E));
    EXPECT_TRUE(sameBytes(loaded.observations.G, observations.G));
    EXPECT_TRUE(
        sameBytes(loaded.length_scale,
                  gp.getSexpAtCovarianceFunction().getLengthScaleRef()));
    EXPECT_EQ(loaded.magn_sigma2, 2.0);
    EXPECT_EQ(loaded.const_sigma2, 0.3);
    EXPECT_EQ(loaded.sigma2, 0.1);
    EXPECT_EQ(loaded.output_mean, 0.25);
    EXPECT_EQ(loaded.output_scale, 1.5);
    EXPECT_TRUE(loaded.output_mean_frozen);
    EXPECT_TRUE(loaded.has_pair_kernel);

    auto restored_atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression restored;
    initialize(restored, restored_atoms);
    restored.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(9.0);
    ASSERT_TRUE(
        gpr::io::applyTrainedGpState(restored, loaded, restored_atoms, true));
    EXPECT_EQ(restored.getSexpAtCovarianceFunction().getMagnSigma2(), 2.0);
    EXPECT_EQ(restored.getConstantCovarianceFunction().getConstSigma2(), 0.3);
    EXPECT_EQ(restored.getLikGaussian().getSigma2(), 0.1);
    EXPECT_EQ(restored.outputMean(), 0.25);
    EXPECT_EQ(restored.outputScale(), 1.5);
    EXPECT_TRUE(restored.outputMeanFrozen());
    EXPECT_TRUE(
        sameBytes(restored.getSexpAtCovarianceFunction().getLengthScaleRef(),
                  loaded.length_scale));

    const auto again = gpr::io::loadTrainedGpState(path.string());
    gpr::io::saveTrainedGpState((directory / "from-load.npz").string(),
                                restored, again.observations, restored_atoms);
    const auto round =
        gpr::io::loadTrainedGpState((directory / "from-load.npz").string());
    EXPECT_TRUE(sameBytes(round.observations.R, loaded.observations.R));
    EXPECT_TRUE(sameBytes(round.observations.E, loaded.observations.E));
    EXPECT_TRUE(sameBytes(round.observations.G, loaded.observations.G));
    EXPECT_TRUE(sameBytes(round.length_scale, loaded.length_scale));
    EXPECT_EQ(round.magn_sigma2, loaded.magn_sigma2);
    EXPECT_EQ(round.sigma2, loaded.sigma2);
    EXPECT_EQ(round.const_sigma2, loaded.const_sigma2);
}

TEST(GpState, RestartDirectoryResolvesTheSiblingFile)
{
    const auto directory =
        std::filesystem::path(::testing::TempDir()) / "gp-state-restart";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto file = directory / "gp-state.npz";
    std::ofstream(file) << "placeholder";
    std::ofstream(directory / "band.h5") << "band";
    EXPECT_EQ(gpr::io::resolveGpStatePath(directory.string(), true),
              file.string());
    EXPECT_EQ(
        gpr::io::resolveGpStatePath((directory / "band.h5").string(), true),
        file.string());
    EXPECT_THROW(gpr::io::resolveGpStatePath(directory.string(), false),
                 std::runtime_error);
}

TEST(GpState, NonFiniteRowIsNotSilent)
{
    gpr::io::TrainedGpState state;
    state.observations.R.resize(2, 3);
    state.observations.R.setZero();
    state.observations.E.resize(2, 1);
    state.observations.E << 1.25, std::numeric_limits<double>::quiet_NaN();
    state.observations.G.resize(2, 3);
    state.observations.G.setZero();
    gpr::neb::ActiveLearningSession session;
    bool refused = false;
    try {
        (void)gpr::io::seedSession(session, state, false);
    } catch (const std::runtime_error& error) {
        const std::string text = error.what();
        refused = text.find("kept 1") != std::string::npos &&
                  text.find("dropped 1") != std::string::npos;
    }
    EXPECT_TRUE(refused)
        << "a non-finite gp-state row was skipped without reporting kept and "
           "dropped";
    EXPECT_EQ(session.training_obs.R.rows(), 0);
}

TEST(GpState, RejectsABadChecksum)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    const auto directory =
        std::filesystem::path(::testing::TempDir()) / "gp-state-crc";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "gp-state.npz";
    gpr::io::saveTrainedGpState(path.string(), gp, twoRows(), atoms);
    auto bytes = fileBytes(path);
    ASSERT_GT(bytes.size(), 20u);
    bytes[14] ^= 0xff;
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    bool refused = false;
    try {
        (void)gpr::io::loadTrainedGpState(path.string());
    } catch (const std::runtime_error& error) {
        refused = std::string(error.what()).find("checksum") != std::string::npos;
    }
    EXPECT_TRUE(refused) << "a gp-state.npz with a bad CRC was accepted";
}

TEST(GpState, EmptyObservationsRoundTripBesideAFittedKernel)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    const gpr::Observation empty;
    const auto directory =
        std::filesystem::path(::testing::TempDir()) / "gp-state-empty";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "gp-state.npz";
    gpr::io::saveTrainedGpState(path.string(), gp, empty, atoms);
    const auto loaded = gpr::io::loadTrainedGpState(path.string());
    EXPECT_EQ(loaded.observations.R.rows(), 0);
    EXPECT_EQ(loaded.observations.E.rows(), 0);
    EXPECT_EQ(loaded.observations.E.cols(), 1);
    EXPECT_EQ(loaded.observations.G.rows(), 0);
    EXPECT_EQ(loaded.observations.R.cols(), loaded.observations.G.cols());
    EXPECT_TRUE(loaded.has_pair_kernel);
    EXPECT_DOUBLE_EQ(loaded.magn_sigma2, 2.0);
}
