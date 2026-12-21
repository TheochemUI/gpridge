// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../gpr/AtomicDimer.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/neb/Session.h"
#include "../../../managers/io/GpState.h"

namespace {

// Processes started with the same environment get the same
// ::testing::TempDir(). Two test_gp_state runs that used one fixed name
// removed each other's files between save and load, so each name carries
// this process id.
std::filesystem::path scratchPath(const std::string& name)
{
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    return std::filesystem::path(::testing::TempDir()) /
           (name + "-" + std::to_string(pid));
}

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

std::uint32_t zipCrc(const unsigned char* data, std::uint32_t count)
{
    std::uint32_t crc = 0xffffffffu;
    for (std::uint32_t i = 0; i < count; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

void writeLe32(std::vector<unsigned char>& bytes, std::size_t at,
               std::uint32_t value)
{
    for (int shift = 0; shift < 32; shift += 8)
        bytes[at + static_cast<std::size_t>(shift / 8)] =
            static_cast<unsigned char>((value >> shift) & 0xffu);
}

void writeLe16(std::vector<unsigned char>& bytes, std::size_t at,
               std::uint16_t value)
{
    bytes[at] = static_cast<unsigned char>(value & 0xffu);
    bytes[at + 1] = static_cast<unsigned char>((value >> 8) & 0xffu);
}

std::uint32_t readLe32(const std::vector<unsigned char>& bytes, std::size_t at)
{
    return static_cast<std::uint32_t>(bytes[at]) |
           (static_cast<std::uint32_t>(bytes[at + 1]) << 8) |
           (static_cast<std::uint32_t>(bytes[at + 2]) << 16) |
           (static_cast<std::uint32_t>(bytes[at + 3]) << 24);
}

std::uint16_t readLe16(const std::vector<unsigned char>& bytes, std::size_t at)
{
    return static_cast<std::uint16_t>(
        bytes[at] | (static_cast<unsigned>(bytes[at + 1]) << 8));
}

// E.npy of twoRows() is shaped (2, 1). Swapping that text for (1, 2) keeps
// the payload length; the local and central CRCs have to move with it.
bool patchEnergyShape(std::vector<unsigned char>& bytes)
{
    const std::string from = "(2, 1)";
    const std::string to = "(1, 2)";
    bool patched = false;
    std::uint32_t crc = 0;
    std::size_t at = 0;
    while (at + 30 <= bytes.size() && readLe32(bytes, at) == 0x04034b50u) {
        const auto name_len = readLe16(bytes, at + 26);
        const auto extra = readLe16(bytes, at + 28);
        const auto size = readLe32(bytes, at + 18);
        const std::size_t data =
            at + 30 + static_cast<std::size_t>(name_len) + extra;
        if (data + size > bytes.size()) return false;
        const std::string name(
            reinterpret_cast<const char*>(bytes.data() + at + 30), name_len);
        if (name == "E.npy") {
            auto start = bytes.begin() + static_cast<std::ptrdiff_t>(data);
            auto end = start + static_cast<std::ptrdiff_t>(size);
            auto found = std::search(start, end, from.begin(), from.end());
            if (found == end) return false;
            std::copy(to.begin(), to.end(), found);
            crc = zipCrc(bytes.data() + data, size);
            writeLe32(bytes, at + 14, crc);
            patched = true;
        }
        at = data + size;
    }
    if (!patched) return false;
    while (at + 46 <= bytes.size() && readLe32(bytes, at) == 0x02014b50u) {
        const auto name_len = readLe16(bytes, at + 28);
        const auto extra = readLe16(bytes, at + 30);
        const auto comment = readLe16(bytes, at + 32);
        const std::string name(
            reinterpret_cast<const char*>(bytes.data() + at + 46), name_len);
        if (name == "E.npy") writeLe32(bytes, at + 16, crc);
        at += 46 + static_cast<std::size_t>(name_len) + extra + comment;
    }
    return true;
}

// Replace `from` with `to` inside one stored npy member. `to` may be longer
// only by consuming the header's space padding, so the zip length stays put.
// fold_payload then moves that member's payload into the header, leaving a
// header-only array whose payload length is zero.
bool patchMemberShape(std::vector<unsigned char>& bytes,
                      const std::string& member, const std::string& from,
                      const std::string& to, bool fold_payload)
{
    if (to.size() < from.size()) return false;
    const auto extra_chars = to.size() - from.size();
    bool patched = false;
    std::uint32_t crc = 0;
    std::size_t at = 0;
    while (at + 30 <= bytes.size() && readLe32(bytes, at) == 0x04034b50u) {
        const auto name_len = readLe16(bytes, at + 26);
        const auto extra = readLe16(bytes, at + 28);
        const auto size = readLe32(bytes, at + 18);
        const std::size_t data =
            at + 30 + static_cast<std::size_t>(name_len) + extra;
        if (data + size > bytes.size()) return false;
        const std::string name(
            reinterpret_cast<const char*>(bytes.data() + at + 30), name_len);
        if (name == member) {
            auto start = bytes.begin() + static_cast<std::ptrdiff_t>(data);
            auto end = start + static_cast<std::ptrdiff_t>(size);
            auto found = std::search(start, end, from.begin(), from.end());
            if (found == end) return false;
            auto spaces = found + static_cast<std::ptrdiff_t>(from.size());
            std::size_t nspace = 0;
            while (spaces + static_cast<std::ptrdiff_t>(nspace) < end &&
                   *(spaces + static_cast<std::ptrdiff_t>(nspace)) == ' ')
                ++nspace;
            if (nspace < extra_chars) return false;
            std::copy(to.begin(), to.end(), found);
            if (fold_payload) {
                if (size < 10) return false;
                const auto header_len =
                    static_cast<std::size_t>(readLe16(bytes, data + 8));
                const auto header_end = 10u + header_len;
                if (header_end > size) return false;
                const auto payload =
                    static_cast<std::size_t>(size) - header_end;
                const auto grown = header_len + payload;
                if (grown > 65535u || header_end == 0) return false;
                std::fill(bytes.begin() + static_cast<std::ptrdiff_t>(
                                              data + header_end - 1),
                          end, static_cast<unsigned char>(' '));
                bytes[data + static_cast<std::size_t>(size) - 1] = '\n';
                writeLe16(bytes, data + 8, static_cast<std::uint16_t>(grown));
            }
            crc = zipCrc(bytes.data() + data, size);
            writeLe32(bytes, at + 14, crc);
            patched = true;
        }
        at = data + size;
    }
    if (!patched) return false;
    while (at + 46 <= bytes.size() && readLe32(bytes, at) == 0x02014b50u) {
        const auto name_len = readLe16(bytes, at + 28);
        const auto extra = readLe16(bytes, at + 30);
        const auto comment = readLe16(bytes, at + 32);
        const std::string name(
            reinterpret_cast<const char*>(bytes.data() + at + 46), name_len);
        if (name == member) writeLe32(bytes, at + 16, crc);
        at += 46 + static_cast<std::size_t>(name_len) + extra + comment;
    }
    return true;
}

std::filesystem::path saveTwoRowState(const std::string& directory_name)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    const auto directory = scratchPath(directory_name);
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "gp-state.npz";
    gpr::io::saveTrainedGpState(path.string(), gp, twoRows(), atoms);
    return path;
}

bool loadRefusedForShapeOverflow(const std::filesystem::path& path)
{
    try {
        (void)gpr::io::loadTrainedGpState(path.string());
    } catch (const std::runtime_error& error) {
        return std::string(error.what()).find("shape overflows") !=
               std::string::npos;
    }
    return false;
}

}  // namespace

TEST(GpState, RoundTripIsBitIdentical)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    const auto observations = twoRows();
    const auto directory = scratchPath("gp-state-roundtrip");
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

TEST(GpState, ReloadRestoresPhysicalLikelihoodNoise)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression source;
    initialize(source, atoms);
    source.restoreOutputTransform(0.25, 2.0, true);
    ASSERT_EQ(
        source.setLikelihoodNoiseVariance(0.0625),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);
    const double physical = source.getSigma2();
    const double training = source.getLikGaussian().getSigma2();
    ASSERT_EQ(physical, 0.0625);
    ASSERT_NE(training, physical);

    const auto observations = twoRows();
    const auto directory = scratchPath("gp-state-physical-noise");
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "gp-state.npz";
    gpr::io::saveTrainedGpState(path.string(), source, observations, atoms);

    auto restored_atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression restored;
    initialize(restored, restored_atoms);
    ASSERT_NE(restored.getSigma2(), physical);
    const auto loaded = gpr::io::loadTrainedGpState(path.string());
    ASSERT_EQ(loaded.sigma2, training);
    ASSERT_EQ(loaded.output_scale, 2.0);
    ASSERT_TRUE(
        gpr::io::applyTrainedGpState(restored, loaded, restored_atoms, true));
    EXPECT_EQ(restored.getLikGaussian().getSigma2(), training);
    EXPECT_EQ(restored.outputScale(), 2.0);
    EXPECT_EQ(restored.getSigma2(), physical);
}

TEST(GpState, LocalKernelSeedSignalIsPhysical)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression source;
    initialize(source, atoms);
    // The file stores the training amplitude. A local Cartesian kernel
    // multiplies physical energies, so its signal variance is that
    // amplitude times the squared output scale, the same conversion
    // getSigma2 applies to the training likelihood.
    ASSERT_EQ(source.getSexpAtCovarianceFunction().getMagnSigma2(), 2.0);
    ASSERT_EQ(source.outputScale(), 1.5);

    const auto directory = scratchPath("gp-state-local-signal");
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "gp-state.npz";
    gpr::io::saveTrainedGpState(path.string(), source, twoRows(), atoms);
    const auto loaded = gpr::io::loadTrainedGpState(path.string());
    ASSERT_EQ(loaded.magn_sigma2, 2.0);
    ASSERT_EQ(loaded.output_scale, 1.5);
    ASSERT_EQ(loaded.length_scale(0, 0), 1.4);

    gpr::neb::ActiveLearningSession session;
    ASSERT_EQ(gpr::io::seedSession(session, loaded, false), 2);
    ASSERT_TRUE(session.localKernelSeed().present);
    EXPECT_DOUBLE_EQ(session.localKernelSeed().signal_variance, 4.5);
    EXPECT_DOUBLE_EQ(session.localKernelSeed().length_scale, 1.4);

    // Scale 1 leaves the saved amplitude unchanged, which is the
    // identity the local-band seed test relies on.
    gpr::io::TrainedGpState identity = loaded;
    identity.output_scale = 1.0;
    identity.magn_sigma2 = 16.0;
    identity.length_scale(0, 0) = 0.2;
    gpr::neb::ActiveLearningSession plain;
    ASSERT_EQ(gpr::io::seedSession(plain, identity, false), 2);
    ASSERT_TRUE(plain.localKernelSeed().present);
    EXPECT_DOUBLE_EQ(plain.localKernelSeed().signal_variance, 16.0);
    EXPECT_DOUBLE_EQ(plain.localKernelSeed().length_scale, 0.2);
}

TEST(GpState, RestartDirectoryResolvesTheSiblingFile)
{
    const auto directory = scratchPath("gp-state-restart");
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
    const auto directory = scratchPath("gp-state-crc");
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
        refused =
            std::string(error.what()).find("checksum") != std::string::npos;
    }
    EXPECT_TRUE(refused) << "a gp-state.npz with a bad CRC was accepted";
}

TEST(GpState, EmptyObservationsRoundTripBesideAFittedKernel)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    const gpr::Observation empty;
    const auto directory = scratchPath("gp-state-empty");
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

TEST(GpState, DimerInitializeRefusesABadSeedRow)
{
    auto refuse = [](const gpr::Observation& rows, const char* expected) {
        gpr::InputParameters parameters;
        parameters.dimer_sep.value = 0.01;
        parameters.T_anglerot_init.value = 0.0873;
        parameters.T_anglerot_gp.value = 0.01;
        gpr::Observation middle;
        middle.R.resize(1, 6);
        middle.R.setZero();
        gpr::Coord orientation(1, 6);
        orientation.setZero();
        orientation(0, 0) = 1.0;
        gpr::AtomsConfiguration atoms;
        atmd::AtomicDimer dimer;
        bool refused = false;
        try {
            dimer.initialize(parameters, rows, middle, orientation, atoms);
        } catch (const std::runtime_error& error) {
            refused =
                std::string(error.what()).find(expected) != std::string::npos;
        }
        EXPECT_TRUE(refused) << expected;
    };

    gpr::Observation nonfinite;
    nonfinite.R.resize(1, 6);
    nonfinite.E.resize(1, 1);
    nonfinite.G.resize(1, 6);
    nonfinite.R.setZero();
    nonfinite.G.setZero();
    nonfinite.E(0, 0) = std::numeric_limits<double>::quiet_NaN();
    refuse(nonfinite, "non-finite");

    gpr::Observation short_row;
    short_row.R.resize(1, 6);
    short_row.E.resize(1, 1);
    short_row.G.resize(1, 3);
    short_row.R.setZero();
    short_row.G.setZero();
    short_row.E.setZero();
    refuse(short_row, "dropped 1");

    gpr::Observation wide;
    wide.R.resize(1, 4);
    wide.E.resize(1, 1);
    wide.G.resize(1, 4);
    wide.R.setZero();
    wide.G.setZero();
    wide.E.setZero();
    refuse(wide, "coordinates do not match");
}

TEST(GpState, MismatchedObservationShapeIsRefused)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    const auto path = scratchPath("gp-state-shape-mismatch").concat(".npz");
    std::filesystem::remove(path);
    gpr::io::saveTrainedGpState(path.string(), gp, twoRows(), atoms);
    auto bytes = fileBytes(path);
    ASSERT_TRUE(patchEnergyShape(bytes));
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    bool refused = false;
    try {
        (void)gpr::io::loadTrainedGpState(path.string());
    } catch (const std::runtime_error& error) {
        refused = std::string(error.what())
                      .find("gp-state.npz observations do not match") !=
                  std::string::npos;
    }
    EXPECT_TRUE(refused);
}

TEST(GpState, ShapeProductOverflowIsRefused)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    const auto directory = scratchPath("gp-state-overflow");
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "gp-state.npz";
    gpr::io::saveTrainedGpState(path.string(), gp, twoRows(), atoms);
    auto bytes = fileBytes(path);
    // twoRows() stores R as shape (2, 6). 2^62 * 4 does not fit in size_t.
    // The longer text consumes header padding so the zip member length,
    // and therefore every offset, stays put.
    const std::string old_tail = "(2, 6), }";
    const std::string new_tail = "(4611686018427387904, 4), }";
    const auto extra_chars = new_tail.size() - old_tail.size();
    bool patched = false;
    std::uint32_t crc = 0;
    std::size_t at = 0;
    while (at + 30 <= bytes.size() && readLe32(bytes, at) == 0x04034b50u) {
        const auto name_len = readLe16(bytes, at + 26);
        const auto extra = readLe16(bytes, at + 28);
        const auto size = readLe32(bytes, at + 18);
        const std::size_t data =
            at + 30 + static_cast<std::size_t>(name_len) + extra;
        ASSERT_LE(data + size, bytes.size());
        const std::string name(
            reinterpret_cast<const char*>(bytes.data() + at + 30), name_len);
        if (name == "R.npy") {
            auto start = bytes.begin() + static_cast<std::ptrdiff_t>(data);
            auto end = start + static_cast<std::ptrdiff_t>(size);
            auto tail =
                std::search(start, end, old_tail.begin(), old_tail.end());
            ASSERT_NE(tail, end);
            auto spaces = tail + static_cast<std::ptrdiff_t>(old_tail.size());
            std::size_t nspace = 0;
            while (spaces + static_cast<std::ptrdiff_t>(nspace) < end &&
                   *(spaces + static_cast<std::ptrdiff_t>(nspace)) == ' ')
                ++nspace;
            ASSERT_GE(nspace, extra_chars);
            std::copy(new_tail.begin(), new_tail.end(), tail);
            crc = zipCrc(bytes.data() + data, size);
            writeLe32(bytes, at + 14, crc);
            patched = true;
        }
        at = data + size;
    }
    ASSERT_TRUE(patched);
    while (at + 46 <= bytes.size() && readLe32(bytes, at) == 0x02014b50u) {
        const auto name_len = readLe16(bytes, at + 28);
        const auto extra = readLe16(bytes, at + 30);
        const auto comment = readLe16(bytes, at + 32);
        const std::string name(
            reinterpret_cast<const char*>(bytes.data() + at + 46), name_len);
        if (name == "R.npy") writeLe32(bytes, at + 16, crc);
        at += 46 + static_cast<std::size_t>(name_len) + extra + comment;
    }
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    bool refused = false;
    try {
        (void)gpr::io::loadTrainedGpState(path.string());
    } catch (const std::runtime_error& error) {
        refused =
            std::string(error.what()).find("overflow") != std::string::npos;
    }
    EXPECT_TRUE(refused) << "an npy shape whose product overflows was accepted";
}

TEST(GpState, Float64ByteCountWrapsToZeroIsRefused)
{
    const auto path = saveTwoRowState("gp-state-nbytes-zero");
    auto bytes = fileBytes(path);
    // (2^61, 2) float64. The element count fits in size_t, then count * 8
    // wraps to 0. A header-only member therefore passes the payload-length
    // check and would be stored.
    ASSERT_TRUE(patchMemberShape(bytes, "R.npy", "(2, 6), }",
                                 "(2305843009213693952, 2), }", true));
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    EXPECT_TRUE(loadRefusedForShapeOverflow(path))
        << "a float64 shape whose byte count wraps to zero was stored";
}

TEST(GpState, Float64ByteCountWrapsToEightIsRefused)
{
    const auto path = saveTwoRowState("gp-state-nbytes-eight");
    auto bytes = fileBytes(path);
    // (2^61 + 1,) float64 with the scalar's 8-byte payload. count * 8 wraps
    // to 8, which is what a one-float64 member must look like, so it would
    // be stored.
    ASSERT_TRUE(patchMemberShape(bytes, "magn_sigma2.npy", "(1,), }",
                                 "(2305843009213693953,), }", false));
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    EXPECT_TRUE(loadRefusedForShapeOverflow(path))
        << "a float64 shape whose byte count wraps to eight was stored";
}

TEST(GpState, DimensionAboveEigenIndexIsRefused)
{
    const auto path = saveTwoRowState("gp-state-eigen-index");
    auto bytes = fileBytes(path);
    const auto above = static_cast<unsigned long long>(
                           std::numeric_limits<Eigen::Index>::max()) +
                       1ull;
    const std::string shape = "(" + std::to_string(above) + ", 6), }";
    ASSERT_TRUE(patchMemberShape(bytes, "R.npy", "(2, 6), }", shape, false));
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    EXPECT_TRUE(loadRefusedForShapeOverflow(path))
        << "a dimension above the Eigen index maximum was stored";
}

// A dimer seed written by gprd has one column per moving coordinate. A table
// that already holds every atom is sliced to those columns, and a frozen atom
// does not have to be a suffix. Any other width, and a non-finite moving
// coordinate, are still refused.
TEST(GpState, FullFrameDimerSeedSlicesToMovingColumns)
{
    gpr::InputParameters parameters;
    parameters.dimer_sep.value = 0.01;
    parameters.T_anglerot_init.value = 0.0873;
    parameters.T_anglerot_gp.value = 0.01;

    gpr::AtomsConfiguration atoms;
    atoms.positions.resize(1, 9);
    atoms.positions << 1.0, 2.0, 3.0, 9.0, 9.0, 9.0, 4.0, 5.0, 6.0;
    atoms.is_frozen.resize(1, 3);
    atoms.is_frozen.data()[0] = MOVING_ATOM;
    atoms.is_frozen.data()[1] = FROZEN_ATOM;
    atoms.is_frozen.data()[2] = MOVING_ATOM;
    atoms.type.resize(1, 3);
    atoms.type.setZero();
    atoms.n_pt = 1;
    atoms.pairtype.resize(1, 1);
    atoms.pairtype.setConstant(0);
    atoms.atoms_mov.resize(2);
    atoms.atoms_mov.positions << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
    atoms.atoms_froz_inactive.resize(1);
    atoms.atoms_froz_inactive.positions << 9.0, 9.0, 9.0;

    gpr::Observation middle;
    middle.R.resize(1, 6);
    middle.R.setZero();
    gpr::Coord orientation(1, 6);
    orientation.setZero();
    orientation(0, 0) = 1.0;

    const auto nan = std::numeric_limits<double>::quiet_NaN();
    gpr::Observation full;
    full.R.resize(2, 9);
    full.G.resize(2, 9);
    full.E.resize(2, 1);
    full.R.row(0) << 1.0, 2.0, 3.0, nan, nan, nan, 4.0, 5.0, 6.0;
    full.G.row(0) << 0.1, 0.2, 0.3, nan, nan, nan, 0.4, 0.5, 0.6;
    full.E(0, 0) = -1.5;
    full.R.row(1) << 7.0, 8.0, 9.0, 0.0, 0.0, 0.0, 10.0, 11.0, 12.0;
    full.G.row(1) << -0.1, -0.2, -0.3, 1.0, 1.0, 1.0, -0.4, -0.5, -0.6;
    full.E(1, 0) = 2.25;

    atmd::AtomicDimer dimer;
    try {
        dimer.initialize(parameters, full, middle, orientation, atoms);
    } catch (const std::exception& error) {
        FAIL() << error.what();
    }
    const auto& positions = dimer.getMidPointCoordForAllObservationPointsRef();
    const auto& gradients = dimer.getGradientForAllObservationPointsRef();
    const auto& energies = dimer.getEnergyForAllObservationPointsRef();
    ASSERT_EQ(positions.rows(), 2);
    ASSERT_EQ(positions.cols(), 6);
    ASSERT_EQ(gradients.rows(), 2);
    ASSERT_EQ(gradients.cols(), 6);
    ASSERT_EQ(energies.rows(), 2);
    ASSERT_EQ(energies.cols(), 1);
    const double expect_r0[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const double expect_g0[] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    const double expect_r1[] = {7.0, 8.0, 9.0, 10.0, 11.0, 12.0};
    const double expect_g1[] = {-0.1, -0.2, -0.3, -0.4, -0.5, -0.6};
    for (int column = 0; column < 6; ++column) {
        EXPECT_DOUBLE_EQ(positions(0, column), expect_r0[column]);
        EXPECT_DOUBLE_EQ(gradients(0, column), expect_g0[column]);
        EXPECT_DOUBLE_EQ(positions(1, column), expect_r1[column]);
        EXPECT_DOUBLE_EQ(gradients(1, column), expect_g1[column]);
    }
    EXPECT_DOUBLE_EQ(energies(0, 0), -1.5);
    EXPECT_DOUBLE_EQ(energies(1, 0), 2.25);

    auto refuses = [&](const gpr::Observation& rows, const char* expected) {
        atmd::AtomicDimer other;
        bool refused = false;
        try {
            other.initialize(parameters, rows, middle, orientation, atoms);
        } catch (const std::runtime_error& error) {
            refused =
                std::string(error.what()).find(expected) != std::string::npos;
        }
        EXPECT_TRUE(refused) << expected;
    };

    gpr::Observation wrong_width;
    wrong_width.R.resize(1, 4);
    wrong_width.E.resize(1, 1);
    wrong_width.G.resize(1, 4);
    wrong_width.R.setZero();
    wrong_width.G.setZero();
    wrong_width.E.setZero();
    refuses(wrong_width, "coordinates do not match");

    gpr::Observation moving_nan;
    moving_nan.R.resize(1, 9);
    moving_nan.E.resize(1, 1);
    moving_nan.G.resize(1, 9);
    moving_nan.R.setZero();
    moving_nan.G.setZero();
    moving_nan.E.setZero();
    moving_nan.R(0, 0) = nan;
    refuses(moving_nan, "non-finite");

    gpr::Observation packed;
    packed.R.resize(1, 6);
    packed.E.resize(1, 1);
    packed.G.resize(1, 6);
    packed.R << 11.0, 12.0, 13.0, 14.0, 15.0, 16.0;
    packed.G << 0.01, 0.02, 0.03, 0.04, 0.05, 0.06;
    packed.E(0, 0) = 3.5;
    atmd::AtomicDimer kept;
    ASSERT_NO_THROW(
        kept.initialize(parameters, packed, middle, orientation, atoms));
    const auto& kept_positions =
        kept.getMidPointCoordForAllObservationPointsRef();
    ASSERT_EQ(kept_positions.cols(), 6);
    EXPECT_DOUBLE_EQ(kept_positions(0, 0), 11.0);
    EXPECT_DOUBLE_EQ(kept_positions(0, 5), 16.0);
}

TEST(GpState, SaveDoesNotOverwriteTheSharedWritingTemporary)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    const auto directory = scratchPath("gp-state-unique-temp");
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto path = directory / "gp-state.npz";
    const auto shared = path.string() + ".writing";
    {
        std::ofstream out(shared, std::ios::binary);
        out << "sentinel";
        ASSERT_TRUE(static_cast<bool>(out));
    }

    gpr::io::saveTrainedGpState(path.string(), gp, twoRows(), atoms);

    const auto kept = fileBytes(shared);
    ASSERT_EQ(kept.size(), static_cast<std::size_t>(8));
    EXPECT_EQ(std::string(kept.begin(), kept.end()), "sentinel");
    const auto loaded = gpr::io::loadTrainedGpState(path.string());
    EXPECT_EQ(loaded.observations.R.rows(), 2);
}

TEST(GpState, FailedSaveRemovesItsTemporary)
{
    auto atoms = atomsWithCutoff(4.0, 0.2);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    const auto directory = scratchPath("gp-state-failed-save");
    std::filesystem::remove_all(directory);
    const auto path = directory / "gp-state.npz";
    std::filesystem::create_directories(path);
    {
        std::ofstream out(path / "occupied", std::ios::binary);
        out << "occupied";
        ASSERT_TRUE(static_cast<bool>(out));
    }

    EXPECT_THROW(
        gpr::io::saveTrainedGpState(path.string(), gp, twoRows(), atoms),
        std::exception);

    const auto prefix = path.filename().string() + ".writing";
    for (const auto& entry: std::filesystem::directory_iterator(directory))
        EXPECT_NE(entry.path().filename().string().rfind(prefix, 0), 0u)
            << entry.path();
    EXPECT_TRUE(std::filesystem::is_directory(path));
}
