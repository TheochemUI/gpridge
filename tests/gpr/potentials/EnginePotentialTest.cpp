// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The host side of the rgpot engine table, against the in-tree harmonic
// engine: loading, the three-valued status, the batch surface, the model
// state counter, hints, and the adaptation to the host's potential wrapper.

#include <dlfcn.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "gpr/auxiliary/Sha256.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/potentials/EnginePotential.h"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

std::string fakeLibrary()
{
    const char* path = std::getenv("GPR_FAKE_ENGINE_LIBRARY");
    return path != nullptr ? path : "";
}

std::vector<unsigned char> springConfig(double k, double variance = 0.25)
{
    std::vector<unsigned char> bytes(2 * sizeof k);
    std::memcpy(bytes.data(), &k, sizeof k);
    std::memcpy(bytes.data() + sizeof k, &variance, sizeof variance);
    return bytes;
}

std::shared_ptr<pot::EnginePotential> openFake(double k, double variance = 0.25,
                                               int threads = 1)
{
    std::string err;
    auto engine = pot::EnginePotential::open(
        fakeLibrary(), springConfig(k, variance), err, false, threads);
    EXPECT_NE(engine, nullptr) << err;
    return engine;
}

const std::array<double, 9> kBox{10, 0, 0, 0, 10, 0, 0, 0, 10};
const int kZ[2] = {1, 1};

struct FakeBatchPointers {
    double* forces = nullptr;
    double* energies = nullptr;
    const double* boxes = nullptr;
    bool recorded = false;
};

FakeBatchPointers lastFakeBatchPointers()
{
    FakeBatchPointers seen;
    void* handle = dlopen(fakeLibrary().c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) return seen;
    using Fn = void (*)(double**, double**, const double**);
    auto fn =
        reinterpret_cast<Fn>(dlsym(handle, "rgpot_fake_last_batch_pointers"));
    if (fn != nullptr) {
        fn(&seen.forces, &seen.energies, &seen.boxes);
        seen.recorded = true;
    }
    dlclose(handle);
    return seen;
}

// Independent of EnginePotential. resolvedPath is dladdr of the force
// export, and an empty dladdr result keeps the path passed to dlopen.
std::string loaderRecordedPath(const std::string& library)
{
    void* handle = dlopen(library.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) return {};
    void* symbol = dlsym(handle, "rgpot_engine_force");
    Dl_info info{};
    std::string recorded;
    if (symbol != nullptr && dladdr(symbol, &info) != 0 &&
        info.dli_fname != nullptr && info.dli_fname[0] != '\0') {
        recorded = info.dli_fname;
    }
    dlclose(handle);
    return recorded;
}

}  // namespace

TEST(EnginePotential, CudaDeviceRefusesAnEngineWithoutTorch)
{
    std::string err;
    auto engine = pot::EnginePotential::open(fakeLibrary(), springConfig(1.0),
                                             err, /*torch_cuda=*/true);
    EXPECT_EQ(engine, nullptr);
    EXPECT_NE(err.find("loads no libtorch_cpu"), std::string::npos) << err;
}

TEST(EnginePotential, MissingStampIsMinorZeroLayoutOne)
{
    auto engine = openFake(1.0);
    ASSERT_NE(engine, nullptr);
    const pot::EngineAbiStamp stamp = engine->abiStamp();
    EXPECT_EQ(stamp.major, 1);
    EXPECT_EQ(stamp.minor, 0);
    EXPECT_EQ(stamp.layout, 1);
    EXPECT_FALSE(engine->unloadSafe());
}

TEST(EnginePotential, EvaluatesEnergyForcesAndVariance)
{
    ASSERT_FALSE(fakeLibrary().empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    auto engine = openFake(2.0);
    ASSERT_NE(engine, nullptr);
    const double x[6] = {1, 0, 0, 0, 2, 0};
    double f[6] = {};
    double e = 0.0, var = 0.0;
    ASSERT_EQ(engine->force(2, x, kZ, kBox.data(), f, &e, &var), 0);
    EXPECT_DOUBLE_EQ(e, 0.5 * 2.0 * (1.0 + 4.0));
    EXPECT_DOUBLE_EQ(f[0], -2.0);
    EXPECT_DOUBLE_EQ(f[4], -4.0);
    EXPECT_DOUBLE_EQ(var, 0.25);
    EXPECT_EQ(engine->abiVersion(), 1);
    EXPECT_FALSE(engine->resolvedPath().empty());
}

TEST(EnginePotential, ResolvedPathMatchesTheLoaderRecord)
{
    ASSERT_FALSE(fakeLibrary().empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    auto engine = openFake(1.0);
    ASSERT_NE(engine, nullptr);
    const std::string recorded = loaderRecordedPath(fakeLibrary());
    EXPECT_FALSE(recorded.empty());
    EXPECT_EQ(engine->resolvedPath(), recorded);
    EXPECT_NE(recorded.find("fake_engine"), std::string::npos) << recorded;
}

TEST(EnginePotential, ReportsTheLibraryWhenCreateFails)
{
    ASSERT_FALSE(fakeLibrary().empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    std::string err;
    auto engine =
        pot::EnginePotential::open(fakeLibrary(), springConfig(-1.0), err);
    EXPECT_EQ(engine, nullptr);
    EXPECT_NE(err.find("spring constant"), std::string::npos) << err;
    EXPECT_NE(err.find(fakeLibrary()), std::string::npos) << err;
}

TEST(EnginePotential, ReportsAMissingLibraryByName)
{
    std::string err;
    auto engine =
        pot::EnginePotential::open("/nonexistent/libnope.so", {}, err);
    EXPECT_EQ(engine, nullptr);
    EXPECT_NE(err.find("libnope.so"), std::string::npos) << err;
}

TEST(EnginePotential, ThreeValuedStatusMarksOnlyFatalHandlesDead)
{
    auto engine = openFake(1.0);
    ASSERT_NE(engine, nullptr);
    double f[3], e;
    const double recoverable[3] = {2.0e6, 0, 0};
    const double fatal[3] = {-2.0e6, 0, 0};
    const double fine[3] = {1, 0, 0};
    EXPECT_EQ(engine->force(1, recoverable, kZ, kBox.data(), f, &e, nullptr),
              3);
    EXPECT_FALSE(engine->dead());
    EXPECT_EQ(engine->force(1, fine, kZ, kBox.data(), f, &e, nullptr), 0);
    EXPECT_EQ(engine->force(1, fatal, kZ, kBox.data(), f, &e, nullptr), -2);
    EXPECT_TRUE(engine->dead());
    EXPECT_LT(engine->force(1, fine, kZ, kBox.data(), f, &e, nullptr), 0);
}

TEST(EnginePotential, WrapperPublishesValidatedEngineVariance)
{
    auto engine = openFake(1.0);
    ASSERT_NE(engine, nullptr);
    auto wrapper = pot::EnginePotential::wrap(engine);
    const double x[3] = {3, 0, 0};
    double f[3] = {}, e = 0, energy_noise = 1.0, force_noise = 0.0;
    wrapper.forceWithUncertainty(1, x, kZ, f, &e, &energy_noise, &force_noise,
                                 kBox.data());
    EXPECT_DOUBLE_EQ(e, 4.5);
    EXPECT_DOUBLE_EQ(energy_noise, 0.0);
    // The engine variance is the host force-noise channel.
    EXPECT_DOUBLE_EQ(force_noise, 0.25);

    const double bad[3] = {2.0e6, 0, 0};
    try {
        wrapper.forceWithUncertainty(1, bad, kZ, f, &e, &energy_noise,
                                     &force_noise, kBox.data());
        FAIL() << "expected EngineError";
    } catch (const pot::EngineError& error) {
        EXPECT_EQ(error.status(), 3);
        EXPECT_FALSE(error.fatal());
    }
}

TEST(EnginePotential, WrapperRejectsInvalidForceVariance)
{
    const double x[3] = {3, 0, 0};
    for (const double variance:
         {-0.25, std::numeric_limits<double>::quiet_NaN(),
          std::numeric_limits<double>::infinity()}) {
        auto engine = openFake(1.0, variance);
        ASSERT_NE(engine, nullptr);
        auto wrapper = pot::EnginePotential::wrap(engine);
        constexpr double kForce = -17.0;
        constexpr double kEnergy = 41.0;
        constexpr double kNoise = -3.0;
        double f[3];
        double e = kEnergy;
        double force_noise = kNoise;
        double energy_noise = kNoise;
        std::fill_n(f, 3, kForce);
        EXPECT_THROW(
            wrapper.forceWithUncertainty(1, x, kZ, f, &e, &energy_noise,
                                         &force_noise, kBox.data()),
            std::domain_error);
        EXPECT_DOUBLE_EQ(e, kEnergy);
        EXPECT_DOUBLE_EQ(force_noise, kNoise);
        EXPECT_DOUBLE_EQ(energy_noise, kNoise);
        for (const double value: f)
            EXPECT_DOUBLE_EQ(value, kForce);
        std::fill_n(f, 3, kForce);
        e = kEnergy;
        force_noise = kNoise;
        energy_noise = kNoise;
        EXPECT_THROW(
            wrapper.forceBatchWithUncertainty(1, 1, x, kZ, f, &e, &energy_noise,
                                              &force_noise, kBox.data()),
            std::domain_error);
        EXPECT_DOUBLE_EQ(e, kEnergy);
        EXPECT_DOUBLE_EQ(force_noise, kNoise);
        EXPECT_DOUBLE_EQ(energy_noise, kNoise);
        for (const double value: f)
            EXPECT_DOUBLE_EQ(value, kForce);
    }
}

TEST(EnginePotential, LaterSystemInvalidVarianceLeavesBatchOutputsUntouched)
{
    auto engine = openFake(1.0);
    ASSERT_NE(engine, nullptr);
    auto wrapper = pot::EnginePotential::wrap(engine);
    ASSERT_TRUE(wrapper.hasForceBatch());
    // System 0 is an ordinary spring. System 1 evaluates and reports a
    // negative force variance (first coordinate exactly 5.0e5).
    const double x[6] = {3.0, 0.0, 0.0, 5.0e5, 0.0, 0.0};
    constexpr double kEnergy = 41.0;
    constexpr double kForce = -17.0;
    constexpr double kNoise = -3.0;
    double forces[6];
    double energies[2];
    double force_noise[2];
    double energy_noise[2];
    std::fill_n(forces, 6, kForce);
    std::fill_n(energies, 2, kEnergy);
    std::fill_n(force_noise, 2, kNoise);
    std::fill_n(energy_noise, 2, kNoise);
    EXPECT_THROW(wrapper.forceBatchWithUncertainty(1, 2, x, kZ, forces,
                                                   energies, energy_noise,
                                                   force_noise, kBox.data()),
                 std::domain_error);
    for (const double value: forces)
        EXPECT_DOUBLE_EQ(value, kForce);
    for (const double value: energies)
        EXPECT_DOUBLE_EQ(value, kEnergy);
    for (const double value: force_noise)
        EXPECT_DOUBLE_EQ(value, kNoise);
    for (const double value: energy_noise)
        EXPECT_DOUBLE_EQ(value, kNoise);
}

TEST(EnginePotential, SingleCallRejectsNonPositiveAtomCount)
{
    auto engine = openFake(1.0);
    ASSERT_NE(engine, nullptr);
    auto wrapper = pot::EnginePotential::wrap(engine);
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -3.0;
    const double x[3] = {3, 0, 0};
    for (const long n: {0L, -1L}) {
        double forces[3];
        double energy = kEnergy;
        double force_noise = kNoise;
        double energy_noise = kNoise;
        std::fill_n(forces, 3, kForce);
        const auto state = engine->modelState();
        EXPECT_THROW(wrapper.forceWithUncertainty(n, x, kZ, forces, &energy,
                                                  &energy_noise, &force_noise,
                                                  kBox.data()),
                     std::invalid_argument);
        EXPECT_EQ(engine->modelState(), state);
        EXPECT_DOUBLE_EQ(energy, kEnergy);
        EXPECT_DOUBLE_EQ(force_noise, kNoise);
        EXPECT_DOUBLE_EQ(energy_noise, kNoise);
        for (const double value: forces)
            EXPECT_DOUBLE_EQ(value, kForce);
    }
    double energy = kEnergy;
    double force_noise = kNoise;
    double energy_noise = kNoise;
    const auto state = engine->modelState();
    EXPECT_THROW(
        wrapper.forceWithUncertainty(0, x, kZ, nullptr, &energy, &energy_noise,
                                     &force_noise, kBox.data()),
        std::invalid_argument);
    EXPECT_EQ(engine->modelState(), state);
    EXPECT_DOUBLE_EQ(energy, kEnergy);
    EXPECT_DOUBLE_EQ(force_noise, kNoise);
    EXPECT_DOUBLE_EQ(energy_noise, kNoise);
}

TEST(EnginePotential, BatchRejectsNonPositiveAtomCount)
{
    auto engine = openFake(1.0);
    ASSERT_NE(engine, nullptr);
    auto wrapper = pot::EnginePotential::wrap(engine);
    ASSERT_TRUE(wrapper.hasForceBatch());
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -3.0;
    const double x[3] = {3, 0, 0};
    for (const long n: {0L, -1L}) {
        double forces[3];
        double energy = kEnergy;
        double force_noise = kNoise;
        double energy_noise = kNoise;
        std::fill_n(forces, 3, kForce);
        EXPECT_THROW(wrapper.forceBatchWithUncertainty(
                         n, 1, x, kZ, forces, &energy, &energy_noise,
                         &force_noise, kBox.data()),
                     std::invalid_argument);
        EXPECT_EQ(engine->modelState(), 0u);
        EXPECT_DOUBLE_EQ(energy, kEnergy);
        EXPECT_DOUBLE_EQ(force_noise, kNoise);
        EXPECT_DOUBLE_EQ(energy_noise, kNoise);
        for (const double value: forces)
            EXPECT_DOUBLE_EQ(value, kForce);
    }
}

TEST(EnginePotential, BatchNullBoxIsForwardedAsNoCell)
{
    auto engine = openFake(1.5);
    ASSERT_NE(engine, nullptr);
    auto wrapper = pot::EnginePotential::wrap(engine);
    ASSERT_TRUE(wrapper.hasForceBatch());
    const double x[6] = {1, 0, 0, 0, 2, 0};
    double ref_f[6] = {};
    double ref_e = 0.0;
    double ref_var = 0.0;
    ASSERT_EQ(engine->force(2, x, kZ, nullptr, ref_f, &ref_e, &ref_var), 0);
    const auto state = engine->modelState();
    constexpr double kForce = -17.0;
    constexpr double kEnergy = 41.0;
    constexpr double kNoise = -3.0;
    double forces[6];
    double energy = kEnergy;
    double force_noise = kNoise;
    double energy_noise = kNoise;
    std::fill_n(forces, 6, kForce);
    wrapper.forceBatchWithUncertainty(2, 1, x, kZ, forces, &energy,
                                      &energy_noise, &force_noise, kBox.data());
    const auto with_box = lastFakeBatchPointers();
    ASSERT_TRUE(with_box.recorded);
    EXPECT_NE(with_box.boxes, nullptr);
    EXPECT_NE(with_box.boxes, kBox.data());
    std::fill_n(forces, 6, kForce);
    energy = kEnergy;
    force_noise = kNoise;
    energy_noise = kNoise;
    EXPECT_NO_THROW(wrapper.forceBatchWithUncertainty(
        2, 1, x, kZ, forces, &energy, &energy_noise, &force_noise, nullptr));
    const auto no_box = lastFakeBatchPointers();
    ASSERT_TRUE(no_box.recorded);
    EXPECT_EQ(no_box.boxes, nullptr);
    EXPECT_EQ(engine->modelState(), state + 2);
    EXPECT_DOUBLE_EQ(ref_var, 0.25);
    EXPECT_DOUBLE_EQ(energy, ref_e);
    EXPECT_DOUBLE_EQ(force_noise, ref_var);
    EXPECT_DOUBLE_EQ(energy_noise, 0.0);
    for (int i = 0; i < 6; ++i)
        EXPECT_DOUBLE_EQ(forces[i], ref_f[i]);
}

TEST(EnginePotential, BatchNullCallerPointersAreForwarded)
{
    auto engine = openFake(1.5);
    ASSERT_NE(engine, nullptr);
    auto wrapper = pot::EnginePotential::wrap(engine);
    ASSERT_TRUE(wrapper.hasForceBatch());
    const double x[6] = {1, 0, 0, 0, 2, 0};
    double forces[6];
    double energy = 41.0;
    std::fill_n(forces, 6, -17.0);

    wrapper.forceBatch(2, 1, x, kZ, forces, &energy, kBox.data());
    const auto both = lastFakeBatchPointers();
    ASSERT_TRUE(both.recorded);
    EXPECT_NE(both.forces, nullptr);
    EXPECT_NE(both.forces, forces);
    EXPECT_NE(both.energies, nullptr);
    EXPECT_NE(both.energies, &energy);
    EXPECT_NE(both.boxes, nullptr);
    EXPECT_NE(both.boxes, kBox.data());

    const double kept = energy;
    wrapper.forceBatch(2, 1, x, kZ, nullptr, &energy, nullptr);
    const auto no_forces = lastFakeBatchPointers();
    ASSERT_TRUE(no_forces.recorded);
    EXPECT_EQ(no_forces.forces, nullptr);
    EXPECT_NE(no_forces.energies, nullptr);
    EXPECT_NE(no_forces.energies, &energy);
    EXPECT_EQ(no_forces.boxes, nullptr);
    EXPECT_DOUBLE_EQ(energy, kept);

    std::fill_n(forces, 6, -17.0);
    wrapper.forceBatch(2, 1, x, kZ, forces, nullptr, kBox.data());
    const auto no_energy = lastFakeBatchPointers();
    ASSERT_TRUE(no_energy.recorded);
    EXPECT_EQ(no_energy.energies, nullptr);
    EXPECT_NE(no_energy.forces, nullptr);
    EXPECT_NE(no_energy.forces, forces);
    EXPECT_NE(no_energy.boxes, nullptr);
    EXPECT_NE(no_energy.boxes, kBox.data());
    for (int i = 0; i < 6; ++i)
        EXPECT_DOUBLE_EQ(forces[i], -1.5 * x[i]);
}

TEST(EnginePotential, BatchSurfaceMatchesSingleCallsAndSharesTheBox)
{
    auto engine = openFake(1.5);
    ASSERT_NE(engine, nullptr);
    ASSERT_TRUE(engine->hasBatch());
    auto wrapper = pot::EnginePotential::wrap(engine);
    ASSERT_TRUE(wrapper.hasForceBatch());
    const double x[12] = {1, 0, 0, 0, 1, 0, 2, 0, 0, 0, 2, 0};
    double fb[12] = {}, eb[2] = {}, force_noise[2] = {};
    wrapper.forceBatchWithUncertainty(2, 2, x, kZ, fb, eb, nullptr, force_noise,
                                      kBox.data());
    EXPECT_DOUBLE_EQ(force_noise[0], 0.25);
    EXPECT_DOUBLE_EQ(force_noise[1], 0.25);
    for (int s = 0; s < 2; ++s) {
        double f[6] = {}, e = 0.0;
        ASSERT_EQ(engine->force(2, x + 6 * s, kZ, kBox.data(), f, &e, nullptr),
                  0);
        EXPECT_EQ(e, eb[s]);
        for (int i = 0; i < 6; ++i)
            EXPECT_EQ(f[i], fb[6 * s + i]);
    }
}

TEST(EnginePotential, ModelStateCountsEvaluationsAndHintsAreAccepted)
{
    auto engine = openFake(1.0);
    ASSERT_NE(engine, nullptr);
    EXPECT_EQ(engine->modelState(), 0u);
    const double x[3] = {1, 0, 0};
    double f[3], e;
    ASSERT_EQ(engine->force(1, x, kZ, kBox.data(), f, &e, nullptr), 0);
    ASSERT_EQ(engine->force(1, x, kZ, kBox.data(), f, &e, nullptr), 0);
    EXPECT_EQ(engine->modelState(), 2u);
    std::string err;
    EXPECT_EQ(engine->hint({1, 2, 3, 4, 5, 6, 7, 8}, err), 0) << err;
    EXPECT_NE(engine->hint({}, err), 0);
    EXPECT_NE(err.find("empty hint"), std::string::npos) << err;
}

#ifdef _OPENMP
TEST(EnginePotential, ForceAndBatchIsolateOracleOpenMpTeamFromLinalgThreads)
{
    ASSERT_FALSE(fakeLibrary().empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    auto engine = openFake(999.0, /*variance=*/0.25, /*threads=*/3);
    ASSERT_NE(engine, nullptr);
    EXPECT_EQ(engine->threadCount(), 3);
    const int saved_linalg = gpr::linalg::configuredLinalgThreads();
    gpr::linalg::configureLinalgThreads(4);
    ASSERT_EQ(omp_get_max_threads(), 4);

    const double x[6] = {1.0, 0.0, 0.0, 0.0, 2.0, 0.0};
    double f[6] = {};
    double e = 0.0, observed_omp = 0.0;
    const char* prior_omp_raw = std::getenv("OMP_NUM_THREADS");
    const std::string prior_omp =
        prior_omp_raw != nullptr ? prior_omp_raw : std::string();
    std::array<unsigned char, sizeof f + sizeof e + sizeof observed_omp>
        reference{};
    for (const char* exported: {"1", "2", "4", "8"}) {
        ASSERT_EQ(setenv("OMP_NUM_THREADS", exported, 1), 0);
        std::memset(f, 0, sizeof f);
        e = 0.0;
        observed_omp = 0.0;
        ASSERT_EQ(engine->force(2, x, kZ, kBox.data(), f, &e, &observed_omp),
                  0);
        EXPECT_DOUBLE_EQ(observed_omp, 33.0);
        std::array<unsigned char, sizeof f + sizeof e + sizeof observed_omp>
            bytes{};
        std::memcpy(bytes.data(), f, sizeof f);
        std::memcpy(bytes.data() + sizeof f, &e, sizeof e);
        std::memcpy(bytes.data() + sizeof f + sizeof e, &observed_omp,
                    sizeof observed_omp);
        if (exported[0] == '1')
            reference = bytes;
        else
            EXPECT_EQ(bytes, reference);
        EXPECT_EQ(omp_get_max_threads(), 4);
    }
    if (prior_omp_raw != nullptr)
        setenv("OMP_NUM_THREADS", prior_omp.c_str(), 1);
    else
        unsetenv("OMP_NUM_THREADS");

    double fb[6] = {}, eb[1] = {}, vb[1] = {};
    ASSERT_EQ(engine->forceBatch(1, 2, x, kZ, kBox.data(), fb, eb, vb), 0);
    EXPECT_DOUBLE_EQ(vb[0], 33.0);
    EXPECT_EQ(omp_get_max_threads(), 4);

    EXPECT_THROW(engine->setThreadCount(0), std::invalid_argument);
    engine->setThreadCount(2);
    EXPECT_EQ(engine->threadCount(), 2);
    gpr::linalg::configureLinalgThreads(saved_linalg);
}
#endif

TEST(Sha256, MatchesTheFipsVectors)
{
    EXPECT_EQ(
        gpr::sha256Hex("", 0),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(
        gpr::sha256Hex("abc", 3),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string two_blocks =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    EXPECT_EQ(
        gpr::sha256Hex(two_blocks.data(), two_blocks.size()),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    const std::string million(1000000, 'a');
    EXPECT_EQ(
        gpr::sha256Hex(million.data(), million.size()),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(Sha256, HashesAFileAndReportsAnUnreadableOne)
{
    const std::string path = ::testing::TempDir() + "/sha256_probe.bin";
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        ASSERT_NE(f, nullptr);
        std::fwrite("abc", 1, 3, f);
        std::fclose(f);
    }
    EXPECT_EQ(
        gpr::sha256File(path),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_TRUE(gpr::sha256File(path + ".missing").empty());
}
