// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

#include "gpr/potentials/ActiveGprModelPotential.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "gpr/potentials/GprModelPotential.h"
#include "gpr/potentials/RgpotFactory.h"
#ifdef USE_RGMIN
#include "gpr/optimization/RgminStep.h"
#endif
#ifdef RGPOT_HAS_UMA
#include "rgpot/UmaPot/UmaPot.hpp"
#endif
#if defined(RGPOT_HAS_UMA) || defined(RGPOT_HAS_METATOMIC)
#include <ATen/Parallel.h>
#endif

#ifdef USE_CAPNP
#include <capnp/serialize.h>

#include "rgpot/rpc/Potentials.capnp.h"
#endif

namespace {
const double cell[9] = {20, 0, 0, 0, 20, 0, 0, 0, 20};
const int species[2] = {78, 78};

class CountingOracle final : public rgpot::PotentialBase {
public:
    CountingOracle() : rgpot::PotentialBase(rgpot::PotType::UNKNOWN) {}

    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) override
    {
        ++calls;
        auto forces = rgpot::types::AtomMatrix::Zero(positions.rows(), 3);
        for (std::size_t i = 0; i < forces.size(); ++i)
            forces.data()[i] = 0.25;
        return {3.0, std::move(forces), 0.0};
    }

    int calls = 0;
};

TEST(RgpotFactory, SharedCatalogIncludesNativeAliases)
{
    EXPECT_TRUE(pot::rgpotBackendAvailable("morse"));
    EXPECT_TRUE(pot::rgpotBackendAvailable("morse_pt"));
    EXPECT_TRUE(pot::rgpotBackendAvailable("lj_cluster"));
    EXPECT_EQ(pot::canonicalRgpotName("ljcluster"), "lj_cluster");
    EXPECT_EQ(pot::canonicalRgpotName("gfn1"), "xtb");
    pot::RgpotRequest request;
    request.potential = "not_a_potential";
    EXPECT_THROW(pot::makeRgpotPotential(request), std::invalid_argument);
    for (const auto& backend: pot::rgpotBackends()) {
        if (!backend.compiled) {
            request.potential = backend.name;
            EXPECT_THROW(pot::makeRgpotPotential(request),
                         std::invalid_argument);
        }
    }
}

TEST(RgpotFactory, SavedCapiModelMatchesCheckedPrediction)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    auto config = gpr_model_config_defaults();
    config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    const double training_positions[12] = {0, 0, 0, 1, 0, 0,
                                           0, 0, 0, 2, 0, 0};
    const double energies[2] = {0, 1};
    const double gradients[12] = {0, 0, 0, 0, 0, 0,
                                  0, 0, 0, 1, 0, 0};
    ASSERT_EQ(gpr_model_train_checked(model, training_positions, 12, energies,
                                      2, gradients, 12, 2, 6),
              GPR_SUCCESS)
        << gpr_last_error();

    const auto path =
        std::filesystem::temp_directory_path() / "gpridge-model-parity.gpr";
    ASSERT_EQ(gpr_model_save(model, path.c_str()), GPR_SUCCESS)
        << gpr_last_error();
    pot::RgpotRequest request;
    request.potential = "gpr_model";
    request.model_path = path.string();
    auto plain = pot::makeRgpotPotential(request);
    pot::GprModelPotential potential(path.string());
    rgpot::types::AtomMatrix query{{0, 0, 0}, {1.5, 0, 0}};
    double energy = 0;
    double energy_variance = 0;
    double gradient[6]{};
    double gradient_variance[6]{};
    ASSERT_EQ(gpr_model_predict_full_checked(
                  model, query.data(), query.size(), &energy, gradient, 6,
                  &energy_variance, gradient_variance, 6, 6),
              GPR_SUCCESS);
    const auto actual = potential.predict(query);
    const std::vector<int> atomic_numbers = {1, 1};
    std::array<std::array<double, 3>, 3> query_cell{};
    const auto [plain_energy, plain_forces, plain_variance] =
        (*plain)(query, atomic_numbers, query_cell);
    const double tolerance =
        std::numeric_limits<double>::epsilon() * static_cast<double>(4096);
    EXPECT_NEAR(actual.energy, energy, tolerance);
    EXPECT_NEAR(actual.energy_variance, energy_variance, tolerance);
    EXPECT_NEAR(plain_energy, energy, tolerance);
    EXPECT_NEAR(plain_variance, energy_variance, tolerance);
    for (std::size_t i = 0; i < query.size(); ++i) {
        EXPECT_NEAR(actual.forces.data()[i], -gradient[i], tolerance);
        EXPECT_NEAR(actual.force_variances.data()[i], gradient_variance[i],
                    tolerance);
        EXPECT_NEAR(plain_forces.data()[i], -gradient[i], tolerance);
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

TEST(RgpotFactory, ActiveSavedModelQueriesOnForceVariance)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    auto model_config = gpr_model_config_defaults();
    model_config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(model, &model_config, atoms), GPR_SUCCESS);
    const double positions[12] = {0, 0, 0, 1, 0, 0,
                                  0, 0, 0, 2, 0, 0};
    const double energies[2] = {0, 1};
    const double gradients[12] = {};
    ASSERT_EQ(gpr_model_train_checked(model, positions, 12, energies, 2,
                                      gradients, 12, 2, 6),
              GPR_SUCCESS);
    const auto path =
        std::filesystem::temp_directory_path() / "gpridge-active-model.gpr";
    ASSERT_EQ(gpr_model_save(model, path.c_str()), GPR_SUCCESS);
    auto oracle = std::make_shared<CountingOracle>();
    pot::ActiveGprModelPotential::Config active_config;
    active_config.force_variance_threshold =
        std::numeric_limits<double>::min();
    pot::ActiveGprModelPotential active(path.string(), oracle, active_config);
    rgpot::types::AtomMatrix query{{0, 0, 0}, {1.5, 0, 0}};
    const std::vector<int> atomic_numbers = {1, 1};
    std::array<std::array<double, 3>, 3> query_cell{};
    const auto prior = active.predict(query);
    const auto [energy, forces, variance] =
        active(query, atomic_numbers, query_cell);
    const auto posterior = active.predict(query);
    EXPECT_EQ(oracle->calls, 1);
    EXPECT_EQ(active.oracleCalls(), 1u);
    EXPECT_DOUBLE_EQ(energy, 3.0);
    EXPECT_DOUBLE_EQ(variance, 0.0);
    EXPECT_NE(posterior.energy, prior.energy);
    for (std::size_t i = 0; i < forces.size(); ++i)
        EXPECT_DOUBLE_EQ(forces.data()[i], 0.25);
    auto quiet_oracle = std::make_shared<CountingOracle>();
    const auto quiet =
        pot::ActiveGprModelPotential::Config::defaults()
            .with_energy_variance_threshold(
                std::numeric_limits<double>::max())
            .with_force_variance_threshold(std::numeric_limits<double>::max());
    pot::ActiveGprModelPotential quiet_active(path.string(), quiet_oracle,
                                              quiet);
    const auto before_quiet = quiet_active.predict(query);
    const auto [quiet_energy, quiet_forces, quiet_variance] =
        quiet_active(query, atomic_numbers, query_cell);
    const auto after_quiet = quiet_active.predict(query);
    EXPECT_EQ(quiet_oracle->calls, 0);
    EXPECT_EQ(quiet_active.oracleCalls(), 0u);
    EXPECT_DOUBLE_EQ(after_quiet.energy, before_quiet.energy);
    EXPECT_DOUBLE_EQ(quiet_energy, before_quiet.energy);
    EXPECT_EQ(quiet_forces.rows(), query.rows());
    EXPECT_GT(quiet_variance, 0.0);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

#ifdef USE_RGMIN
TEST(RgpotFactory, RgminMinimizesThroughPlainRgpotPotential)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    auto model_config = gpr_model_config_defaults();
    model_config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(model, &model_config, atoms), GPR_SUCCESS);
    const double positions[12] = {
        0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0,
    };
    const double energies[2] = {0, 0.5};
    const double gradients[12] = {
        0, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0,
    };
    ASSERT_EQ(gpr_model_train_checked(model, positions, 12, energies, 2,
                                      gradients, 12, 2, 6),
              GPR_SUCCESS)
        << gpr_last_error();
    const char* requested_path = std::getenv("GPRIDGE_TEST_MODEL_OUT");
    const auto path = requested_path != nullptr
                          ? std::filesystem::path(requested_path)
                          : std::filesystem::temp_directory_path() /
                                "gpridge-rgmin-model.gpr";
    ASSERT_EQ(gpr_model_save(model, path.c_str()), GPR_SUCCESS);
    pot::GprModelPotential potential(path.string());
    const std::vector<int> atomic_numbers = {1, 1};
    std::array<std::array<double, 3>, 3> query_cell{};
    Eigen::VectorXd coordinates(6);
    coordinates << 0, 0, 0, 1.5, 0, 0;
    rgpot::types::AtomMatrix initial(2, 3);
    std::copy_n(coordinates.data(), 6, initial.data());
    const double initial_energy =
        std::get<0>(potential(initial, atomic_numbers, query_cell));
    gpr::optim::RgminStep optimizer;
    int accepted_steps = 0;
    for (int iteration = 0; iteration < 24; ++iteration) {
        rgpot::types::AtomMatrix geometry(2, 3);
        std::copy_n(coordinates.data(), 6, geometry.data());
        auto result = potential(geometry, atomic_numbers, query_cell);
        Eigen::Map<const Eigen::VectorXd> force(
            std::get<1>(result).data(), 6);
        if (!optimizer.step(coordinates, -force, 0.2, 0.05)) break;
        ++accepted_steps;
    }
    rgpot::types::AtomMatrix final_geometry(2, 3);
    std::copy_n(coordinates.data(), 6, final_geometry.data());
    const double final_energy =
        std::get<0>(potential(final_geometry, atomic_numbers, query_cell));
    EXPECT_GT(accepted_steps, 0);
    EXPECT_LT(final_energy, initial_energy);
    if (requested_path == nullptr) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}
#endif

#ifdef RGPOT_HAS_UMA
TEST(RgpotFactory, UmaAdvertisesItsNativeBatchEntryPoint)
{
    rgpot::UmaConfig config;
    config.model_path = "unloaded.pt2";
    rgpot::UmaPot backend(config);
    EXPECT_TRUE(backend.caps().batched);
}
#endif

#ifdef USE_CAPNP
std::vector<unsigned char> configBytes(capnp::MessageBuilder& message)
{
    const auto words = capnp::messageToFlatArray(message);
    const auto bytes = words.asBytes();
    return {bytes.begin(), bytes.end()};
}

#ifdef GPR_SCHEMA_HAS_MORSE_CONFIG
TEST(RgpotFactory, MorseConfigurationMatchesAnalyticEnergyAndForces)
{
    capnp::MallocMessageBuilder message;
    auto params = message.initRoot<::PotentialConfig>().initMorse();
    params.setDe(2.0);
    params.setA(0.8);
    params.setRe(3.1);
    params.setCutoff(5.0);
    pot::RgpotRequest request;
    request.potential = "morse_pt";
    request.config = configBytes(message);
    std::shared_ptr<rgpot::PotentialBase> backend =
        pot::makeRgpotPotential(request);
    auto potential = pot::PotentialWrapper::from_rgpot(backend);
    for (double r: {2.8, 3.1, 4.0, 5.1}) {
        const double positions[] = {0, 0, 0, r, 0, 0};
        double force[6]{}, energy = 0, noise = -1;
        potential.force(2, positions, species, force, &energy, &noise, cell);
        const double t = std::exp(-0.8 * (r - 3.1));
        const double tc = std::exp(-0.8 * (5.0 - 3.1));
        const double expected_energy =
            r < 5 ? 2 * ((1 - t) * (1 - t) - (1 - tc) * (1 - tc)) : 0;
        const double expected_force = r < 5 ? 3.2 * t * (1 - t) : 0;
        EXPECT_NEAR(energy, expected_energy, 2e-13);
        EXPECT_NEAR(force[0], expected_force, 2e-13);
        EXPECT_NEAR(force[3], -expected_force, 2e-13);
        EXPECT_DOUBLE_EQ(force[1], 0);
        EXPECT_DOUBLE_EQ(force[2], 0);
        EXPECT_DOUBLE_EQ(noise, 0);
    }
}
#endif

TEST(RgpotFactory, RejectsMismatchedAndMalformedConfiguration)
{
    capnp::MallocMessageBuilder message;
    message.initRoot<::PotentialConfig>().initCpmd();
    pot::RgpotRequest request;
    request.potential = "lj";
    request.config = configBytes(message);
    EXPECT_THROW(pot::makeRgpotPotential(request), std::invalid_argument);
    request.config.pop_back();
    EXPECT_THROW(pot::makeRgpotPotential(request), std::invalid_argument);
#ifdef GPR_SCHEMA_HAS_MORSE_CONFIG
    request.config.clear();
    request.potential = "morse";
    message.getRoot<::PotentialConfig>().getMorse().setCutoff(-1);
    request.config = configBytes(message);
    EXPECT_THROW(pot::makeRgpotPotential(request), std::invalid_argument);
#endif
}

#ifdef GPR_SCHEMA_HAS_XTB_CONFIG
TEST(RgpotFactory, RejectsAnXtbAliasThatChangesTheConfiguredMethod)
{
    capnp::MallocMessageBuilder message;
    message.initRoot<::PotentialConfig>().initXtb().setMethod("gfn1");
    pot::RgpotRequest request;
    request.potential = "gfn2";
    request.config = configBytes(message);
    EXPECT_THROW(pot::applyRgpotConfig(request), std::invalid_argument);
    request.potential = "gfn1";
    EXPECT_NO_THROW(pot::applyRgpotConfig(request));
    request.potential = "xtb";
    EXPECT_NO_THROW(pot::applyRgpotConfig(request));
}
#endif

#if defined(GPR_SCHEMA_HAS_CP2K_CONFIG) && defined(RGPOT_HAS_CP2K)
TEST(RgpotFactory, Cp2kReadsItsNativeArmAndNamesAMissingShim)
{
    ASSERT_TRUE(pot::rgpotBackendAvailable("cp2k"));
    EXPECT_EQ(pot::canonicalRgpotName("cp2k"), "cp2k");
    capnp::MallocMessageBuilder message;
    auto cp2k = message.initRoot<::PotentialConfig>().initCp2k();
    cp2k.setEnginePath("/nonexistent/libcp2kc_rgpot.so");
    pot::RgpotRequest request;
    request.potential = "cpmd";
    request.config = configBytes(message);
    EXPECT_THROW(pot::makeRgpotPotential(request), std::invalid_argument);
    // The arm reaches CP2KPot, which reports the shim it could not load
    // instead of failing at the first force call.
    ::unsetenv("CP2KC_LIBRARY");
    ::unsetenv("RGPOT_CP2K_ENGINE");
    request.potential = "cp2k";
    try {
        pot::makeRgpotPotential(request);
        FAIL() << "CP2KPot loaded a shim from a nonexistent path";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("CP2K unavailable"),
                  std::string::npos)
            << error.what();
    }
}
#endif

#if (defined(RGPOT_HAS_UMA) || defined(RGPOT_HAS_METATOMIC)) && defined(GPR_SCHEMA_HAS_UMA_CONFIG)
TEST(RgpotFactory, TensorRuntimeUsesConfiguredCountsAndAcceptsRepeatedSetup)
{
    capnp::MallocMessageBuilder message;
    auto config = message.initRoot<::PotentialConfig>().initUma();
    config.setIntraopThreads(2);
    config.setInteropThreads(1);
    pot::RgpotRequest request;
    request.potential = "uma";
    request.config = configBytes(message);
    pot::configureRgpotRuntime(request);
    EXPECT_EQ(at::get_num_threads(), 2);
    EXPECT_EQ(at::get_num_interop_threads(), 1);
    EXPECT_NO_THROW(pot::configureRgpotRuntime(request));
    config.setIntraopThreads(0);
    request.config = configBytes(message);
    pot::configureRgpotRuntime(request);
    EXPECT_EQ(at::get_num_threads(), 2);
    request.config.clear();
    pot::configureRgpotRuntime(request);
    EXPECT_EQ(at::get_num_threads(), 1);
}
#endif

#ifdef GPR_SCHEMA_HAS_UMA_CONFIG
TEST(RgpotFactory, ExplicitOverridesReachTheEngineMessage)
{
    capnp::MallocMessageBuilder message;
    auto config = message.initRoot<::PotentialConfig>().initUma();
    config.setModelPath("file.pt2");
    config.setDevice("cuda:1");
    config.setCharge(2);
    config.setSpin(3);
    pot::RgpotRequest request;
    request.potential = "omol";
    request.model_path = "cli.pt2";
    request.charge = 0;
    request.overrides = {"model_path", "charge"};
    request.config = configBytes(message);
    pot::applyRgpotConfig(request);
    EXPECT_EQ(request.model_path, "cli.pt2");
    EXPECT_EQ(request.device, "cuda:1");
    EXPECT_EQ(request.charge, 0);
    EXPECT_EQ(request.spin, 3);
    const auto native =
        pot::potentialConfigArm(request.config, request.potential);
    std::vector<capnp::word> words(native.size() / sizeof(capnp::word));
    std::memcpy(words.data(), native.data(), native.size());
    capnp::FlatArrayMessageReader reader(
        kj::arrayPtr(words.data(), words.size()));
    auto uma = reader.getRoot<::UmaParams>();
    EXPECT_EQ(std::string(uma.getModelPath().cStr()), "cli.pt2");
    EXPECT_EQ(uma.getCharge(), 0);
    EXPECT_EQ(uma.getSpin(), 3);
    EXPECT_EQ(std::string(uma.getDevice().cStr()), "cuda:1");
}
#endif
#ifdef RGPOT_HAS_METATOMIC
TEST(RgpotFactory, ExplicitModelExtrasMatchNativeAndEngineConfiguration)
{
    capnp::MallocMessageBuilder message;
    auto config = message.initRoot<::PotentialConfig>().initMetatomic();
    config.setModelPath("file.pt");
    pot::RgpotRequest request;
    request.potential = "metatomic";
    request.config = configBytes(message);
    request.task_name = "custom-head";
    request.charge = -1;
    request.spin = 3;
    request.overrides = {"task_name", "charge", "spin"};
    pot::applyRgpotConfig(request);
    const auto native = pot::makeRgpotMetatomicConfig(request);
    EXPECT_EQ(native.task_name, "custom-head");
    EXPECT_EQ(native.charge, -1);
    EXPECT_EQ(native.spin, 3);
}
#endif

#endif

class CountingPotential : public rgpot::PotentialBase {
public:
    explicit CountingPotential(bool batch)
        : rgpot::PotentialBase(rgpot::PotType::LJ), batch_(batch)
    {
    }
    int scalar_calls = 0;
    int batch_calls = 0;
    rgpot::PotCaps caps() const noexcept override
    {
        return {.batched = batch_};
    }
    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions, const std::vector<int>&,
        const std::array<std::array<double, 3>, 3>&) override
    {
        ++scalar_calls;
        auto forces = positions;
        for (std::size_t i = 0; i < positions.rows(); ++i)
            for (std::size_t d = 0; d < 3; ++d)
                forces(i, d) = -positions(i, d);
        return {7.0, forces, 0.25};
    }
    void forceBatch(const rgpot::ForceBatch& batch) override
    {
        ++batch_calls;
        for (std::size_t i = 0; i < batch.nSystems; ++i) {
            batch.out[i].energy = 7.0;
            batch.out[i].variance = 0.25;
            for (std::size_t j = 0; j < 3 * batch.in[i].nAtoms; ++j)
                batch.out[i].F[j] = -batch.in[i].pos[j];
        }
    }

private:
    bool batch_;
};

TEST(RgpotFactory, ErasedOwnershipKeepsBatchDispatchAndBothNoiseChannels)
{
    for (bool native_batch: {false, true}) {
        auto backend = std::make_shared<CountingPotential>(native_batch);
        auto wrapper = pot::PotentialWrapper::from_rgpot(
            std::static_pointer_cast<rgpot::PotentialBase>(backend));
        const double positions[12] = {0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6};
        double forces[12]{}, energy[2]{}, enoise[2]{}, fnoise[2]{1, 1};
        ASSERT_TRUE(wrapper.hasForceBatchWithUncertainty());
        wrapper.forceBatchWithUncertainty(2, 2, positions, species, forces,
                                          energy, enoise, fnoise, cell);
        EXPECT_EQ(backend->batch_calls, native_batch ? 1 : 0);
        EXPECT_EQ(backend->scalar_calls, native_batch ? 0 : 2);
        for (int i = 0; i < 12; ++i)
            EXPECT_DOUBLE_EQ(forces[i], -positions[i]);
        for (int i = 0; i < 2; ++i) {
            EXPECT_DOUBLE_EQ(energy[i], 7);
            EXPECT_DOUBLE_EQ(enoise[i], 0.25);
            EXPECT_DOUBLE_EQ(fnoise[i], 0);
        }
    }
}

struct Concurrency {
    std::atomic<int> active{0};
    std::atomic<int> maximum{0};
};
class SerialPotential : public CountingPotential {
public:
    explicit SerialPotential(Concurrency& state)
        : CountingPotential(false), state_(state)
    {
    }
    rgpot::PotCaps caps() const noexcept override
    {
        return {.reentrancy = rgpot::Reentrancy::ProcessSerial};
    }
    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions,
        const std::vector<int>& types,
        const std::array<std::array<double, 3>, 3>& box) override
    {
        const int active = ++state_.active;
        int maximum = state_.maximum;
        while (maximum < active &&
               !state_.maximum.compare_exchange_weak(maximum, active)) { }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        auto result = CountingPotential::operator()(positions, types, box);
        --state_.active;
        return result;
    }

private:
    Concurrency& state_;
};

class SerialInstancePotential : public SerialPotential {
public:
    using SerialPotential::SerialPotential;
    rgpot::PotCaps caps() const noexcept override
    {
        return {.reentrancy = rgpot::Reentrancy::PerInstance};
    }
};

TEST(RgpotFactory, SharedBackendAliasesKeepTheSameInstanceLock)
{
    Concurrency state;
    std::barrier start(2);
    std::shared_ptr<rgpot::PotentialBase> backend =
        std::make_shared<SerialInstancePotential>(state);
    auto first_wrapper = pot::PotentialWrapper::from_rgpot(backend);
    auto second_wrapper = pot::PotentialWrapper::from_rgpot(backend);
    auto run = [&](pot::PotentialWrapper& wrapper) {
        double positions[6]{}, forces[6]{}, energy = 0;
        start.arrive_and_wait();
        for (int i = 0; i < 20; ++i)
            wrapper.force(2, positions, species, forces, &energy, nullptr,
                          cell);
    };
    std::thread first(run, std::ref(first_wrapper));
    std::thread second(run, std::ref(second_wrapper));
    first.join();
    second.join();
    EXPECT_EQ(state.maximum.load(), 1);
    EXPECT_EQ(state.active.load(), 0);
}

TEST(RgpotFactory, ProcessSerialCapabilitySerializesSeparateInstances)
{
    Concurrency state;
    std::barrier start(2);
    auto run = [&] {
        std::shared_ptr<rgpot::PotentialBase> backend =
            std::make_shared<SerialPotential>(state);
        auto wrapper = pot::PotentialWrapper::from_rgpot(backend);
        double positions[6]{}, forces[6]{}, energy = 0;
        start.arrive_and_wait();
        for (int i = 0; i < 20; ++i)
            wrapper.force(2, positions, species, forces, &energy, nullptr,
                          cell);
    };
    std::thread first(run), second(run);
    first.join();
    second.join();
    EXPECT_EQ(state.maximum.load(), 1);
    EXPECT_EQ(state.active.load(), 0);
}
}  // namespace
