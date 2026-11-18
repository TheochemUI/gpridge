// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "gpr/capi/gpr_optim_c.h"
#include "rgpot/ExternalPot/external_potentials.h"

extern "C" int rgpot_md_session_engine_create(
    const void* spec, std::size_t spec_len, const char* options,
    rgpot_md_session_ops* ops, void** ctx, std::size_t* n_atoms, char* err,
    std::size_t err_len);

namespace {

std::filesystem::path saveModel()
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    if (atoms == nullptr) throw std::runtime_error(gpr_last_error());
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    if (model == nullptr) throw std::runtime_error(gpr_last_error());
    auto config = gpr_model_config_defaults();
    config.max_iter = 1;
    if (gpr_model_init(model, &config, atoms) != GPR_SUCCESS)
        throw std::runtime_error(gpr_last_error());
    const double positions[12] = {0, 0, 0, 1, 0, 0,
                                  0, 0, 0, 2, 0, 0};
    const double energies[2] = {0, 1};
    const double gradients[12]{};
    if (gpr_model_train_checked(model, positions, 12, energies, 2, gradients,
                                12, 2, 6) != GPR_SUCCESS)
        throw std::runtime_error(gpr_last_error());
    const auto path = std::filesystem::temp_directory_path() /
                      "gpridge-md-session-model.gpr";
    if (gpr_model_save(model, path.c_str()) != GPR_SUCCESS)
        throw std::runtime_error(gpr_last_error());
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
    return path;
}

std::string specification(const std::filesystem::path& model,
                          double force_threshold)
{
    const char* oracle = std::getenv("GPR_FAKE_ENGINE_LIBRARY");
    if (oracle == nullptr) throw std::runtime_error("fake engine path missing");
    std::ostringstream threshold;
    threshold << std::setprecision(std::numeric_limits<double>::max_digits10)
              << force_threshold;
    return "rgpot-md-session-v1\n"
           "mode=standard\n"
           "n_atoms=2\n"
           "masses_amu=1,4\n"
           "atomic_numbers=1,1\n"
           "box_angstrom=20,0,0,0,20,0,0,0,20\n"
           "model=" +
           model.string() + "\noracle_engine=" + oracle +
           "\nforce_variance_threshold_ev2_per_a2=" + threshold.str() + "\n";
}

std::string longStrideSpecification(const std::filesystem::path& model,
                                    double flow_threshold,
                                    bool rescale_energy = false)
{
    std::string spec = specification(model, 0.0);
    const std::size_t mode = spec.find("mode=standard");
    spec.replace(mode, std::string("mode=standard").size(),
                 "mode=long_stride");
    std::ostringstream threshold;
    threshold << std::setprecision(std::numeric_limits<double>::max_digits10)
              << flow_threshold;
    spec += "stride_microsteps=3\n"
            "flow_variance_threshold=" +
            threshold.str() +
            "\nflow_length_scale=10\n"
            "flow_signal_variance=1\n"
            "flow_noise_variance=" +
            std::to_string(std::numeric_limits<double>::epsilon()) +
            "\nenergy_rescale=" +
            (rescale_energy ? "true\n" : "false\n");
    return spec;
}

struct DirectSession {
    void* context = nullptr;
    rgpot_md_session_ops operations{};
    std::size_t atoms = 0;
    DirectSession() = default;
    DirectSession(const DirectSession&) = delete;
    DirectSession& operator=(const DirectSession&) = delete;
    DirectSession(DirectSession&& other) noexcept
        : context(other.context),
          operations(other.operations),
          atoms(other.atoms)
    {
        other.context = nullptr;
    }
    ~DirectSession()
    {
        if (context != nullptr) operations.destroy(context);
    }
};

DirectSession createDirect(const std::string& spec)
{
    DirectSession session;
    char error[512]{};
    if (rgpot_md_session_engine_create(
            spec.data(), spec.size(), nullptr, &session.operations,
            &session.context, &session.atoms, error, sizeof error) != 0)
        throw std::runtime_error(error);
    return session;
}

void initialize(DirectSession& session)
{
    const double positions[6] = {0, 0, 0, 1.5, 0, 0};
    const double velocities[6] = {0.1, 0, 0, -0.025, 0, 0};
    char error[512]{};
    ASSERT_EQ(session.operations.set_positions(
                  session.context, positions, 6, error, sizeof error),
              0)
        << error;
    ASSERT_EQ(session.operations.set_velocities(
                  session.context, velocities, 6, error, sizeof error),
              0)
        << error;
}

std::uint64_t oracleCalls(DirectSession& session)
{
    double force_variances[6]{};
    std::uint64_t calls = 0;
    char error[512]{};
    if (session.operations.get_uncertainty(
            session.context, force_variances, 6, nullptr, &calls, error,
            sizeof error) != 0)
        throw std::runtime_error(error);
    return calls;
}

struct PublicSession {
    rgpot_md_session* value = nullptr;
    PublicSession() = default;
    PublicSession(const PublicSession&) = delete;
    PublicSession& operator=(const PublicSession&) = delete;
    PublicSession(PublicSession&& other) noexcept : value(other.value)
    {
        other.value = nullptr;
    }
    ~PublicSession()
    {
        if (value != nullptr) rgpot_md_session_destroy(value);
    }
};

PublicSession createPublic(const std::string& spec)
{
    char error[512]{};
    PublicSession session;
    session.value = rgpot_md_session_create(
        "gpridge", nullptr, spec.data(), spec.size(), nullptr, error,
        sizeof error);
    if (session.value == nullptr) throw std::runtime_error(error);
    return session;
}

void initialize(rgpot_md_session* session)
{
    const double positions[6] = {0, 0, 0, 1.5, 0, 0};
    const double velocities[6] = {0.1, 0, 0, -0.025, 0, 0};
    char error[512]{};
    ASSERT_EQ(rgpot_md_session_set_positions(session, positions, 6, error,
                                             sizeof error),
              0)
        << error;
    ASSERT_EQ(rgpot_md_session_set_velocities(session, velocities, 6, error,
                                              sizeof error),
              0)
        << error;
}

TEST(MdSessionEngine, ExposesExactActiveUncertaintyAndOracleCount)
{
    const auto model = saveModel();
    DirectSession session = createDirect(
        specification(model, std::numeric_limits<double>::min()));
    EXPECT_EQ(session.atoms, 2u);
    EXPECT_GE(session.operations.struct_size, sizeof(rgpot_md_session_ops));
    ASSERT_NE(session.operations.get_uncertainty, nullptr);
    const double positions[6] = {0, 0, 0, 1.5, 0, 0};
    const double velocities[6]{};
    char error[512]{};
    ASSERT_EQ(session.operations.set_positions(
                  session.context, positions, 6, error, sizeof error),
              0)
        << error;
    ASSERT_EQ(session.operations.set_velocities(
                  session.context, velocities, 6, error, sizeof error),
              0)
        << error;
    double energy_variance = 0.0;
    double force_variances[6]{};
    std::uint64_t oracle_calls = 0;
    ASSERT_EQ(session.operations.get_uncertainty(
                  session.context, force_variances, 6, &energy_variance,
                  &oracle_calls, error, sizeof error),
              0)
        << error;
    EXPECT_GE(oracle_calls, 1u);
    EXPECT_DOUBLE_EQ(energy_variance, 0.0);
    for (double variance: force_variances)
        EXPECT_DOUBLE_EQ(variance, 0.0);
    std::error_code ignored;
    std::filesystem::remove(model, ignored);
}

TEST(MdSessionEngine, EngineNameAndFixedSeedProjectedBaoabAreDeterministic)
{
    const auto model = saveModel();
    const std::string spec = specification(model, 0.0);
    PublicSession first = createPublic(spec);
    PublicSession second = createPublic(spec);
    initialize(first.value);
    initialize(second.value);
    const double plane_point[6] = {0, 0, 0, 1.5, 0, 0};
    const double plane_normal[6] = {1, 0, 0, -1, 0, 0};
    const double wall_point[6] = {0, 0, -0.001, 0, 0, 0};
    const double wall_normal[6] = {0, 0, 1, 0, 0, 0};
    std::uint64_t first_hits = 0, second_hits = 0;
    char error[512]{};
    ASSERT_EQ(rgpot_md_session_step_langevin(
                  first.value, 0.025, 1.5, 0.0005, plane_point, plane_normal,
                  wall_point, wall_normal, 1, 6, 12, 9487, &first_hits, error,
                  sizeof error),
              0)
        << error;
    ASSERT_EQ(rgpot_md_session_step_langevin(
                  second.value, 0.025, 1.5, 0.0005, plane_point, plane_normal,
                  wall_point, wall_normal, 1, 6, 12, 9487, &second_hits, error,
                  sizeof error),
              0)
        << error;
    double first_positions[6]{}, first_velocities[6]{};
    double second_positions[6]{}, second_velocities[6]{};
    ASSERT_EQ(rgpot_md_session_get_state(
                  first.value, first_positions, first_velocities, nullptr, 6,
                  nullptr, nullptr, error, sizeof error),
              0)
        << error;
    ASSERT_EQ(rgpot_md_session_get_state(
                  second.value, second_positions, second_velocities, nullptr,
                  6, nullptr, nullptr, error, sizeof error),
              0)
        << error;
    for (std::size_t i = 0; i < 6; ++i) {
        EXPECT_DOUBLE_EQ(first_positions[i], second_positions[i]);
        EXPECT_DOUBLE_EQ(first_velocities[i], second_velocities[i]);
    }
    EXPECT_EQ(first_hits, second_hits);
    EXPECT_GT(first_hits, 0u);
    const double tolerance =
        std::numeric_limits<double>::epsilon() * 4096.0;
    EXPECT_NEAR((first_positions[0] - plane_point[0]) -
                    (first_positions[3] - plane_point[3]),
                0.0, tolerance);
    EXPECT_LE(first_positions[2] - wall_point[2], tolerance);
    std::error_code ignored;
    std::filesystem::remove(model, ignored);
}

struct EnergyDrift {
    double initial = 0.0;
    double first_half_mean = 0.0;
    double second_half_mean = 0.0;
    double first_half_range = 0.0;
    double endpoint = 0.0;
    double range = 0.0;
    std::uint64_t oracle_calls = 0;
};

EnergyDrift harmonicDrift(const std::filesystem::path& model, double time_step,
                          std::size_t steps)
{
    DirectSession session = createDirect(
        specification(model, std::numeric_limits<double>::min()));
    const double positions[6] = {0.2, 0.0, 0.0, 0.0, 0.0, 0.15};
    const double velocities[6] = {0.0, 0.05, 0.0, -0.01, 0.0, 0.0};
    char error[512]{};
    if (session.operations.set_positions(session.context, positions, 6, error,
                                         sizeof error) != 0 ||
        session.operations.set_velocities(session.context, velocities, 6,
                                          error, sizeof error) != 0)
        throw std::runtime_error(error);
    auto total = [&] {
        double potential = 0.0;
        double kinetic = 0.0;
        if (session.operations.get_state(session.context, nullptr, nullptr,
                                         nullptr, 0, &potential, &kinetic,
                                         error, sizeof error) != 0)
            throw std::runtime_error(error);
        return potential + kinetic;
    };
    const double initial = total();
    double lowest = initial;
    double highest = initial;
    double first_sum = 0.0;
    double second_sum = 0.0;
    double first_low = initial;
    double first_high = initial;
    const std::size_t half = steps / 2;
    for (std::size_t step = 0; step < steps; ++step) {
        if (session.operations.step_nve(session.context, time_step, 1, error,
                                        sizeof error) != 0)
            throw std::runtime_error(error);
        const double energy = total();
        lowest = std::min(lowest, energy);
        highest = std::max(highest, energy);
        if (step < half) {
            first_sum += energy;
            first_low = std::min(first_low, energy);
            first_high = std::max(first_high, energy);
        } else {
            second_sum += energy;
        }
    }
    EnergyDrift drift;
    drift.initial = initial;
    drift.endpoint = total() - initial;
    drift.range = highest - lowest;
    drift.first_half_mean = first_sum / static_cast<double>(half);
    drift.second_half_mean =
        second_sum / static_cast<double>(steps - half);
    drift.first_half_range = first_high - first_low;
    drift.oracle_calls = oracleCalls(session);
    return drift;
}

TEST(MdSessionEngine, PlainHarmonicOracleConservesEnergy)
{
    const auto model = saveModel();
    const EnergyDrift coarse = harmonicDrift(model, 0.001, 40);
    const EnergyDrift fine = harmonicDrift(model, 0.0005, 80);
    // The initial evaluation plus one oracle force per velocity-Verlet step.
    EXPECT_EQ(coarse.oracle_calls, 41u);
    EXPECT_EQ(fine.oracle_calls, 81u);
    EXPECT_GT(coarse.range, 0.0);
    EXPECT_LT(fine.range, coarse.range);
    EXPECT_LE(std::abs(coarse.second_half_mean - coarse.first_half_mean),
              coarse.first_half_range);
    EXPECT_LE(std::abs(fine.second_half_mean - fine.first_half_mean),
              fine.first_half_range);
    std::cerr << "NVE harmonic oracle dt=0.001 endpoint_drift="
              << coarse.endpoint << " range=" << coarse.range
              << " initial=" << coarse.initial
              << " dt=0.0005 endpoint_drift=" << fine.endpoint
              << " range=" << fine.range << " initial=" << fine.initial
              << '\n';
    std::error_code ignored;
    std::filesystem::remove(model, ignored);
}

TEST(MdSessionEngine, VelocityVerletNveIsDeterministic)
{
    const auto model = saveModel();
    const std::string spec = specification(model, 0.0);
    PublicSession first = createPublic(spec);
    PublicSession second = createPublic(spec);
    initialize(first.value);
    initialize(second.value);
    char error[512]{};
    ASSERT_EQ(rgpot_md_session_step_nve(first.value, 0.0005, 10, error,
                                        sizeof error),
              0)
        << error;
    ASSERT_EQ(rgpot_md_session_step_nve(second.value, 0.0005, 10, error,
                                        sizeof error),
              0)
        << error;
    double first_positions[6]{}, first_velocities[6]{};
    double second_positions[6]{}, second_velocities[6]{};
    ASSERT_EQ(rgpot_md_session_get_state(
                  first.value, first_positions, first_velocities, nullptr, 6,
                  nullptr, nullptr, error, sizeof error),
              0);
    ASSERT_EQ(rgpot_md_session_get_state(
                  second.value, second_positions, second_velocities, nullptr,
                  6, nullptr, nullptr, error, sizeof error),
              0);
    for (std::size_t i = 0; i < 6; ++i) {
        EXPECT_DOUBLE_EQ(first_positions[i], second_positions[i]);
        EXPECT_DOUBLE_EQ(first_velocities[i], second_velocities[i]);
    }
    std::error_code ignored;
    std::filesystem::remove(model, ignored);
}

TEST(MdSessionEngine, LongStrideAcquiresRefitsThenPredictsDirectly)
{
    const auto model = saveModel();
    DirectSession session =
        createDirect(longStrideSpecification(model, 1.0));
    initialize(session);
    char error[512]{};
    ASSERT_EQ(session.operations.step_nve(session.context, 0.0005, 1, error,
                                          sizeof error),
              0)
        << error;
    const std::uint64_t acquired = oracleCalls(session);
    EXPECT_EQ(acquired, 4u);

    // The just-observed phase-space point is in the fitted flow map.
    initialize(session);
    ASSERT_EQ(session.operations.step_nve(session.context, 0.0005, 1, error,
                                          sizeof error),
              0)
        << error;
    EXPECT_EQ(oracleCalls(session), acquired);

    double positions[6]{}, velocities[6]{}, energy = 0.0;
    ASSERT_EQ(session.operations.get_state(
                  session.context, positions, velocities, nullptr, 6, &energy,
                  nullptr, error, sizeof error),
              0)
        << error;
    EXPECT_TRUE(std::isfinite(energy));
    for (double value: positions) EXPECT_TRUE(std::isfinite(value));
    for (double value: velocities) EXPECT_TRUE(std::isfinite(value));
    std::error_code ignored;
    std::filesystem::remove(model, ignored);
}

TEST(MdSessionEngine, LongStrideReacquiresAboveFlowVarianceThreshold)
{
    const auto model = saveModel();
    DirectSession session = createDirect(longStrideSpecification(
        model, std::numeric_limits<double>::min()));
    initialize(session);
    char error[512]{};
    ASSERT_EQ(session.operations.step_nve(session.context, 0.0005, 1, error,
                                          sizeof error),
              0)
        << error;
    const std::uint64_t first = oracleCalls(session);
    EXPECT_EQ(first, 4u);
    const double distant_positions[6] = {3, 0, 0, -2, 0, 0};
    const double distant_velocities[6] = {0, 0.1, 0, 0, -0.025, 0};
    ASSERT_EQ(session.operations.set_positions(
                  session.context, distant_positions, 6, error, sizeof error),
              0)
        << error;
    ASSERT_EQ(session.operations.set_velocities(
                  session.context, distant_velocities, 6, error, sizeof error),
              0)
        << error;
    ASSERT_EQ(session.operations.step_nve(session.context, 0.0005, 1, error,
                                          sizeof error),
              0)
        << error;
    EXPECT_EQ(oracleCalls(session), first + 4u);
    std::error_code ignored;
    std::filesystem::remove(model, ignored);
}

}  // namespace
