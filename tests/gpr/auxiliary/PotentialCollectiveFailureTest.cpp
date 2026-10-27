// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "../../../gpr/auxiliary/ProblemSetUp.h"
#include "../../../gpr/potentials/PotentialWrapper.h"
#include "../../../managers/MpiLifetime.h"

namespace {

void initializeMpi()
{
    static int argc = 0;
    static char** argv = nullptr;
    static gpr::MpiLifetime lifetime(argc, argv);
}

}  // namespace

// A potential with a batch surface: the owner's images reach it in one
// call, so a refusal inside that call is a refusal of every image of the
// call, and the attempted images are what the call counter reports.
TEST(PotentialCollectiveFailure, RejectsBatchFailuresOnAnyOwnerAndRecovers)
{
    initializeMpi();
    int ranks = 1;
#ifdef GPR_HAVE_MPI
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
#endif
    gpr::AtomsConfiguration configuration;
    configuration.positions = gpr::Coord::Zero(1, 3);
    configuration.is_frozen.resize(1, 1);
    configuration.is_frozen.setConstant(MOVING_ATOM);
    configuration.atomicNrs.resize(1, 1);
    configuration.atomicNrs.setConstant(1);
    gpr::vector3_reg box[3] = {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                               Eigen::Vector3d::Zero()};
    aux::ProblemSetUp setup;
    for (const int images: {2, 2 * ranks + 1}) {
        for (const int failure_kind: {0, 1}) {
            SCOPED_TRACE(::testing::Message()
                         << "images=" << images << " kind=" << failure_kind);
            gpr::Observation observation;
            observation.R = gpr::Coord::Zero(images, 3);
            for (int row = 0; row < images; ++row)
                observation.R(row, 0) = row + 1.0;
            bool fail = true;
            gpr::Index_t attempted_images = 0;
            const auto evaluate_one = [&](const double* positions,
                                          double* forces, double* energy) {
                std::fill_n(forces, 3, 0.0);
                *energy = positions[0] * positions[0];
                forces[0] = -2.0 * positions[0];
                if (!fail || positions[0] != 2.0) return;
                if (failure_kind == 0)
                    throw std::runtime_error("batch refused on image owner");
                *energy = std::numeric_limits<double>::quiet_NaN();
            };
            pot::PotentialWrapper potential(
                [&](long, const double* positions, const int*, double* forces,
                    double* energy, double*, const double*) {
                    ++attempted_images;
                    evaluate_one(positions, forces, energy);
                });
            potential.setForceBatch([&](long, std::size_t systems,
                                        const double* positions, const int*,
                                        double* forces, double* energies,
                                        double* noise, const double*) {
                attempted_images += static_cast<gpr::Index_t>(systems);
                for (std::size_t s = 0; s < systems; ++s) {
                    if (noise) noise[s] = 0.0;
                    evaluate_one(positions + 3 * s, forces + 3 * s,
                                 energies + s);
                }
            });
            gpr::Index_t calls = 0;
            std::string error;
            try {
                setup.calculateGeneralPotential(configuration, box, observation,
                                                potential, calls);
            } catch (const std::runtime_error& exception) {
                error = exception.what();
            }
            EXPECT_EQ(error, failure_kind == 0
                                 ? "batch refused on image owner"
                                 : "Potential evaluation returned nonfinite "
                                   "energy or forces");
            EXPECT_FALSE(observation.E.allFinite());
            EXPECT_FALSE(observation.G.allFinite());
            gpr::Index_t total_attempted = attempted_images;
#ifdef GPR_HAVE_MPI
            MPI_Allreduce(&attempted_images, &total_attempted, 1, MPI_UINT32_T,
                          MPI_SUM, MPI_COMM_WORLD);
#endif
            EXPECT_EQ(calls, total_attempted);
            EXPECT_GE(calls, 1U);

            fail = false;
            const auto previous_calls = calls;
            EXPECT_NO_THROW(setup.calculateGeneralPotential(
                configuration, box, observation, potential, calls));
            EXPECT_EQ(calls, previous_calls + images);
            for (int row = 0; row < images; ++row) {
                EXPECT_DOUBLE_EQ(observation.E(row, 0),
                                 (row + 1.0) * (row + 1.0));
                EXPECT_DOUBLE_EQ(observation.G(row, 0), 2.0 * (row + 1.0));
                EXPECT_DOUBLE_EQ(observation.G(row, 1), 0.0);
                EXPECT_DOUBLE_EQ(observation.G(row, 2), 0.0);
            }
        }
    }
}

TEST(PotentialCollectiveFailure, RejectsFailuresOnAnyOwnerAndRecovers)
{
    initializeMpi();
    int ranks = 1;
#ifdef GPR_HAVE_MPI
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
#endif
    gpr::AtomsConfiguration configuration;
    configuration.positions = gpr::Coord::Zero(1, 3);
    configuration.is_frozen.resize(1, 1);
    configuration.is_frozen.setConstant(MOVING_ATOM);
    configuration.atomicNrs.resize(1, 1);
    configuration.atomicNrs.setConstant(1);
    gpr::vector3_reg box[3] = {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                               Eigen::Vector3d::Zero()};
    aux::ProblemSetUp setup;
    for (const int images: {1, 2, ranks + 1}) {
        for (const int failure_kind: {0, 1, 2}) {
            SCOPED_TRACE(::testing::Message()
                         << "images=" << images << " kind=" << failure_kind);
            gpr::Observation observation;
            observation.R = gpr::Coord::Zero(images, 3);
            for (int row = 0; row < images; ++row)
                observation.R(row, 0) = row + 1.0;
            const double failing_position = images == 1 ? 1.0 : 2.0;
            bool fail = true;
            gpr::Index_t attempts = 0;
            pot::PotentialWrapper potential(
                [&](long atoms, const double* positions, const int*,
                    double* forces, double* energy, double*, const double*) {
                    ++attempts;
                    std::fill_n(forces, 3 * atoms, 0.0);
                    *energy = positions[0] * positions[0];
                    forces[0] = -2.0 * positions[0];
                    if (!fail || positions[0] != failing_position) return;
                    if (failure_kind == 0)
                        throw std::runtime_error(
                            "oracle failure on image owner");
                    if (failure_kind == 1)
                        *energy = std::numeric_limits<double>::quiet_NaN();
                    else
                        forces[1] = std::numeric_limits<double>::quiet_NaN();
                });
            gpr::Index_t calls = 0;
            std::string error;
            try {
                setup.calculateGeneralPotential(configuration, box, observation,
                                                potential, calls);
            } catch (const std::runtime_error& exception) {
                error = exception.what();
            }
            EXPECT_EQ(error, failure_kind == 0
                                 ? "oracle failure on image owner"
                                 : "Potential evaluation returned nonfinite "
                                   "energy or forces");
            EXPECT_FALSE(observation.E.allFinite());
            EXPECT_FALSE(observation.G.allFinite());
            gpr::Index_t total_attempts = attempts;
#ifdef GPR_HAVE_MPI
            MPI_Allreduce(&attempts, &total_attempts, 1, MPI_UINT32_T, MPI_SUM,
                          MPI_COMM_WORLD);
#endif
            EXPECT_EQ(calls, total_attempts);
            EXPECT_GE(calls, 1U);

            fail = false;
            const auto previous_calls = calls;
            EXPECT_NO_THROW(setup.calculateGeneralPotential(
                configuration, box, observation, potential, calls));
            EXPECT_EQ(calls, previous_calls + images);
            for (int row = 0; row < images; ++row) {
                EXPECT_DOUBLE_EQ(observation.E(row, 0),
                                 (row + 1.0) * (row + 1.0));
                EXPECT_DOUBLE_EQ(observation.G(row, 0), 2.0 * (row + 1.0));
                EXPECT_DOUBLE_EQ(observation.G(row, 1), 0.0);
                EXPECT_DOUBLE_EQ(observation.G(row, 2), 0.0);
            }
        }
    }
}
