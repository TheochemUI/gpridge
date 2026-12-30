// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../gpr/auxiliary/ProblemSetUp.h"
#include "../../../gpr/potentials/OracleBatch.h"
#include "../../../gpr/potentials/PotentialWrapper.h"
#include "../../../managers/MpiLifetime.h"

namespace {

void initializeMpi()
{
    static int argc = 0;
    static char** argv = nullptr;
    static gpr::MpiLifetime lifetime(argc, argv);
}

pot::OracleBatchLayout layoutOf(int rank, int nprocs, Eigen::Index chunk,
                                int offset = 0)
{
    pot::OracleBatchLayout layout;
    layout.rank = rank;
    layout.nprocs = nprocs;
    layout.chunk = chunk;
    layout.owner_offset = offset;
    return layout;
}

// A smooth potential whose values depend on the geometry alone, so that the
// bits an owner produces are the bits every layout must reproduce.
void quarticForce(long atoms, const double* positions, double* forces,
                  double* energy)
{
    double e = 0.0;
    for (long i = 0; i < 3 * atoms; ++i) {
        const double x = positions[i];
        e += 0.25 * x * x * x * x - 0.5 * x * x + 0.1 * std::sin(3.0 * x);
        forces[i] = -(x * x * x - x + 0.3 * std::cos(3.0 * x));
    }
    *energy = e;
}

}  // namespace

TEST(OracleBatch, OwnerMapIsAFunctionOfPointAndLayoutAlone)
{
    // Point round robin with an offset.
    const auto rr = layoutOf(0, 4, 0, 2);
    EXPECT_EQ(pot::oracleBatchOwner(0, 8, rr), 2);
    EXPECT_EQ(pot::oracleBatchOwner(1, 8, rr), 3);
    EXPECT_EQ(pot::oracleBatchOwner(2, 8, rr), 0);
    EXPECT_EQ(pot::oracleBatchOwner(7, 8, rr), 1);
    // Chunks of three: chunk c sits on rank c % nprocs.
    const auto chunked = layoutOf(0, 4, 3);
    for (Eigen::Index i = 0; i < 12; ++i)
        EXPECT_EQ(pot::oracleBatchOwner(i, 12, chunked), (i / 3) % 4) << i;
    // A lone point always sits on the root, whatever the offset.
    EXPECT_EQ(pot::oracleBatchOwner(0, 1, layoutOf(0, 4, 0, 3)), 0);
    EXPECT_EQ(pot::oracleBatchOwner(0, 1, layoutOf(0, 4, 5, 3)), 0);
    // One rank owns everything.
    EXPECT_EQ(pot::oracleBatchOwner(5, 9, layoutOf(0, 1, 0, 7)), 0);
}

TEST(OracleBatch, GroupsPartitionThePointsOnceAcrossRanks)
{
    for (const Eigen::Index chunk:
         {Eigen::Index{0}, Eigen::Index{1}, Eigen::Index{3}, Eigen::Index{5}}) {
        for (const int nprocs: {1, 2, 4, 5}) {
            for (const Eigen::Index count:
                 {Eigen::Index{1}, Eigen::Index{2}, Eigen::Index{7},
                  Eigen::Index{12}}) {
                std::vector<int> seen(static_cast<std::size_t>(count), 0);
                for (int rank = 0; rank < nprocs; ++rank) {
                    const auto groups = pot::ownedOracleGroups(
                        count, layoutOf(rank, nprocs, chunk, 1));
                    for (const auto& group: groups) {
                        ASSERT_FALSE(group.empty());
                        if (chunk > 0) ASSERT_LE(group.size(), chunk);
                        for (const Eigen::Index i: group) {
                            ASSERT_GE(i, 0);
                            ASSERT_LT(i, count);
                            ++seen[static_cast<std::size_t>(i)];
                            EXPECT_EQ(
                                pot::oracleBatchOwner(
                                    i, count, layoutOf(rank, nprocs, chunk, 1)),
                                rank);
                        }
                    }
                    // Point round robin: everything a rank owns is one call.
                    if (chunk == 0) ASSERT_LE(groups.size(), 1U);
                }
                for (const int hits: seen)
                    EXPECT_EQ(hits, 1);
            }
        }
    }
}

TEST(OracleBatch, RotatedGroupsMatchAnIndependentScan)
{
    constexpr auto limit = std::numeric_limits<int>::max();
    const Eigen::Index wide = std::numeric_limits<Eigen::Index>::max();
    for (int offset: {std::numeric_limits<int>::min(), -8, -1, 0, 9, limit})
        for (Eigen::Index chunk: {Eigen::Index{0}, Eigen::Index{4}, wide})
            for (int rank = 0; rank < 5; ++rank) {
                const auto layout = layoutOf(rank, 5, chunk, offset);
                std::vector<std::vector<Eigen::Index>> expected;
                for (Eigen::Index point = 0; point < 37; ++point) {
                    const auto unit = chunk ? point / chunk : point;
                    const auto owner = (unit + offset % 5 + 5) % 5;
                    EXPECT_EQ(pot::oracleBatchOwner(point, 37, layout), owner);
                    if (rank != owner) continue;
                    if (expected.empty() || (chunk && point % chunk == 0))
                        expected.emplace_back();
                    expected.back().push_back(point);
                }
                EXPECT_EQ(pot::ownedOracleGroups(37, layout), expected);
            }
    EXPECT_EQ(pot::oracleBatchOwner(wide - 1, wide, layoutOf(0, 5, 0, 4)),
              ((wide - 1) % 5 + 4) % 5);
    EXPECT_EQ(pot::oracleBatchOwner(1, 2, layoutOf(0, limit, 0, limit - 1)), 0);
}

TEST(OracleBatch, ChunksAreContiguousAndInPointOrder)
{
    const auto groups = pot::ownedOracleGroups(11, layoutOf(1, 3, 4));
    // Chunks: [0,4) rank 0, [4,8) rank 1, [8,11) rank 2.
    ASSERT_EQ(groups.size(), 1U);
    ASSERT_EQ(groups[0].size(), 4U);
    for (std::size_t k = 0; k < 4; ++k)
        EXPECT_EQ(groups[0][k], static_cast<Eigen::Index>(4 + k));
    const auto tail = pot::ownedOracleGroups(11, layoutOf(2, 3, 4));
    ASSERT_EQ(tail.size(), 1U);
    EXPECT_EQ(tail[0].size(), 3U);
}

TEST(OracleBatch, EveryRankAgreesOnTheOwnersValuesBitForBit)
{
    initializeMpi();
    const auto layout = pot::OracleBatchLayout::world();
    const Eigen::Index count = 7;
    const Eigen::Index D = 6;
    Eigen::MatrixXd points(D, count);
    for (Eigen::Index i = 0; i < count; ++i)
        for (Eigen::Index j = 0; j < D; ++j)
            points(j, i) = 0.37 * static_cast<double>(i) -
                           0.11 * static_cast<double>(j) + 0.5;

    // Serial reference: what one rank alone would produce.
    std::vector<double> ref_energy(static_cast<std::size_t>(count));
    Eigen::MatrixXd ref_gradient(count, D);
    for (Eigen::Index i = 0; i < count; ++i) {
        Eigen::VectorXd f(D);
        quarticForce(2, points.col(i).data(), f.data(),
                     &ref_energy[static_cast<std::size_t>(i)]);
        ref_gradient.row(i) = f.transpose();
    }

    std::vector<double> energy(static_cast<std::size_t>(count), 0.0);
    Eigen::MatrixXd gradient = Eigen::MatrixXd::Zero(count, D);
    int owned = 0;
    for (const auto& group: pot::ownedOracleGroups(count, layout)) {
        for (const Eigen::Index i: group) {
            Eigen::VectorXd f(D);
            quarticForce(2, points.col(i).data(), f.data(),
                         &energy[static_cast<std::size_t>(i)]);
            gradient.row(i) = f.transpose();
            ++owned;
        }
    }
    int total_owned = owned;
#ifdef GPR_HAVE_MPI
    MPI_Allreduce(&owned, &total_owned, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
    EXPECT_EQ(total_owned, count);
    const auto ok =
        pot::agreeOracleBatchStatus(pot::OracleBatchStatus::Ok, "", layout);
    EXPECT_EQ(ok.status, pot::OracleBatchStatus::Ok);
    EXPECT_EQ(ok.owner, -1);
    EXPECT_TRUE(ok.message.empty());
    double seconds = 0.0;
    pot::allreduceOwnedOracleValues(energy, gradient, layout, &seconds);
    for (Eigen::Index i = 0; i < count; ++i) {
        EXPECT_EQ(energy[static_cast<std::size_t>(i)],
                  ref_energy[static_cast<std::size_t>(i)]);
        for (Eigen::Index j = 0; j < D; ++j)
            EXPECT_EQ(gradient(i, j), ref_gradient(i, j));
    }
}

TEST(OracleBatch, CollectivePreservesSignedZeroAndExtremeFiniteValues)
{
    initializeMpi();
    const auto layout = pot::OracleBatchLayout::world();
    const std::vector<double> reference = {
        -0.0,
        0.0,
        std::numeric_limits<double>::denorm_min(),
        -std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max(),
        std::nextafter(1.0, 2.0)};
    std::vector<double> energy(reference.size(), 0.0);
    Eigen::MatrixXd gradient = Eigen::MatrixXd::Zero(reference.size(), 3);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (pot::oracleBatchOwner(i, reference.size(), layout) != layout.rank)
            continue;
        energy[i] = reference[i];
        for (Eigen::Index j = 0; j < gradient.cols(); ++j)
            gradient(i, j) = reference[(i + j) % reference.size()];
    }
    pot::allreduceOwnedOracleValues(energy, gradient, layout);
    const auto bits = [](double value) {
        std::uint64_t result;
        std::memcpy(&result, &value, sizeof result);
        return result;
    };
    for (std::size_t i = 0; i < reference.size(); ++i) {
        EXPECT_EQ(bits(energy[i]), bits(reference[i])) << i;
        for (Eigen::Index j = 0; j < gradient.cols(); ++j)
            EXPECT_EQ(bits(gradient(i, j)),
                      bits(reference[(i + j) % reference.size()]))
                << i << ',' << j;
    }
}

TEST(OracleBatch, JoinedAndInPlaceRowsPreserveTheOwnersBits)
{
    initializeMpi();
    const auto layout = pot::OracleBatchLayout::world(0, -1);
    for (const int rows: {0, 1, 512, 513, 43691}) {
        std::vector<double> energy(rows, 0.0);
        std::vector<char> accepted(rows, 0);
        Eigen::MatrixXd gradients = Eigen::MatrixXd::Zero(rows, 3);
        const double tiny = std::numeric_limits<double>::denorm_min();
        for (int i = 0; i < rows; ++i) {
            if (pot::oracleBatchOwner(i, rows, layout) != layout.rank) continue;
            energy[i] = -0.0;
            gradients.row(i) << static_cast<double>(i), -tiny, -0.0;
            accepted[i] = static_cast<char>(i % 2);
        }
        pot::allreduceOwnedOracleValues(energy, gradients, layout);
        pot::allreduceOwnedOracleMask(accepted, layout);
        for (int i = 0; i < rows; ++i) {
            EXPECT_EQ(energy[i], 0.);
            EXPECT_TRUE(std::signbit(energy[i]));
            EXPECT_EQ(gradients(i, 0), static_cast<double>(i));
            EXPECT_EQ(gradients(i, 1), -tiny);
            EXPECT_EQ(gradients(i, 2), 0.);
            EXPECT_TRUE(std::signbit(gradients(i, 2)));
            EXPECT_EQ(accepted[i], i % 2);
        }
    }
}

TEST(OracleBatch, FailureOnOneRankReachesEveryRankWithItsMessage)
{
    initializeMpi();
    const auto layout = pot::OracleBatchLayout::world();
    const int failing = layout.nprocs - 1;
    const bool mine = layout.rank == failing;
    const auto failed = pot::agreeOracleBatchStatus(
        mine ? pot::OracleBatchStatus::Failed : pot::OracleBatchStatus::Ok,
        mine ? "refused on the last rank" : "", layout);
    EXPECT_EQ(failed.status, pot::OracleBatchStatus::Failed);
    EXPECT_EQ(failed.owner, failing);
    EXPECT_EQ(failed.message, "refused on the last rank");

    // A restart request outranks a refusal, and the lowest failing rank
    // of the winning status names the message.
    const bool restarts = layout.rank == 0;
    const auto restart =
        pot::agreeOracleBatchStatus(restarts ? pot::OracleBatchStatus::Restart
                                             : pot::OracleBatchStatus::Failed,
                                    restarts ? "restart" : "refusal", layout);
    EXPECT_EQ(restart.status, pot::OracleBatchStatus::Restart);
    EXPECT_EQ(restart.owner, 0);
    EXPECT_EQ(restart.message, "restart");

    const bool wall = layout.rank == failing;
    const auto wall_stop = pot::agreeOracleBatchStatus(
        wall ? pot::OracleBatchStatus::WallClockLimit
             : pot::OracleBatchStatus::Restart,
        wall ? "wall-clock limit reached" : "restart", layout);
    EXPECT_EQ(wall_stop.status, pot::OracleBatchStatus::WallClockLimit);
    EXPECT_EQ(wall_stop.owner, failing);
    EXPECT_EQ(wall_stop.message, "wall-clock limit reached");
}

TEST(OracleBatch, DimerImagesThroughTheBatchSurfaceMatchTheLoopAtEveryLayout)
{
    initializeMpi();
    const long atoms = 3;
    gpr::AtomsConfiguration configuration;
    configuration.positions = gpr::Coord::Zero(1, 3 * atoms);
    configuration.is_frozen.resize(1, atoms);
    configuration.is_frozen.setConstant(MOVING_ATOM);
    configuration.atomicNrs.resize(1, atoms);
    configuration.atomicNrs.setConstant(1);
    gpr::vector3_reg box[3] = {Eigen::Vector3d(10, 0, 0),
                               Eigen::Vector3d(0, 10, 0),
                               Eigen::Vector3d(0, 0, 10)};
    const auto make_points = [&](int images) {
        gpr::Observation observation;
        observation.R = gpr::Coord::Zero(images, 3 * atoms);
        for (int row = 0; row < images; ++row)
            for (long j = 0; j < 3 * atoms; ++j)
                observation.R(row, j) =
                    0.2 * row + 0.07 * static_cast<double>(j) - 0.4;
        return observation;
    };
    int single_calls = 0;
    int batch_calls = 0;
    int batch_systems = 0;
    pot::PotentialWrapper loop([&](long n, const double* positions, const int*,
                                   double* forces, double* energy, double*,
                                   const double*) {
        ++single_calls;
        quarticForce(n, positions, forces, energy);
    });
    pot::PotentialWrapper batched([&](long n, const double* positions,
                                      const int*, double* forces,
                                      double* energy, double*, const double*) {
        ++single_calls;
        quarticForce(n, positions, forces, energy);
    });
    batched.setForceBatch(
        [&](long n, std::size_t systems, const double* positions, const int*,
            double* forces, double* energies, double* noise, const double*) {
            ++batch_calls;
            batch_systems += static_cast<int>(systems);
            for (std::size_t s = 0; s < systems; ++s) {
                quarticForce(n, positions + s * 3 * n, forces + s * 3 * n,
                             energies + s);
                if (noise) noise[s] = 0.0;
            }
        });
    aux::ProblemSetUp setup;
    for (const int images: {1, 2, 5, 9}) {
        for (const Eigen::Index chunk: {Eigen::Index{0}, Eigen::Index{2}}) {
            SCOPED_TRACE(::testing::Message()
                         << "images=" << images << " chunk=" << chunk);
            // Reference: the loop wrapper on the same communicator; its
            // values are the single potential call's, whatever the layout.
            gpr::Observation reference = make_points(images);
            gpr::Index_t reference_calls = 0;
            setup.calculateGeneralPotential(configuration, box, reference, loop,
                                            reference_calls, chunk);
            EXPECT_EQ(reference_calls, static_cast<gpr::Index_t>(images));

            gpr::Observation observation = make_points(images);
            gpr::Index_t calls = 0;
            batch_calls = 0;
            batch_systems = 0;
            setup.calculateGeneralPotential(configuration, box, observation,
                                            batched, calls, chunk);
            EXPECT_EQ(calls, static_cast<gpr::Index_t>(images));
            int total_batch_systems = batch_systems;
#ifdef GPR_HAVE_MPI
            MPI_Allreduce(&batch_systems, &total_batch_systems, 1, MPI_INT,
                          MPI_SUM, MPI_COMM_WORLD);
#endif
            // Every image reaches the potential exactly once, through the
            // batch surface whenever a rank owns more than one image. The
            // owner rotation is the call count before the call, zero here.
            const auto layout = pot::OracleBatchLayout::world(chunk);
            int expected_batched = 0;
            for (int rank = 0; rank < layout.nprocs; ++rank) {
                auto probe = layout;
                probe.rank = rank;
                probe.owner_offset = 0;
                for (const auto& group: pot::ownedOracleGroups(images, probe))
                    if (group.size() > 1)
                        expected_batched += static_cast<int>(group.size());
            }
            EXPECT_EQ(total_batch_systems, expected_batched);
            for (int row = 0; row < images; ++row) {
                EXPECT_EQ(observation.E(row, 0), reference.E(row, 0));
                for (long j = 0; j < 3 * atoms; ++j)
                    EXPECT_EQ(observation.G(row, j), reference.G(row, j));
            }
        }
    }
}
