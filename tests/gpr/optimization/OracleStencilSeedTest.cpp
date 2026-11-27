// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../gpr/neb/OracleStencil.h"
#include "../../../managers/MpiLifetime.h"

namespace {

constexpr int dimension = 6;
constexpr int probes = 2 * dimension + 1;
constexpr double step = 0.01;

void initializeMpi()
{
    static int argc = 0;
    static char** argv = nullptr;
    static gpr::MpiLifetime lifetime(argc, argv);
}

int globalCalls(int local)
{
#ifdef GPR_HAVE_MPI
    int total = 0;
    MPI_Allreduce(&local, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    return total;
#else
    return local;
#endif
}

Eigen::VectorXd center()
{
    Eigen::VectorXd x(dimension);
    x << 0.125, -0.25, 0.5, -1.0, 0.75, 1.25;
    return x;
}

std::pair<double, Eigen::VectorXd> analytic(const Eigen::VectorXd& x)
{
    const Eigen::VectorXd stiffness =
        Eigen::VectorXd::LinSpaced(x.size(), 1.0, x.size());
    Eigen::VectorXd gradient = stiffness.array() * x.array();
    return {-97482.92750094149 + 0.5 * x.dot(gradient), gradient};
}

gpr::neb::CartesianOracleCenter measuredCenter()
{
    const auto [energy, gradient] = analytic(center());
    return {center(), energy, gradient};
}

// Every coordinate, as an anchored geometry measures.
Eigen::MatrixXd axes()
{
    return Eigen::MatrixXd::Identity(dimension, dimension);
}

int originalColumn(const Eigen::VectorXd& point)
{
    const Eigen::VectorXd x = center();
    if ((point.array() == x.array()).all()) return 0;
    for (int j = 0; j < dimension; ++j) {
        for (int side = 0; side < 2; ++side) {
            Eigen::VectorXd displaced = x;
            displaced(j) += side == 0 ? step : -step;
            if ((point.array() == displaced.array()).all())
                return 2 * j + 1 + side;
        }
    }
    return -1;
}

void expectSameRows(const gpr::neb::CartesianOracleStencil& first,
                    const gpr::neb::CartesianOracleStencil& second)
{
    ASSERT_EQ(first.positions.rows(), second.positions.rows());
    ASSERT_EQ(first.positions.cols(), second.positions.cols());
    ASSERT_EQ(first.observations.energy.size(),
              second.observations.energy.size());
    ASSERT_EQ(first.observations.gradient.rows(),
              second.observations.gradient.rows());
    ASSERT_EQ(first.observations.gradient.cols(),
              second.observations.gradient.cols());
    EXPECT_EQ(first.observations.valid, second.observations.valid);
    EXPECT_EQ(std::memcmp(first.positions.data(), second.positions.data(),
                          first.positions.size() * sizeof(double)),
              0);
    EXPECT_EQ(std::memcmp(first.observations.energy.data(),
                          second.observations.energy.data(),
                          first.observations.energy.size() * sizeof(double)),
              0);
    EXPECT_EQ(std::memcmp(first.observations.gradient.data(),
                          second.observations.gradient.data(),
                          first.observations.gradient.size() * sizeof(double)),
              0);
}

class OracleStencilSeed : public testing::Test {
protected:
    void SetUp() override
    {
        initializeMpi();
    }
};

TEST_F(OracleStencilSeed, ScalarReusePreservesEveryCartesianMeasurement)
{
    const auto layout = pot::OracleBatchLayout::world();
    int local_calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& point) {
        ++local_calls;
        const int column = originalColumn(point);
        EXPECT_GE(column, 0);
        EXPECT_EQ(pot::oracleBatchOwner(column, probes, layout), layout.rank);
        return analytic(point);
    };
    const auto fresh = gpr::neb::evaluateCartesianOracleStencil(center(), step,
                                                                axes(), oracle);
    EXPECT_EQ(globalCalls(local_calls), probes);
    EXPECT_FALSE(fresh.center_reused);
    local_calls = 0;
    const auto seeded = gpr::neb::evaluateCartesianOracleStencil(
        center(), step, axes(), oracle, measuredCenter());
    EXPECT_EQ(globalCalls(local_calls), probes - 1);
    EXPECT_TRUE(seeded.center_reused);
    EXPECT_TRUE(seeded.complete());
    EXPECT_EQ(seeded.positions.cols(), probes);
    expectSameRows(fresh, seeded);
}

TEST_F(OracleStencilSeed, BatchReusePreservesOriginalOwnersAndGroups)
{
    for (const Eigen::Index chunk: {Eigen::Index{0}, Eigen::Index{2}}) {
        const auto layout = pot::OracleBatchLayout::world(chunk);
        int scalar_calls = 0;
        int physical_rows = 0;
        std::vector<std::vector<Eigen::Index>> observed;
        const auto oracle = [&](const Eigen::VectorXd& point) {
            ++scalar_calls;
            return analytic(point);
        };
        const gpr::neb::NEBBatchOracle batch =
            [&](const std::vector<Eigen::VectorXd>& points) {
                std::vector<Eigen::Index> columns;
                std::vector<std::pair<double, Eigen::VectorXd>> values;
                for (const auto& point: points) {
                    const int column = originalColumn(point);
                    EXPECT_GT(column, 0);
                    EXPECT_EQ(pot::oracleBatchOwner(column, probes, layout),
                              layout.rank);
                    columns.push_back(column);
                    values.push_back(analytic(point));
                    ++physical_rows;
                }
                observed.push_back(std::move(columns));
                return values;
            };
        const auto seeded = gpr::neb::evaluateCartesianOracleStencil(
            center(), step, axes(), oracle, measuredCenter(), &batch, chunk);
        std::vector<std::vector<Eigen::Index>> expected;
        for (const auto& group: pot::ownedOracleGroups(probes, layout)) {
            std::vector<Eigen::Index> pending;
            for (auto column: group)
                if (column != 0) pending.push_back(column);
            if (!pending.empty()) expected.push_back(std::move(pending));
        }
        EXPECT_EQ(observed, expected);
        EXPECT_EQ(globalCalls(physical_rows), probes - 1);
        EXPECT_EQ(globalCalls(scalar_calls), 0);
        EXPECT_TRUE(seeded.complete());
        const auto fresh = gpr::neb::evaluateCartesianOracleStencil(
            center(), step, axes(), analytic);
        expectSameRows(fresh, seeded);
    }
}

TEST_F(OracleStencilSeed, InvalidOrPartialRootMeasurementsUseFreshStencil)
{
    std::vector<gpr::neb::CartesianOracleCenter> invalid(7, measuredCenter());
    invalid[0].position(0) = std::nextafter(invalid[0].position(0), 1.0);
    invalid[1].position(0) = std::numeric_limits<double>::quiet_NaN();
    invalid[2].energy = std::numeric_limits<double>::infinity();
    invalid[3].gradient(0) = std::numeric_limits<double>::quiet_NaN();
    invalid[4].position.conservativeResize(3);
    invalid[5].gradient.conservativeResize(3);
    invalid[6] = {};
    for (const auto& seed: invalid) {
        int calls = 0;
        const auto oracle = [&](const Eigen::VectorXd& point) {
            ++calls;
            return analytic(point);
        };
        const auto stencil = gpr::neb::evaluateCartesianOracleStencil(
            center(), step, axes(), oracle, seed);
        EXPECT_FALSE(stencil.center_reused);
        EXPECT_TRUE(stencil.complete());
        EXPECT_EQ(globalCalls(calls), probes);
    }
}

TEST_F(OracleStencilSeed, RootMeasurementAloneSuppliesUniformReuseDecision)
{
    const auto layout = pot::OracleBatchLayout::world();
    gpr::neb::CartesianOracleCenter seed;
    if (layout.rank == 0) seed = measuredCenter();
    int calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& point) {
        ++calls;
        EXPECT_NE(originalColumn(point), 0);
        return analytic(point);
    };
    const auto stencil = gpr::neb::evaluateCartesianOracleStencil(
        center(), step, axes(), oracle, seed);
    EXPECT_TRUE(stencil.center_reused);
    EXPECT_TRUE(stencil.complete());
    EXPECT_EQ(globalCalls(calls), probes - 1);
    const auto expected = measuredCenter();
    EXPECT_DOUBLE_EQ(stencil.observations.energy[0], expected.energy);
    EXPECT_EQ(
        (stencil.observations.gradient.row(0).transpose() - expected.gradient)
            .norm(),
        0.0);
}

TEST_F(OracleStencilSeed, ValidPeerMeasurementsCannotOverrideInvalidRoot)
{
    const auto layout = pot::OracleBatchLayout::world();
    auto seed = measuredCenter();
    if (layout.rank == 0) seed.position(0) += step;
    int calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& point) {
        ++calls;
        return analytic(point);
    };
    const auto stencil = gpr::neb::evaluateCartesianOracleStencil(
        center(), step, axes(), oracle, seed);
    EXPECT_FALSE(stencil.center_reused);
    EXPECT_TRUE(stencil.complete());
    EXPECT_EQ(globalCalls(calls), probes);
}

TEST_F(OracleStencilSeed, SerializationMarksOnlyReusedCenters)
{
    const auto fresh = gpr::neb::evaluateCartesianOracleStencil(
        center(), step, axes(), analytic);
    const auto seed = measuredCenter();
    const auto seeded = gpr::neb::evaluateCartesianOracleStencil(
        center(), step, axes(), analytic, seed);
    if (pot::OracleBatchLayout::world().rank != 0) return;
    const std::string path =
        "/tmp/gpr-oracle-stencil-" + std::to_string(getpid()) + ".json";
    const std::vector<int> species{1, 1};
    const std::array<double, 9> cell{30, 0, 0, 0, 30, 0, 0, 0, 30};
    const auto serialized = [&](const auto& stencil, int calls) {
        gpr::neb::writeCartesianOracleStencil(path, stencil, species, cell,
                                              calls);
        std::ifstream stream(path);
        return std::string(std::istreambuf_iterator<char>(stream),
                           std::istreambuf_iterator<char>());
    };
    const auto original = serialized(fresh, probes);
    EXPECT_EQ(original.find("center_reused"), std::string::npos);
    const auto reused = serialized(seeded, probes - 1);
    EXPECT_NE(reused.find("\"schema_version\":1"), std::string::npos);
    EXPECT_NE(reused.find("\"center_reused\":true"), std::string::npos);
    EXPECT_NE(reused.find("\"oracle_calls\":12"), std::string::npos);
    std::ostringstream energy;
    energy << std::setprecision(17) << seed.energy;
    EXPECT_NE(reused.find("\"energies_eV\":[" + energy.str()),
              std::string::npos);
    EXPECT_EQ(seeded.observations.energy.size(), probes);
    gpr::neb::CartesianStencilRefinement probes_only;
    probes_only.positions = seeded.positions.transpose().topRows(2);
    probes_only.gradients = seeded.observations.gradient.topRows(2);
    probes_only.negative_upper = -0.2;
    probes_only.positive_lower = 0.01;
    probes_only.negative_pair_upper = 0.02;
    probes_only.first_order = true;
    probes_only.higher_order = false;
    gpr::neb::writeCartesianOracleStencil(path, seeded, species, cell,
                                          probes - 1, &probes_only);
    std::ifstream refined_stream(path);
    const std::string refined_text{
        std::istreambuf_iterator<char>(refined_stream),
        std::istreambuf_iterator<char>()};
    EXPECT_NE(refined_text.find("\"schema_version\":2"), std::string::npos);
    EXPECT_EQ(refined_text.find("\"schema_version\":1"), std::string::npos);
    EXPECT_NE(refined_text.find("\"refinement\":{"), std::string::npos);
    EXPECT_NE(refined_text.find("\"first_order\":true"), std::string::npos);
    EXPECT_NE(refined_text.find("\"positive_lower\":0.01"), std::string::npos);
    // An unresolved refinement leaves a bound infinite; the record stays
    // JSON, which has no token for it.
    probes_only.negative_pair_upper = std::numeric_limits<double>::infinity();
    probes_only.first_order = false;
    gpr::neb::writeCartesianOracleStencil(path, seeded, species, cell,
                                          probes - 1, &probes_only);
    std::ifstream unresolved_stream(path);
    const std::string unresolved_text{
        std::istreambuf_iterator<char>(unresolved_stream),
        std::istreambuf_iterator<char>()};
    EXPECT_NE(unresolved_text.find("\"negative_pair_upper\":null"),
              std::string::npos);
    EXPECT_EQ(unresolved_text.find("inf"), std::string::npos);
    EXPECT_NE(unresolved_text.find("\"index\":\"unresolved\""),
              std::string::npos);
    EXPECT_EQ(std::remove(path.c_str()), 0);
}

TEST_F(OracleStencilSeed, UnresolvedStencilIsNotCertified)
{
    const auto unresolved =
        gpr::neb::saddleCertificateReport(true, true, false, true);
    EXPECT_STREQ(unresolved.label, "unresolved");
    EXPECT_FALSE(unresolved.certified);
    EXPECT_STREQ(gpr::neb::stencilIndexLabel(false, false), "unresolved");

    const auto certified =
        gpr::neb::saddleCertificateReport(true, true, true, false);
    EXPECT_STREQ(certified.label, "yes");
    EXPECT_TRUE(certified.certified);

    gpr::neb::CartesianStencilRefinement refinement;
    refinement.positions = Eigen::MatrixXd::Zero(1, 6);
    refinement.gradients = Eigen::MatrixXd::Zero(1, 6);
    refinement.first_order = false;
    refinement.higher_order = false;
    const auto stencil = gpr::neb::evaluateCartesianOracleStencil(
        center(), step, axes(), analytic);
    if (pot::OracleBatchLayout::world().rank != 0) return;
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("gpr-unresolved-stencil-" + std::to_string(getpid()) + ".json");
    gpr::neb::writeCartesianOracleStencil(path.string(), stencil, {1, 1},
                                          {30, 0, 0, 0, 30, 0, 0, 0, 30},
                                          probes, &refinement);
    std::ifstream stream(path);
    const std::string text{std::istreambuf_iterator<char>(stream),
                           std::istreambuf_iterator<char>()};
    EXPECT_NE(text.find("\"index\":\"unresolved\""), std::string::npos);
    EXPECT_NE(text.find("\"first_order\":false"), std::string::npos);
    EXPECT_EQ(text.find("\"first_order\":true"), std::string::npos);
    std::filesystem::remove(path);
}

// The campaign path is created by the writer. A missing parent used to
// throw and make a certified search exit 2.
TEST_F(OracleStencilSeed, MissingParentDirectoryIsCreated)
{
    if (pot::OracleBatchLayout::world().rank != 0) return;
    const auto stencil = gpr::neb::evaluateCartesianOracleStencil(
        center(), step, axes(), analytic);
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() /
        ("gpr-stencil-parent-" + std::to_string(getpid()));
    std::filesystem::remove_all(directory);
    const std::filesystem::path path =
        directory / "nested" / "oracle-stencil.json";
    ASSERT_FALSE(std::filesystem::exists(directory));
    const std::vector<int> species{1, 1};
    const std::array<double, 9> cell{30, 0, 0, 0, 30, 0, 0, 0, 30};
    gpr::neb::writeCartesianOracleStencil(path.string(), stencil, species, cell,
                                          probes);
    const std::filesystem::path blocked = directory / "not-a-directory";
    {
        std::ofstream blocker(blocked);
        blocker << "x";
    }
    EXPECT_THROW(gpr::neb::writeCartesianOracleStencil(
                     (blocked / "oracle-stencil.json").string(), stencil,
                     species, cell, probes),
                 std::runtime_error);
    std::ifstream stream(path);
    const std::string text{std::istreambuf_iterator<char>(stream),
                           std::istreambuf_iterator<char>()};
    EXPECT_NE(text.find("\"schema_version\":1"), std::string::npos);
    EXPECT_NE(text.find("\"oracle_calls\":13"), std::string::npos);
    std::filesystem::remove_all(directory);
}

// A stencil along fewer directions than coordinates displaces along each
// of them and records them, so a reader can rebuild every row.
TEST_F(OracleStencilSeed, DirectionalStencilRecordsItsDirections)
{
    Eigen::MatrixXd seed(dimension, 3);
    seed << 1, 0, 2, 0, 1, 0, 1, 1, 0, 0, 2, 1, 1, 0, 0, 0, 1, 1;
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(seed);
    const Eigen::MatrixXd directions =
        qr.householderQ() * Eigen::MatrixXd::Identity(dimension, 3);
    int calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& point) {
        ++calls;
        return analytic(point);
    };
    const auto stencil = gpr::neb::evaluateCartesianOracleStencil(
        center(), step, directions, oracle, measuredCenter());
    EXPECT_TRUE(stencil.complete());
    EXPECT_EQ(globalCalls(calls), 6);
    ASSERT_EQ(stencil.positions.cols(), 7);
    const Eigen::MatrixXd points =
        gpr::optim::centralDifferencePoints(center(), step, directions);
    EXPECT_EQ(std::memcmp(stencil.positions.rightCols(6).data(), points.data(),
                          points.size() * sizeof(double)),
              0);
    // The analytic surface is quadratic, so every action is exact and the
    // rebuilt columns of the measured directions are H d.
    const Eigen::MatrixXd actions =
        gpr::neb::stencilDirectionalActions(stencil);
    const Eigen::VectorXd stiffness =
        Eigen::VectorXd::LinSpaced(dimension, 1.0, dimension);
    EXPECT_LT((actions - stiffness.asDiagonal() * directions).norm(), 1e-9);
    if (pot::OracleBatchLayout::world().rank != 0) return;
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("gpr-directional-stencil-" + std::to_string(getpid()) + ".json");
    gpr::neb::writeCartesianOracleStencil(path.string(), stencil, {1, 1},
                                          {30, 0, 0, 0, 30, 0, 0, 0, 30}, 6);
    std::ifstream stream(path);
    const std::string text{std::istreambuf_iterator<char>(stream),
                           std::istreambuf_iterator<char>()};
    EXPECT_NE(text.find("\"schema_version\":3"), std::string::npos);
    EXPECT_NE(text.find("\"directions\":[["), std::string::npos);
    EXPECT_NE(text.find("\"oracle_calls\":6"), std::string::npos);
    std::filesystem::remove(path);
}

TEST_F(OracleStencilSeed, FailedDisplacementRemainsIncompleteWithRetainedCenter)
{
    int calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& point) {
        ++calls;
        if (originalColumn(point) == 1)
            throw std::runtime_error("displacement refused");
        return analytic(point);
    };
    const auto stencil = gpr::neb::evaluateCartesianOracleStencil(
        center(), step, axes(), oracle, measuredCenter());
    EXPECT_TRUE(stencil.center_reused);
    EXPECT_FALSE(stencil.complete());
    EXPECT_TRUE(stencil.observations.valid[0]);
    EXPECT_FALSE(stencil.observations.valid[1]);
    EXPECT_EQ(globalCalls(calls), probes - 1);
}

TEST_F(OracleStencilSeed, RawCenterSignedZerosSurviveOwnerUnion)
{
    auto seed = measuredCenter();
    seed.energy = -0.0;
    seed.gradient(0) = -0.0;
    seed.gradient(1) = 0.0;
    const auto stencil = gpr::neb::evaluateCartesianOracleStencil(
        center(), step, axes(), analytic, seed);
    EXPECT_TRUE(stencil.center_reused);
    EXPECT_TRUE(std::signbit(stencil.observations.energy[0]));
    EXPECT_TRUE(std::signbit(stencil.observations.gradient(0, 0)));
    EXPECT_FALSE(std::signbit(stencil.observations.gradient(0, 1)));
    EXPECT_EQ((stencil.positions.col(0) - seed.position).norm(), 0.0);
}

}  // namespace
