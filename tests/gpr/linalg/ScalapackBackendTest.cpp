// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef GPR_LINALG_SLATE
#include <dlfcn.h>
#endif

#include "../../../gpr/capi/gpridge_c.h"
#include "../../../gpr/linalg/Backend.h"
#include "../../../gpr/linalg/BackendContext.h"
#include "../../../gpr/linalg/DistributedState.h"
#include "RestoreLinalgThreads.h"

namespace {

// Known 3x3 SPD matrix: C = {{4,2,1},{2,5,3},{1,3,6}}
gpr::EigenMatrix make_spd_3x3()
{
    gpr::EigenMatrix C(3, 3);
    C << 4, 2, 1, 2, 5, 3, 1, 3, 6;
    return C;
}

#ifdef GPR_LINALG_SCALAPACK
gpr::EigenMatrix gather_cached_L(bool broadcast_result = false)
{
    auto& st = gpr::linalg::DistributedState::instance();
    gpr::EigenMatrix L =
        st.gather(st.cached_L(), st.cached_L_desc(), st.cached_n(),
                  st.cached_n(), broadcast_result);
    if (L.size() != 0) {
        for (int j = 1; j < L.cols(); ++j)
            for (int i = 0; i < j; ++i)
                L(i, j) = 0.0;
    }
    return L;
}

class ScopedDistributedGrid {
public:
    ScopedDistributedGrid(int block_size, int nprow)
    {
        auto& st = gpr::linalg::DistributedState::instance();
        st.configure(block_size, nprow);
        st.initialize();
    }

    ~ScopedDistributedGrid()
    {
        auto& st = gpr::linalg::DistributedState::instance();
        st.configure(0, 0);
        st.initialize();
    }
};
#endif

}  // namespace

#ifdef GPR_LINALG_SCALAPACK
TEST(ScalapackBackendTest, OverlappingSumsRoundOnce)
{
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    const auto context = state.communication()->view();
    // A second rounding after an extended-precision sum loses the low
    // bit just above the halfway point. Large opposite terms also cancel.
    double data[] = {0.0, 0.0, 0.0};
    if (context.rank == 0) {
        data[0] = 1.0;
        data[1] = -1.0;
        data[2] = 0x1p800;
    } else if (context.rank == 1) {
        data[0] = 0x1.0000000000001p-53;
        data[1] = -0x1.0000000000001p-53;
        data[2] = 0x1p-800;
    } else if (context.rank == 2) {
        data[2] = -0x1p800;
    }
    gpr::linalg::ordered_sum_bcast(data, 3, context);
    const double expected = context.nprocs == 1 ? 1.0 : 0x1.0000000000001p0;
    EXPECT_EQ(data[0], expected);
    EXPECT_EQ(data[1], -expected);
    EXPECT_EQ(data[2], context.nprocs < 3 ? 0x1p800 : 0x1p-800);
}

TEST(ScalapackBackendTest, ColumnVectorGatherPreservesDisjointValues)
{
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    int empty_descriptor[9]{};
    EXPECT_EQ(state.gather_colvector_root(nullptr, empty_descriptor, 0).size(),
              0);
    EXPECT_THROW(state.gather_colvector_root(nullptr, empty_descriptor, -1),
                 std::invalid_argument);
    const int ranks = state.nprocs();
    const double values[] = {
        0.0,
        -0.0,
        1.0,
        -1.0,
        std::nextafter(1.0, 2.0),
        std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max(),
        std::numeric_limits<double>::min(),
        -std::numeric_limits<double>::min(),
        std::numeric_limits<double>::denorm_min(),
        -std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        std::bit_cast<double>(std::uint64_t{0x7ff8000000000042}),
    };
    const auto check = [](const Eigen::VectorXd& actual,
                          const Eigen::VectorXd& expected) {
        ASSERT_EQ(actual.size(), expected.size());
        if (expected.size() > 0)
            EXPECT_EQ(std::memcmp(actual.data(), expected.data(),
                                  expected.size() * sizeof(double)),
                      0);
    };
    for (const int rows: {1, ranks, 0}) {
        ScopedDistributedGrid grid(4, rows);
        for (const int n: {1, 3, 17, 130}) {
            SCOPED_TRACE(::testing::Message()
                         << "grid rows=" << rows << " vector length=" << n);
            Eigen::VectorXd expected(n);
            for (int i = 0; i < n; ++i)
                expected(i) = values[i % (sizeof(values) / sizeof(values[0]))];
            int descriptor[9];
            auto local = state.alloc_local(n, 1, descriptor);
            if (ranks > 1)
                EXPECT_THROW(
                    state.gather_colvector_root(nullptr, descriptor, n, true),
                    std::invalid_argument);
            if (state.local_cols(1) > 0) {
                for (int row = 0; row < state.local_rows(n); ++row) {
                    const int global = state.global_index_for_local(
                        row, state.block_size(), state.myrow(), state.nprow());
                    local[row] = expected(global);
                }
            }
            const auto replicated =
                state.gather_colvector_root(local.data(), descriptor, n, true);
            const auto root_only =
                state.gather_colvector_root(local.data(), descriptor, n, false);
            check(replicated, expected);
            int linear_descriptor[9];
            const auto linear = state.scatter_lin_colvector_root(
                expected, n, linear_descriptor);
            check(state.gather_lin_colvector_root(linear.data(),
                                                  linear_descriptor, n),
                  expected);
            check(root_only, state.is_root() ? expected : Eigen::VectorXd());
        }
    }
}

TEST(ScalapackBackendTest, DenseSolvesRespectTheConfiguredWorkerBudget)
{
    const int previous_linalg = gpr::linalg::configuredLinalgThreads();
    const int previous_workers = gpr::linalg::LocalExecutor().concurrency();
    gpr::linalg::configureKernelThreads(1);
    gpr::linalg::configureLinalgThreads(1);
    EXPECT_EQ(gpr::linalg::ScopedSolveThreads::solveThreadTarget(), 1);
    {
        gpr::linalg::ScopedSolveThreads scope;
        EXPECT_LE(gpr::linalg::blasThreadCount(), 1);
    }
    gpr::linalg::configureLinalgThreads(2);
    const int selected = gpr::linalg::blasThreadCount();
    {
        gpr::linalg::ScopedSolveThreads scope;
        EXPECT_EQ(gpr::linalg::blasThreadCount(), selected);
    }
    EXPECT_EQ(gpr::linalg::blasThreadCount(), selected);
    gpr::linalg::configureKernelThreads(previous_workers);
    gpr::linalg::configureLinalgThreads(previous_linalg);
}

TEST(ScalapackBackendTest, VectorSolvesMatchMatrixSolvesAcrossGrids)
{
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    const int ranks = state.nprocs();
    for (const int rows: {1, ranks, 0}) {
        ScopedDistributedGrid grid(4, rows);
        for (const int n: {1, 3, 17, 65}) {
            SCOPED_TRACE(::testing::Message()
                         << "grid rows=" << rows << " vector length=" << n);
            gpr::EigenMatrix lower = gpr::EigenMatrix::Zero(n, n);
            Eigen::VectorXd rhs(n);
            for (int i = 0; i < n; ++i) {
                lower(i, i) = 1.0 + i / 64.0;
                for (int j = 0; j < i; ++j)
                    lower(i, j) = ((i + j) % 7 - 3) / 64.0;
                rhs(i) = (i % 9 - 4) / 8.0;
            }
            int descriptor[9];
            auto local = state.scatter(lower, n, n, descriptor);
            state.cache_L(std::move(local), descriptor, n);
            const gpr::EigenMatrix cached;
            // Only the root supplies input values; other ranks supply the size.
            const Eigen::VectorXd input =
                state.is_root()
                    ? rhs
                    : Eigen::VectorXd::Constant(
                          n, std::numeric_limits<double>::quiet_NaN());
            const gpr::EigenMatrix matrix_input = input;
            const auto forward = gpr::linalg::forward_solve(cached, input);
            const auto forward_matrix =
                gpr::linalg::forward_solve_mat(cached, matrix_input);
            const auto back = gpr::linalg::back_solve(cached, input);
            const auto back_matrix =
                gpr::linalg::back_solve_mat(cached, matrix_input);
            ASSERT_EQ(forward.size(), n);
            ASSERT_EQ(back.size(), n);
            ASSERT_EQ(forward_matrix.rows(), n);
            ASSERT_EQ(back_matrix.rows(), n);
            ASSERT_EQ(forward_matrix.cols(), 1);
            ASSERT_EQ(back_matrix.cols(), 1);
            EXPECT_EQ(std::memcmp(forward.data(), forward_matrix.data(),
                                  n * sizeof(double)),
                      0);
            EXPECT_EQ(std::memcmp(back.data(), back_matrix.data(),
                                  n * sizeof(double)),
                      0);
            EXPECT_LE((lower * forward - rhs).lpNorm<Eigen::Infinity>(), 1e-12);
            EXPECT_LE(
                (lower.transpose() * back - rhs).lpNorm<Eigen::Infinity>(),
                1e-12);
        }
    }
}
#endif

#ifdef GPR_LINALG_SCALAPACK
TEST(ScalapackBackendTest, ReproduciblePosteriorMatchesOneRankAcrossThreads)
{
    using namespace gpr::linalg;
    DistributedState::instance().initialize();
    gpr::test_helpers::RestoreLinalgThreads restore;
    configureLinalgThreads(1);
    configureTileThreads(1);
    constexpr int n = 37, columns = 11, block = 8;
    gpr::EigenMatrix covariance(n, n), rhs(n, columns);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
            covariance(i, j) =
                std::exp(-0.13 * std::abs(i - j)) + (i == j ? 0.1 : 0.0);
        for (int j = 0; j < columns; ++j)
            rhs(i, j) = std::sin(0.17 * i + 0.31 * j);
    }
    const auto posterior = [&](BackendContext& context) {
        auto& state = context.distributed();
        state.configure(block, 0);
        gpr::EigenMatrix factor;
        const bool ok = context.cholesky(covariance, factor);
        EXPECT_TRUE(ok);
        std::vector<gpr::EigenMatrix> output;
        if (!ok) return output;
        const gpr::EigenMatrix forward = context.forward_solve_mat(factor, rhs);
        const gpr::EigenMatrix solution =
            context.back_solve_mat(factor, forward);
        const gpr::EigenMatrix inverse = context.cholesky_inverse(factor);
        EXPECT_LT((covariance * solution - rhs).cwiseAbs().maxCoeff(), 1e-11);
        EXPECT_LT((covariance * inverse - gpr::EigenMatrix::Identity(n, n))
                      .cwiseAbs()
                      .maxCoeff(),
                  1e-11);
        output.push_back(solution);
        output.push_back(inverse);
        state.invalidate_inv();
        cache_cholesky_inverse(factor, state);
        output.push_back(context.cholesky_inverse(factor));
        output.push_back(
            context.cholesky_inverse_diagonal_distributed(factor, n));
        int descriptor[9];
        auto cross = state.scatter(rhs, n, columns, descriptor);
        output.push_back(context.forward_solve_mat_bilinear_distributed(
            factor, std::move(cross), descriptor, n, columns));
        std::vector<double> lower_inverse;
        const bool inverted =
            context.factor_inverse_lower(factor, n, lower_inverse, descriptor);
        EXPECT_TRUE(inverted);
        if (!inverted) return output;
        const gpr::EigenMatrix gathered =
            state.gather(lower_inverse.data(), descriptor, n, n, true);
        output.push_back(gathered.selfadjointView<Eigen::Lower>());
        return output;
    };
    BackendContext single(std::make_shared<MpiCommunicator>(MPI_COMM_SELF));
    const auto reference = posterior(single);
    ASSERT_EQ(reference.size(), 6);
    for (const int threads: {1, 2}) {
        SCOPED_TRACE(threads);
        configureLinalgThreads(threads);
        configureTileThreads(threads);
        BackendContext distributed(
            std::make_shared<MpiCommunicator>(MPI_COMM_WORLD));
        const auto actual = posterior(distributed);
        ASSERT_EQ(actual.size(), reference.size());
        for (std::size_t i = 0; i < actual.size(); ++i) {
            SCOPED_TRACE(i);
            ASSERT_EQ(actual[i].rows(), reference[i].rows());
            ASSERT_EQ(actual[i].cols(), reference[i].cols());
            EXPECT_EQ(std::memcmp(actual[i].data(), reference[i].data(),
                                  actual[i].size() * sizeof(double)),
                      0);
        }
    }
}

TEST(ScalapackBackendTest, WorkersShareOneFactorAndSolutionAcrossGrids)
{
    gpr::test_helpers::RestoreLinalgThreads restore;
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    const int ranks = state.nprocs();

    const int n = 37;
    gpr::EigenMatrix factor_input = gpr::EigenMatrix::Zero(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            factor_input(i, j) = ((7 * i + 3 * j) % 11 - 5) / 16.0;
    const gpr::EigenMatrix C =
        factor_input * factor_input.transpose() +
        static_cast<double>(n) * gpr::EigenMatrix::Identity(n, n);
    Eigen::VectorXd rhs(n);
    for (int i = 0; i < n; ++i)
        rhs(i) = (i % 5 - 2) / 4.0;
    const Eigen::VectorXd dense_solution = C.llt().solve(rhs);
    // log_det_cholesky returns the sum of the logarithms of diag(L).
    const gpr::EigenMatrix dense_factor = C.llt().matrixL();
    const double dense_log_det = dense_factor.diagonal().array().log().sum();

    bool have_reference = false;
    gpr::EigenMatrix reference_factor;
    Eigen::VectorXd reference_solution;
    double reference_log_det = 0.0;
    for (const int workers: {1, 4}) {
        gpr::linalg::configureLinalgThreads(workers);
        ASSERT_EQ(gpr::linalg::configuredLinalgThreads(), workers);
        ASSERT_EQ(gpr::linalg::tileThreadCount().load(), workers);
        for (const int rows: {1, ranks, 0}) {
            SCOPED_TRACE(::testing::Message()
                         << "workers=" << workers << " grid rows=" << rows);
            ScopedDistributedGrid grid(4, rows);
            gpr::EigenMatrix L;
            ASSERT_TRUE(gpr::linalg::cholesky(C, L));
            const gpr::EigenMatrix factor = gather_cached_L(true);
            const gpr::EigenMatrix cached;
            const Eigen::VectorXd forward =
                gpr::linalg::forward_solve(cached, rhs);
            const Eigen::VectorXd solution =
                gpr::linalg::back_solve(cached, forward);
            const double log_det = gpr::linalg::log_det_cholesky(cached);
            ASSERT_EQ(factor.rows(), n);
            ASSERT_EQ(solution.size(), n);
            EXPECT_LE((solution - dense_solution).lpNorm<Eigen::Infinity>(),
                      1e-12);
            EXPECT_NEAR(log_det, dense_log_det, 1e-11);
            if (!have_reference) {
                reference_factor = factor;
                reference_solution = solution;
                reference_log_det = log_det;
                have_reference = true;
                continue;
            }
            EXPECT_EQ(std::memcmp(factor.data(), reference_factor.data(),
                                  sizeof(double) * n * n),
                      0);
            EXPECT_EQ(std::memcmp(solution.data(), reference_solution.data(),
                                  sizeof(double) * n),
                      0);
            EXPECT_EQ(std::memcmp(&log_det, &reference_log_det, sizeof(double)),
                      0);
        }
    }

    // A change of grid invalidates all cached representations.
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
    ASSERT_TRUE(state.has_cached_L());
    ScopedDistributedGrid different(state.block_size() + 1, 1);
    EXPECT_FALSE(state.has_cached_L());
    EXPECT_FALSE(state.has_cached_inv());
}

TEST(ScalapackBackendTest, ParkedFactorsRequireTheSameStateAndGrid)
{
    using gpr::linalg::DistributedState;
    auto& world = DistributedState::instance();
    world.initialize();
    DistributedState first(world.communication()),
        second(world.communication());
    first.initialize();
    second.initialize();
    ASSERT_EQ(first.grid_generation(), second.grid_generation());
    ASSERT_NE(first.state_id(), second.state_id());
    int descriptor[9];
    const gpr::EigenMatrix matrix = make_spd_3x3().llt().matrixL();
    auto local = first.scatter(matrix, 3, 3, descriptor);
    first.cache_L(std::move(local), descriptor, 3);
    first.claim_cached_L(&first);
    auto snapshot = first.take_cached_L(&first);
    ASSERT_TRUE(first.can_restore_cached_L(snapshot));
    EXPECT_FALSE(second.can_restore_cached_L(snapshot));
    EXPECT_FALSE(second.restore_cached_L(snapshot, &second));
    EXPECT_FALSE(first.restore_cached_L(snapshot, nullptr));
    ASSERT_TRUE(first.restore_cached_L(snapshot, &first));
    EXPECT_TRUE(first.cached_L_owned_by(&first));
    first.configure(first.block_size() + 1, 1);
    first.initialize();
    EXPECT_FALSE(first.can_restore_cached_L(snapshot));
    EXPECT_FALSE(first.restore_cached_L(std::move(snapshot), &first));
    EXPECT_FALSE(first.has_cached_L());
}

// The LP64 decision on descriptors of an order that faulted in pdpotf2
// (n = 100000, nb = 64), without allocating the arrays. On one process and
// on 2 x 2 the local array passes 2^31 - 1 entries; on six processes it
// does not. Every rank must reach the same decision, or the ranks would
// enter different collectives.
// An invalidated factor, transpose or inverse gives its storage back: a
// held buffer is a share of an n x n matrix that would sit beside the next
// factorization (the n = 93000 benchmark was OOM-killed assembling its
// second covariance next to the first factor and its transpose).
TEST(ScalapackBackendTest, InvalidatedCachesReleaseTheirStorage)
{
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    const gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
    ASSERT_TRUE(state.has_cached_L());
    state.cache_U(std::vector<double>(64, 1.0));
    state.cache_inv(std::vector<double>(64, 1.0), state.cached_L_desc(), 3);
    state.invalidate_L();
    state.invalidate_inv();
    EXPECT_FALSE(state.has_cached_L());
    EXPECT_EQ(state.cached_L(), nullptr);
    EXPECT_EQ(state.cached_U(), nullptr);
    EXPECT_EQ(state.cached_inv(), nullptr);
}

TEST(ScalapackBackendTest, Lp64DecisionOnSyntheticDescriptorsIsCollective)
{
    auto& state = gpr::linalg::DistributedState::instance();
    ScopedDistributedGrid grid(64, 0);
    int large[9], small[9];
    state.make_desc(100000, 100000, large);
    state.make_desc(64, 64, small);
    const bool expected =
        gpr::linalg::largestLocalEntries(large, state.nprow(), state.npcol()) >
        gpr::linalg::kLp64IndexLimit;
    if (state.nprocs() == 1 || state.nprocs() == 4) EXPECT_TRUE(expected);
    if (state.nprocs() == 6) EXPECT_FALSE(expected);
    EXPECT_EQ(state.exceeds_lp64(large), expected);
    EXPECT_FALSE(state.exceeds_lp64(small));

    const auto small_entries =
        gpr::linalg::largestLocalEntries(small, state.nprow(), state.npcol());
    EXPECT_LE(small_entries, gpr::linalg::kLp64IndexLimit);
    EXPECT_GE(
        gpr::linalg::largestLocalEntries(large, state.nprow(), state.npcol()),
        small_entries);
    if (expected)
        EXPECT_THROW(state.require_lp64(large, "test"), std::length_error);
    else
        EXPECT_NO_THROW(state.require_lp64(large, "test"));
    EXPECT_NO_THROW(state.require_lp64(small, "test"));
    const int mine = state.exceeds_lp64(large) ? 1 : 0;
    int lowest = 0, highest = 0;
    MPI_Allreduce(&mine, &lowest, 1, MPI_INT, MPI_MIN, state.world_comm());
    MPI_Allreduce(&mine, &highest, 1, MPI_INT, MPI_MAX, state.world_comm());
    EXPECT_EQ(lowest, highest);
    EXPECT_EQ(lowest, static_cast<int>(expected));
    // The same descriptor must hit the 64-bit boundary check under a
    // synthetic LP64 limit, even on a grid with very little local work.
    gpr::linalg::ScopedLp64IndexLimit limit(0);
    EXPECT_TRUE(state.exceeds_lp64(small));
    EXPECT_TRUE(state.exceeds_lp64(large));
}

// Scatter and block gather past the index limit move entries by hand-packed
// panels in place of Cpdgemr2d; the local arrays and the gathered blocks
// carry the same bits as the redistribution below the limit.
TEST(ScalapackBackendTest, ScatterAndGatherPastTheIndexLimitMatchRedistribution)
{
    constexpr int rows = 29, columns = 31;
    gpr::EigenMatrix expected(rows, columns);
    for (int j = 0; j < columns; ++j)
        for (int i = 0; i < rows; ++i)
            expected(i, j) = 0.125 * i - 0.75 * j + 1.0 / (1 + i + j);
    expected(3, 5) = -0.0;
    auto& state = gpr::linalg::DistributedState::instance();
    for (const int grid_rows: {1, 0}) {
        SCOPED_TRACE(grid_rows);
        ScopedDistributedGrid grid(4, grid_rows);
        int reference_desc[9], routed_desc[9];
        const std::vector<double> reference =
            state.scatter(expected, rows, columns, reference_desc);
        std::vector<double> routed;
        {
            gpr::linalg::ScopedLp64IndexLimit limit(0);
            ASSERT_TRUE(state.exceeds_lp64(reference_desc));
            routed = state.scatter(expected, rows, columns, routed_desc);
        }
        ASSERT_EQ(routed.size(), reference.size());
        EXPECT_EQ(std::memcmp(routed.data(), reference.data(),
                              routed.size() * sizeof(double)),
                  0);
        for (const bool replicate: {false, true}) {
            const auto block = state.gather_block(routed.data(), routed_desc, 5,
                                                  7, 17, 13, replicate);
            if (!replicate && !state.is_root()) {
                EXPECT_EQ(block.size(), 0);
                continue;
            }
            const gpr::EigenMatrix wanted = expected.block(5, 7, 17, 13);
            ASSERT_EQ(block.rows(), 17);
            ASSERT_EQ(block.cols(), 13);
            EXPECT_EQ(std::memcmp(block.data(), wanted.data(),
                                  wanted.size() * sizeof(double)),
                      0);
        }
    }
}

#ifndef GPR_LINALG_SLATE
// Forcing every index above the LP64 limit must leave every tile unchanged.
TEST(ScalapackBackendTest, FactorsAndSolvesAreIndependentOfTheLp64Limit)
{
    gpr::test_helpers::RestoreLinalgThreads restore;
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    const int ranks = state.nprocs();
    const int n = 41;
    gpr::EigenMatrix factor_input(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            factor_input(i, j) = ((5 * i + 11 * j) % 13 - 6) / 8.0;
    const gpr::EigenMatrix C =
        factor_input * factor_input.transpose() +
        static_cast<double>(n) * gpr::EigenMatrix::Identity(n, n);
    Eigen::VectorXd rhs(n);
    for (int i = 0; i < n; ++i)
        rhs(i) = (i % 7 - 3) / 5.0;
    struct Result {
        gpr::EigenMatrix factor, inverse;
        Eigen::VectorXd solution;
    };
    const auto run = [&]() {
        Result result;
        gpr::EigenMatrix L;
        EXPECT_TRUE(gpr::linalg::cholesky(C, L));
        result.factor = gather_cached_L(true);
        const gpr::EigenMatrix cached;
        result.solution = gpr::linalg::back_solve(
            cached, gpr::linalg::forward_solve(cached, rhs));
        result.inverse = gpr::linalg::cholesky_inverse(cached);
        return result;
    };
    for (const int rows: {1, ranks, 0}) {
        SCOPED_TRACE(::testing::Message() << "grid rows=" << rows);
        ScopedDistributedGrid grid(4, rows);
        gpr::linalg::configureLinalgThreads(1);
        const Result reference = run();
        gpr::linalg::configureLinalgThreads(4);
        Result routed;
        {
            gpr::linalg::ScopedLp64IndexLimit limit(0);
            routed = run();
        }
        ASSERT_EQ(routed.factor.rows(), n);
        EXPECT_EQ(std::memcmp(routed.factor.data(), reference.factor.data(),
                              sizeof(double) * n * n),
                  0);
        EXPECT_EQ(std::memcmp(routed.solution.data(), reference.solution.data(),
                              sizeof(double) * n),
                  0);
        ASSERT_EQ(routed.inverse.size(), reference.inverse.size());
        EXPECT_EQ(std::memcmp(routed.inverse.data(), reference.inverse.data(),
                              sizeof(double) * reference.inverse.size()),
                  0);
        EXPECT_LE(
            (routed.solution - C.llt().solve(rhs)).lpNorm<Eigen::Infinity>(),
            1e-12);
    }
}
#endif
#endif

TEST(ScalapackBackendTest, CholeskyPD)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;

    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    L = gather_cached_L(true);
#endif

    // Verify L * L^T = C
    gpr::EigenMatrix reconstructed = L * L.transpose();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_NEAR(reconstructed(i, j), C(i, j), 1e-12);
        }
    }
}

#ifdef GPR_LINALG_SCALAPACK
// The cached-factor Schur error used to sum its residual with MPI_Allreduce.
// A one-rank group and the world group must return the same bits, and every
// world rank must see those bits. Meson runs this binary at np 1 and np 4.
TEST(ScalapackBackendTest, CachedFactorSchurErrorMatchesOneRank)
{
    using namespace gpr::linalg;
    DistributedState::instance().initialize();
    gpr::test_helpers::RestoreLinalgThreads restore;
    configureLinalgThreads(1);
    configureTileThreads(1);

    // A smooth exponential kernel rounds to the same Schur bound under
    // MPI_SUM. The residual of this Hilbert factor does not: the double
    // reduction follows the rank tree, and exact_sum_bcast does not.
    constexpr int n = 8;
    gpr::EigenMatrix covariance(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            covariance(i, j) = 1.0 / (1.0 + i + j);
    const auto relative_error = [&](MPI_Comm comm, bool* factored) {
        BackendContext context(std::make_shared<MpiCommunicator>(comm));
        auto& state = context.distributed();
        state.configure(4, 0);
        state.initialize();
        gpr::EigenMatrix factor;
        *factored = context.cholesky(covariance, factor);
        if (!*factored) return std::numeric_limits<double>::quiet_NaN();
        return context.cached_factor_schur_relative_error(n);
    };
    bool serial_ok = false;
    bool world_ok = false;
    const double serial = relative_error(MPI_COMM_SELF, &serial_ok);
    const double distributed = relative_error(MPI_COMM_WORLD, &world_ok);
    ASSERT_TRUE(serial_ok);
    ASSERT_TRUE(world_ok);
    EXPECT_EQ(std::memcmp(&serial, &distributed, sizeof(double)), 0);

    int ranks = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    std::vector<double> gathered(static_cast<std::size_t>(ranks));
    MPI_Allgather(&distributed, 1, MPI_DOUBLE, gathered.data(), 1, MPI_DOUBLE,
                  MPI_COMM_WORLD);
    for (const double value: gathered)
        EXPECT_EQ(std::memcmp(&serial, &value, sizeof(double)), 0);
}
#endif

#ifdef GPR_LINALG_SLATE
TEST(ScalapackBackendTest, RankLocalSlateValidationFailsCollectively)
{
    ScopedDistributedGrid grid(4, 0);
    auto& state = gpr::linalg::DistributedState::instance();
    constexpr int n = 17;
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(n, -0.3, 0.7);
    const gpr::EigenMatrix covariance =
        2.0 * gpr::EigenMatrix::Identity(n, n) + x * x.transpose();
    int desc[9];
    auto factor = state.scatter(covariance, n, n, desc);
    const auto original = factor;
    const int* invalid = state.is_root() ? nullptr : desc;
    EXPECT_FALSE(gpr::linalg::slate_kernels::potrf_lower(factor.data(), invalid,
                                                         n, state));
    EXPECT_EQ(factor, original);
    ASSERT_TRUE(
        gpr::linalg::slate_kernels::potrf_lower(factor.data(), desc, n, state));
    const auto lower = factor;
    EXPECT_FALSE(gpr::linalg::slate_kernels::potri_lower(factor.data(), invalid,
                                                         n, state));
    EXPECT_EQ(factor, lower);
    EXPECT_FALSE(gpr::linalg::slate_kernels::rank_block_cholesky_append_lower(
        factor.data(), desc, n, state.is_root() ? n : n - 3, state));
    EXPECT_EQ(factor, lower);

    const gpr::EigenMatrix rhs = gpr::EigenMatrix::Ones(n, 2);
    int rhs_desc[9];
    auto rhs_local = state.scatter(rhs, n, 2, rhs_desc);
    const auto rhs_original = rhs_local;
    EXPECT_FALSE(gpr::linalg::slate_kernels::trsm_left_lower(
        factor.data(), invalid, n, rhs_local.data(), rhs_desc, 2, false,
        state));
    EXPECT_EQ(rhs_local, rhs_original);

    int eig_desc[9];
    auto eig_local = state.scatter(covariance, n, n, eig_desc);
    const auto eig_original = eig_local;
    auto eig_vectors = eig_local;
    for (const auto& saved:
         {std::vector<double>{}, std::vector<double>{42.0}}) {
        auto eigenvalues = saved;
        EXPECT_FALSE(gpr::linalg::slate_kernels::heev_lower(
            eig_local.data(), eig_desc, n, eig_vectors.data(), invalid,
            eigenvalues, state));
        EXPECT_EQ(eigenvalues, saved);
        EXPECT_EQ(eig_local, eig_original);
        EXPECT_EQ(eig_vectors, eig_original);
    }

    ASSERT_TRUE(
        gpr::linalg::slate_kernels::potri_lower(factor.data(), desc, n, state));
    gpr::EigenMatrix inverse = state.gather(factor.data(), desc, n, n, true);
    inverse = inverse.selfadjointView<Eigen::Lower>();
    EXPECT_LT((covariance * inverse - gpr::EigenMatrix::Identity(n, n)).norm(),
              1e-12);
}
#endif

TEST(ScalapackBackendTest, ConstantUpdatePreservesSmallNoiseAndInverse)
{
    const int n = 17;
    const double noise = 1e-12;
    auto& state = gpr::linalg::DistributedState::instance();
    ScopedDistributedGrid grid(2, 0);
    gpr::EigenMatrix base = noise * gpr::EigenMatrix::Identity(n, n);
    const Eigen::VectorXd update = Eigen::VectorXd::Ones(n);
    Eigen::VectorXd contrast = Eigen::VectorXd::Zero(n);
    contrast(0) = 1.0;
    contrast(n - 1) = -1.0;
    gpr::EigenMatrix factor;
    ASSERT_TRUE(gpr::linalg::cholesky(base, factor));
    const gpr::EigenMatrix inverse_before =
        gpr::linalg::cholesky_inverse(factor);
    ASSERT_EQ(inverse_before.rows(), n);
    ASSERT_TRUE(gpr::linalg::cholesky_rank_update(factor, update));
    const Eigen::VectorXd b = gpr::linalg::forward_solve(factor, contrast);
    EXPECT_NEAR(b.squaredNorm() * noise, 2.0, 1e-12);
    const double expected_logdet =
        (n - 1) * std::log(noise) + std::log(n + noise);
    EXPECT_NEAR(2.0 * gpr::linalg::log_det_cholesky(factor), expected_logdet,
                1e-12);
    const gpr::EigenMatrix inverse = gpr::linalg::cholesky_inverse(factor);
    const gpr::EigenMatrix expected =
        gpr::EigenMatrix::Identity(n, n) -
        gpr::EigenMatrix::Ones(n, n) / (n + noise);
    EXPECT_LT((noise * inverse - expected).norm(), 1e-11);
    EXPECT_TRUE(state.has_cached_L());
}

TEST(ScalapackBackendTest, BlockedConstantUpdateMatchesSequentialRotations)
{
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    const int ranks = state.nprocs();
    for (const int grid_rows: {1, ranks, 0}) {
        for (const int block: {1, 3, 8, 32}) {
            ScopedDistributedGrid grid(block, grid_rows);
            for (const int n: {1, 5, 17}) {
                SCOPED_TRACE(::testing::Message()
                             << "grid rows=" << grid_rows << " block=" << block
                             << " order=" << n);
                gpr::EigenMatrix base = gpr::EigenMatrix::Zero(n, n);
                Eigen::VectorXd update(n);
                for (int j = 0; j < n; ++j) {
                    base(j, j) = 0.5 + 0.1 * j;
                    update(j) = j % 3 == 0 ? 0.0 : 0.25 * (j % 5 - 2);
                    for (int i = j + 1; i < n; ++i)
                        base(i, j) = 0.02 * ((i + 3 * j) % 7 - 3);
                }
                int descriptor[9];
                auto local = state.scatter(base, n, n, descriptor);
                state.cache_L(std::move(local), descriptor, n);
                gpr::EigenMatrix expected = base;
                ASSERT_TRUE(
                    gpr::linalg::rank_one_update_lower(expected, update));
                gpr::EigenMatrix implicit;
                ASSERT_TRUE(
                    gpr::linalg::cholesky_rank_update(implicit, update));
                const gpr::EigenMatrix actual = gather_cached_L(true);
                ASSERT_EQ(actual.rows(), n);
                ASSERT_EQ(actual.cols(), n);
                EXPECT_EQ(std::memcmp(
                              actual.data(), expected.data(),
                              static_cast<std::size_t>(n) * n * sizeof(double)),
                          0);
                const gpr::EigenMatrix covariance =
                    base * base.transpose() + update * update.transpose();
                EXPECT_LT((actual * actual.transpose() - covariance).norm(),
                          1e-13 * covariance.norm());
            }
        }
    }
}

TEST(ScalapackBackendTest, BlockedConstantUpdateInvalidatesOnAnInteriorPivot)
{
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    const int ranks = state.nprocs();
    for (const int grid_rows: {1, ranks, 0}) {
        ScopedDistributedGrid grid(3, grid_rows);
        const int n = 11;
        gpr::EigenMatrix lower = gpr::EigenMatrix::Identity(n, n);
        lower(4, 4) = -1.0;
        int descriptor[9];
        auto local = state.scatter(lower, n, n, descriptor);
        state.cache_L(std::move(local), descriptor, n);
        gpr::EigenMatrix implicit;
        EXPECT_FALSE(gpr::linalg::cholesky_rank_update(
            implicit, Eigen::VectorXd::Ones(n)));
        EXPECT_FALSE(state.has_cached_L());
    }
}

TEST(ScalapackBackendTest, ExplicitInverseKeepsCachedFactorAndSolvesConsistent)
{
    ScopedDistributedGrid grid(2, 0);
    const gpr::EigenMatrix covariance = make_spd_3x3();
    const gpr::EigenMatrix lower = covariance.llt().matrixL();
    gpr::EigenMatrix other = covariance;
    other.diagonal().array() += 4.0;
    gpr::EigenMatrix implicit;
    ASSERT_TRUE(gpr::linalg::cholesky(other, implicit));
    gpr::linalg::cache_cholesky_inverse(implicit);

    const gpr::EigenMatrix inverse = gpr::linalg::cholesky_inverse(lower);
    ASSERT_EQ(inverse.rows(), 3);
    EXPECT_LT((covariance * inverse - gpr::EigenMatrix::Identity(3, 3)).norm(),
              1e-12);
    EXPECT_LT((gather_cached_L(true) - lower).norm(), 1e-12);

    const gpr::EigenMatrix cached;
    const Eigen::Vector3d rhs(1.0, -2.0, 0.5);
    const Eigen::VectorXd forward = gpr::linalg::forward_solve(cached, rhs);
    EXPECT_LT((lower * forward - rhs).norm(), 1e-12);
    const Eigen::VectorXd solution = gpr::linalg::back_solve(cached, forward);
    EXPECT_LT((covariance * solution - rhs).norm(), 1e-12);
    gpr::linalg::cache_cholesky_inverse(cached);
    EXPECT_LT((gpr::linalg::cholesky_inverse(cached) - inverse).norm(), 1e-12);
}

TEST(ScalapackBackendTest, InverseEntriesRespectDescriptorLeadingDimension)
{
    auto& state = gpr::linalg::DistributedState::instance();
    ScopedDistributedGrid grid(4, 0);
    for (const int n: {1, 17}) {
        int desc[9];
        state.make_desc(n, n, desc);
        const int local_rows = state.local_rows(n);
        const int local_cols = state.local_cols(n);
        desc[8] += 3;
        std::vector<double> storage(
            static_cast<std::size_t>(desc[8]) * local_cols, -1.0);
        const auto expected = [](int row, int col) {
            return 128.0 * (std::min(row, col) + 1) + std::max(row, col) + 1;
        };
        for (int col = 0; col < local_cols; ++col) {
            const int global_col = state.global_index_for_local(
                col, state.block_size(), state.mycol(), state.npcol());
            for (int row = 0; row < local_rows; ++row) {
                const int global_row = state.global_index_for_local(
                    row, state.block_size(), state.myrow(), state.nprow());
                storage[row + static_cast<std::size_t>(col) * desc[8]] =
                    expected(global_row, global_col);
            }
        }
        state.cache_inv(std::move(storage), desc, n);
        int checked = 0;
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < n; ++row) {
                if (!state.owns_global_entry(row, col)) continue;
                EXPECT_DOUBLE_EQ(state.cached_inv_local_entry(row, col),
                                 expected(row, col));
                ++checked;
            }
        }
        EXPECT_EQ(checked, local_rows * local_cols);
        state.invalidate_inv();
    }
}

TEST(ScalapackBackendTest, DistributedStateReportsCompileBackend)
{
    auto& state = gpr::linalg::DistributedState::instance();
#ifdef GPR_LINALG_SLATE
    EXPECT_EQ(state.backend_kind(), gpr::linalg::DistributedBackendKind::Slate);
    EXPECT_STREQ(state.backend_name(), "slate");
    EXPECT_EQ(gpr::linalg::DistributedState::compiled_backend(),
              gpr::linalg::DistributedBackendKind::Slate);
#elif defined(GPR_LINALG_SCALAPACK)
    EXPECT_EQ(state.backend_kind(),
              gpr::linalg::DistributedBackendKind::Scalapack);
    EXPECT_STREQ(state.backend_name(), "scalapack");
    EXPECT_EQ(gpr::linalg::DistributedState::compiled_backend(),
              gpr::linalg::DistributedBackendKind::Scalapack);
#else
    EXPECT_EQ(state.backend_kind(), gpr::linalg::DistributedBackendKind::None);
    EXPECT_STREQ(state.backend_name(), "eigen");
    EXPECT_EQ(gpr::linalg::DistributedState::compiled_backend(),
              gpr::linalg::DistributedBackendKind::None);
#endif
}

#ifdef __linux__
TEST(ScalapackBackendTest, CpuShareDividesAnAffinityMaskAmongItsRanks)
{
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    const int affinity = gpr::linalg::affinityCpuCount();
    if (affinity <= 0) GTEST_SKIP() << "affinity mask unavailable";
    MPI_Comm node = MPI_COMM_NULL;
    MPI_Comm_split_type(state.world_comm(), MPI_COMM_TYPE_SHARED, 0,
                        MPI_INFO_NULL, &node);
    int node_ranks = 1;
    MPI_Comm_size(node, &node_ranks);
    std::vector<cpu_set_t> masks(static_cast<std::size_t>(node_ranks));
    cpu_set_t mine;
    CPU_ZERO(&mine);
    ASSERT_EQ(sched_getaffinity(0, sizeof(mine), &mine), 0);
    MPI_Allgather(&mine, static_cast<int>(sizeof(mine)), MPI_BYTE, masks.data(),
                  static_cast<int>(sizeof(mine)), MPI_BYTE, node);
    MPI_Comm_free(&node);
    int same = 0, disjoint = 0;
    for (cpu_set_t& other: masks) {
        cpu_set_t common;
        CPU_AND(&common, &mine, &other);
        if (CPU_EQUAL(&mine, &other)) ++same;
        if (CPU_COUNT(&common) == 0) ++disjoint;
    }
    EXPECT_GE(state.cpu_share(), 1);
    EXPECT_LE(state.cpu_share(), affinity);
    // Ranks launched unbound share one mask; ranks bound to their own CPUs
    // keep them.
    if (same == node_ranks)
        EXPECT_EQ(state.cpu_share(), std::max(1, affinity / node_ranks));
    if (same + disjoint == node_ranks)
        EXPECT_EQ(state.cpu_share(), std::max(1, affinity / same));
}
#endif

#ifdef GPR_LINALG_SLATE
TEST(ScalapackBackendTest, SlateFailurePreservesTheScalapackWorkspace)
{
    auto& st = gpr::linalg::DistributedState::instance();
    st.initialize();
    constexpr int n = 3;
    int desc[9];
    auto a = st.scatter(make_spd_3x3(), n, n, desc);
    auto z = st.alloc_local(n, n, desc);
    const std::vector<double> saved = {3.0, 4.0, 5.0};
    auto eigenvalues = saved;
    // One bad descriptor makes every rank fall back. ScaLAPACK needs
    // exactly n live entries, including on ranks with no local columns.
    EXPECT_FALSE(gpr::linalg::slate_kernels::heev_lower(
        a.data(), st.is_root() ? nullptr : desc, n, z.data(), desc, eigenvalues,
        st));
    EXPECT_EQ(eigenvalues, saved);
}

TEST(ScalapackBackendTest, SlateTaskTeamUsesTheConfiguredNumericalBudget)
{
    using GetThreads = int (*)();
    const auto get_omp_threads = reinterpret_cast<GetThreads>(
        dlsym(RTLD_DEFAULT, "omp_get_max_threads"));
    const auto get_blas_threads = reinterpret_cast<GetThreads>(
        dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
    ASSERT_NE(get_omp_threads, nullptr);
    ASSERT_NE(get_blas_threads, nullptr);

    const int original_linalg = gpr::linalg::configuredLinalgThreads();
    const int original_workers = gpr::linalg::LocalExecutor().concurrency();
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    // The team is capped at the CPUs this rank shares with no other rank of
    // the node (the whole mask at one rank).
    const int share = state.cpu_share();
    const int cpus = share > 0 ? share : gpr::linalg::affinityCpuCount();
    const auto expected = [cpus](int requested) {
        return cpus > 0 ? std::min(requested, cpus) : requested;
    };
    const gpr::EigenMatrix covariance = make_spd_3x3();
    gpr::EigenMatrix factor;
    gpr::linalg::configureKernelThreads(1);
    for (const int threads: {3, 2, 1}) {
        gpr::linalg::configureLinalgThreads(threads);
        for (int repeat = 0; repeat < 2; ++repeat) {
            EXPECT_TRUE(gpr::linalg::cholesky(covariance, factor));
            EXPECT_EQ(get_omp_threads(), expected(threads));
            EXPECT_EQ(get_blas_threads(), 1);
            const gpr::EigenMatrix gathered_factor = gather_cached_L(true);
            EXPECT_LT(
                (gathered_factor * gathered_factor.transpose() - covariance)
                    .norm(),
                1e-12);
        }
    }
    if (gpr::linalg::LocalExecutor::parallelAvailable()) {
        gpr::linalg::configureKernelThreads(3);
        EXPECT_TRUE(gpr::linalg::cholesky(covariance, factor));
        EXPECT_EQ(get_omp_threads(), expected(3));
        EXPECT_EQ(get_blas_threads(), 1);
        const gpr::EigenMatrix gathered_factor = gather_cached_L(true);
        EXPECT_LT(
            (gathered_factor * gathered_factor.transpose() - covariance).norm(),
            1e-12);
    }
    gpr::linalg::configureKernelThreads(original_workers);
    gpr::linalg::configureLinalgThreads(original_linalg);
    gpr::linalg::slate_kernels::configure_nested_blas_threading();
}

TEST(ScalapackBackendTest, SlateCholeskyUsesSingleThreadNestedOpenBlas)
{
    using GetThreads = int (*)();
    auto* symbol = dlsym(RTLD_DEFAULT, "openblas_get_num_threads");
    if (symbol == nullptr) {
        GTEST_SKIP() << "OpenBLAS thread control symbol unavailable";
    }
    auto get_threads = reinterpret_cast<GetThreads>(symbol);

    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));

    EXPECT_EQ(get_threads(), 1);
}

TEST(ScalapackBackendTest, SlateKernelsUseSingleOpenMpTeam)
{
    using GetThreads = int (*)();
    auto* symbol = dlsym(RTLD_DEFAULT, "omp_get_max_threads");
    ASSERT_NE(symbol, nullptr);
    auto get_threads = reinterpret_cast<GetThreads>(symbol);

    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));

    EXPECT_EQ(get_threads(), 1);
}

TEST(ScalapackBackendTest, SlateRestoresNestedBudgetAfterDenseThreadChanges)
{
    using GetThreads = int (*)();
    using SetThreads = void (*)(int);
    const auto get_threads = reinterpret_cast<GetThreads>(
        dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
    const auto set_threads = reinterpret_cast<SetThreads>(
        dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));
    ASSERT_NE(get_threads, nullptr);
    ASSERT_NE(set_threads, nullptr);

    const gpr::EigenMatrix covariance = make_spd_3x3();
    gpr::EigenMatrix factor;
    ASSERT_TRUE(gpr::linalg::cholesky(covariance, factor));
    set_threads(2);
    EXPECT_EQ(get_threads(), 2);
    ASSERT_TRUE(gpr::linalg::cholesky(covariance, factor));
    EXPECT_EQ(get_threads(), 1);

    const Eigen::VectorXd rhs = Eigen::Vector3d(1.0, -2.0, 3.0);
    set_threads(2);
    const Eigen::VectorXd lower = gpr::linalg::forward_solve(factor, rhs);
    EXPECT_EQ(get_threads(), 1);
    set_threads(2);
    const Eigen::VectorXd solution = gpr::linalg::back_solve(factor, lower);
    EXPECT_EQ(get_threads(), 1);
    EXPECT_LT((covariance * solution - rhs).norm(), 1e-12);
}

TEST(ScalapackBackendTest, SlateRepeatedInverseWithTwoTaskWorkers)
{
    struct ThreadBudgetRestore {
        int dense = gpr::linalg::configuredLinalgThreads();
        int workers = gpr::linalg::LocalExecutor().concurrency();
        ~ThreadBudgetRestore()
        {
            gpr::linalg::configureKernelThreads(workers);
            gpr::linalg::configureLinalgThreads(dense);
            gpr::linalg::slate_kernels::configure_nested_blas_threading();
        }
    } restore;
    gpr::linalg::configureKernelThreads(1);
    gpr::linalg::configureLinalgThreads(2);
    ScopedDistributedGrid grid(16, 0);
    auto& state = gpr::linalg::DistributedState::instance();
    const int n = 193;
    gpr::EigenMatrix covariance(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            covariance(i, j) =
                std::exp(-0.05 * std::abs(i - j)) + (i == j ? 1.0 : 0.0);

    for (int repeat = 0; repeat < 16; ++repeat) {
        SCOPED_TRACE(repeat);
        int descriptor[9];
        auto local = state.scatter(covariance, n, n, descriptor);
        ASSERT_TRUE(gpr::linalg::slate_kernels::potrf_lower(local.data(),
                                                            descriptor, n));
        ASSERT_TRUE(gpr::linalg::slate_kernels::potri_lower(local.data(),
                                                            descriptor, n));
        const gpr::EigenMatrix lower =
            state.gather(local.data(), descriptor, n, n, true);
        const gpr::EigenMatrix inverse = lower.selfadjointView<Eigen::Lower>();
        const gpr::EigenMatrix residual =
            covariance * inverse - gpr::EigenMatrix::Identity(n, n);
        EXPECT_LT(residual.cwiseAbs().maxCoeff(), 1e-11);
    }
}

TEST(ScalapackBackendTest, SlateInverseRetainsTilesAcrossRepeatedBroadcasts)
{
    struct ThreadBudgetRestore {
        int dense = gpr::linalg::configuredLinalgThreads();
        int workers = gpr::linalg::LocalExecutor().concurrency();
        ~ThreadBudgetRestore()
        {
            gpr::linalg::configureKernelThreads(workers);
            gpr::linalg::configureLinalgThreads(dense);
            gpr::linalg::slate_kernels::configure_nested_blas_threading();
        }
    } restore;
    gpr::linalg::configureKernelThreads(1);
    gpr::linalg::configureLinalgThreads(2);
    ScopedDistributedGrid grid(64, 0);
    auto& state = gpr::linalg::DistributedState::instance();
    const int n = 350;
    Eigen::VectorXd v(n);
    for (int i = 0; i < n; ++i)
        v[i] = std::sin(0.013 * (i + 1)) / std::sqrt(double(n));
    const gpr::EigenMatrix outer = v * v.transpose();
    const gpr::EigenMatrix covariance =
        gpr::EigenMatrix::Identity(n, n) + outer;
    const gpr::EigenMatrix expected =
        gpr::EigenMatrix::Identity(n, n) - outer / (1.0 + v.squaredNorm());
    int descriptor[9];
    const auto original = state.scatter(covariance, n, n, descriptor);
    int expected_descriptor[9];
    const auto reference = state.scatter(expected, n, n, expected_descriptor);
    std::vector<std::size_t> lower_entries;
    for (int col = 0; col < state.local_cols(n); ++col) {
        const int global_col = state.global_index_for_local(
            col, state.block_size(), state.mycol(), state.npcol());
        for (int row = 0; row < state.local_rows(n); ++row) {
            const int global_row = state.global_index_for_local(
                row, state.block_size(), state.myrow(), state.nprow());
            if (global_row >= global_col)
                lower_entries.push_back(row + std::size_t(col) * descriptor[8]);
        }
    }

    // A partial final tile and repeated broadcasts exercise workspace reuse.
    // The rank-one inverse supplies an independent reference without a solve.
    for (int repeat = 0; repeat < 5000; ++repeat) {
        SCOPED_TRACE(repeat);
        auto local = original;
        ASSERT_TRUE(gpr::linalg::slate_kernels::potrf_lower(local.data(),
                                                            descriptor, n));
        ASSERT_TRUE(gpr::linalg::slate_kernels::potri_lower(local.data(),
                                                            descriptor, n));
        double error = 0.0;
        for (const auto entry: lower_entries) {
            const double delta = std::abs(local[entry] - reference[entry]);
            error = std::isfinite(delta)
                        ? std::max(error, delta)
                        : std::numeric_limits<double>::infinity();
        }
        MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX,
                      state.world_comm());
        ASSERT_LT(error, 1e-11);
    }
}

TEST(ScalapackBackendTest, SlatePotrfPotriMatchesDirectScalapack)
{
    auto& st = gpr::linalg::DistributedState::instance();
    st.initialize();

    const int n = 96;
    gpr::EigenMatrix X(n, n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const double row = static_cast<double>(i + 1);
            const double col = static_cast<double>(j + 1);
            X(i, j) = std::sin(0.013 * row * col) +
                      0.25 * std::cos(0.017 * (row + col));
        }
    }
    const gpr::EigenMatrix C =
        X * X.transpose() +
        static_cast<double>(n) * gpr::EigenMatrix::Identity(n, n);

    int desc_ref[9];
    int desc_slate[9];
    std::vector<double> ref = st.scatter(C, n, n, desc_ref);
    std::vector<double> slate = st.scatter(C, n, n, desc_slate);

    int info = 0;
    int one = 1;
    pdpotrf_("L", &n, ref.data(), &one, &one, desc_ref, &info);
    ASSERT_EQ(info, 0);
    ASSERT_TRUE(
        gpr::linalg::slate_kernels::potrf_lower(slate.data(), desc_slate, n));

    gpr::EigenMatrix ref_factor = st.gather(ref.data(), desc_ref, n, n, true);
    gpr::EigenMatrix slate_factor =
        st.gather(slate.data(), desc_slate, n, n, true);
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            const double scale = std::max(1.0, std::fabs(ref_factor(i, j)));
            EXPECT_NEAR(slate_factor(i, j), ref_factor(i, j), 5e-12 * scale)
                << "factor entry (" << i << ", " << j << ")";
        }
    }

    pdpotri_("L", &n, ref.data(), &one, &one, desc_ref, &info);
    ASSERT_EQ(info, 0);
    ASSERT_TRUE(
        gpr::linalg::slate_kernels::potri_lower(slate.data(), desc_slate, n));

    gpr::EigenMatrix ref_inverse = st.gather(ref.data(), desc_ref, n, n, true);
    gpr::EigenMatrix slate_inverse =
        st.gather(slate.data(), desc_slate, n, n, true);
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            const double scale = std::max(1.0, std::fabs(ref_inverse(i, j)));
            EXPECT_NEAR(slate_inverse(i, j), ref_inverse(i, j), 5e-12 * scale)
                << "inverse entry (" << i << ", " << j << ")";
        }
    }
}
#endif

TEST(ScalapackBackendTest, CholeskyNonPD)
{
    gpr::EigenMatrix M(2, 2);
    M << 1, 0, 0, -1;

    gpr::EigenMatrix L;
    EXPECT_FALSE(gpr::linalg::cholesky(M, L));
}

TEST(ScalapackBackendTest, ForwardSolve)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    const gpr::EigenMatrix L_dense = gather_cached_L(true);
#else
    const gpr::EigenMatrix& L_dense = L;
#endif

    Eigen::VectorXd b(3);
    b << 1, 2, 3;

    Eigen::VectorXd x = gpr::linalg::forward_solve(L, b);

    // Verify L * x = b
    Eigen::VectorXd Lx = L_dense * x;
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(Lx(i), b(i), 1e-12);
    }
}

TEST(ScalapackBackendTest, BackSolve)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    const gpr::EigenMatrix L_dense = gather_cached_L(true);
#else
    const gpr::EigenMatrix& L_dense = L;
#endif

    Eigen::VectorXd b(3);
    b << 1, 2, 3;

    Eigen::VectorXd x = gpr::linalg::back_solve(L, b);

    // Verify L^T * x = b
    Eigen::VectorXd LTx = L_dense.transpose() * x;
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(LTx(i), b(i), 1e-12);
    }
}

TEST(ScalapackBackendTest, ForwardSolveMat)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    const gpr::EigenMatrix L_dense = gather_cached_L(true);
#else
    const gpr::EigenMatrix& L_dense = L;
#endif

    gpr::EigenMatrix B(3, 2);
    B << 1, 4, 2, 5, 3, 6;

    gpr::EigenMatrix X = gpr::linalg::forward_solve_mat(L, B);

    // Verify L * X = B
    gpr::EigenMatrix LX = L_dense * X;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 2; ++j) {
            EXPECT_NEAR(LX(i, j), B(i, j), 1e-12);
        }
    }
}

TEST(ScalapackBackendTest, ForwardSolveMatColumnSquaredNorm)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    const gpr::EigenMatrix L_dense = gather_cached_L(true);
#else
    const gpr::EigenMatrix& L_dense = L;
#endif

    gpr::EigenMatrix B(3, 2);
    B << 1, 4, 2, 5, 3, 6;

    const gpr::EigenMatrix X = gpr::linalg::forward_solve_mat(L, B);
    ASSERT_EQ(L_dense.rows(), B.rows());
    const Eigen::VectorXd expected = X.colwise().squaredNorm().transpose();
    const Eigen::VectorXd actual =
        gpr::linalg::forward_solve_mat_colwise_squared_norm(L, B);

    ASSERT_EQ(actual.size(), expected.size());
    for (int i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual(i), expected(i), 1e-12);
}

#ifdef GPR_LINALG_SCALAPACK
TEST(ScalapackBackendTest, ColumnNormRoundsOnceAcrossProcessRows)
{
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    const int m = 2 * state.block_size() + 1;
    gpr::EigenMatrix rhs = gpr::EigenMatrix::Zero(m, 2);
    rhs(0, 0) = rhs(m / 2, 0) = rhs(m - 1, 0) = 0x1p-538;
    rhs(0, 1) = std::numeric_limits<double>::max();
    int desc[9];
    auto data = state.scatter(rhs, m, 2, desc);
    const auto norms =
        gpr::linalg::columnSquaredNormsExact(data, desc, m, 2, state);
    EXPECT_EQ(norms(0), 0x1p-1074);
    EXPECT_EQ(norms(1), std::numeric_limits<double>::infinity());
}

TEST(ScalapackBackendTest, ColumnReductionsUseTheSuppliedPanelLayout)
{
    gpr::linalg::BackendContext workspace;
    auto& state = workspace.distributed();
    state.configure(4, 0);
    state.initialize();
    constexpr int rows = 7, columns = 11;
    constexpr int mb = 3, nb = 2;
    for (int layout = 0; layout < 3; ++layout) {
        SCOPED_TRACE(layout);
        int desc[9];
        if (layout == 0)
            state.make_desc(rows, columns, desc);
        else if (layout == 1)
            state.make_lin_desc(rows, columns, desc);
        else
            state.make_col_desc(rows, columns, desc);

        const int ctxt = desc[1];
        int nr, nc, row, col;
        Cblacs_gridinfo(ctxt, &nr, &nc, &row, &col);
        const int rsrc = nr - 1, csrc = nc - 1;
        const int local_rows = numroc_(&rows, &mb, &row, &rsrc, &nr);
        const int local_cols = numroc_(&columns, &nb, &col, &csrc, &nc);
        const int lld = local_rows + 3;
        int info = 0;
        descinit_(desc, &rows, &columns, &mb, &nb, &rsrc, &csrc, &ctxt, &lld,
                  &info);
        ASSERT_EQ(info, 0);
        std::vector<double> data(lld * local_cols,
                                 std::numeric_limits<double>::quiet_NaN());
        for (int j = 0; j < columns; ++j) {
            if ((j / nb + csrc) % nc != col) continue;
            const int local_j = j / nb / nc * nb + j % nb;
            for (int i = 0; i < local_rows; ++i)
                data[local_j * lld + i] = j + 1;
        }

        // The last row and column of the stored panel are outside this solve.
        const Eigen::VectorXd prior =
            Eigen::VectorXd::Constant(columns - 1, 1024.0);
        const auto norms = gpr::linalg::columnSquaredNormsExact(
            data, desc, rows - 1, columns - 1, state);
        const auto schur = gpr::linalg::columnSchurComplementsExact(
            data, desc, rows - 1, columns - 1, prior, state);
        for (int j = 0; j < columns - 1; ++j) {
            const double expected = (rows - 1) * (j + 1) * (j + 1);
            EXPECT_EQ(norms(j), expected);
            EXPECT_EQ(schur(j), prior(j) - expected);
        }
    }
}

TEST(ScalapackBackendTest, ForwardSolveMatColumnSquaredNormDistributedBuffer)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));

    gpr::EigenMatrix L_dense = gather_cached_L(true);

    gpr::EigenMatrix B(3, 2);
    B << 1, 4, 2, 5, 3, 6;

    auto& st = gpr::linalg::DistributedState::instance();
    int desc_b[9];
    std::vector<double> b_buf = st.scatter(B, 3, 2, desc_b);

    const gpr::EigenMatrix X_dense =
        L_dense.triangularView<Eigen::Lower>().solve(B);
    const Eigen::VectorXd expected =
        X_dense.colwise().squaredNorm().transpose();
    const Eigen::VectorXd actual =
        gpr::linalg::forward_solve_mat_colwise_squared_norm_distributed(
            L, std::move(b_buf), desc_b, 3, 2);

    ASSERT_EQ(actual.size(), expected.size());
    for (int i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual(i), expected(i), 1e-12);
}
#endif

TEST(ScalapackBackendTest, CholeskyInverse)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    const gpr::EigenMatrix L_dense = gather_cached_L(true);
#else
    const gpr::EigenMatrix& L_dense = L;
#endif

    gpr::EigenMatrix Cinv = gpr::linalg::cholesky_inverse(L);

    // Verify Cinv * C = I
    ASSERT_EQ(L_dense.rows(), C.rows());
    gpr::EigenMatrix I = Cinv * C;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double expected = (i == j) ? 1.0 : 0.0;
            EXPECT_NEAR(I(i, j), expected, 1e-12);
        }
    }
}

TEST(ScalapackBackendTest, TraceProduct)
{
    gpr::EigenMatrix A(2, 2);
    A << 1, 2, 3, 4;

    gpr::EigenMatrix B(2, 2);
    B << 5, 6, 7, 8;

    // sum(A .* B) = 1*5 + 2*6 + 3*7 + 4*8 = 5 + 12 + 21 + 32 = 70
    EXPECT_DOUBLE_EQ(gpr::linalg::trace_product(A, B), 70.0);
}

#ifdef GPR_LINALG_SCALAPACK
TEST(ScalapackBackendTest, DefaultGridUsesSquareFactorization)
{
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(1, 4), 1);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(2, 4), 1);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(4, 4), 2);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(8, 4), 2);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(12, 4), 3);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(16, 4), 4);
}

TEST(ScalapackBackendTest, InitializeCanReconfigureBlockSize)
{
    auto& st = gpr::linalg::DistributedState::instance();
    st.initialize();

    const int initial_block = st.block_size();
    const int requested_block = (initial_block == 7) ? 8 : 7;

    st.initialize(requested_block);
    EXPECT_EQ(st.block_size(), requested_block);

    st.initialize(initial_block);
    EXPECT_EQ(st.block_size(), initial_block);
}

TEST(ScalapackBackendTest, ConfigureOverridesCallSiteBlockSize)
{
    auto& st = gpr::linalg::DistributedState::instance();
    st.configure(11, 0);
    st.initialize(7);
    EXPECT_EQ(st.block_size(), 11);

    st.configure(0, 0);
    st.initialize(7);
    EXPECT_EQ(st.block_size(), 7);
}
#endif

TEST(ScalapackBackendTest, TraceCholeskySolveMatchesDenseInverse)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    L = gather_cached_L(true);
#endif

    gpr::EigenMatrix B(3, 3);
    B << 2, 1, 0, 1, 3, 1, 0, 1, 4;

    const gpr::EigenMatrix Cinv = C.inverse();
    const double dense_trace = (Cinv * B).trace();
    const double solve_trace =
        gpr::linalg::trace_cholesky_solve_scalapack(L, B);

    EXPECT_NEAR(solve_trace, dense_trace, 1e-12);
}

#ifdef GPR_LINALG_SCALAPACK
TEST(ScalapackBackendTest, CachedInverseSymmetricTraceMatchesSolveTrace)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));

    gpr::EigenMatrix B(3, 3);
    B << 2, 1, 0, 1, 3, 1, 0, 1, 4;

    auto& st = gpr::linalg::DistributedState::instance();
    int desc_b[9];
    std::vector<double> b_buf = st.scatter(B, 3, 3, desc_b);

    const double solve_trace =
        gpr::linalg::trace_cholesky_solve_scalapack_distributed(L, b_buf.data(),
                                                                desc_b, 3, 3);

    gpr::linalg::cache_cholesky_inverse(L);
    const double cached_inverse_trace =
        gpr::linalg::trace_cached_inverse_times_symmetric_distributed(
            b_buf.data(), desc_b, 3);

    EXPECT_NEAR(cached_inverse_trace, solve_trace,
                1e-12 * std::max(1.0, std::fabs(solve_trace)));
}

TEST(ScalapackBackendTest, CachedInverseObservationTileTraceMatchesDense)
{
    auto& st = gpr::linalg::DistributedState::instance();
    st.initialize();
    if (st.nprocs() != 1) GTEST_SKIP() << "np=1 local-buffer contraction";

    gpr::EigenMatrix C(6, 6);
    C << 7.0, 0.4, 0.3, 0.2, 0.1, 0.05, 0.4, 6.5, 0.6, 0.25, 0.15, 0.1, 0.3,
        0.6, 7.2, 0.35, 0.2, 0.12, 0.2, 0.25, 0.35, 6.8, 0.45, 0.18, 0.1, 0.15,
        0.2, 0.45, 7.4, 0.3, 0.05, 0.1, 0.12, 0.18, 0.3, 6.9;

    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
    gpr::linalg::cache_cholesky_inverse(L);

    gpr::EigenMatrix block(3, 3);
    block << 0.2, -0.1, 0.4, 1.3, 0.5, -0.7, -0.2, 0.9, 0.8;

    const gpr::EigenMatrix Cinv = C.inverse();
    const int tile_size = 2;
    const int row_component = 1;
    const int col_component = 0;

    double expected = 0.0;
    double expected_transpose = 0.0;
    for (int local_j = 0; local_j < block.cols(); ++local_j) {
        const int global_col = local_j * tile_size + col_component;
        for (int local_i = 0; local_i < block.rows(); ++local_i) {
            const int global_row = local_i * tile_size + row_component;
            if (global_row < global_col) continue;
            const double weight = (global_row == global_col) ? 1.0 : 2.0;
            expected +=
                weight * Cinv(global_row, global_col) * block(local_i, local_j);
            expected_transpose +=
                weight * Cinv(global_row, global_col) * block(local_j, local_i);
        }
    }

    const double actual =
        gpr::linalg::cached_inverse_observation_tile_trace_np1(
            block, row_component, col_component, tile_size);
    const double actual_transpose =
        gpr::linalg::cached_inverse_observation_tile_trace_np1(
            block, row_component, col_component, tile_size, true);
    const double unchecked =
        gpr::linalg::observation_tile_lower_trace_colmajor_unchecked(
            Cinv.data(), static_cast<int>(Cinv.rows()),
            static_cast<int>(Cinv.rows()), block, row_component, col_component,
            tile_size);
    const double unchecked_transpose =
        gpr::linalg::observation_tile_lower_trace_colmajor_unchecked(
            Cinv.data(), static_cast<int>(Cinv.rows()),
            static_cast<int>(Cinv.rows()), block, row_component, col_component,
            tile_size, true);

    EXPECT_NEAR(actual, expected, 1e-12);
    EXPECT_NEAR(actual_transpose, expected_transpose, 1e-12);
    EXPECT_NEAR(unchecked, expected, 1e-12);
    EXPECT_NEAR(unchecked_transpose, expected_transpose, 1e-12);
}
#endif

TEST(ScalapackBackendTest, LogDetCholesky)
{
#ifdef GPR_LINALG_SCALAPACK
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
    gpr::EigenMatrix L_dense = gather_cached_L(true);
    double expected = 0.0;
    for (int i = 0; i < L_dense.rows(); ++i)
        expected += std::log(L_dense(i, i));
    EXPECT_NEAR(gpr::linalg::log_det_cholesky(L), expected, 1e-12);
#endif
#ifndef GPR_LINALG_SCALAPACK
    gpr::EigenMatrix L = gpr::EigenMatrix::Zero(3, 3);
    L(0, 0) = 2.0;
    L(1, 1) = 3.0;
    L(2, 2) = 5.0;

    // sum(ln(diag)) = ln(2) + ln(3) + ln(5)
    double expected = std::log(2.0) + std::log(3.0) + std::log(5.0);
    EXPECT_NEAR(gpr::linalg::log_det_cholesky(L), expected, 1e-15);
#endif
}

#ifdef GPR_LINALG_SCALAPACK
TEST(ScalapackBackendTest, RecommendedBlockSizeIsStableAcrossRanks)
{
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_block_size(7, 1), 7);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_block_size(7, 2), 7);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_block_size(7, 8), 7);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_block_size(7, 16), 7);
}

TEST(ScalapackBackendTest, RecommendedProcessGridStaysCloseToSquare)
{
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(2, 7), 1);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(4, 7), 2);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(8, 7), 2);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(16, 14), 4);
    EXPECT_EQ(gpr::linalg::DistributedState::recommended_nprow(16, 129), 4);
}
#endif

#ifdef GPR_LINALG_SCALAPACK
#include <Eigen/SVD>

TEST(ScalapackBackendTest, DistributedColumnProductCoversUnevenAndEmptyBlocks)
{
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    for (int n: {0, 1, 2, 7, 2 * state.nprocs() + 1}) {
        gpr::EigenMatrix A(5, 3), B(3, n), C;
        for (int i = 0; i < A.rows(); ++i)
            for (int j = 0; j < A.cols(); ++j)
                A(i, j) = i - 2 * j;
        for (int i = 0; i < B.rows(); ++i)
            for (int j = 0; j < B.cols(); ++j)
                B(i, j) = 3 * i + j - 4;
        ASSERT_TRUE(gpr::linalg::distributed_gemm_nn(A, B, C));
        ASSERT_EQ(C.rows(), 5);
        ASSERT_EQ(C.cols(), n);
        const gpr::EigenMatrix expected = A * B;
        EXPECT_EQ((C - expected).squaredNorm(), 0.0);
    }
}

TEST(ScalapackBackendTest,
     DistributedPosteriorProductMatchesDenseOnPartialTiles)
{
    gpr::linalg::BackendContext workspace;
    auto& state = workspace.distributed();
    state.configure(4, 0);
    for (const int order: {1, 17}) {
        gpr::EigenMatrix design(order, order);
        for (int i = 0; i < order; ++i)
            for (int j = 0; j < order; ++j)
                design(i, j) = std::sin(0.3 * i + 0.7 * j);
        gpr::EigenMatrix covariance = design * design.transpose();
        covariance.diagonal().array() += 0.5;
        gpr::EigenMatrix factor;
        ASSERT_TRUE(workspace.cholesky(covariance, factor));
        const Eigen::LLT<gpr::EigenMatrix> reference(covariance);
        ASSERT_EQ(reference.info(), Eigen::Success);
        for (const int columns: {0, 1, 5, 13}) {
            SCOPED_TRACE(::testing::Message() << order << " " << columns);
            gpr::EigenMatrix rhs(order, columns);
            for (int i = 0; i < order; ++i)
                for (int j = 0; j < columns; ++j)
                    rhs(i, j) = std::cos(0.2 * i - 0.5 * j);
            int descriptor[9]{};
            std::vector<double> local;
            if (columns > 0)
                local = state.scatter(rhs, order, columns, descriptor);
            const gpr::EigenMatrix actual =
                workspace.forward_solve_mat_bilinear_distributed(
                    factor, std::move(local), descriptor, order, columns);
            const gpr::EigenMatrix expected =
                rhs.transpose() * reference.solve(rhs);
            ASSERT_EQ(actual.rows(), columns);
            ASSERT_EQ(actual.cols(), columns);
            EXPECT_LT((actual - expected).norm(), 2e-12);
            EXPECT_EQ((actual - actual.transpose()).squaredNorm(), 0.0);
        }
    }
}

TEST(ScalapackBackendTest, EmptyTrainingPosteriorDiagonalIsThePrior)
{
    gpr::linalg::BackendContext workspace;
    auto& state = workspace.distributed();
    state.configure(4, 0);
    state.initialize();
    const gpr::EigenMatrix no_factor;
    const int queries = 3;
    Eigen::VectorXd prior(queries);
    prior << 2.5, 0.75, 1.0e-3;
    int descriptor[9]{};

    // With no observation the posterior is the prior. The diagonal must be
    // written, not left as the caller's default-constructed vector.
    Eigen::VectorXd diagonal;
    const gpr::EigenMatrix gram =
        workspace.forward_solve_mat_bilinear_distributed(
            no_factor, {}, descriptor, 0, queries, &prior, &diagonal);
    EXPECT_EQ(gram.rows(), queries);
    EXPECT_EQ(gram.cols(), queries);
    EXPECT_EQ(gram.squaredNorm(), 0.0);
    ASSERT_EQ(diagonal.size(), queries);
    EXPECT_EQ((diagonal - prior).squaredNorm(), 0.0);

    // The diagonal-only stable entry point returns the prior as well.
    const bool previous = gpr::linalg::stablePosteriorVarianceEnabled();
    gpr::linalg::configureStablePosteriorVariance(true);
    const Eigen::VectorXd only =
        workspace.bordered_cholesky_diagonal_distributed(
            no_factor, {}, descriptor, 0, queries, prior);
    gpr::linalg::configureStablePosteriorVariance(previous);
    ASSERT_EQ(only.size(), queries);
    EXPECT_EQ((only - prior).squaredNorm(), 0.0);
}

TEST(ScalapackBackendTest, NarrowSolveMatchesDenseAcrossFactorReplacements)
{
    gpr::linalg::BackendContext workspace;
    auto& state = workspace.distributed();
    state.configure(4, 0);
    state.initialize();
    const int order = 4 * std::max(3, state.nprocs()) + 3;
    gpr::EigenMatrix design(order, order), rhs(order, 3);
    for (int i = 0; i < order; ++i) {
        for (int j = 0; j < order; ++j)
            design(i, j) = std::sin(0.17 * i + 0.31 * j);
        for (int j = 0; j < rhs.cols(); ++j)
            rhs(i, j) = std::cos(0.23 * i - 0.41 * j);
    }
    for (double diagonal: {0.5, 2.0}) {
        gpr::EigenMatrix covariance = design * design.transpose();
        covariance.diagonal().array() += diagonal;
        const Eigen::LLT<gpr::EigenMatrix> reference(covariance);
        ASSERT_EQ(reference.info(), Eigen::Success);
        gpr::EigenMatrix factor;
        ASSERT_TRUE(workspace.cholesky(covariance, factor));
        const gpr::EigenMatrix expected_forward =
            reference.matrixL().solve(rhs);
        const gpr::EigenMatrix expected_backward =
            reference.matrixU().solve(rhs);
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto forward = workspace.forward_solve_mat(factor, rhs);
            const auto backward = workspace.back_solve_mat(factor, rhs);
            EXPECT_LT((forward - expected_forward).norm(), 2e-11);
            EXPECT_LT((backward - expected_backward).norm(), 2e-11);
            EXPECT_LT(
                (workspace.forward_solve_mat_colwise_squared_norm(factor, rhs) -
                 expected_forward.colwise().squaredNorm().transpose())
                    .norm(),
                2e-11);
        }
    }
}

TEST(ScalapackBackendTest, NarrowSolveTracksInPlaceFactorUpdates)
{
    gpr::linalg::BackendContext workspace;
    auto& state = workspace.distributed();
    state.configure(4, 0);
    state.initialize();
    const int order = 4 * std::max(3, state.nprocs()) + 3;
    gpr::EigenMatrix covariance = gpr::EigenMatrix::Identity(order, order);
    gpr::EigenMatrix factor;
    ASSERT_TRUE(workspace.cholesky(covariance, factor));
    const gpr::EigenMatrix rhs = gpr::EigenMatrix::Ones(order, 3);
    EXPECT_LT((workspace.forward_solve_mat(factor, rhs) - rhs).norm(), 2e-12);
    double* local = state.cached_L_mut();
    const int stride = state.cached_L_desc()[8];
    for (int j = 0; j < state.local_cols(order); ++j) {
        const int global_j = state.global_index_for_local(
            j, state.block_size(), state.mycol(), state.npcol());
        if ((global_j / state.block_size()) % state.nprow() != state.myrow())
            continue;
        const int i = state.local_index_for_global(
            global_j, state.block_size(), state.myrow(), state.nprow());
        local[i + static_cast<std::size_t>(j) * stride] *= 2.0;
    }
    EXPECT_LT((workspace.forward_solve_mat(factor, rhs) - 0.5 * rhs).norm(),
              2e-12);
}

TEST(ScalapackBackendTest, DistributedGatherPreservesRectangularPanels)
{
    constexpr int rows = 1025, columns = 2049;
    gpr::EigenMatrix expected(rows, columns);
    for (int column = 0; column < columns; ++column)
        for (int row = 0; row < rows; ++row)
            expected(row, column) = 0.25 * row - 0.5 * column;
    for (const int block_size: {32, 4096}) {
        SCOPED_TRACE(block_size);
        gpr::linalg::BackendContext workspace;
        auto& state = workspace.distributed();
        state.configure(block_size, 0);
        state.initialize();
        int descriptor[9];
        const auto local = state.scatter(expected, rows, columns, descriptor);
        const auto replicated =
            state.gather(local.data(), descriptor, rows, columns);
        ASSERT_EQ(replicated.rows(), rows);
        ASSERT_EQ(replicated.cols(), columns);
        EXPECT_EQ((replicated - expected).cwiseAbs().maxCoeff(), 0.0);
        const auto root_only =
            state.gather(local.data(), descriptor, rows, columns, false);
        if (state.is_root()) {
            ASSERT_EQ(root_only.rows(), rows);
            ASSERT_EQ(root_only.cols(), columns);
            EXPECT_EQ((root_only - expected).cwiseAbs().maxCoeff(), 0.0);
        } else {
            EXPECT_EQ(root_only.size(), 0);
        }
    }
}

TEST(ScalapackBackendTest, SingleColumnGatherPreservesEveryRepresentation)
{
    constexpr int rows = 19, columns = 13;
    const std::uint64_t patterns[] = {
        0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000001ULL,
        0x8000000000000001ULL, 0x7fefffffffffffffULL, 0xffefffffffffffffULL,
        0x7ff0000000000000ULL, 0xfff0000000000000ULL, 0x7ff8000000001234ULL,
        0xfff8000000005678ULL, 0x3ff0000000000001ULL};
    gpr::linalg::BackendContext workspace;
    auto& state = workspace.distributed();
    state.configure(4, 0);
    state.initialize();
    for (int layout = 0; layout < 3; ++layout) {
        int descriptor[9];
        if (layout == 0)
            state.make_desc(rows, columns, descriptor);
        else if (layout == 1)
            state.make_lin_desc(rows, columns, descriptor);
        else
            state.make_col_desc(rows, columns, descriptor);
        int grid_rows, grid_columns, row, column;
        Cblacs_gridinfo(descriptor[1], &grid_rows, &grid_columns, &row,
                        &column);
        const int row_origin = grid_rows - 1, column_origin = grid_columns - 1;
        const int row_block = 3, column_block = 5;
        const int local_rows =
            numroc_(&rows, &row_block, &row, &row_origin, &grid_rows);
        const int local_columns = numroc_(&columns, &column_block, &column,
                                          &column_origin, &grid_columns);
        const int leading_dimension = local_rows + 7;
        const int context = descriptor[1];
        int info = 0;
        descinit_(descriptor, &rows, &columns, &row_block, &column_block,
                  &row_origin, &column_origin, &context, &leading_dimension,
                  &info);
        ASSERT_EQ(info, 0);
        std::vector<double> local(leading_dimension *
                                  std::max(1, local_columns));
        gpr::EigenMatrix expected(rows, columns);
        for (int j = 0; j < columns; ++j) {
            for (int i = 0; i < rows; ++i) {
                const auto pattern =
                    patterns[(i + 3 * j) % std::size(patterns)];
                expected(i, j) = std::bit_cast<double>(pattern);
                if ((i / row_block + row_origin) % grid_rows != row ||
                    (j / column_block + column_origin) % grid_columns != column)
                    continue;
                const int local_i =
                    (i / row_block / grid_rows) * row_block + i % row_block;
                const int local_j =
                    (j / column_block / grid_columns) * column_block +
                    j % column_block;
                local[local_i + local_j * leading_dimension] = expected(i, j);
            }
        }
        for (const int first_row: {0, 4}) {
            for (const int first_column: {0, 6, 12}) {
                for (const bool replicate: {false, true}) {
                    SCOPED_TRACE(::testing::Message()
                                 << layout << " " << first_row << " "
                                 << first_column << " " << replicate);
                    const int count = rows - first_row;
                    const auto actual =
                        state.gather_block(local.data(), descriptor, first_row,
                                           first_column, count, 1, replicate);
                    if (replicate || state.is_root()) {
                        const gpr::EigenMatrix reference =
                            expected.block(first_row, first_column, count, 1);
                        ASSERT_EQ(actual.rows(), count);
                        ASSERT_EQ(actual.cols(), 1);
                        EXPECT_EQ(std::memcmp(actual.data(), reference.data(),
                                              count * sizeof(double)),
                                  0);
                    } else {
                        EXPECT_EQ(actual.size(), 0);
                    }
                }
            }
        }
    }
}

TEST(ScalapackBackendTest, GatherHonorsGridOriginsAndPaddedLeadingDimensions)
{
    constexpr int rows = 19, columns = 23;
    gpr::EigenMatrix expected(rows, columns);
    for (int j = 0; j < columns; ++j)
        for (int i = 0; i < rows; ++i)
            expected(i, j) = 0.25 * i - 0.5 * j;
    expected(0, 0) = -0.0;
    gpr::linalg::BackendContext workspace;
    auto& state = workspace.distributed();
    state.configure(4, 0);
    state.initialize();
    int source[9];
    const auto distributed = state.scatter(expected, rows, columns, source);
    for (int layout = 0; layout < 3; ++layout) {
        SCOPED_TRACE(layout);
        int descriptor[9];
        if (layout == 0)
            state.make_desc(rows, columns, descriptor);
        else if (layout == 1)
            state.make_lin_desc(rows, columns, descriptor);
        else
            state.make_col_desc(rows, columns, descriptor);
        int grid_rows, grid_columns, row, column;
        Cblacs_gridinfo(descriptor[1], &grid_rows, &grid_columns, &row,
                        &column);
        const int row_origin = grid_rows - 1, column_origin = grid_columns - 1;
        const int row_block = 3, column_block = 5;
        const int local_rows =
            numroc_(&rows, &row_block, &row, &row_origin, &grid_rows);
        const int local_columns = numroc_(&columns, &column_block, &column,
                                          &column_origin, &grid_columns);
        const int leading_dimension = local_rows + 7;
        const int context = descriptor[1];
        int info = 0;
        descinit_(descriptor, &rows, &columns, &row_block, &column_block,
                  &row_origin, &column_origin, &context, &leading_dimension,
                  &info);
        ASSERT_EQ(info, 0);
        std::vector<double> local(
            leading_dimension * std::max(1, local_columns),
            std::numeric_limits<double>::quiet_NaN());
        Cpdgemr2d(rows, columns, distributed.data(), 1, 1, source, local.data(),
                  1, 1, descriptor, state.compute_ictxt());
        for (const bool replicate: {false, true}) {
            for (const bool prefix: {false, true}) {
                SCOPED_TRACE(::testing::Message()
                             << replicate << " " << prefix);
                const int m = prefix ? 7 : rows, n = prefix ? 11 : columns;
                const auto gathered =
                    state.gather(local.data(), descriptor, m, n, replicate);
                if (replicate || state.is_root()) {
                    const gpr::EigenMatrix reference =
                        expected.topLeftCorner(m, n);
                    ASSERT_EQ(gathered.rows(), m);
                    ASSERT_EQ(gathered.cols(), n);
                    EXPECT_EQ(std::memcmp(gathered.data(), reference.data(),
                                          reference.size() * sizeof(double)),
                              0);
                } else {
                    EXPECT_EQ(gathered.size(), 0);
                }
            }
        }
    }
}

TEST(ScalapackBackendTest, DistributedFactorSnapshotRetainsIdleRanks)
{
    gpr::linalg::BackendContext workspace;
    auto& state = workspace.distributed();
    state.configure(64, 0);
    const gpr::EigenMatrix covariance = 2.0 * gpr::EigenMatrix::Identity(3, 3);
    gpr::EigenMatrix factor;
    ASSERT_TRUE(workspace.cholesky(covariance, factor));
    state.claim_cached_L(&workspace);
    auto snapshot = state.take_cached_L(&workspace);
    ASSERT_TRUE(snapshot.valid());
    ASSERT_TRUE(state.restore_cached_L(std::move(snapshot), &workspace));
    EXPECT_TRUE(state.cached_L_owned_by(&workspace));
    const Eigen::Vector3d rhs(1.0, -2.0, 3.0);
    const Eigen::VectorXd solution =
        workspace.back_solve(factor, workspace.forward_solve(factor, rhs));
    EXPECT_LT((solution - 0.5 * rhs).norm(), 1e-14);
}

TEST(ScalapackBackendTest, DistributedColumnProductMatchesLongDoubleDots)
{
    constexpr int m = 129, k = 137, n = 133;
    gpr::EigenMatrix A(m, k), B(k, n), C;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < k; ++j)
            A(i, j) = std::sin(0.13 * i + 0.17 * j);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < n; ++j)
            B(i, j) = std::cos(0.23 * i - 0.11 * j);
    ASSERT_TRUE(gpr::linalg::distributed_gemm_nn(A, B, C));
    ASSERT_EQ(C.rows(), m);
    ASSERT_EQ(C.cols(), n);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            long double expected = 0.0L;
            for (int l = 0; l < k; ++l)
                expected += static_cast<long double>(A(i, l)) * B(l, j);
            EXPECT_NEAR(C(i, j), static_cast<double>(expected), 2e-13);
        }
    }
}

TEST(ScalapackBackendTest, DistributedColumnProductRejectsAliasingAndBadShapes)
{
    gpr::EigenMatrix A = gpr::EigenMatrix::Identity(3, 3);
    gpr::EigenMatrix B = gpr::EigenMatrix::Ones(3, 2);
    gpr::EigenMatrix C = gpr::EigenMatrix::Constant(1, 1, 7.0);
    EXPECT_FALSE(gpr::linalg::distributed_gemm_nn(A, B, A));
    EXPECT_FALSE(gpr::linalg::distributed_gemm_nn(A, B, B));
    EXPECT_FALSE(gpr::linalg::distributed_gemm_nn(B, A, C));
    EXPECT_EQ((A - gpr::EigenMatrix::Identity(3, 3)).squaredNorm(), 0.0);
    EXPECT_EQ((B - gpr::EigenMatrix::Ones(3, 2)).squaredNorm(), 0.0);
    ASSERT_EQ(C.size(), 1);
    EXPECT_EQ(C(0, 0), 7.0);
}

// Distributed thin SVD (pdgesvd) must reproduce the serial Eigen SVD: same
// singular values and a reconstruction U S V^T == A. Runs at np=1 and np=4
// (the harness wires both); the result is gathered to replicated, so every rank
// asserts the same. This is the HS-SVD strong-scaling kernel (#89).
TEST(ScalapackBackendTest, DistributedThinSvdMatchesSerial)
{
    const int m = 12, n = 30;  // short-fat design (nobs x N modes)
    gpr::EigenMatrix A(m, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            A(i, j) = std::sin(0.3 * i + 1) * std::cos(0.2 * j + 0.5) +
                      0.01 * (i - j);

    gpr::EigenMatrix U, V;
    Eigen::VectorXd S;
    ASSERT_TRUE(gpr::linalg::distributed_thin_svd(A, U, S, V));

    Eigen::BDCSVD<gpr::EigenMatrix> ref(
        A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const int k = std::min(m, n);
    ASSERT_EQ(S.size(), k);
    // Singular values match (descending order, both libraries).
    for (int i = 0; i < k; ++i)
        EXPECT_NEAR(S(i), ref.singularValues()(i), 1e-10);
    // Reconstruction U S V^T == A (sign-robust: tests the product, not
    // factors).
    const gpr::EigenMatrix rec = U * S.asDiagonal() * V.transpose();
    EXPECT_LT((rec - A).norm() / A.norm(), 1e-10);
    // Left factor orthonormal (cond(Psi)=1, the HS-SVD invariant).
    const gpr::EigenMatrix UtU = U.transpose() * U;
    EXPECT_LT((UtU - gpr::EigenMatrix::Identity(k, k)).norm(), 1e-10);
}

// Mode-distributed thin SVD (#89 strong-scaling entry): each rank passes ONLY
// the contiguous column block it owns (col_block_range) -- the full m x n
// design is never formed on one rank -- and the Cpdgemr2d redistribution +
// pdgesvd must reproduce the serial Eigen SVD identically. At np=1 one rank
// owns all columns (degenerate-but-valid); at np=4 the four ranks own disjoint
// contiguous mode blocks.
TEST(ScalapackBackendTest, DistributedThinSvdColblockMatchesSerial)
{
    const int m = 12, n = 30;  // short-fat design (nobs x N modes)
    auto column = [](int i, int j) {
        return std::sin(0.3 * i + 1) * std::cos(0.2 * j + 0.5) + 0.01 * (i - j);
    };

    auto& st = gpr::linalg::DistributedState::instance();
    st.initialize();
    int start = 0, count = 0;
    st.col_block_range(n, start, count);

    // This rank builds ONLY its contiguous column slice [start, start+count).
    gpr::EigenMatrix A_local(m, count);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < count; ++j)
            A_local(i, j) = column(i, start + j);

    gpr::EigenMatrix U, V;
    Eigen::VectorXd S;
    ASSERT_TRUE(
        gpr::linalg::distributed_thin_svd_colblock(A_local, m, n, U, S, V));

    // Reference: full design assembled serially, Eigen SVD.
    gpr::EigenMatrix A(m, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            A(i, j) = column(i, j);
    Eigen::BDCSVD<gpr::EigenMatrix> ref(
        A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const int k = std::min(m, n);
    ASSERT_EQ(S.size(), k);
    for (int i = 0; i < k; ++i)
        EXPECT_NEAR(S(i), ref.singularValues()(i), 1e-10);
    const gpr::EigenMatrix rec = U * S.asDiagonal() * V.transpose();
    EXPECT_LT((rec - A).norm() / A.norm(), 1e-10);
    const gpr::EigenMatrix UtU = U.transpose() * U;
    EXPECT_LT((UtU - gpr::EigenMatrix::Identity(k, k)).norm(), 1e-10);
}

// TSQR thin SVD (#90): each rank passes only its contiguous mode-column block;
// the local-QR + R-reduction + small-SVD pipeline (pure MPI + Eigen, no
// ScaLAPACK) must reproduce the serial Eigen SVD. At np=4 the four ranks hold
// disjoint mode-row blocks of A^T; at np=1 one rank holds all of it.
TEST(ScalapackBackendTest, DistributedThinSvdTsqrMatchesSerial)
{
    const int m = 12, n = 30;  // nobs x N modes (A^T is N x nobs, tall-skinny)
    auto column = [](int i, int j) {
        return std::sin(0.3 * i + 1) * std::cos(0.2 * j + 0.5) + 0.01 * (i - j);
    };
    auto& st = gpr::linalg::DistributedState::instance();
    st.initialize();
    int start = 0, count = 0;
    st.col_block_range(n, start, count);
    gpr::EigenMatrix A_local(m, count);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < count; ++j)
            A_local(i, j) = column(i, start + j);

    gpr::EigenMatrix U, V;
    Eigen::VectorXd S;
    ASSERT_TRUE(gpr::linalg::distributed_thin_svd_tsqr(A_local, m, n, U, S, V));

    gpr::EigenMatrix A(m, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            A(i, j) = column(i, j);
    Eigen::BDCSVD<gpr::EigenMatrix> ref(
        A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const int k = std::min(m, n);
    ASSERT_EQ(S.size(), k);
    for (int i = 0; i < k; ++i)
        EXPECT_NEAR(S(i), ref.singularValues()(i), 1e-10);
    const gpr::EigenMatrix rec = U * S.asDiagonal() * V.transpose();
    EXPECT_LT((rec - A).norm() / A.norm(), 1e-10);
    const gpr::EigenMatrix UtU = U.transpose() * U;
    EXPECT_LT((UtU - gpr::EigenMatrix::Identity(k, k)).norm(), 1e-10);
}

TEST(ScalapackBackendTest,
     DistributedThinSvdTsqrKeepsSmallSingularModesOrthonormal)
{
    // A = U diag(S) V^T with S spanning eleven decades. Forming the right
    // singular vectors as A^T U S^-1 divides the rounding of A^T U, of order
    // eps ||A||, by s_min, so the small-mode columns of V lose orthogonality
    // at eps s_max / s_min (about 1e-5 here); composing the local and stacked
    // Householder factors with U_R keeps every column orthonormal to eps.
    const int m = 12, n = 30;  // nobs x N modes, k = m
    gpr::EigenMatrix G(n, m), H(m, m);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j)
            G(i, j) = std::sin(0.7 * i + 0.3 * j + 1.0) + std::cos(0.2 * i * j);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            H(i, j) = std::cos(0.5 * i - 0.4 * j) + 0.1 * (i == j);
    const gpr::EigenMatrix V_ref =
        Eigen::HouseholderQR<gpr::EigenMatrix>(G).householderQ() *
        gpr::EigenMatrix::Identity(n, m);
    const gpr::EigenMatrix U_ref =
        Eigen::HouseholderQR<gpr::EigenMatrix>(H).householderQ() *
        gpr::EigenMatrix::Identity(m, m);
    Eigen::VectorXd S_ref(m);
    for (int i = 0; i < m; ++i)
        S_ref(i) = std::pow(10.0, -i);
    const gpr::EigenMatrix A = U_ref * S_ref.asDiagonal() * V_ref.transpose();

    auto& st = gpr::linalg::DistributedState::instance();
    st.initialize();
    int start = 0, count = 0;
    st.col_block_range(n, start, count);
    const gpr::EigenMatrix A_local = A.middleCols(start, count);

    gpr::EigenMatrix U, V;
    Eigen::VectorXd S;
    ASSERT_TRUE(gpr::linalg::distributed_thin_svd_tsqr(A_local, m, n, U, S, V));
    ASSERT_EQ(S.size(), m);
    ASSERT_EQ(U.rows(), m);
    ASSERT_EQ(V.rows(), n);
    ASSERT_EQ(V.cols(), m);
    for (int i = 0; i < m; ++i)
        EXPECT_NEAR(S(i), S_ref(i), 1e-13);
    const gpr::EigenMatrix VtV = V.transpose() * V;
    EXPECT_LT((VtV - gpr::EigenMatrix::Identity(m, m)).norm(), 1e-10);
    const gpr::EigenMatrix UtU = U.transpose() * U;
    EXPECT_LT((UtU - gpr::EigenMatrix::Identity(m, m)).norm(), 1e-10);
    const gpr::EigenMatrix rec = U * S.asDiagonal() * V.transpose();
    EXPECT_LT((rec - A).norm() / A.norm(), 1e-10);
    // Well separated modes are recovered up to sign; the subspace angle of
    // mode i is bounded by eps s_max / gap_i, so the check stops where the
    // gap reaches 1e-7.
    for (int i = 0; i < m && S_ref(i) >= 1e-6; ++i) {
        EXPECT_NEAR(std::abs(V.col(i).dot(V_ref.col(i))), 1.0, 1e-8);
        EXPECT_NEAR(std::abs(U.col(i).dot(U_ref.col(i))), 1.0, 1e-8);
    }
}

#include "../../../gpr/ml/gp/StableBasis.h"

TEST(ScalapackBackendTest, DistributedKernelAppendPreservesCovarianceAndSolve)
{
    constexpr int old_n = 513, added_n = 9, n = old_n + added_n;
    gpr::EigenMatrix features(n, 23);
    for (int i = 0; i < features.rows(); ++i)
        for (int j = 0; j < features.cols(); ++j)
            features(i, j) =
                std::sin(0.17 * i + 0.31 * j) + std::cos(0.11 * i * (j + 1));
    gpr::EigenMatrix K = features * features.transpose() / features.cols();
    for (int i = 0; i < n; ++i)
        K(i, i) += 0.4 + 0.001 * i;

    gpr::StableBasisND old_basis, appended;
    old_basis.factorizeKernel(K.topLeftCorner(old_n, old_n), 1e-13, 0.0);
    ASSERT_TRUE(appended.factorizeKernelAppend(
        old_basis, K.topRightCorner(old_n, added_n),
        K.bottomRightCorner(added_n, added_n), 1e-13, 0.0));
    ASSERT_EQ(appended.rank(), n);
    const auto& U = appended.leftSingularVectors();
    const auto& S = appended.singularValues();
    const gpr::EigenMatrix reconstructed =
        U * S.array().square().matrix().asDiagonal() * U.transpose();
    EXPECT_LT((reconstructed - K).norm() / K.norm(), 1e-11);
    EXPECT_LT((U.transpose() * U - gpr::EigenMatrix::Identity(n, n)).norm(),
              1e-10);

    const Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(n, -1.0, 1.0);
    constexpr double noise = 1e-4;
    const Eigen::VectorXd projected = U.transpose() * y;
    const Eigen::VectorXd solved =
        U * (projected.array() / (S.array().square() + noise)).matrix();
    const Eigen::VectorXd residual = (K * solved + noise * solved) - y;
    EXPECT_LT(residual.norm() / y.norm(), 1e-11);
}

TEST(ScalapackBackendTest, GpuEigensolverPolicyMatchesMpiWorldSize)
{
    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    int process_count = 0;
    ASSERT_EQ(MPI_Comm_size(MPI_COMM_WORLD, &process_count), MPI_SUCCESS);
    EXPECT_EQ(gpr::detail::useGpuEigensolverForProcessCount(process_count),
              process_count == 1);
}

// The mode-distributed design build (factorizeGPCartesianDistributed, #89) must
// produce the SAME gradient-enhanced GP as the serial factorizeGPCartesian.
// The posterior mean A^T (K+sigma2 I)^{-1} y is basis-independent, so the
// predicted energy is sign-robust under SVD sign/degeneracy ambiguity: serial
// and distributed predictEnergy must agree to ~1e-9. At np=4 the four ranks
// each build a disjoint block of the N mode-columns; at np=1 one rank builds
// all of them (so this also guards the serial-equivalent code path).
TEST(ScalapackBackendTest, FactorizeGPCartesianDistributedMatchesSerial)
{
    const int d = 3, M = 6, C = 3;  // 3 descriptors, 6 configs, 3 force comps
    const int max_degree = 8;
    gpr::EigenMatrix X(M, d);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < d; ++j)
            X(i, j) = 0.4 + 0.15 * std::sin(1.7 * i + 0.9 * j);
    std::vector<gpr::EigenMatrix> jac(M, gpr::EigenMatrix(d, C));
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < d; ++k)
            for (int c = 0; c < C; ++c)
                jac[i](k, c) = std::cos(0.5 * i + 1.3 * k - 0.7 * c) + 0.05 * k;
    Eigen::VectorXd eps(d);
    for (int j = 0; j < d; ++j)
        eps(j) = 0.8 + 0.1 * j;

    gpr::StableBasisND serial, dist;
    serial.factorizeGPCartesian(X, eps, /*alpha=*/1.0, /*overall_scale=*/1.0,
                                max_degree, jac, /*component_major=*/true);
    ASSERT_TRUE(dist.factorizeGPCartesianDistributed(
        X, eps, 1.0, 1.0, max_degree, jac, /*component_major=*/true));

    // Same Mercer mode count and (truncation is data-driven) numerical rank.
    EXPECT_EQ(serial.numBasis(), dist.numBasis());
    EXPECT_EQ(serial.rank(), dist.rank());

    // Targets in [E ; G] order (component_major G); arbitrary smooth values.
    const int nobs = M + M * C;
    Eigen::VectorXd y(nobs);
    for (int i = 0; i < nobs; ++i)
        y(i) = std::sin(0.3 * i) + 0.2 * i;
    const double sigma2 = 1e-6;
    const Eigen::VectorXd p_s = serial.posteriorMeanReducedCoeffs(y, sigma2);
    const Eigen::VectorXd p_d = dist.posteriorMeanReducedCoeffs(y, sigma2);

    gpr::EigenMatrix Xstar(4, d);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < d; ++j)
            Xstar(i, j) = 0.45 + 0.1 * i - 0.03 * j;
    const Eigen::VectorXd mu_s = serial.predictEnergy(Xstar, p_s);
    const Eigen::VectorXd mu_d = dist.predictEnergy(Xstar, p_d);
    EXPECT_LT((mu_s - mu_d).norm(), 1e-9);
}

TEST(ScalapackBackendTest, DistributedSymmetricEigenHasNoSerialFloor)
{
    EXPECT_EQ(gpr::linalg::kMinDistributedSymmetricEigenOrder, 1);
}

TEST(ScalapackBackendTest,
     DistributedDualKernelFactorizationMatchesSerialPosteriorAction)
{
    int mpi_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    if (mpi_size != 6) {
        GTEST_SKIP() << "six-rank distributed grid contract";
    }
    ScopedDistributedGrid grid(/*block_size=*/4, /*nprow=*/2);

    constexpr Eigen::Index n = 36;
    constexpr Eigen::Index r = 18;
    gpr::EigenMatrix Z(n, r);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < r; ++j) {
            Z(i, j) = std::sin(0.17 * static_cast<double>((i + 1) * (j + 2))) +
                      0.3 * std::cos(0.11 * static_cast<double>(i + 3 * j + 1));
        }
    }
    const Eigen::HouseholderQR<gpr::EigenMatrix> qr(Z);
    const gpr::EigenMatrix Q =
        qr.householderQ() * gpr::EigenMatrix::Identity(n, r);

    Eigen::VectorXd eig(r);
    for (Eigen::Index i = 0; i < r; ++i) {
        const double band = static_cast<double>(i / 3);
        const double split = static_cast<double>(i % 3);
        eig(i) = std::pow(0.38, band) * (1.0 + 2.0e-10 * split);
    }
    const gpr::EigenMatrix K = Q * eig.asDiagonal() * Q.transpose();

    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        y(i) = std::sin(0.23 * static_cast<double>(i + 1)) +
               0.4 * std::cos(0.07 * static_cast<double>(i * i + 3));
    }
    gpr::EigenMatrix rhs(n, 5);
    for (Eigen::Index i = 0; i < rhs.rows(); ++i) {
        for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
            rhs(i, j) = std::cos(0.13 * static_cast<double>((i + 2) * (j + 1)));
        }
    }

    constexpr double sigma2 = 1.0e-6;
    gpr::StableBasisND serial;
    if (!serial.factorizeKernelLapackRrr(K, /*sv_rtol=*/0.0,
                                         /*sv_abs_tol=*/0.0,
                                         /*sv_chop_tol=*/0.0)) {
        serial.factorizeKernel(K, /*sv_rtol=*/0.0, /*sv_abs_tol=*/0.0,
                               /*sv_chop_tol=*/0.0);
    }
    gpr::StableBasisND distributed;
    ASSERT_TRUE(distributed.factorizeKernelDistributed(
        K, /*sv_rtol=*/0.0, /*sv_abs_tol=*/0.0, /*sv_chop_tol=*/0.0));

    const gpr::EigenMatrix K_serial = serial.reconstructKernel(true);
    const gpr::EigenMatrix K_distributed = distributed.reconstructKernel(true);
    const double kernel_rel =
        (K_distributed - K_serial).norm() / std::max(1.0, K_serial.norm());

    const gpr::StableBasisPosteriorWeights serial_weights =
        serial.noisyPosteriorWeights(y, sigma2);
    const gpr::StableBasisPosteriorWeights distributed_weights =
        distributed.noisyPosteriorWeights(y, sigma2);
    const Eigen::VectorXd serial_mu = K * serial_weights.alpha;
    const Eigen::VectorXd distributed_mu = K * distributed_weights.alpha;
    const double mu_rel =
        (distributed_mu - serial_mu).norm() / std::max(1.0, serial_mu.norm());
    const Eigen::VectorXd serial_quad =
        serial.noisyRangeSelfQuadratic(rhs, sigma2);
    const Eigen::VectorXd distributed_quad =
        distributed.noisyRangeSelfQuadratic(rhs, sigma2);
    const double quad_rel = (distributed_quad - serial_quad).norm() /
                            std::max(1.0, serial_quad.norm());
    const double regularized_condition_bound =
        (eig.maxCoeff() + sigma2) / sigma2;
    const double gamma_n =
        static_cast<double>(n) * std::numeric_limits<double>::epsilon() /
        (1.0 - static_cast<double>(n) * std::numeric_limits<double>::epsilon());
    const double posterior_rel_bound =
        8.0 * gamma_n * regularized_condition_bound;

    EXPECT_LE(kernel_rel, 1.0e-10) << "kernel_rel=" << kernel_rel;
    EXPECT_LE(mu_rel, posterior_rel_bound)
        << "mu_rel=" << mu_rel
        << " backward-stable bound=" << posterior_rel_bound;
    EXPECT_LE(quad_rel, 1.0e-10) << "quad_rel=" << quad_rel;
}
#endif
