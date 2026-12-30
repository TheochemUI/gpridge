// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Backend-equivalence tests for KernelInverse implementations.
//
// The 200-row PSD fixture is built from K = A A^T + 1e-3 I with A drawn
// from mt19937(42). Determinism across runs is critical: every concrete
// KernelInverse impl in this file is validated against an in-test Eigen
// LLT reference using the same fixture, so any regression triggers a
// numeric mismatch rather than silently bit-shifting.
//
// Tolerances:
//   - DenseLLT vs Eigen LLT (same algorithm under different wrappers):
//     1e-10 relative L2 / scalar error.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

#include "../../../gpr/linalg/CusolverInverse.h"
#include "../../../gpr/linalg/DenseLLTInverse.h"
#include "../../../gpr/linalg/LocalExecutor.h"
#include "RestoreLinalgThreads.h"
#ifdef GPR_LINALG_SCALAPACK
#include <vector>

#include "../../../gpr/linalg/Backend.h"
#include "../../../gpr/linalg/DistributedState.h"
#include "../../../gpr/linalg/ScalapackPDPotrfInverse.h"
#ifdef GPR_LINALG_SLATE
#include "../../../gpr/linalg/SlateKernels.h"
#endif
#endif

namespace {

// Build the fixed 200-row PSD matrix used across every test in this file.
// K = A A^T + 1e-3 I. The 1e-3 jitter floors the smallest eigenvalue
// so Cholesky succeeds without dancing around the PD boundary.
gpr::EigenMatrix makeFixture(int n)
{
    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    gpr::EigenMatrix A(n, n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            A(i, j) = nd(rng);
        }
    }
    gpr::EigenMatrix K = A * A.transpose();
    K.diagonal().array() += 1e-3;
    return K;
}

// Deterministic vector RHS: same seed each call so the fixture stays
// reproducible across the whole TU.
Eigen::VectorXd makeRhsVector(int n, unsigned seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::VectorXd b(n);
    for (int i = 0; i < n; ++i) {
        b(i) = nd(rng);
    }
    return b;
}

// Deterministic dense matrix RHS.
gpr::EigenMatrix makeRhsMatrix(int n, int k, unsigned seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    gpr::EigenMatrix B(n, k);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < k; ++j) {
            B(i, j) = nd(rng);
        }
    }
    return B;
}

constexpr int kFixtureN = 200;
constexpr double kRelTol = 1e-10;

// Tile-aligned fixture for the np=4 ScalapackPDPotrfInverse path.
//
// The default DistributedState::block_size_ is 64 (see
// DistributedState::initialize fall-through when the caller does not configure
// an override. At np=4 the DistributedState::recommended_nprow rule (block_size
// > 16 branch) returns sqrt(nprocs) = 2, giving a 2x2 BLACS grid. block-cyclic
// divisibility on a 2x2 grid with mb=64 wants N % (block_size * sqrt(nprocs))
// == 0, so 64 * 2 = 128 must divide N.
//
// Picking N = 256 satisfies 256 % 128 == 0 and gives every rank a 128x128
// local slab spanning 2 tiles per dim per rank. This is genuine non-trivial
// distribution: every rank holds 2x2 = 4 of the 16 global tiles, exercising
// owner-aware off-diagonal panel update in pdpotrf and the cross-row /
// cross-col communication in pdtrsm. Contrast with the existing
// kFixtureN = 200 path: at np=1 the grid is 1x1 and the "distributed" slab
// is a verbatim copy of K, so neither pdpotrf nor pdtrsm exchange anything.
constexpr int kFixtureNp4 = 256;

}  // namespace

TEST(DenseLLTInverseTest, FactoriseSucceedsOnPSD)
{
    const auto K = makeFixture(kFixtureN);
    gpr::linalg::DenseLLTInverse op;
    ASSERT_TRUE(op.factorise(K));
    EXPECT_EQ(op.kind(), gpr::linalg::KernelInverse::Kind::RankLocal);
}

TEST(DenseLLTInverseTest, SolveMatchesEigenLLT)
{
    const auto K = makeFixture(kFixtureN);
    Eigen::LLT<gpr::EigenMatrix> ref(K);
    const Eigen::VectorXd b = makeRhsVector(kFixtureN, 7);

    gpr::linalg::DenseLLTInverse op;
    ASSERT_TRUE(op.factorise(K));

    const Eigen::VectorXd x = op.solve(b);
    const Eigen::VectorXd x_ref = ref.solve(b);
    const double rel = (x - x_ref).norm() / x_ref.norm();
    EXPECT_LT(rel, kRelTol) << "rel L2 err = " << rel;
}

TEST(DenseLLTInverseTest, SolveMatMatchesEigenLLT)
{
    const auto K = makeFixture(kFixtureN);
    Eigen::LLT<gpr::EigenMatrix> ref(K);
    const gpr::EigenMatrix B = makeRhsMatrix(kFixtureN, 5, 11);

    gpr::linalg::DenseLLTInverse op;
    ASSERT_TRUE(op.factorise(K));

    const gpr::EigenMatrix X = op.solve_mat(B);
    const gpr::EigenMatrix X_ref = ref.solve(B);
    const double rel = (X - X_ref).norm() / X_ref.norm();
    EXPECT_LT(rel, kRelTol) << "rel Frobenius err = " << rel;
}

TEST(DenseLLTInverseTest, LogDetMatchesDirect)
{
    const auto K = makeFixture(kFixtureN);
    Eigen::LLT<gpr::EigenMatrix> ref(K);
    const double ref_logdet =
        2.0 * ref.matrixL().toDenseMatrix().diagonal().array().log().sum();

    gpr::linalg::DenseLLTInverse op;
    ASSERT_TRUE(op.factorise(K));

    EXPECT_NEAR(op.log_det(), ref_logdet, kRelTol * std::fabs(ref_logdet));
}

TEST(DenseLLTInverseTest, TraceInvTimesMatchesDirect)
{
    const auto K = makeFixture(kFixtureN);
    gpr::EigenMatrix A = makeRhsMatrix(kFixtureN, kFixtureN, 13);
    A = 0.5 * (A + A.transpose());  // symmetrise; tr(K^-1 A) is nicer on sym A

    Eigen::LLT<gpr::EigenMatrix> ref(K);
    const double t_ref = ref.solve(A).trace();

    gpr::linalg::DenseLLTInverse op;
    ASSERT_TRUE(op.factorise(K));

    EXPECT_NEAR(op.trace_inv_times(A), t_ref, kRelTol * std::fabs(t_ref));
}

TEST(DenseLLTInverseTest, ThrowsBeforeFactorise)
{
    gpr::linalg::DenseLLTInverse op;
    // Wrap each [[nodiscard]] op call in a lambda so the EXPECT_THROW
    // macro discards the returned proxy without a -Wunused-result warn.
    EXPECT_THROW({ (void)op.solve(Eigen::VectorXd::Zero(2)); },
                 std::logic_error);
    EXPECT_THROW({ (void)op.solve_mat(gpr::EigenMatrix::Zero(2, 2)); },
                 std::logic_error);
    EXPECT_THROW({ (void)op.log_det(); }, std::logic_error);
    EXPECT_THROW({ (void)op.trace_inv_times(gpr::EigenMatrix::Zero(2, 2)); },
                 std::logic_error);
}

TEST(DenseLLTInverseTest, ConcurrentOpsRestoreEigenThreadsAndStayDeterministic)
{
    struct RestoreThreads {
        int value = Eigen::nbThreads();
        ~RestoreThreads()
        {
            Eigen::setNbThreads(value);
        }
    } restore;

    const auto K0 = makeFixture(kFixtureN);
    auto K1 = makeFixture(kFixtureN);
    K1.diagonal().array() += 0.35;
    const Eigen::VectorXd b0 = makeRhsVector(kFixtureN, 7);
    const Eigen::VectorXd b1 = makeRhsVector(kFixtureN, 17);
    const gpr::EigenMatrix B0 = makeRhsMatrix(kFixtureN, 8, 11);
    const gpr::EigenMatrix B1 = makeRhsMatrix(kFixtureN, 8, 21);
    gpr::EigenMatrix A0 = makeRhsMatrix(kFixtureN, kFixtureN, 13);
    A0 = 0.5 * (A0 + A0.transpose());
    gpr::EigenMatrix A1 = makeRhsMatrix(kFixtureN, kFixtureN, 23);
    A1 = 0.5 * (A1 + A1.transpose());

    Eigen::setNbThreads(1);
    gpr::linalg::DenseLLTInverse ref0, ref1;
    ASSERT_TRUE(ref0.factorise(K0));
    ASSERT_TRUE(ref1.factorise(K1));
    const Eigen::VectorXd ref_x0 = ref0.solve(b0);
    const Eigen::VectorXd ref_x1 = ref1.solve(b1);
    const gpr::EigenMatrix ref_X0 = ref0.solve_mat(B0);
    const gpr::EigenMatrix ref_X1 = ref1.solve_mat(B1);
    const double ref_tr0 = ref0.trace_inv_times(A0);
    const double ref_tr1 = ref1.trace_inv_times(A1);

    constexpr int kConfiguredThreads = 4;
    constexpr int kRounds = 16;
    Eigen::setNbThreads(kConfiguredThreads);
    const int expected_threads = Eigen::nbThreads();
#ifdef _OPENMP
    ASSERT_EQ(expected_threads, kConfiguredThreads);
#else
    // Without OpenMP Eigen has no thread team to restrict, so this build has
    // nothing for the guard to save or restore. State that, do not skip.
    ASSERT_EQ(expected_threads, 1);
#endif

    std::mutex start_mutex;
    std::condition_variable start_cv;
    int arrived = 0;
    int generation = 0;
    auto sync_start = [&]() {
        std::unique_lock<std::mutex> lock(start_mutex);
        const int my_gen = generation;
        if (++arrived == 2) {
            arrived = 0;
            ++generation;
            start_cv.notify_all();
        } else {
            start_cv.wait(lock, [&]() { return generation != my_gen; });
        }
    };

    for (int round = 0; round < kRounds; ++round) {
        bool ok0 = false, ok1 = false;
        Eigen::VectorXd x0, x1;
        gpr::EigenMatrix X0, X1;
        double tr0 = 0.0, tr1 = 0.0;

        std::thread t0([&]() {
            sync_start();
            gpr::linalg::DenseLLTInverse op;
            ok0 = op.factorise(K0);
            if (ok0) {
                x0 = op.solve(b0);
                X0 = op.solve_mat(B0);
                tr0 = op.trace_inv_times(A0);
            }
        });
        std::thread t1([&]() {
            sync_start();
            gpr::linalg::DenseLLTInverse op;
            ok1 = op.factorise(K1);
            if (ok1) {
                x1 = op.solve(b1);
                X1 = op.solve_mat(B1);
                tr1 = op.trace_inv_times(A1);
            }
        });
        t0.join();
        t1.join();

        EXPECT_EQ(Eigen::nbThreads(), expected_threads) << "round=" << round;
        ASSERT_TRUE(ok0);
        ASSERT_TRUE(ok1);
        EXPECT_EQ(std::memcmp(
                      x0.data(), ref_x0.data(),
                      static_cast<std::size_t>(ref_x0.size()) * sizeof(double)),
                  0);
        EXPECT_EQ(std::memcmp(
                      x1.data(), ref_x1.data(),
                      static_cast<std::size_t>(ref_x1.size()) * sizeof(double)),
                  0);
        EXPECT_EQ(std::memcmp(
                      X0.data(), ref_X0.data(),
                      static_cast<std::size_t>(ref_X0.size()) * sizeof(double)),
                  0);
        EXPECT_EQ(std::memcmp(
                      X1.data(), ref_X1.data(),
                      static_cast<std::size_t>(ref_X1.size()) * sizeof(double)),
                  0);
        EXPECT_EQ(std::memcmp(&tr0, &ref_tr0, sizeof(double)), 0);
        EXPECT_EQ(std::memcmp(&tr1, &ref_tr1, sizeof(double)), 0);
    }
}

// The Eigen reference checks the norm error on an ill-conditioned Gram
// matrix. The independent rational fixture also checks each bit.
namespace {
constexpr double kCusolverRelTol = 1e-9;
}

TEST(CusolverInverseTest, OriginalTriangleDeterminesEveryRoundedComponent)
{
    // The second column is a different rational solution. Using L L^T
    // in the residual can return a neighbouring double for these entries.
    gpr::EigenMatrix K(2, 2), B(2, 2), expected(2, 2);
    K << 4.0, 99.0, 1.0, 3.0;
    B << 1.0, 3.0, 2.0, -1.0;
    expected << 1.0 / 11, 10.0 / 11, 7.0 / 11, -7.0 / 11;
    gpr::linalg::CusolverInverse op;
    ASSERT_TRUE(op.factorise(K));
    K.setZero();
    const auto X = op.solve_mat(B);
    EXPECT_EQ(std::memcmp(X.data(), expected.data(), 4 * sizeof(double)), 0);
    for (int j = 0; j < 2; ++j) {
        const auto x = op.solve(B.col(j));
        EXPECT_EQ(
            std::memcmp(x.data(), expected.col(j).data(), 2 * sizeof(double)),
            0);
    }
    EXPECT_EQ(op.solve_mat(gpr::EigenMatrix(2, 0)).size(), 0);
    EXPECT_THROW((void)op.solve(Eigen::VectorXd::Ones(3)),
                 std::invalid_argument);
    EXPECT_FALSE(op.factorise(K));
    EXPECT_THROW((void)op.solve_mat(B), std::logic_error);
}

TEST(CusolverInverseTest, ParallelRowsRoundEveryRightHandSide)
{
    // Each independent pair solves [4, 1; 1, 3] x = [u, v].
    constexpr int n = 32, columns = 5;
    gpr::EigenMatrix K = gpr::EigenMatrix::Zero(n, n);
    for (int i = 0; i < n; i += 2)
        K.block<2, 2>(i, i) << 4, 1, 1, 3;
    gpr::test_helpers::RestoreLinalgThreads restore;
    gpr::linalg::CusolverInverse op;
    ASSERT_TRUE(op.factorise(K));
    // With offset 1 the first pair includes (u, v) = (1, 3).
    // Its exact zero shares a column with non-dyadic entries.
    for (int offset: {3, 1}) {
        gpr::EigenMatrix B(n, columns), expected(n, columns);
        for (int i = 0; i < n; i += 2) {
            for (int j = 0; j < columns; ++j) {
                const double u = i + offset, v = j + 1;
                B(i, j) = u;
                B(i + 1, j) = v;
                expected(i, j) = (3 * u - v) / 11;
                expected(i + 1, j) = (4 * v - u) / 11;
            }
        }
        for (int workers: {1, 2, 4, 8}) {
            if (workers > 1 && !gpr::linalg::LocalExecutor::parallelAvailable())
                break;
            gpr::linalg::configureLinalgThreads(workers);
            const auto X = op.solve_mat(B);
            EXPECT_EQ(std::memcmp(X.data(), expected.data(),
                                  n * columns * sizeof(double)),
                      0)
                << "workers = " << workers << ", offset = " << offset;
        }
    }
}

TEST(CusolverInverseTest, FactoriseSucceedsOnPSD)
{
    const auto K = makeFixture(kFixtureN);
    gpr::linalg::CusolverInverse op;
    ASSERT_TRUE(op.factorise(K));
    EXPECT_EQ(op.kind(), gpr::linalg::KernelInverse::Kind::RankLocal);
}

TEST(CusolverInverseTest, SolveMatchesEigenLLT)
{
    const auto K = makeFixture(kFixtureN);
    Eigen::LLT<gpr::EigenMatrix> ref(K);
    const Eigen::VectorXd b = makeRhsVector(kFixtureN, 7);

    gpr::linalg::CusolverInverse op;
    ASSERT_TRUE(op.factorise(K));

    const Eigen::VectorXd x = op.solve(b);
    const Eigen::VectorXd x_ref = ref.solve(b);
    const double rel = (x - x_ref).norm() / x_ref.norm();
    EXPECT_LT(rel, kCusolverRelTol) << "rel L2 err = " << rel;
}

TEST(CusolverInverseTest, SolveMatMatchesEigenLLT)
{
    const auto K = makeFixture(kFixtureN);
    Eigen::LLT<gpr::EigenMatrix> ref(K);
    const gpr::EigenMatrix B = makeRhsMatrix(kFixtureN, 5, 11);

    gpr::linalg::CusolverInverse op;
    ASSERT_TRUE(op.factorise(K));

    const gpr::EigenMatrix X = op.solve_mat(B);
    const gpr::EigenMatrix X_ref = ref.solve(B);
    const double rel = (X - X_ref).norm() / X_ref.norm();
    EXPECT_LT(rel, kCusolverRelTol) << "rel Frobenius err = " << rel;
}

TEST(CusolverInverseTest, LogDetMatchesDirect)
{
    const auto K = makeFixture(kFixtureN);
    Eigen::LLT<gpr::EigenMatrix> ref(K);
    const double ref_logdet =
        2.0 * ref.matrixL().toDenseMatrix().diagonal().array().log().sum();

    gpr::linalg::CusolverInverse op;
    ASSERT_TRUE(op.factorise(K));

    EXPECT_NEAR(op.log_det(), ref_logdet,
                kCusolverRelTol * std::fabs(ref_logdet));
}

TEST(CusolverInverseTest, TraceInvTimesMatchesDirect)
{
    const auto K = makeFixture(kFixtureN);
    gpr::EigenMatrix A = makeRhsMatrix(kFixtureN, kFixtureN, 13);
    A = 0.5 * (A + A.transpose());

    Eigen::LLT<gpr::EigenMatrix> ref(K);
    const double t_ref = ref.solve(A).trace();

    gpr::linalg::CusolverInverse op;
    ASSERT_TRUE(op.factorise(K));

    EXPECT_NEAR(op.trace_inv_times(A), t_ref,
                kCusolverRelTol * std::fabs(t_ref));
}

TEST(CusolverInverseTest, ThrowsBeforeFactorise)
{
    gpr::linalg::CusolverInverse op;
    EXPECT_THROW({ (void)op.solve(Eigen::VectorXd::Zero(2)); },
                 std::logic_error);
    EXPECT_THROW({ (void)op.solve_mat(gpr::EigenMatrix::Zero(2, 2)); },
                 std::logic_error);
    EXPECT_THROW({ (void)op.log_det(); }, std::logic_error);
    EXPECT_THROW({ (void)op.trace_inv_times(gpr::EigenMatrix::Zero(2, 2)); },
                 std::logic_error);
}

#ifdef GPR_LINALG_SCALAPACK

namespace {

// ScalapackPDPotrfInverse vs DenseLLTInverse on the 200-row PSD fixture
// at np=1. Single-rank pin: at one MPI rank the BLACS grid is 1x1, the
// "distributed" buffer is a verbatim copy of the dense K, and pdpotrf /
// pdtrsm reduce to the underlying serial LAPACK calls -- so the only
// numerical drift vs Eigen LLT is the LAPACK vs Eigen Cholesky kernel
// difference. The 1e-10 bar matches the DenseLLT-vs-Eigen-LLT tolerance
// already in this file.
//
// The same TU is launched a second time at mpiexec -np 4 by
// tests/meson.build (test_scalapack_kernel_inverse_np4); the
// SolveMatchesDenseLLTNp4 / MultiOperatorInterleavedNp4 cases below
// exercise the genuine 2x2 BLACS grid with cross-rank pdpotrf and pdtrsm
// communication, against the same DenseLLT reference at the same 1e-10
// bar. The MultiOperatorInterleavedNp4 case is the regression lock for
// owned distributed factor state under real distribution.
constexpr double kScalapackRelTol = 1e-10;

// Assemble the tile-distributed K buffer from a dense fixture by routing
// through DistributedState::scatter. At np=1 this is a memcpy under a 1x1
// BLACS grid; at np>1 Cpdgemr2d redistributes root-owned dense input into the
// block-cyclic layout. The descriptor is filled in-place by scatter().
std::vector<double> makeDistributedK(const gpr::EigenMatrix& K, int* desc_out)
{
    auto& st = gpr::linalg::DistributedState::instance();
    st.initialize();
    const int n = static_cast<int>(K.rows());
    return st.scatter(K, n, n, desc_out);
}

std::vector<double> copyScalapackLCache(int n)
{
    auto& st = gpr::linalg::DistributedState::instance();
    const int lr = st.local_rows(n);
    const int lc = st.local_cols(n);
    return std::vector<double>(
        st.cached_L(),
        st.cached_L() + static_cast<size_t>(lr) * static_cast<size_t>(lc));
}

void expectScalapackLCacheUnchanged(const std::vector<double>& expected, int n)
{
    const std::vector<double> actual = copyScalapackLCache(n);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_TRUE(std::equal(actual.begin(), actual.end(), expected.begin()));
}

struct ResetScalapackConfig {
    ~ResetScalapackConfig()
    {
        auto& st = gpr::linalg::DistributedState::instance();
        st.configure(0, 0);
        st.initialize();
    }
};

}  // namespace

TEST(ScalapackPDPotrfInverseTest, FactoriseSucceedsOnDistributedK)
{
    const auto K = makeFixture(kFixtureN);
    int desc[9];
    auto K_dist = makeDistributedK(K, desc);

    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(K_dist), desc, kFixtureN));
    EXPECT_EQ(op.kind(), gpr::linalg::KernelInverse::Kind::Distributed);
}

TEST(ScalapackPDPotrfInverseTest, PrecisionPreservesTheOwnedFactor)
{
    const auto covariance = makeFixture(256);
    gpr::linalg::ScalapackPDPotrfInverse factor;
    ASSERT_TRUE(factor.factorise(covariance));
    const auto lower = factor.lowerFactor();
    EXPECT_LT(
        (lower * lower.transpose() - covariance).norm() / covariance.norm(),
        1e-12);
    const gpr::EigenMatrix reference =
        covariance.llt().solve(gpr::EigenMatrix::Identity(256, 256));
    const auto precision = factor.precision();
    EXPECT_LT((precision - reference).norm() / reference.norm(), kRelTol);
    EXPECT_DOUBLE_EQ((factor.lowerFactor() - lower).norm(), 0.0);
    const auto rhs = makeRhsVector(256, 18);
    const auto solution = factor.solve(rhs);
    EXPECT_LT((covariance * solution - rhs).norm() / rhs.norm(), kRelTol);

    gpr::linalg::ScalapackPDPotrfInverse independent;
    ASSERT_TRUE(independent.factorise(2.0 * covariance));
    EXPECT_LT(
        (independent.precision() - 0.5 * reference).norm() / reference.norm(),
        kRelTol);
    EXPECT_DOUBLE_EQ((factor.lowerFactor() - lower).norm(), 0.0);
    EXPECT_LT((factor.precision() - reference).norm() / reference.norm(),
              kRelTol);
    EXPECT_FALSE(factor.factorise(gpr::EigenMatrix::Zero(0, 0)));
    EXPECT_THROW((void)factor.precision(), std::logic_error);
    EXPECT_THROW((void)factor.lowerFactor(), std::logic_error);
}

TEST(ScalapackPDPotrfInverseTest, SolveMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);
    const Eigen::VectorXd b = makeRhsVector(kFixtureN, 7);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const Eigen::VectorXd x_ref = ref.solve(b);

    int desc[9];
    auto K_dist = makeDistributedK(K, desc);
    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(K_dist), desc, kFixtureN));
    const Eigen::VectorXd x = op.solve(b);

    const double rel = (x - x_ref).norm() / x_ref.norm();
    EXPECT_LT(rel, kScalapackRelTol) << "rel L2 err = " << rel;
}

TEST(ScalapackPDPotrfInverseTest, LinearGridSolveMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);
    const Eigen::VectorXd b = makeRhsVector(kFixtureN, 11);
    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const Eigen::VectorXd x_ref = ref.solve(b);

    auto& state = gpr::linalg::DistributedState::instance();
    state.initialize();
    int desc[9];
    auto distributed = state.scatter_lin(K, kFixtureN, kFixtureN, desc);
    EXPECT_EQ(desc[1], state.lin_context());
    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(distributed), desc, kFixtureN));
    const Eigen::VectorXd x = op.solve(b);
    const double rel = (x - x_ref).norm() / x_ref.norm();
    EXPECT_LT(rel, kScalapackRelTol) << "rel L2 err = " << rel;
}

TEST(ScalapackPDPotrfInverseTest,
     LinearGridPosteriorOperationsMatchDenseAcrossWorkers)
{
    using namespace gpr::linalg;
    gpr::test_helpers::RestoreLinalgThreads restore;
    auto& state = DistributedState::instance();
    state.initialize();
    const auto covariance = makeFixture(kFixtureN);
    const auto rhs = makeRhsMatrix(kFixtureN, 5, 97);
    const gpr::EigenMatrix identity =
        gpr::EigenMatrix::Identity(kFixtureN, kFixtureN);
    DenseLLTInverse reference;
    ASSERT_TRUE(reference.factorise(covariance));
    const auto expected_solution = reference.solve_mat(rhs);
    const auto expected_inverse = reference.solve_mat(identity);
    const double expected_logdet = reference.log_det();
    const double expected_trace = reference.trace_inv_times(identity);
    gpr::EigenMatrix first_solution, first_inverse;
    for (const int workers: {1, 4}) {
        SCOPED_TRACE(workers);
        configureLinalgThreads(workers);
        int descriptor[9];
        auto local =
            state.scatter_lin(covariance, kFixtureN, kFixtureN, descriptor);
        ScalapackPDPotrfInverse factor;
        ASSERT_TRUE(factor.factorise(std::move(local), descriptor, kFixtureN));
        const auto solution = factor.solve_mat(rhs);
        EXPECT_LT(
            (solution - expected_solution).norm() / expected_solution.norm(),
            kScalapackRelTol);
        const auto inverse = factor.precision();
        EXPECT_LT((inverse - expected_inverse).norm() / expected_inverse.norm(),
                  kScalapackRelTol);
        EXPECT_NEAR(factor.log_det(), expected_logdet,
                    kScalapackRelTol * std::abs(expected_logdet));
        EXPECT_NEAR(factor.trace_inv_times(identity), expected_trace,
                    kScalapackRelTol * std::abs(expected_trace));
        if (workers == 1) {
            first_solution = solution;
            first_inverse = inverse;
        } else {
            ASSERT_EQ(solution.size(), first_solution.size());
            ASSERT_EQ(inverse.size(), first_inverse.size());
            EXPECT_EQ(std::memcmp(solution.data(), first_solution.data(),
                                  solution.size() * sizeof(double)),
                      0);
            EXPECT_EQ(std::memcmp(inverse.data(), first_inverse.data(),
                                  inverse.size() * sizeof(double)),
                      0);
        }
    }
}

TEST(ScalapackPDPotrfInverseTest,
     PanelStoragePreservesRankLocalLifetimeAndCopyIsolation)
{
    auto& st = gpr::linalg::DistributedState::instance();
    st.initialize();
    ResetScalapackConfig reset_config;
    constexpr int order = 197;
    const auto covariance = makeFixture(order);
    gpr::linalg::CholeskyPanels panels;
    {
        gpr::linalg::ScalapackPDPotrfInverse factor;
        ASSERT_TRUE(factor.factorise(covariance));
        panels = factor.lowerFactorPanels();
    }
    MPI_Comm local = MPI_COMM_NULL;
    MPI_Comm_split_type(st.world_comm(), MPI_COMM_TYPE_SHARED, st.myrank(),
                        MPI_INFO_NULL, &local);
    int local_ranks = 0;
    MPI_Comm_size(local, &local_ranks);
    MPI_Comm_free(&local);
#ifdef __unix__
    EXPECT_EQ(panels.hasSharedStorage(), local_ranks > 1);
#else
    EXPECT_FALSE(panels.hasSharedStorage());
#endif
    ASSERT_EQ(panels.rows(), order);
    EXPECT_LT(panels.storedElements(), order * order);

    // The local snapshot owns its storage independently of the process grid.
    st.configure(/*block_size=*/17, /*nprow=*/1);
    st.initialize();
    auto changed = panels;
    for (Eigen::Index i = 0; i < changed.panelCount(); ++i)
        changed.panel(i).setZero();
    EXPECT_FALSE(changed.hasSharedStorage());
    const auto reference = covariance.llt();
    for (int query = 0; query <= st.myrank(); ++query) {
        const auto rhs = makeRhsMatrix(order, query + 1, 91 + query);
        const gpr::EigenMatrix expected = reference.solve(rhs);
        auto solution = rhs;
        panels.solveInPlace(solution);
        EXPECT_LT((solution - expected).norm() / expected.norm(),
                  kScalapackRelTol);
    }
    // Each rank retires its last mapping without calling a collective from
    // the destructor; peers retain usable factors until their own retirement.
    for (int owner = 0; owner < st.nprocs(); ++owner) {
        if (st.myrank() == owner) panels = gpr::linalg::CholeskyPanels();
        MPI_Barrier(st.world_comm());
        if (st.myrank() > owner) {
            const auto rhs = makeRhsVector(order, 71 + owner);
            const Eigen::VectorXd expected = reference.solve(rhs);
            auto solution = rhs;
            panels.solveInPlace(solution);
            EXPECT_LT((solution - expected).norm() / expected.norm(),
                      kScalapackRelTol);
        }
    }
}

TEST(ScalapackPDPotrfInverseTest, SolveMatMatchesDenseLLT)
{
    // 5-column matrix RHS twin of SolveMatchesDenseLLT. Validates the
    // forward_solve_mat + back_solve_mat pdtrsm pair (matrix RHS) the
    // same way SolveMatchesDenseLLT validates the vector pdtrsm pair.
    // Reusing kFixtureN keeps the relative-error bar (kScalapackRelTol
    // = 1e-10) comparable to the dense LLT vs Eigen LLT pin already in
    // this file.
    const auto K = makeFixture(kFixtureN);
    const gpr::EigenMatrix B = makeRhsMatrix(kFixtureN, /*k=*/5, /*seed=*/97);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const gpr::EigenMatrix X_ref = ref.solve_mat(B);

    int desc[9];
    auto K_dist = makeDistributedK(K, desc);
    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(K_dist), desc, kFixtureN));
    const gpr::EigenMatrix X = op.solve_mat(B);

    const double rel = (X - X_ref).norm() / X_ref.norm();
    EXPECT_LT(rel, kScalapackRelTol) << "rel Frobenius err = " << rel;
}

TEST(ScalapackPDPotrfInverseTest, MultiOperatorInterleaved)
{
    // Sibling-operator regression: two ScalapackPDPotrfInverse instances
    // of the same n must each produce K_i^{-1} b correctly. K_b differs
    // from K_a only by a +0.5 diagonal shift, so Cholesky succeeds on both
    // and the relative error from returning the wrong factor is well above
    // the 1e-10 tolerance bar.
    const auto K_a = makeFixture(kFixtureN);
    auto K_b = makeFixture(kFixtureN);
    K_b.diagonal().array() += 0.5;
    const Eigen::VectorXd b = makeRhsVector(kFixtureN, 31);

    gpr::linalg::DenseLLTInverse ref_a;
    ASSERT_TRUE(ref_a.factorise(K_a));
    const Eigen::VectorXd x_a_ref = ref_a.solve(b);

    gpr::linalg::DenseLLTInverse ref_b;
    ASSERT_TRUE(ref_b.factorise(K_b));
    const Eigen::VectorXd x_b_ref = ref_b.solve(b);

    int desc_a[9];
    auto K_a_dist = makeDistributedK(K_a, desc_a);
    gpr::linalg::ScalapackPDPotrfInverse op_a;
    ASSERT_TRUE(op_a.factorise(std::move(K_a_dist), desc_a, kFixtureN));

    int desc_b[9];
    auto K_b_dist = makeDistributedK(K_b, desc_b);
    gpr::linalg::ScalapackPDPotrfInverse op_b;
    ASSERT_TRUE(op_b.factorise(std::move(K_b_dist), desc_b, kFixtureN));

    // Interleave the solves: each operator must use its own L_dist_.
    const Eigen::VectorXd x_a = op_a.solve(b);
    const Eigen::VectorXd x_b = op_b.solve(b);

    const double rel_a = (x_a - x_a_ref).norm() / x_a_ref.norm();
    const double rel_b = (x_b - x_b_ref).norm() / x_b_ref.norm();
    EXPECT_LT(rel_a, kScalapackRelTol)
        << "op_a leaked op_b's L: rel L2 err = " << rel_a;
    EXPECT_LT(rel_b, kScalapackRelTol)
        << "op_b used the wrong L: rel L2 err = " << rel_b;
}

TEST(ScalapackPDPotrfInverseTest, DoesNotMutateSingletonFactorState)
{
    auto sentinel = makeFixture(kFixtureN);
    sentinel.diagonal().array() += 1.25;
    gpr::EigenMatrix sentinel_L;
    ASSERT_TRUE(gpr::linalg::cholesky(sentinel, sentinel_L));
    const std::vector<double> sentinel_cache = copyScalapackLCache(kFixtureN);

    const auto K_a = makeFixture(kFixtureN);
    auto K_b = makeFixture(kFixtureN);
    K_b.diagonal().array() += 0.5;
    const Eigen::VectorXd b = makeRhsVector(kFixtureN, 31);
    gpr::EigenMatrix A = makeRhsMatrix(kFixtureN, kFixtureN, 13);
    A = 0.5 * (A + A.transpose());

    int desc_a[9];
    auto K_a_dist = makeDistributedK(K_a, desc_a);
    gpr::linalg::ScalapackPDPotrfInverse op_a;
    ASSERT_TRUE(op_a.factorise(std::move(K_a_dist), desc_a, kFixtureN));
    expectScalapackLCacheUnchanged(sentinel_cache, kFixtureN);

    int desc_b[9];
    auto K_b_dist = makeDistributedK(K_b, desc_b);
    gpr::linalg::ScalapackPDPotrfInverse op_b;
    ASSERT_TRUE(op_b.factorise(std::move(K_b_dist), desc_b, kFixtureN));
    expectScalapackLCacheUnchanged(sentinel_cache, kFixtureN);

    static_cast<void>(op_a.solve(b));
    expectScalapackLCacheUnchanged(sentinel_cache, kFixtureN);

    static_cast<void>(op_b.solve_mat(A.leftCols(5)));
    expectScalapackLCacheUnchanged(sentinel_cache, kFixtureN);

    static_cast<void>(op_a.log_det());
    expectScalapackLCacheUnchanged(sentinel_cache, kFixtureN);

    static_cast<void>(op_b.trace_inv_times(A));
    expectScalapackLCacheUnchanged(sentinel_cache, kFixtureN);
}

TEST(ScalapackPDPotrfInverseTest, LogDetMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const double ld_ref = ref.log_det();

    int desc[9];
    auto K_dist = makeDistributedK(K, desc);
    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(K_dist), desc, kFixtureN));
    const double ld = op.log_det();

    EXPECT_NEAR(ld, ld_ref, kScalapackRelTol * std::fabs(ld_ref))
        << "rel err = " << std::fabs(ld - ld_ref) / std::fabs(ld_ref);
}

TEST(ScalapackPDPotrfInverseTest, TraceInvTimesMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);
    gpr::EigenMatrix A = makeRhsMatrix(kFixtureN, kFixtureN, 13);
    A = 0.5 * (A + A.transpose());  // match the sym-A pattern from above

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const double t_ref = ref.trace_inv_times(A);

    int desc[9];
    auto K_dist = makeDistributedK(K, desc);
    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(K_dist), desc, kFixtureN));
    const double t = op.trace_inv_times(A);

    EXPECT_NEAR(t, t_ref, kScalapackRelTol * std::fabs(t_ref))
        << "rel err = " << std::fabs(t - t_ref) / std::fabs(t_ref);
}

// np=4 ScalapackPDPotrfInverse path on a tile-aligned 256-row PSD fixture.
//
// At mpiexec -np 4 the BLACS grid is 2x2 with mb=64 (see kFixtureNp4 comment
// for the divisibility argument). Each rank holds a 128x128 local slab
// covering 4 of the 16 global tiles; pdpotrf must exchange Schur updates
// across the row and column communicators and pdtrsm must propagate the
// triangular solves across the same. The DenseLLT reference is computed
// on every rank from the same deterministic mt19937(42) fixture (identical
// K everywhere), and ScalapackPDPotrfInverse::solve returns its result
// replicated everywhere via gather_colvector_root(broadcast=true) -- so
// the EXPECT_LT comparison fires identically on every rank.
//
// At np=1 this test is a no-op duplicate of SolveMatchesDenseLLT on a
// larger N; the test_scalapack_kernel_inverse (np=1) launch still
// exercises it but the real regression value lives at np=4 where the
// distributed code paths are non-trivial.
TEST(ScalapackPDPotrfInverseTest, SolveMatchesDenseLLTNp4)
{
#ifdef GPR_LINALG_SLATE
    gpr::test_helpers::RestoreLinalgThreads restore;
    gpr::linalg::configureLinalgThreads(1);
#endif
    const auto K = makeFixture(kFixtureNp4);
    const Eigen::VectorXd b = makeRhsVector(kFixtureNp4, 7);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const Eigen::VectorXd x_ref = ref.solve(b);

    int desc[9];
    auto K_dist = makeDistributedK(K, desc);
    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(K_dist), desc, kFixtureNp4));
#ifdef GPR_LINALG_SLATE
    gpr::linalg::slate_kernels::resetTriangularSolveCallsForTesting();
#endif
    const Eigen::VectorXd x = op.solve(b);

    const double rel = (x - x_ref).norm() / x_ref.norm();
    EXPECT_LT(rel, kScalapackRelTol) << "rel L2 err = " << rel;
#ifdef GPR_LINALG_SLATE
    gpr::linalg::configureLinalgThreads(4);
    const Eigen::VectorXd repeated = op.solve(b);
    ASSERT_EQ(x.size(), repeated.size());
    EXPECT_EQ(std::memcmp(x.data(), repeated.data(), x.size() * sizeof(double)),
              0);
    EXPECT_EQ(gpr::linalg::slate_kernels::triangularSolveCallsForTesting(),
              std::size_t{0});
#endif
}

TEST(ScalapackPDPotrfInverseTest, LogDetMatchesDenseLLTNp4)
{
    // Diagonal-traversal + ordered_sum_bcast collective on a 2x2 grid:
    // diagonal owners straddle (myrow == mycol) on a non-trivial 2x2
    // distribution, so this exercises the per-owner partial sum and the
    // cross-rank reduction. At np=1 the diagonal sits entirely on rank 0
    // and the collective is a no-op pass-through.
    const auto K = makeFixture(kFixtureNp4);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const double ld_ref = ref.log_det();

    int desc[9];
    auto K_dist = makeDistributedK(K, desc);
    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(K_dist), desc, kFixtureNp4));
    const double ld = op.log_det();

    EXPECT_NEAR(ld, ld_ref, kScalapackRelTol * std::fabs(ld_ref))
        << "rel err = " << std::fabs(ld - ld_ref) / std::fabs(ld_ref);
}

TEST(ScalapackPDPotrfInverseTest, RankZeroDecidesOnTheRightHandSide)
{
    // The solves scatter the right-hand side of rank 0. The other ranks may
    // pass an empty one, and a right-hand side that does not match the factor
    // there is refused on every rank.
    const auto K = makeFixture(kFixtureNp4);
    auto A = K;
    A.diagonal().array() += 1.0;
    const Eigen::VectorXd b = makeRhsVector(kFixtureNp4, 41);
    const gpr::EigenMatrix B = makeRhsMatrix(kFixtureNp4, /*k=*/3, /*seed=*/43);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const Eigen::VectorXd x_ref = ref.solve(b);
    const gpr::EigenMatrix X_ref = ref.solve_mat(B);
    const double trace_ref = ref.trace_inv_times(A);

    int desc[9];
    auto K_dist = makeDistributedK(K, desc);
    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(K_dist), desc, kFixtureNp4));

    const bool root = gpr::linalg::DistributedState::instance().is_root();
    const Eigen::VectorXd x = op.solve(root ? b : Eigen::VectorXd());
    EXPECT_LT((x - x_ref).norm() / x_ref.norm(), kScalapackRelTol);
    const gpr::EigenMatrix X = op.solve_mat(root ? B : gpr::EigenMatrix());
    EXPECT_LT((X - X_ref).norm() / X_ref.norm(), kScalapackRelTol);
    EXPECT_NEAR(op.trace_inv_times(root ? A : gpr::EigenMatrix()), trace_ref,
                kScalapackRelTol * std::fabs(trace_ref));

    EXPECT_THROW((void)op.solve(root ? Eigen::VectorXd(b.head(1)) : b),
                 std::invalid_argument);
    EXPECT_THROW((void)op.solve_mat(root ? gpr::EigenMatrix(B.topRows(1)) : B),
                 std::invalid_argument);
}

TEST(ScalapackPDPotrfInverseTest, ConfiguredTallGridMatchesDenseLLT)
{
    auto& st = gpr::linalg::DistributedState::instance();
    st.configure(0, 0);
    st.initialize();
    if (st.nprocs() < 2) {
        GTEST_SKIP() << "configured tall-grid path requires multiple ranks";
    }
    ResetScalapackConfig reset_config;
    st.configure(/*block_size=*/4, /*nprow=*/st.nprocs());
    st.initialize();
    ASSERT_EQ(st.block_size(), 4);
    ASSERT_EQ(st.nprow(), st.nprocs());
    ASSERT_EQ(st.npcol(), 1);

    constexpr int n = 64;
    const auto K = makeFixture(n);
    const Eigen::VectorXd b = makeRhsVector(n, 103);
    const gpr::EigenMatrix B = makeRhsMatrix(n, /*k=*/7, /*seed=*/107);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));

    int desc[9];
    auto K_dist = makeDistributedK(K, desc);
    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(K_dist), desc, n));

    const Eigen::VectorXd x = op.solve(b);
    const Eigen::VectorXd x_ref = ref.solve(b);
    EXPECT_LT((x - x_ref).norm() / x_ref.norm(), kScalapackRelTol);

    const gpr::EigenMatrix X = op.solve_mat(B);
    const gpr::EigenMatrix X_ref = ref.solve_mat(B);
    EXPECT_LT((X - X_ref).norm() / X_ref.norm(), kScalapackRelTol);

    const double ld = op.log_det();
    const double ld_ref = ref.log_det();
    EXPECT_NEAR(ld, ld_ref, kScalapackRelTol * std::fabs(ld_ref));
}

TEST(ScalapackPDPotrfInverseTest, MultiOperatorInterleavedNp4)
{
    // Regression lock for owned factors under genuine 2x2 BLACS
    // distribution. Two ScalapackPDPotrfInverse instances on the same
    // n=kFixtureNp4 are factored back-to-back; op_a.solve(b) must run
    // against op_a's L slabs on every rank and op_b.solve(b) against op_b's
    // slabs on every rank. The +0.5 diagonal shift on K_b makes the two
    // factors numerically distinct so a leak surfaces well above the
    // 1e-10 bar.
    const auto K_a = makeFixture(kFixtureNp4);
    auto K_b = makeFixture(kFixtureNp4);
    K_b.diagonal().array() += 0.5;
    const Eigen::VectorXd b = makeRhsVector(kFixtureNp4, 31);

    gpr::linalg::DenseLLTInverse ref_a;
    ASSERT_TRUE(ref_a.factorise(K_a));
    const Eigen::VectorXd x_a_ref = ref_a.solve(b);

    gpr::linalg::DenseLLTInverse ref_b;
    ASSERT_TRUE(ref_b.factorise(K_b));
    const Eigen::VectorXd x_b_ref = ref_b.solve(b);

    int desc_a[9];
    auto K_a_dist = makeDistributedK(K_a, desc_a);
    gpr::linalg::ScalapackPDPotrfInverse op_a;
    ASSERT_TRUE(op_a.factorise(std::move(K_a_dist), desc_a, kFixtureNp4));

    int desc_b[9];
    auto K_b_dist = makeDistributedK(K_b, desc_b);
    gpr::linalg::ScalapackPDPotrfInverse op_b;
    ASSERT_TRUE(op_b.factorise(std::move(K_b_dist), desc_b, kFixtureNp4));

    const Eigen::VectorXd x_a = op_a.solve(b);
    const Eigen::VectorXd x_b = op_b.solve(b);

    const double rel_a = (x_a - x_a_ref).norm() / x_a_ref.norm();
    const double rel_b = (x_b - x_b_ref).norm() / x_b_ref.norm();
    EXPECT_LT(rel_a, kScalapackRelTol)
        << "op_a leaked op_b's L under 2x2 grid: rel L2 err = " << rel_a;
    EXPECT_LT(rel_b, kScalapackRelTol)
        << "op_b used the wrong L under 2x2 grid: rel L2 err = " << rel_b;
}

#endif  // GPR_LINALG_SCALAPACK
