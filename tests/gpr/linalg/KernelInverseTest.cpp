// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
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
//   - HodlrInverse vs DenseLLTInverse (HODLR ACA truncation):
//     1e-7 relative L2 / scalar error on the 200-row fixture at
//     leaf=64, max_rank=120, tol=1e-8 (per Task 2 acceptance bar).

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include "../../../gpr/linalg/DenseLLTInverse.h"
#include "../../../gpr/linalg/HodlrInverse.h"
#include "../../../gpr/linalg/NystromInverse.h"
#ifdef GPR_LINALG_SCALAPACK
#include <vector>

#include "../../../gpr/linalg/Backend.h"
#include "../../../gpr/linalg/ScalapackPDPotrfInverse.h"
#include "../../../gpr/linalg/ScalapackState.h"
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
// The default ScalapackState::block_size_ is 64 (see ScalapackState::initialize
// fall-through when neither GPR_SCALAPACK_BLOCK_SIZE is set nor the caller
// passes a non-zero override). At np=4 the ScalapackState::recommended_nprow
// rule (block_size > 16 branch) returns sqrt(nprocs) = 2, giving a 2x2 BLACS
// grid. block-cyclic divisibility on a 2x2 grid with mb=64 wants
// N % (block_size * sqrt(nprocs)) == 0, so 64 * 2 = 128 must divide N.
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

namespace {

// HodlrInverse vs DenseLLTInverse on the same 200-row fixture: 1e-7 rel
// is the documented ACA tolerance bar. Larger than the DenseLLT 1e-10
// bar because the HODLR ACA truncates each off-diagonal block to a
// rank cap of 120 with Frobenius tol 1e-8; the resulting solve error
// is bounded by ACA_tol * cond(K) (HodlrFactor.h numerical contract).
constexpr double kHodlrRelTol = 1e-7;
constexpr int kHodlrLeaf = 64;
constexpr int kHodlrMaxRank = 120;
constexpr double kHodlrAcaTol = 1e-8;

}  // namespace

TEST(HodlrInverseTest, FactoriseSucceedsOnPSD)
{
    const auto K = makeFixture(kFixtureN);
    gpr::linalg::HodlrInverse op;
    ASSERT_TRUE(op.factorise(K, kHodlrLeaf, kHodlrMaxRank, kHodlrAcaTol));
    EXPECT_EQ(op.kind(), gpr::linalg::KernelInverse::Kind::RankLocal);
}

TEST(HodlrInverseTest, SolveMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);
    const Eigen::VectorXd b = makeRhsVector(kFixtureN, 7);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const Eigen::VectorXd x_ref = ref.solve(b);

    gpr::linalg::HodlrInverse op;
    ASSERT_TRUE(op.factorise(K, kHodlrLeaf, kHodlrMaxRank, kHodlrAcaTol));
    const Eigen::VectorXd x = op.solve(b);

    const double rel = (x - x_ref).norm() / x_ref.norm();
    EXPECT_LT(rel, kHodlrRelTol) << "rel L2 err = " << rel;
}

TEST(HodlrInverseTest, SolveMatMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);
    const gpr::EigenMatrix B = makeRhsMatrix(kFixtureN, 5, 11);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const gpr::EigenMatrix X_ref = ref.solve_mat(B);

    gpr::linalg::HodlrInverse op;
    ASSERT_TRUE(op.factorise(K, kHodlrLeaf, kHodlrMaxRank, kHodlrAcaTol));
    const gpr::EigenMatrix X = op.solve_mat(B);

    const double rel = (X - X_ref).norm() / X_ref.norm();
    EXPECT_LT(rel, kHodlrRelTol) << "rel Frobenius err = " << rel;
}

TEST(HodlrInverseTest, LogDetMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const double ld_ref = ref.log_det();

    gpr::linalg::HodlrInverse op;
    ASSERT_TRUE(op.factorise(K, kHodlrLeaf, kHodlrMaxRank, kHodlrAcaTol));
    const double ld = op.log_det();

    EXPECT_NEAR(ld, ld_ref, kHodlrRelTol * std::fabs(ld_ref))
        << "rel err = " << std::fabs(ld - ld_ref) / std::fabs(ld_ref);
}

TEST(HodlrInverseTest, TraceInvTimesMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);
    gpr::EigenMatrix A = makeRhsMatrix(kFixtureN, kFixtureN, 13);
    A = 0.5 * (A + A.transpose());  // match DenseLLT test's symmetric A

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const double t_ref = ref.trace_inv_times(A);

    gpr::linalg::HodlrInverse op;
    ASSERT_TRUE(op.factorise(K, kHodlrLeaf, kHodlrMaxRank, kHodlrAcaTol));
    const double t = op.trace_inv_times(A);

    EXPECT_NEAR(t, t_ref, kHodlrRelTol * std::fabs(t_ref))
        << "rel err = " << std::fabs(t - t_ref) / std::fabs(t_ref);
}

// Knob validation contract: factorise rejects non-positive leaf, non-positive
// max_rank, and non-positive (or NaN) tol with a false return. After such a
// rejection the op stays unfactorised, so any subsequent solve call must
// throw std::logic_error per the header contract.
TEST(HodlrInverseTest, FactoriseRejectsBadKnobs)
{
    const auto K = makeFixture(kFixtureN);
    const Eigen::VectorXd b = makeRhsVector(kFixtureN, 7);

    {
        gpr::linalg::HodlrInverse op;
        EXPECT_FALSE(op.factorise(K, 0, kHodlrMaxRank, kHodlrAcaTol));
        EXPECT_THROW({ (void)op.solve(b); }, std::logic_error);
    }
    {
        gpr::linalg::HodlrInverse op;
        EXPECT_FALSE(op.factorise(K, kHodlrLeaf, -1, kHodlrAcaTol));
        EXPECT_THROW({ (void)op.solve(b); }, std::logic_error);
    }
    {
        gpr::linalg::HodlrInverse op;
        EXPECT_FALSE(op.factorise(K, kHodlrLeaf, kHodlrMaxRank, 0.0));
        EXPECT_THROW({ (void)op.solve(b); }, std::logic_error);
    }
}

namespace {

// NystromInverse vs DenseLLTInverse on the same 200-row fixture at
// m == n. With inducing set = training set the Nystrom approximation
// Q := K_nm K_mm^{-1} K_nm^T equals K identically (Williams-Seeger 2001;
// pinned in python/tests/test_sympy_kernel_approximations.py::A1), so
// the only error left is the SMW arithmetic vs the dense LLT path. The
// 1e-10 bar matches the DenseLLT-vs-Eigen-LLT tolerance above; tighter
// would expose roundoff in log_det(A) - log_det(K_mm). The m << n VFE-
// bound regime is pinned in NystromBackendTest.cpp and out of scope
// here.
//
// sigma2 = 1.0 chosen to match the implicit jitter scale at which the
// SMW K_nm A^{-1} K_nm^T term and the (1/sigma^2) v term are of
// comparable magnitude; this is the regime where catastrophic
// cancellation, if present, would show up.
constexpr double kNystromRelTol = 1e-10;
constexpr double kNystromSigma2 = 1.0;
constexpr std::size_t kNystromM = static_cast<std::size_t>(kFixtureN);

// The Nystrom backend factors (Q + sigma^2 I), not K. The DenseLLT
// reference therefore needs to factor K + sigma^2 I to make the two
// operators algebraically the same M.
gpr::EigenMatrix makeFixturePlusJitter(int n, double sigma2)
{
    gpr::EigenMatrix M = makeFixture(n);
    M.diagonal().array() += sigma2;
    return M;
}

}  // namespace

TEST(NystromInverseTest, FactoriseSucceedsAtMEqualsN)
{
    const auto K = makeFixture(kFixtureN);
    gpr::linalg::NystromInverse op;
    ASSERT_TRUE(op.factorise(K, kNystromSigma2, kNystromM));
    EXPECT_EQ(op.kind(), gpr::linalg::KernelInverse::Kind::RankLocal);
}

TEST(NystromInverseTest, SolveMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);
    const auto M = makeFixturePlusJitter(kFixtureN, kNystromSigma2);
    const Eigen::VectorXd b = makeRhsVector(kFixtureN, 7);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(M));
    const Eigen::VectorXd x_ref = ref.solve(b);

    gpr::linalg::NystromInverse op;
    ASSERT_TRUE(op.factorise(K, kNystromSigma2, kNystromM));
    const Eigen::VectorXd x = op.solve(b);

    const double rel = (x - x_ref).norm() / x_ref.norm();
    EXPECT_LT(rel, kNystromRelTol) << "rel L2 err = " << rel;
}

TEST(NystromInverseTest, SolveMatMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);
    const auto M = makeFixturePlusJitter(kFixtureN, kNystromSigma2);
    const gpr::EigenMatrix B = makeRhsMatrix(kFixtureN, 5, 11);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(M));
    const gpr::EigenMatrix X_ref = ref.solve_mat(B);

    gpr::linalg::NystromInverse op;
    ASSERT_TRUE(op.factorise(K, kNystromSigma2, kNystromM));
    const gpr::EigenMatrix X = op.solve_mat(B);

    const double rel = (X - X_ref).norm() / X_ref.norm();
    EXPECT_LT(rel, kNystromRelTol) << "rel Frobenius err = " << rel;
}

TEST(NystromInverseTest, LogDetMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);
    const auto M = makeFixturePlusJitter(kFixtureN, kNystromSigma2);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(M));
    const double ld_ref = ref.log_det();

    gpr::linalg::NystromInverse op;
    ASSERT_TRUE(op.factorise(K, kNystromSigma2, kNystromM));
    const double ld = op.log_det();

    EXPECT_NEAR(ld, ld_ref, kNystromRelTol * std::fabs(ld_ref))
        << "rel err = " << std::fabs(ld - ld_ref) / std::fabs(ld_ref);
}

TEST(NystromInverseTest, TraceInvTimesMatchesDenseLLT)
{
    const auto K = makeFixture(kFixtureN);
    const auto M = makeFixturePlusJitter(kFixtureN, kNystromSigma2);
    gpr::EigenMatrix A = makeRhsMatrix(kFixtureN, kFixtureN, 13);
    A = 0.5 * (A + A.transpose());  // match the sym-A pattern from above

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(M));
    const double t_ref = ref.trace_inv_times(A);

    gpr::linalg::NystromInverse op;
    ASSERT_TRUE(op.factorise(K, kNystromSigma2, kNystromM));
    const double t = op.trace_inv_times(A);

    EXPECT_NEAR(t, t_ref, kNystromRelTol * std::fabs(t_ref))
        << "rel err = " << std::fabs(t - t_ref) / std::fabs(t_ref);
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
// the prime_cache_for_op() always-reseed cache-safety fix under real
// distribution.
constexpr double kScalapackRelTol = 1e-10;

// Assemble the tile-distributed K buffer from a dense fixture by routing
// through ScalapackState::scatter. At np=1 this is a memcpy under a 1x1
// BLACS grid; at np>1 it would use Cpdgemr2d / Bcast as wired in
// ScalapackState. The descriptor is filled in-place by scatter().
std::vector<double> makeDistributedK(const gpr::EigenMatrix& K,
                                     int* desc_out)
{
    auto& st = gpr::linalg::ScalapackState::instance();
    st.initialize();
    const int n = static_cast<int>(K.rows());
    return st.scatter(K, n, n, desc_out);
}

std::vector<double> copyScalapackLCache(int n)
{
    auto& st = gpr::linalg::ScalapackState::instance();
    const int lr = st.local_rows(n);
    const int lc = st.local_cols(n);
    return std::vector<double>(
        st.cached_L(),
        st.cached_L() + static_cast<size_t>(lr) * static_cast<size_t>(lc));
}

void expectScalapackLCacheUnchanged(const std::vector<double>& expected,
                                    int n)
{
    const std::vector<double> actual = copyScalapackLCache(n);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_TRUE(std::equal(actual.begin(), actual.end(), expected.begin()));
}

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
    // of the same n must each produce K_i^{-1} b correctly, even when the
    // shared ScalapackState::L_cache_ singleton was overwritten by the
    // most recent factorise. K_b differs from K_a only by a +0.5 diagonal
    // shift, so Cholesky succeeds on both and the relative error from
    // returning the wrong factor is well above the 1e-10 tolerance bar.
    //
    // Pre-fix: prime_cache_for_op() short-circuited when
    // cached_n() == n_, so op_a.solve(b) reused op_b's distributed L
    // and silently returned K_b^{-1} b. After the always-reseed fix,
    // each prime_cache_for_op() pushes the operator's own L_dist_ back
    // into the cache; both EXPECT_LT checks below pass.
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
    // op_b.factorise overwrites ScalapackState::L_cache_ with K_b's L.
    ASSERT_TRUE(op_b.factorise(std::move(K_b_dist), desc_b, kFixtureN));

    // Interleave the solves: op_a.solve must reseed the cache from its
    // own L_dist_ rather than reuse op_b's stale L sitting in the
    // singleton. op_b.solve then must reseed back to K_b's L.
    const Eigen::VectorXd x_a = op_a.solve(b);
    const Eigen::VectorXd x_b = op_b.solve(b);

    const double rel_a = (x_a - x_a_ref).norm() / x_a_ref.norm();
    const double rel_b = (x_b - x_b_ref).norm() / x_b_ref.norm();
    EXPECT_LT(rel_a, kScalapackRelTol)
        << "op_a leaked op_b's L: rel L2 err = " << rel_a;
    EXPECT_LT(rel_b, kScalapackRelTol)
        << "op_b cache reseed broken: rel L2 err = " << rel_b;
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
    const auto K = makeFixture(kFixtureNp4);
    const Eigen::VectorXd b = makeRhsVector(kFixtureNp4, 7);

    gpr::linalg::DenseLLTInverse ref;
    ASSERT_TRUE(ref.factorise(K));
    const Eigen::VectorXd x_ref = ref.solve(b);

    int desc[9];
    auto K_dist = makeDistributedK(K, desc);
    gpr::linalg::ScalapackPDPotrfInverse op;
    ASSERT_TRUE(op.factorise(std::move(K_dist), desc, kFixtureNp4));
    const Eigen::VectorXd x = op.solve(b);

    const double rel = (x - x_ref).norm() / x_ref.norm();
    EXPECT_LT(rel, kScalapackRelTol) << "rel L2 err = " << rel;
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

TEST(ScalapackPDPotrfInverseTest, MultiOperatorInterleavedNp4)
{
    // Regression lock for the prime_cache_for_op() always-reseed fix under
    // genuine 2x2 BLACS distribution. Two ScalapackPDPotrfInverse instances
    // on the same n=kFixtureNp4 are factored back-to-back so op_b's
    // distributed L overwrites the singleton ScalapackState::L_cache_;
    // op_a.solve(b) must reseed from its own L_dist_ rather than reuse the
    // stale singleton -- otherwise the BLACS-distributed pdtrsm would run
    // against op_b's L slabs on every rank and produce a silently wrong
    // x_a. The +0.5 diagonal shift on K_b makes the two factors numerically
    // distinct so a leak surfaces well above the 1e-10 bar (the same way
    // the MultiOperatorInterleaved np=1 case does).
    //
    // Why this is more than the np=1 sibling: at np=1 the L_cache_ aliasing
    // bug only had to corrupt a single rank's local LAPACK call. At np=4
    // every rank's prime_cache_for_op() must see the same operator's L
    // slab (op_a everywhere, then op_b everywhere) or the BLACS pdtrsm
    // collective deadlocks / produces inconsistent global x. This test
    // pins both safety properties at once.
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
        << "op_b cache reseed broken under 2x2 grid: rel L2 err = " << rel_b;
}

#endif  // GPR_LINALG_SCALAPACK
