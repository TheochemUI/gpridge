// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <dlfcn.h>
#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../gpr/linalg/TrainingProductApi.h"
#include "../../../gpr/linalg/schemeii/SchemeII.h"

namespace s2 = gpr::linalg::schemeii;

namespace {

using Int128 = __int128;

// Engines under test. The builtin INT8 kernel always runs; MKL, oneDNN and
// the CUDA device join when GPR_SCHEME2_MKL / GPR_SCHEME2_ONEDNN /
// GPR_SCHEME2_CUDA name their libraries.
std::vector<std::string> engineSpecs()
{
    std::vector<std::string> specs = {"scheme2:fp64",
                                      "scheme2:int8:provider=builtin"};
    if (const char* mkl = std::getenv("GPR_SCHEME2_MKL"); mkl && *mkl)
        specs.push_back(std::string("scheme2:int8:provider=mkl:library=") +
                        mkl);
    if (const char* dnnl = std::getenv("GPR_SCHEME2_ONEDNN"); dnnl && *dnnl)
        specs.push_back(std::string("scheme2:int8:provider=onednn:library=") +
                        dnnl);
    // The CUDA provider twice: every run on the device (device_min=0), and
    // with its default size threshold, below which runs stay on the host.
    if (const char* cuda = std::getenv("GPR_SCHEME2_CUDA"); cuda && *cuda) {
        specs.push_back(
            std::string("scheme2:int8:provider=cuda:device_min=0:library=") +
            cuda);
        specs.push_back(std::string("scheme2:int8:provider=cuda:library=") +
                        cuda);
    }
    return specs;
}

Eigen::MatrixXd randomMatrix(int rows, int cols, unsigned seed,
                             double phi = 0.0)
{
    // a = (rand - 0.5) exp(phi randn), the test family of arXiv:2504.08009.
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::normal_distribution<double> normal;
    Eigen::MatrixXd m(rows, cols);
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < rows; ++i)
            m(i, j) = (uniform(gen) - 0.5) * std::exp(phi * normal(gen));
    return m;
}

// Squared-exponential covariance of clustered points: symmetric positive
// definite with a condition number of order 1e12 and entries in [0, 1].
Eigen::MatrixXd covariance(int n, double length, unsigned seed)
{
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> normal;
    Eigen::MatrixXd x(n, 3);
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d)
            x(i, d) = 0.05 * i + 1e-3 * normal(gen);
    Eigen::MatrixXd k(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            k(i, j) = std::exp(-(x.row(i) - x.row(j)).squaredNorm() /
                               (2 * length * length));
    k.diagonal().array() += 1e-10;
    return k;
}

// The integers A' (rows of op(A)) and B' (columns of op(B)) of a plan.
struct Scaled {
    std::vector<std::int64_t> a, b;  // a[i + l m], b[l + j k]
    std::vector<int> s, t;
};

Scaled scaled(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b, int bits)
{
    const int m = static_cast<int>(a.rows()), k = static_cast<int>(a.cols());
    const int n = static_cast<int>(b.cols());
    Scaled out;
    out.a.resize(static_cast<std::size_t>(m) * k);
    out.b.resize(static_cast<std::size_t>(k) * n);
    for (int i = 0; i < m; ++i) {
        const int s = s2::scaleExponent(a.row(i).cwiseAbs().maxCoeff(), bits);
        out.s.push_back(s);
        for (int l = 0; l < k; ++l)
            out.a[i + static_cast<std::size_t>(l) * m] =
                static_cast<std::int64_t>(
                    std::nearbyint(std::ldexp(a(i, l), s)));
    }
    for (int j = 0; j < n; ++j) {
        const int t = s2::scaleExponent(b.col(j).cwiseAbs().maxCoeff(), bits);
        out.t.push_back(t);
        for (int l = 0; l < k; ++l)
            out.b[l + static_cast<std::size_t>(j) * k] =
                static_cast<std::int64_t>(
                    std::nearbyint(std::ldexp(b(l, j), t)));
    }
    return out;
}

Int128 exactEntry(const Scaled& z, int m, int k, int i, int j)
{
    Int128 sum = 0;
    for (int l = 0; l < k; ++l)
        sum += static_cast<Int128>(z.a[i + static_cast<std::size_t>(l) * m]) *
               z.b[l + static_cast<std::size_t>(j) * k];
    return sum;
}

Eigen::MatrixXd product(const s2::Context& context, const Eigen::MatrixXd& a,
                        const Eigen::MatrixXd& b)
{
    Eigen::MatrixXd c(a.rows(), b.cols());
    context.gemm(false, false, a.rows(), b.cols(), a.cols(), 1.0, a.data(),
                 a.rows(), b.data(), b.rows(), 0.0, c.data(), c.rows());
    return c;
}

bool sameBits(const Eigen::MatrixXd& x, const Eigen::MatrixXd& y)
{
    return x.rows() == y.rows() && x.cols() == y.cols() &&
           std::memcmp(x.data(), y.data(), sizeof(double) * x.size()) == 0;
}

}  // namespace

TEST(SchemeIIModuli, PairwiseCoprimeAndExactGemmBounds)
{
    const auto int8 = s2::engineModuli(s2::Engine::Int8, 65536);
    ASSERT_GE(int8.size(), 16u);
    for (std::size_t i = 0; i < int8.size(); ++i) {
        EXPECT_LE(int8[i], 256u);
        for (std::size_t j = 0; j < i; ++j)
            EXPECT_EQ(std::gcd(int8[i], int8[j]), 1u);
    }
    // INT32 accumulation over the INT8 chunk: 128 * 255 * chunk < 2^31.
    EXPECT_LT(128.0 * 255.0 * s2::engineChunk(s2::Engine::Int8, 1 << 20),
              std::ldexp(1.0, 31));
    for (const std::int64_t k: {1, 64, 256, 1000, 4096, 100000}) {
        const std::int64_t chunk = s2::engineChunk(s2::Engine::Fp64, k);
        const auto fp64 = s2::engineModuli(s2::Engine::Fp64, chunk);
        ASSERT_GE(fp64.size(), 8u);
        for (std::size_t i = 0; i < fp64.size(); ++i) {
            const long double half = (fp64[i] - 1) / 2;
            EXPECT_LE(chunk * half * half, std::ldexp(1.0L, 53));
            for (std::size_t j = 0; j < i; ++j)
                EXPECT_EQ(std::gcd(fp64[i], fp64[j]), 1u);
        }
    }
}

TEST(SchemeIIModuli, DefaultPlanSupportsFiftySixBits)
{
    for (const auto& spec: engineSpecs()) {
        const s2::Context context(s2::parseOptions(spec));
        for (const std::int64_t k: {1, 64, 256, 4096, 12000, 65536}) {
            const s2::Plan plan = context.plan(k);
            EXPECT_EQ(plan.bits, 56) << spec;
            // 2 k 2^(2 bits - 2) < M.
            EXPECT_GT(
                plan.log2_modulus_product,
                1.0 + std::log2(static_cast<double>(k)) + 2 * plan.bits - 2)
                << spec << " k=" << k;
        }
    }
    // A fixed count of moduli selects the widest integers it supports.
    const s2::Context few(s2::parseOptions("scheme2:fp64:moduli=3"));
    EXPECT_LT(few.plan(256).bits, 56);
    EXPECT_THROW(s2::parseOptions("scheme2:fp32"), std::invalid_argument);
    EXPECT_THROW(s2::parseOptions("scheme2:fp64:bits=70"),
                 std::invalid_argument);
    EXPECT_THROW(s2::Context(s2::parseOptions("scheme2:int8:bits=62:moduli=4")),
                 std::invalid_argument);
}

TEST(SchemeIIExactness, EveryModularProductMatchesTheIntegerProduct)
{
    for (const auto& spec: engineSpecs()) {
        for (const int k: {1, 37, 300}) {
            SCOPED_TRACE(spec + " k=" + std::to_string(k));
            const s2::Context context(s2::parseOptions(spec));
            const int m = 23, n = 19;
            const Eigen::MatrixXd a = randomMatrix(m, k, 11 + k, 2.0);
            const Eigen::MatrixXd b = randomMatrix(k, n, 29 + k, 2.0);
            const s2::Plan plan = context.plan(k);
            const s2::Operand rows =
                context.prepareRows(a.data(), m, false, m, k, plan);
            const s2::Operand cols =
                context.prepareColumns(b.data(), k, false, k, n, plan);
            std::vector<std::uint32_t> residues;
            const s2::Task task{&rows, 0, m, &cols, 0, n, 1.0, 0.0, nullptr, m};
            context.residues(task, residues);
            const Scaled z = scaled(a, b, plan.bits);
            EXPECT_EQ(rows.exponents(), z.s);
            EXPECT_EQ(cols.exponents(), z.t);
            for (std::size_t t = 0; t < plan.moduli.size(); ++t) {
                const Int128 p = plan.moduli[t];
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < m; ++i) {
                        Int128 r = exactEntry(z, m, k, i, j) % p;
                        if (r < 0) r += p;
                        ASSERT_EQ(residues[t * m * n + i + j * m],
                                  static_cast<std::uint32_t>(r))
                            << "modulus " << plan.moduli[t];
                    }
            }
        }
    }
}

TEST(SchemeIIExactness, ProductIsTheRoundedIntegerProduct)
{
    for (const auto& spec: engineSpecs()) {
        SCOPED_TRACE(spec);
        const s2::Context context(s2::parseOptions(spec));
        const int m = 41, n = 37, k = 129;
        const Eigen::MatrixXd a = randomMatrix(m, k, 3, 1.0);
        const Eigen::MatrixXd b = randomMatrix(k, n, 4, 1.0);
        const Eigen::MatrixXd c = product(context, a, b);
        const Scaled z = scaled(a, b, context.plan(k).bits);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
                const Int128 x = exactEntry(z, m, k, i, j);
                // (double) of an __int128 rounds to nearest.
                const double reference =
                    std::ldexp(static_cast<double>(x), -(z.s[i] + z.t[j]));
                const double ulp =
                    std::abs(std::nextafter(reference, 0.0) - reference);
                ASSERT_LE(std::abs(c(i, j) - reference), ulp) << i << "," << j;
            }
    }
}

TEST(SchemeIIAccuracy, ErrorWithinTheStatedBound)
{
    for (const auto& spec: engineSpecs()) {
        for (const double phi: {0.0, 0.5, 2.0}) {
            SCOPED_TRACE(spec + " phi=" + std::to_string(phi));
            const s2::Context context(s2::parseOptions(spec));
            const int m = 64, n = 48, k = 700;
            const Eigen::MatrixXd a = randomMatrix(m, k, 7, phi);
            const Eigen::MatrixXd b = randomMatrix(k, n, 8, phi);
            const Eigen::MatrixXd c = product(context, a, b);
            const int bits = context.plan(k).bits;
            std::vector<double> a_max(static_cast<std::size_t>(m)),
                b_max(static_cast<std::size_t>(n));
            for (int i = 0; i < m; ++i)
                a_max[static_cast<std::size_t>(i)] =
                    a.row(i).cwiseAbs().maxCoeff();
            for (int j = 0; j < n; ++j)
                b_max[static_cast<std::size_t>(j)] =
                    b.col(j).cwiseAbs().maxCoeff();
            double worst = 0.0;
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i) {
                    long double exact = 0.0L;
                    for (int l = 0; l < k; ++l)
                        exact += static_cast<long double>(a(i, l)) * b(l, j);
                    const double ai = a_max[static_cast<std::size_t>(i)];
                    const double bj = b_max[static_cast<std::size_t>(j)];
                    // Truncation bound plus the final rounding (2u faithful)
                    // plus the long double reference (k 2^-64 sum|a||b|).
                    const double bound =
                        k * ai * bj *
                            (std::ldexp(1.0, 2 - bits) +
                             std::ldexp(1.0, 2 - 2 * bits)) +
                        std::ldexp(1.0, -52) *
                            std::abs(static_cast<double>(exact)) +
                        k * std::ldexp(1.0, -63) * ai * bj;
                    const double error =
                        std::abs(static_cast<double>(c(i, j) - exact));
                    ASSERT_LE(error, bound) << i << "," << j;
                    worst = std::max(worst, error / (k * ai * bj));
                }
            RecordProperty("worst_error_over_k_ai_bj", std::to_string(worst));
        }
    }
}

TEST(SchemeIIAccuracy, CovarianceFactorProducts)
{
    // Products of an ill-conditioned covariance with its Cholesky factor:
    // the trailing-update shape of a training factorization.
    const Eigen::MatrixXd k = covariance(300, 0.6, 5);
    const Eigen::MatrixXd l = k.llt().matrixL();
    for (const auto& spec: engineSpecs()) {
        SCOPED_TRACE(spec);
        const s2::Context context(s2::parseOptions(spec));
        Eigen::MatrixXd c = k;
        context.gemm(false, true, 300, 300, 300, -1.0, l.data(), 300, l.data(),
                     300, 1.0, c.data(), 300);
        std::vector<double> row_max(300);
        for (int i = 0; i < 300; ++i)
            row_max[static_cast<std::size_t>(i)] =
                l.row(i).cwiseAbs().maxCoeff();
        for (int j = 0; j < 300; ++j)
            for (int i = 0; i < 300; ++i) {
                long double exact = k(i, j);
                for (int q = 0; q < 300; ++q)
                    exact -= static_cast<long double>(l(i, q)) * l(j, q);
                const double bound = 300 *
                                         row_max[static_cast<std::size_t>(i)] *
                                         row_max[static_cast<std::size_t>(j)] *
                                         std::ldexp(1.0, -53) +
                                     std::ldexp(1.0, -52) * std::abs(k(i, j));
                ASSERT_LE(std::abs(static_cast<double>(c(i, j) - exact)),
                          bound);
            }
    }
}

TEST(SchemeIIInvariance, ThreadCountsPartitionsAndEnginesAgreeBitwise)
{
    const int m = 300, n = 280, k = 333;
    const Eigen::MatrixXd a = randomMatrix(m, k, 21, 1.0);
    const Eigen::MatrixXd b = randomMatrix(k, n, 22, 1.0);
    Eigen::MatrixXd first;
    for (const auto& spec: engineSpecs()) {
        SCOPED_TRACE(spec);
        const s2::Context one(s2::parseOptions(spec + ":threads=1"));
        const s2::Context four(
            s2::parseOptions(spec + ":threads=4:block_rows=64:block_cols=48"));
        const Eigen::MatrixXd whole = product(one, a, b);
        EXPECT_TRUE(sameBits(whole, product(four, a, b)));
        // Rows and columns computed in separate calls equal the whole.
        Eigen::MatrixXd pieces(m, n);
        for (const auto& [r0, rows]: {std::pair{0, 97}, std::pair{97, 203}})
            for (const auto& [c0, cols]: {std::pair{0, 13}, std::pair{13, 267}})
                pieces.block(r0, c0, rows, cols) = product(
                    four, a.middleRows(r0, rows), b.middleCols(c0, cols));
        EXPECT_TRUE(sameBits(whole, pieces));
        // Two engines with the same bits reconstruct the same integers.
        if (first.size() == 0)
            first = whole;
        else
            EXPECT_TRUE(sameBits(first, whole));
    }
}

TEST(SchemeIIInvariance, EnginesAgreeOnRandomShapesAndOffsets)
{
    // Shapes and task offsets as the tile factorization produces them: odd
    // sizes, narrow blocks, inner dimensions across one GEMM chunk.
    std::mt19937 gen(97);
    const s2::Context reference(s2::parseOptions("scheme2:fp64:threads=1"));
    for (int trial = 0; trial < 40; ++trial) {
        const int m = 1 + static_cast<int>(gen() % 300);
        const int n = 1 + static_cast<int>(gen() % 120);
        const int k = 1 + static_cast<int>(gen() % 1100);
        const Eigen::MatrixXd a = randomMatrix(m, k, 1000 + trial, 1.0);
        const Eigen::MatrixXd b = randomMatrix(k, n, 2000 + trial, 1.0);
        const Eigen::MatrixXd expected = product(reference, a, b);
        for (const auto& spec: engineSpecs()) {
            SCOPED_TRACE(spec + " m=" + std::to_string(m) +
                         " n=" + std::to_string(n) + " k=" + std::to_string(k));
            const s2::Context context(s2::parseOptions(spec + ":threads=3"));
            const s2::Plan plan = context.plan(k);
            const s2::Operand rows =
                context.prepareRows(a.data(), m, false, m, k, plan);
            const s2::Operand cols =
                context.prepareColumns(b.data(), k, false, k, n, plan);
            Eigen::MatrixXd c = Eigen::MatrixXd::Zero(m, n);
            // Tasks over a split at an odd row and column.
            const int r = m / 3, q = n / 2;
            std::vector<s2::Task> tasks;
            for (const auto& [r0, rr]: {std::pair{0, r}, std::pair{r, m - r}})
                for (const auto& [c0, cc]:
                     {std::pair{0, q}, std::pair{q, n - q}})
                    tasks.push_back({&rows, r0, rr, &cols, c0, cc, 1.0, 0.0,
                                     c.data() + r0 + c0 * m, m});
            context.run(tasks);
            ASSERT_TRUE(sameBits(c, expected));
        }
    }
}

TEST(SchemeIIInvariance, SplitInnerDimensionThroughResidues)
{
    // The inner dimension split across parts, as across ranks: residues
    // summed modulo p_t and reconstructed equal one whole product.
    const int m = 50, n = 40, k = 512;
    const Eigen::MatrixXd a = randomMatrix(m, k, 31, 1.5);
    const Eigen::MatrixXd b = randomMatrix(k, n, 32, 1.5);
    for (const auto& spec: engineSpecs()) {
        SCOPED_TRACE(spec);
        const s2::Context context(s2::parseOptions(spec));
        const s2::Plan plan = context.plan(k);
        std::vector<int> s(m), t(n);
        for (int i = 0; i < m; ++i)
            s[i] = s2::scaleExponent(a.row(i).cwiseAbs().maxCoeff(), plan.bits);
        for (int j = 0; j < n; ++j)
            t[j] = s2::scaleExponent(b.col(j).cwiseAbs().maxCoeff(), plan.bits);
        std::vector<std::uint64_t> sum(plan.moduli.size() * m * n, 0);
        for (const auto& [l0, depth]:
             {std::pair{0, 100}, std::pair{100, 300}, std::pair{400, 112}}) {
            const Eigen::MatrixXd ap = a.middleCols(l0, depth);
            const Eigen::MatrixXd bp = b.middleRows(l0, depth);
            const s2::Operand rows = context.prepareRows(ap.data(), m, false, m,
                                                         depth, plan, s.data());
            const s2::Operand cols = context.prepareColumns(
                bp.data(), depth, false, depth, n, plan, t.data());
            std::vector<std::uint32_t> part;
            context.residues({&rows, 0, m, &cols, 0, n, 1.0, 0.0, nullptr, m},
                             part);
            for (std::size_t q = 0; q < part.size(); ++q)
                sum[q] += part[q];
        }
        std::vector<std::uint32_t> reduced(sum.size());
        for (std::size_t tt = 0; tt < plan.moduli.size(); ++tt)
            for (int q = 0; q < m * n; ++q)
                reduced[tt * m * n + q] = static_cast<std::uint32_t>(
                    sum[tt * m * n + q] % plan.moduli[tt]);
        Eigen::MatrixXd c(m, n);
        context.reconstruct(plan, reduced, s, t, m, n, 1.0, 0.0, c.data(), m);
        EXPECT_TRUE(sameBits(c, product(context, a, b)));
    }
}

TEST(SchemeIIInvariance, RepeatedRunsAgreeBitwise)
{
    // A device run must not depend on kernel selection, split-K or stream
    // timing: the same product three times gives the same bits.
    const int m = 517, n = 389, k = 1000;
    const Eigen::MatrixXd a = randomMatrix(m, k, 41, 1.5);
    const Eigen::MatrixXd b = randomMatrix(k, n, 42, 1.5);
    const s2::Context reference(s2::parseOptions("scheme2:fp64"));
    const Eigen::MatrixXd expected = product(reference, a, b);
    for (const auto& spec: engineSpecs()) {
        SCOPED_TRACE(spec);
        const s2::Context context(s2::parseOptions(spec));
        for (int repeat = 0; repeat < 3; ++repeat)
            ASSERT_TRUE(sameBits(product(context, a, b), expected)) << repeat;
    }
}

TEST(SchemeIIInvariance, InnerDimensionAcrossInt8Chunks)
{
    // k beyond one INT32 accumulation chunk (65536) of the INT8 engines:
    // residues of the chunks are summed modulo p before reconstruction.
    const int m = 9, n = 7, k = 65536 + 301;
    const Eigen::MatrixXd a = randomMatrix(m, k, 51, 1.0);
    const Eigen::MatrixXd b = randomMatrix(k, n, 52, 1.0);
    const s2::Context reference(s2::parseOptions("scheme2:fp64"));
    const Eigen::MatrixXd expected = product(reference, a, b);
    for (const auto& spec: engineSpecs()) {
        SCOPED_TRACE(spec);
        const s2::Context context(s2::parseOptions(spec));
        ASSERT_TRUE(sameBits(product(context, a, b), expected));
    }
}

TEST(SchemeIIInvariance, ExtremeOperandsAgreeAcrossEngines)
{
    // Integers at the scaling limit with aligned signs drive A'B' to the
    // bound k 2^(2 bits - 2) that the moduli must cover; tiny and huge
    // scales send the unscaling through its subnormal and ldexp branches.
    const int m = 33, n = 35, k = 700;
    Eigen::MatrixXd a(m, k), b(k, n);
    for (int l = 0; l < k; ++l) {
        for (int i = 0; i < m; ++i)
            a(i, l) = (i % 3 == 0 ? -1.0 : 1.0) * (1.0 - std::ldexp(1.0, -53));
        for (int j = 0; j < n; ++j)
            b(l, j) = (j % 5 == 0 ? -1.0 : 1.0) * (1.0 - std::ldexp(1.0, -53));
    }
    std::mt19937_64 gen(61);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    // Rows 1 and 2: products of order 1e-320 (subnormal) and 1e300.
    for (int l = 0; l < k; ++l) {
        a(1, l) = 1e-300 * uniform(gen);
        a(2, l) = 1e+290 * uniform(gen);
    }
    for (int l = 0; l < k; ++l)
        b(l, 3) = 1e-21 * uniform(gen);
    const s2::Context reference(s2::parseOptions("scheme2:fp64"));
    const Eigen::MatrixXd expected = product(reference, a, b);
    ASSERT_TRUE(expected.allFinite());
    for (const auto& spec: engineSpecs()) {
        SCOPED_TRACE(spec);
        const s2::Context context(s2::parseOptions(spec));
        ASSERT_TRUE(sameBits(product(context, a, b), expected));
    }
}

TEST(SchemeIIInterface, TransposesAlphaBetaAndStridedOutput)
{
    const s2::Context context(s2::parseOptions("scheme2:fp64"));
    const int m = 31, n = 29, k = 17;
    for (const bool ta: {false, true})
        for (const bool tb: {false, true}) {
            const Eigen::MatrixXd a0 = randomMatrix(m, k, 41);
            const Eigen::MatrixXd b0 = randomMatrix(k, n, 42);
            const Eigen::MatrixXd a = ta ? Eigen::MatrixXd(a0.transpose()) : a0;
            const Eigen::MatrixXd b = tb ? Eigen::MatrixXd(b0.transpose()) : b0;
            Eigen::MatrixXd store = Eigen::MatrixXd::Constant(m + 3, n, 5.0);
            const Eigen::MatrixXd plain = product(context, a0, b0);
            context.gemm(ta, tb, m, n, k, -2.0, a.data(), a.rows(), b.data(),
                         b.rows(), 0.5, store.data(), store.rows());
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < m; ++i)
                    EXPECT_EQ(store(i, j), -2.0 * plain(i, j) + 2.5);
                for (int i = m; i < m + 3; ++i)
                    EXPECT_EQ(store(i, j), 5.0);
            }
        }
    Eigen::MatrixXd bad = randomMatrix(4, 4, 1);
    bad(1, 2) = std::numeric_limits<double>::quiet_NaN();
    Eigen::MatrixXd c(4, 4);
    EXPECT_THROW(context.gemm(false, false, 4, 4, 4, 1.0, bad.data(), 4,
                              bad.data(), 4, 0.0, c.data(), 4),
                 std::invalid_argument);
    // Zero rows and columns scale to zero.
    Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(5, 6);
    zero(0, 0) = 1.0;
    const Eigen::MatrixXd zz = product(context, zero, zero.transpose());
    EXPECT_EQ(zz(0, 0), 1.0);
    EXPECT_EQ(zz.cwiseAbs().sum(), 1.0);
}

TEST(SchemeIIInterface, RejectsAnOutputSpanThatOverflows)
{
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    // A zero inner dimension still scales C. Beta zero does not read it.
    // One row uses the same path.
    Eigen::MatrixXd c(2, 3);
    c.setConstant(4.0);
    context.gemm(false, false, 2, 3, 0, 1.0, nullptr, 2, nullptr, 3, 0.5,
                 c.data(), 2);
    EXPECT_TRUE((c.array() == 2.0).all());
    c.setConstant(4.0);
    context.gemm(false, false, 2, 3, 0, 1.0, nullptr, 2, nullptr, 3, 0.0,
                 c.data(), 2);
    EXPECT_TRUE((c.array() == 0.0).all());
    double row[3] = {8.0, 4.0, 7.0};
    context.gemm(false, false, 1, 2, 0, 1.0, nullptr, 1, nullptr, 2, 0.5, row,
                 1);
    EXPECT_EQ(row[0], 4.0);
    EXPECT_EQ(row[1], 2.0);
    EXPECT_EQ(row[2], 7.0);

    // In-range stride. m = 2, n = 3, ldc = 4 fills ten doubles. Padding
    // between the columns stays 7. The k > 0 path writes the same slots
    // as a packed product.
    constexpr int bm = 2, bn = 3, bldc = 4;
    constexpr int bcount = (bn - 1) * bldc + bm;
    double boundary[bcount];
    for (double& value: boundary)
        value = 7.0;
    context.gemm(false, false, bm, bn, 0, 1.0, nullptr, bm, nullptr, bn, 0.0,
                 boundary, bldc);
    for (int j = 0; j < bn; ++j)
        for (int i = 0; i < bm; ++i)
            EXPECT_EQ(boundary[i + static_cast<std::size_t>(j) * bldc], 0.0);
    for (int j = 0; j < bn - 1; ++j)
        for (int i = bm; i < bldc; ++i)
            EXPECT_EQ(boundary[i + static_cast<std::size_t>(j) * bldc], 7.0);
    const Eigen::MatrixXd left = Eigen::MatrixXd::Ones(bm, 1);
    const Eigen::MatrixXd right = Eigen::MatrixXd::Ones(1, bn);
    const Eigen::MatrixXd packed = product(context, left, right);
    for (double& value: boundary)
        value = 7.0;
    context.gemm(false, false, bm, bn, 1, 1.0, left.data(), left.rows(),
                 right.data(), right.rows(), 0.0, boundary, bldc);
    for (int j = 0; j < bn; ++j)
        for (int i = 0; i < bm; ++i)
            EXPECT_EQ(boundary[i + static_cast<std::size_t>(j) * bldc],
                      packed(i, j));
    for (int j = 0; j < bn - 1; ++j)
        for (int i = bm; i < bldc; ++i)
            EXPECT_EQ(boundary[i + j * bldc], 7.0);

    // One row, k = 1, leading dimension 2. Column 1 is 2 * 5.
    const double a_row = 2.0;
    const double b_row[2] = {3.0, 5.0};
    double wide[3] = {7.0, 7.0, 7.0};
    context.gemm(false, false, 1, 2, 1, 1.0, &a_row, 1, b_row, 1, 0.0, wide, 2);
    // Column 1 starts at ldc, so the padding entry between them stays 7.
    EXPECT_EQ(wide[0], 6.0);
    EXPECT_EQ(wide[1], 7.0);
    EXPECT_EQ(wide[2], 10.0);

    char created[160] = {};
    void* workspace = gpr_training_product_create_v1(created, sizeof created);
    ASSERT_NE(workspace, nullptr) << created;
    double abi_c[6];
    std::fill(abi_c, abi_c + 6, 4.0);
    char abi_error[160] = {};
    EXPECT_EQ(gpr_training_product_gemm_v1(workspace, 0, 0, 2, 3, 0, 1.0,
                                           nullptr, 2, nullptr, 3, 0.5, abi_c,
                                           2, abi_error, sizeof abi_error),
              0);
    EXPECT_EQ(abi_error[0], '\0');
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(abi_c[i], 2.0);

    const auto expect_rejected =
        [&](const char* name, std::int64_t m, std::int64_t n, std::int64_t k,
            std::int64_t ldc, double beta, double fill, int slots,
            const double* a, std::int64_t lda, const double* b,
            std::int64_t ldb) {
            SCOPED_TRACE(name);
            std::vector<double> host(static_cast<std::size_t>(slots), fill);
            const std::vector<double> saved = host;
            EXPECT_THROW(context.gemm(false, false, m, n, k, 1.0, a, lda, b,
                                      ldb, beta, host.data(), ldc),
                         std::invalid_argument);
            EXPECT_EQ(host, saved);
            char error[160] = {};
            const int status = gpr_training_product_gemm_v1(
                workspace, 0, 0, m, n, k, 1.0, a, lda, b, ldb, beta,
                host.data(), ldc, error, sizeof error);
            EXPECT_EQ(status, 1) << error;
            EXPECT_NE(std::string(error).find("invalid Scheme II"),
                      std::string::npos);
            EXPECT_EQ(host, saved);
        };

    const std::int64_t p60 = std::int64_t{1} << 60;
    const std::int64_t p61 = std::int64_t{1} << 61;
    const std::int64_t p62 = std::int64_t{1} << 62;
    const double ones_a[2] = {1.0, 1.0};
    const double ones_b[3] = {1.0, 1.0, 1.0};
    const double pair_b[2] = {3.0, 5.0};

    // One column of 2^62 doubles is 2^65 bytes. The length wraps.
    expect_rejected("rows-2^62", p62, 1, 0, p62, 0.0, 7.0, 1, nullptr, 1,
                    nullptr, 1);
    // Leading dimension 2^62, three columns. The element index does not
    // fit in int64, and the byte stride wraps.
    expect_rejected("n3-ldc-2^62", 2, 3, 0, p62, 0.0, 7.0, 2, nullptr, 2,
                    nullptr, 3);
    // n = 2. The element index fits in int64. The byte stride is 2^64
    // or 2^65 and wraps onto the two entries the caller owns.
    expect_rejected("n2-ldc-2^61", 2, 2, 0, p61, 0.0, 7.0, 2, nullptr, 2,
                    nullptr, 2);
    expect_rejected("n2-ldc-2^62", 2, 2, 0, p62, 0.0, 7.0, 2, nullptr, 2,
                    nullptr, 2);
    // Three scalings of {8, 8} by 0.5 would leave {1, 1}. Two would
    // leave {2, 2}.
    expect_rejected("n3-ldc-2^61-scale", 2, 3, 0, p61, 0.5, 8.0, 2, nullptr, 2,
                    nullptr, 3);
    expect_rejected("n2-ldc-2^62-scale", 2, 2, 0, p62, 0.5, 8.0, 2, nullptr, 2,
                    nullptr, 2);
    // One row. Column 1 of a k = 0 zero-fill, and of a k = 1 product
    // with B = {3, 5}, would land on column 0.
    expect_rejected("m1-n2-ldc-2^61-k0", 1, 2, 0, p61, 0.0, 7.0, 1, nullptr, 1,
                    nullptr, 2);
    expect_rejected("m1-n2-ldc-2^62-k0", 1, 2, 0, p62, 0.0, 7.0, 1, nullptr, 1,
                    nullptr, 2);
    expect_rejected("m1-n2-ldc-2^61-k1", 1, 2, 1, p61, 0.0, 7.0, 1, ones_a, 1,
                    pair_b, 1);
    expect_rejected("m1-n2-ldc-2^62-k1", 1, 2, 1, p62, 0.0, 7.0, 1, ones_a, 1,
                    pair_b, 1);
    // k > 0, two rows. The reconstruction stores c + j * ldc.
    expect_rejected("n3-ldc-2^61-k1", 2, 3, 1, p61, 0.5, 0.0, 2, ones_a, 2,
                    ones_b, 1);
    // alpha = 0 takes the same scaling store as k = 0.
    {
        SCOPED_TRACE("alpha0-ldc-2^61");
        double host[2] = {8.0, 8.0};
        EXPECT_THROW(context.gemm(false, false, 2, 2, 1, 0.0, ones_a, 2, ones_b,
                                  1, 0.5, host, p61),
                     std::invalid_argument);
        EXPECT_EQ(host[0], 8.0);
        EXPECT_EQ(host[1], 8.0);
        char error[160] = {};
        const int status = gpr_training_product_gemm_v1(
            workspace, 0, 0, 2, 2, 1, 0.0, ones_a, 2, ones_b, 1, 0.5, host, p61,
            error, sizeof error);
        EXPECT_EQ(status, 1) << error;
        EXPECT_EQ(host[0], 8.0);
        EXPECT_EQ(host[1], 8.0);
    }
    // n = 3, ldc = 2^60. The byte stride is 2^63, which is not a
    // ptrdiff_t offset. The unfixed store walks off the buffer.
    expect_rejected("n3-ldc-2^60", 2, 3, 0, p60, 0.0, 7.0, 2, nullptr, 2,
                    nullptr, 3);

    // Operand leading dimensions. The output fits; lda or ldb does not.
    // A second column would be read from the first entry of a one-entry
    // buffer.
    {
        SCOPED_TRACE("lda-2^61");
        const double a_one = 1.0;
        const double b_col[2] = {3.0, 4.0};
        double host = 8.0;
        EXPECT_THROW(context.gemm(false, false, 1, 1, 2, 1.0, &a_one, p61,
                                  b_col, 2, 0.0, &host, 1),
                     std::invalid_argument);
        EXPECT_EQ(host, 8.0);
        char error[160] = {};
        const int status = gpr_training_product_gemm_v1(
            workspace, 0, 0, 1, 1, 2, 1.0, &a_one, p61, b_col, 2, 0.0, &host, 1,
            error, sizeof error);
        EXPECT_EQ(status, 1) << error;
        EXPECT_EQ(host, 8.0);
    }
    {
        SCOPED_TRACE("lda-2^61-transposed");
        const double a_one = 1.0;
        const double b_one = 4.0;
        double host[2] = {7.0, 7.0};
        EXPECT_THROW(context.gemm(true, false, 2, 1, 1, 1.0, &a_one, p61,
                                  &b_one, 1, 0.0, host, 2),
                     std::invalid_argument);
        EXPECT_EQ(host[0], 7.0);
        EXPECT_EQ(host[1], 7.0);
    }
    {
        SCOPED_TRACE("ldb-2^61");
        const double a_one = 1.0;
        const double b_one = 3.0;
        double host[2] = {7.0, 7.0};
        EXPECT_THROW(context.gemm(false, false, 1, 2, 1, 1.0, &a_one, 1, &b_one,
                                  p61, 0.0, host, 1),
                     std::invalid_argument);
        EXPECT_EQ(host[0], 7.0);
        EXPECT_EQ(host[1], 7.0);
        char error[160] = {};
        const int status = gpr_training_product_gemm_v1(
            workspace, 0, 0, 1, 2, 1, 1.0, &a_one, 1, &b_one, p61, 0.0, host, 1,
            error, sizeof error);
        EXPECT_EQ(status, 1) << error;
        EXPECT_EQ(host[0], 7.0);
        EXPECT_EQ(host[1], 7.0);
    }

    // m == 0 copies no entries. The span check accepts ldc = 2^59 with
    // three columns, and c + 2 * ldc is not a ptrdiff_t offset. gemm
    // returns without a store. The C ABI must do the same and leave the
    // caller's byte unchanged. A nonzero beta takes the other copy.
    {
        SCOPED_TRACE("m0-n3-ldc-2^59");
        double host = 7.0;
        const std::int64_t p59 = std::int64_t{1} << 59;
        context.gemm(false, false, 0, 3, 0, 1.0, nullptr, 1, nullptr, 1, 0.0,
                     &host, p59);
        EXPECT_EQ(host, 7.0);
        char error[160] = {};
        const int status = gpr_training_product_gemm_v1(
            workspace, 0, 0, 0, 3, 0, 1.0, nullptr, 1, nullptr, 1, 0.0, &host,
            p59, error, sizeof error);
        EXPECT_EQ(status, 0) << error;
        EXPECT_EQ(error[0], '\0');
        EXPECT_EQ(host, 7.0);
        error[0] = '\0';
        const int scaled = gpr_training_product_gemm_v1(
            workspace, 0, 0, 0, 3, 0, 1.0, nullptr, 1, nullptr, 1, 0.5, &host,
            p59, error, sizeof error);
        EXPECT_EQ(scaled, 0) << error;
        EXPECT_EQ(error[0], '\0');
        EXPECT_EQ(host, 7.0);
    }
    // n == 0 is the other empty span. No column pointer is formed.
    {
        SCOPED_TRACE("n0-m2");
        double row[2] = {7.0, 7.0};
        context.gemm(false, false, 2, 0, 0, 1.0, nullptr, 2, nullptr, 1, 0.0,
                     row, 2);
        EXPECT_EQ(row[0], 7.0);
        EXPECT_EQ(row[1], 7.0);
        char error[160] = {};
        const int status = gpr_training_product_gemm_v1(
            workspace, 0, 0, 2, 0, 0, 1.0, nullptr, 2, nullptr, 1, 0.0, row, 2,
            error, sizeof error);
        EXPECT_EQ(status, 0) << error;
        EXPECT_EQ(error[0], '\0');
        EXPECT_EQ(row[0], 7.0);
        EXPECT_EQ(row[1], 7.0);
    }

    gpr_training_product_destroy_v1(workspace);
}

namespace {

// Zero residues and zero exponents. A wrapping leading dimension is what
// the call is asked to reject; the integers themselves are in range.
void reconstructZeros(const s2::Context& context, const s2::Plan& plan,
                      std::int64_t m, std::int64_t n, std::int64_t ldc,
                      double beta, double* c)
{
    const std::size_t entries = static_cast<std::size_t>(m) *
                                static_cast<std::size_t>(n) *
                                plan.moduli.size();
    std::vector<std::uint32_t> residues(entries, 0);
    std::vector<int> rows(static_cast<std::size_t>(m), 0);
    std::vector<int> cols(static_cast<std::size_t>(n), 0);
    context.reconstruct(plan, residues, rows, cols, m, n, 1.0, beta, c, ldc);
}

void expectRejectedReconstruction(const char* name, std::int64_t m,
                                  std::int64_t n, std::int64_t ldc, double beta,
                                  double fill, int slots)
{
    SCOPED_TRACE(name);
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const s2::Plan plan = context.plan(1);
    std::vector<double> host(static_cast<std::size_t>(slots), fill);
    const std::vector<double> saved = host;
    try {
        reconstructZeros(context, plan, m, n, ldc, beta, host.data());
        ADD_FAILURE() << "reconstruct returned";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "invalid Scheme II reconstruction");
    }
    EXPECT_EQ(host, saved);
}

}  // namespace

TEST(SchemeIIInterface, RejectsReconstructionLeadingDimension2To61)
{
    const std::int64_t p61 = std::int64_t{1} << 61;
    // The element index fits in int64. The byte step is 2^64 and wraps
    // onto the entries the caller owns. Beta 0.5 scales each column that
    // lands there: one column leaves 4, two columns leave 2. One row
    // uses the same store.
    expectRejectedReconstruction("n2-ldc-2^61", 2, 2, p61, 0.5, 8.0, 2);
    expectRejectedReconstruction("m1-n2-ldc-2^61", 1, 2, p61, 0.5, 8.0, 1);
}

TEST(SchemeIIInterface, RejectsReconstructionLeadingDimension2To62)
{
    const std::int64_t p62 = std::int64_t{1} << 62;
    expectRejectedReconstruction("n2-ldc-2^62", 2, 2, p62, 0.5, 8.0, 2);
    expectRejectedReconstruction("m1-n2-ldc-2^62", 1, 2, p62, 0.5, 8.0, 1);
}

TEST(SchemeIIInterface, RejectsReconstructionLeadingDimensionBelowRows)
{
    // Two columns of two rows at ldc = 1 share an entry. gemm rejects that
    // leading dimension, and a zero one when no row is stored.
    expectRejectedReconstruction("m2-n2-ldc-1", 2, 2, 1, 0.5, 8.0, 3);
    expectRejectedReconstruction("m0-n3-ldc-0", 0, 3, 0, 0.5, 8.0, 1);
}

TEST(SchemeIIInterface, RejectsReconstructionDimensionsWhoseProductOverflows)
{
    // The size checks form m * n in int64. Both pairs overflow it, so the
    // dimension and span checks have to reject them first.
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const s2::Plan plan = context.plan(1);
    const std::int64_t p32 = std::int64_t{1} << 32;
    const std::int64_t lowest = std::numeric_limits<std::int64_t>::min();
    double host = 8.0;
    EXPECT_THROW(
        context.reconstruct(plan, {}, {}, {}, p32, p32, 1.0, 0.5, &host, p32),
        std::invalid_argument);
    EXPECT_THROW(
        context.reconstruct(plan, {}, {}, {}, lowest, -1, 1.0, 0.5, &host, 1),
        std::invalid_argument);
    EXPECT_EQ(host, 8.0);
}

TEST(SchemeIIInterface, ValidatesAnEmptyReconstruction)
{
    // No row is stored, but two column exponents for three columns is
    // still an invalid call. The empty return comes after the checks.
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const s2::Plan plan = context.plan(1);
    const std::vector<int> cols(2, 0);
    double host = 8.0;
    EXPECT_THROW(
        context.reconstruct(plan, {}, {}, cols, 0, 3, 1.0, 0.5, &host, 1),
        std::invalid_argument);
    EXPECT_EQ(host, 8.0);
}

TEST(SchemeIIInterface, ReconstructionOfZeroRowsDoesNotFormAWrappingPointer)
{
    // m == 0 stores no entries. The span check accepts ldc = 2^59 with
    // three columns, and c + 2 * ldc is not a ptrdiff_t offset. gemm
    // returns without a store. reconstruct must do the same.
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const s2::Plan plan = context.plan(1);
    double host = 7.0;
    const std::int64_t p59 = std::int64_t{1} << 59;
    reconstructZeros(context, plan, 0, 3, p59, 0.0, &host);
    EXPECT_EQ(host, 7.0);
    reconstructZeros(context, plan, 0, 3, p59, 0.5, &host);
    EXPECT_EQ(host, 7.0);
    // n == 0 is the other empty span. No column pointer is formed.
    double row[2] = {7.0, 7.0};
    reconstructZeros(context, plan, 2, 0, 2, 0.0, row);
    EXPECT_EQ(row[0], 7.0);
    EXPECT_EQ(row[1], 7.0);
}

TEST(SchemeIIInterface, OrdinaryReconstructionMatchesTheProduct)
{
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const int m = 2, n = 2, k = 2;
    Eigen::MatrixXd a(m, k);
    Eigen::MatrixXd b(k, n);
    a << 0.1, 0.2, 0.3, 0.4;
    b << 0.5, 0.6, 0.7, 0.8;
    const s2::Plan plan = context.plan(k);
    const s2::Operand rows =
        context.prepareRows(a.data(), m, false, m, k, plan);
    const s2::Operand cols =
        context.prepareColumns(b.data(), k, false, k, n, plan);
    std::vector<std::uint32_t> part;
    context.residues({&rows, 0, m, &cols, 0, n, 1.0, 0.0, nullptr, m}, part);
    Eigen::MatrixXd c(m, n);
    context.reconstruct(plan, part, rows.exponents(), cols.exponents(), m, n,
                        1.0, 0.0, c.data(), m);
    EXPECT_TRUE(sameBits(c, product(context, a, b)));
}

TEST(SchemeIIProviders, LoadingAProviderLeavesGlobalSymbolsAlone)
{
    // A provider's symbols must stay out of the global scope, or MKL's
    // dgemm_ and LAPACK would answer later lookups from ScaLAPACK and LAPACKE.
    // Record what the host process already exposes before loading any provider
    // (nullptr on OpenBLAS/reference BLAS; unchanged if the host BLAS itself
    // links MKL), so the test checks that provider loading adds nothing global.
    constexpr std::array<const char*, 4> symbols = {
        "MKL_Get_Version", "cblas_gemm_s8u8s32", "dnnl_gemm_s8s8s32",
        "dnnl_version"};
    std::array<void*, 4> before{};
    for (std::size_t i = 0; i < symbols.size(); ++i)
        before[i] = dlsym(RTLD_DEFAULT, symbols[i]);
    for (const auto& spec: engineSpecs()) {
        SCOPED_TRACE(spec);
        const s2::Context context(s2::parseOptions(spec));
        for (std::size_t i = 0; i < symbols.size(); ++i)
            EXPECT_EQ(dlsym(RTLD_DEFAULT, symbols[i]), before[i]) << symbols[i];
    }
    if (const char* mkl = std::getenv("GPR_SCHEME2_MKL"); mkl && *mkl) {
        EXPECT_THROW(s2::Context(s2::parseOptions(
                         "scheme2:int8:provider=mkl:library=libmkl_rt.so")),
                     std::invalid_argument);
    }
}

namespace {

// Zero operands. A wrapping leading dimension is what the call is asked
// to reject; the product itself is zero, so beta is the only store.
void expectRejectedRun(const char* name, int m, int n, std::int64_t ldc,
                       double beta, double fill, int slots)
{
    SCOPED_TRACE(name);
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const int k = 1;
    const Eigen::MatrixXd a = Eigen::MatrixXd::Zero(m, k);
    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(k, n);
    const s2::Plan plan = context.plan(k);
    const s2::Operand rows =
        context.prepareRows(a.data(), a.rows(), false, m, k, plan);
    const s2::Operand cols =
        context.prepareColumns(b.data(), b.rows(), false, k, n, plan);
    std::vector<double> host(static_cast<std::size_t>(slots), fill);
    const std::vector<double> saved = host;
    const std::vector<s2::Task> tasks{
        {&rows, 0, m, &cols, 0, n, 1.0, beta, host.data(), ldc}};
    try {
        context.run(tasks);
        ADD_FAILURE() << "run returned";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "invalid Scheme II task");
    }
    EXPECT_EQ(host, saved);
}

}  // namespace

TEST(SchemeIIInterface, RejectsRunLeadingDimension2To61)
{
    const std::int64_t p61 = std::int64_t{1} << 61;
    // The element index fits in int64. The byte step is 2^64 and wraps
    // onto the entries the caller owns. Beta 0.5 scales each column that
    // lands there: one column leaves 4, two columns leave 2. One row
    // uses the same store.
    expectRejectedRun("n2-ldc-2^61", 2, 2, p61, 0.5, 8.0, 2);
    expectRejectedRun("m1-n2-ldc-2^61", 1, 2, p61, 0.5, 8.0, 1);
}

TEST(SchemeIIInterface, RejectsRunLeadingDimension2To62)
{
    const std::int64_t p62 = std::int64_t{1} << 62;
    expectRejectedRun("n2-ldc-2^62", 2, 2, p62, 0.5, 8.0, 2);
    expectRejectedRun("m1-n2-ldc-2^62", 1, 2, p62, 0.5, 8.0, 1);
}

TEST(SchemeIIInterface, RunOfZeroRowsDoesNotFormAWrappingPointer)
{
    // m == 0 stores no entries. run skips that task before any pointer,
    // including ldc = 2^59, where c + 2 * ldc is not a ptrdiff_t offset,
    // and ldc = 2^61, which the span check rejects for a positive row
    // count. n == 0 is the other empty task.
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    double host = 7.0;
    const std::int64_t p59 = std::int64_t{1} << 59;
    std::vector<s2::Task> wide{
        {nullptr, 0, 0, nullptr, 0, 3, 1.0, 0.5, &host, p59}};
    context.run(wide);
    EXPECT_EQ(host, 7.0);
    wide[0].ldc = std::int64_t{1} << 61;
    wide[0].beta = 0.0;
    context.run(wide);
    EXPECT_EQ(host, 7.0);
    double row[2] = {7.0, 7.0};
    const std::vector<s2::Task> none{
        {nullptr, 0, 2, nullptr, 0, 0, 1.0, 0.0, row, 2}};
    context.run(none);
    EXPECT_EQ(row[0], 7.0);
    EXPECT_EQ(row[1], 7.0);
    // A zero factor is still empty when the other factor is negative.
    wide[0].n = -3;
    wide[0].beta = 0.5;
    context.run(wide);
    EXPECT_EQ(host, 7.0);
    const std::vector<s2::Task> negm{
        {nullptr, 0, -2, nullptr, 0, 0, 1.0, 0.0, row, 2}};
    context.run(negm);
    EXPECT_EQ(row[0], 7.0);
    EXPECT_EQ(row[1], 7.0);
}

TEST(SchemeIIInterface, OrdinaryRunMatchesTheProduct)
{
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const int m = 2, n = 2, k = 2;
    Eigen::MatrixXd a(m, k);
    Eigen::MatrixXd b(k, n);
    a << 0.1, 0.2, 0.3, 0.4;
    b << 0.5, 0.6, 0.7, 0.8;
    const s2::Plan plan = context.plan(k);
    const s2::Operand rows =
        context.prepareRows(a.data(), m, false, m, k, plan);
    const s2::Operand cols =
        context.prepareColumns(b.data(), k, false, k, n, plan);
    Eigen::MatrixXd c(m, n);
    const std::vector<s2::Task> tasks{
        {&rows, 0, m, &cols, 0, n, 1.0, 0.0, c.data(), m}};
    context.run(tasks);
    EXPECT_TRUE(sameBits(c, product(context, a, b)));
    // Leading dimension 4 is in range. Padding between the columns stays 7.
    constexpr int ldc = 4;
    std::vector<double> wide(static_cast<std::size_t>((n - 1) * ldc + m), 7.0);
    const std::vector<s2::Task> strided{
        {&rows, 0, m, &cols, 0, n, 1.0, 0.0, wide.data(), ldc}};
    context.run(strided);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i)
            EXPECT_EQ(wide[static_cast<std::size_t>(i + j * ldc)], c(i, j));
        for (int i = m; i < ldc && j + 1 < n; ++i)
            EXPECT_EQ(wide[static_cast<std::size_t>(i + j * ldc)], 7.0);
    }
}

TEST(SchemeIIInterface, RejectsRunLeadingDimensionBelowRows)
{
    // Two columns overlap at ldc 1. The span check alone accepts this.
    expectRejectedRun("m2-n2-ldc-1", 2, 2, 1, 0.5, 8.0, 3);
}

TEST(SchemeIIInterface, RejectsRunBeforeAnyTaskStores)
{
    // Every task is checked before the first store, so a wrapping second
    // task leaves the first task's output alone. Single-column blocks
    // give each block a span that fits; the check is on the whole task.
    for (const char* spec:
         {"scheme2:fp64:threads=1", "scheme2:fp64:threads=1:block_cols=1"}) {
        SCOPED_TRACE(spec);
        const s2::Context context(s2::parseOptions(spec));
        const int m = 2, n = 2, k = 1;
        const Eigen::MatrixXd a = Eigen::MatrixXd::Zero(m, k);
        const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(k, n);
        const s2::Plan plan = context.plan(k);
        const s2::Operand rows =
            context.prepareRows(a.data(), m, false, m, k, plan);
        const s2::Operand cols =
            context.prepareColumns(b.data(), k, false, k, n, plan);
        std::vector<double> first(m * n, 8.0), second(m, 8.0);
        const std::int64_t p61 = std::int64_t{1} << 61;
        const std::vector<s2::Task> tasks{
            {&rows, 0, m, &cols, 0, n, 1.0, 0.5, first.data(), m},
            {&rows, 0, m, &cols, 0, n, 1.0, 0.5, second.data(), p61}};
        EXPECT_THROW(context.run(tasks), std::invalid_argument);
        EXPECT_EQ(first, std::vector<double>(m * n, 8.0));
        EXPECT_EQ(second, std::vector<double>(m, 8.0));
        EXPECT_THROW(context.run(std::span<const s2::Task>(&tasks[1], 1)),
                     std::invalid_argument);
        EXPECT_EQ(second, std::vector<double>(m, 8.0));
    }
}

namespace {

s2::Operand preparedRows(const s2::Context& context, int rows, int k,
                         const s2::Plan& plan)
{
    const Eigen::MatrixXd a = Eigen::MatrixXd::Zero(rows, k);
    return context.prepareRows(a.data(), a.rows(), false, rows, k, plan);
}

s2::Operand preparedCols(const s2::Context& context, int cols, int k,
                         const s2::Plan& plan)
{
    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(k, cols);
    return context.prepareColumns(b.data(), b.rows(), false, k, cols, plan);
}

void expectRejectedWindow(const char* name, std::int64_t row0, std::int64_t m,
                          std::int64_t col0, std::int64_t n,
                          const char* message)
{
    SCOPED_TRACE(name);
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const int k = 1;
    const s2::Plan plan = context.plan(k);
    const s2::Operand rows = preparedRows(context, 2, k, plan);
    const s2::Operand cols = preparedCols(context, 2, k, plan);
    std::vector<double> host(4, 8.0);
    const std::vector<double> saved = host;
    const std::int64_t ldc = m > 0 ? m : 1;
    const std::vector<s2::Task> tasks{
        {&rows, row0, m, &cols, col0, n, 1.0, 0.0, host.data(), ldc}};
    try {
        context.run(tasks);
        ADD_FAILURE() << "run returned";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), message);
    }
    EXPECT_EQ(host, saved);
}

void expectRejectedResidues(const char* name, std::int64_t row0, std::int64_t m,
                            std::int64_t col0, std::int64_t n,
                            const char* message)
{
    SCOPED_TRACE(name);
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const int k = 1;
    const s2::Plan plan = context.plan(k);
    const s2::Operand rows = preparedRows(context, 2, k, plan);
    const s2::Operand cols = preparedCols(context, 2, k, plan);
    std::vector<std::uint32_t> out(4, 7);
    const std::vector<std::uint32_t> saved = out;
    try {
        context.residues({&rows, row0, m, &cols, col0, n, 1.0, 0.0, nullptr, 1},
                         out);
        ADD_FAILURE() << "residues returned";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), message);
    }
    EXPECT_EQ(out, saved);
}

}  // namespace

TEST(SchemeIIInterface, RejectsRunWindowThatOverflowsTheSum)
{
    // row0 + m and col0 + n overflow int64 before the compare, so the
    // wrapped sum is not greater than the extent and the unfixed call
    // stores into the buffer. The host is filled with 8.
    const std::int64_t huge = std::numeric_limits<std::int64_t>::max() - 1;
    expectRejectedWindow("row-wrap", huge, 2, 0, 1,
                         "mismatched Scheme II operands");
    expectRejectedWindow("col-wrap", 0, 1, huge, 2,
                         "mismatched Scheme II operands");
    expectRejectedWindow("row-past", 5, 1, 0, 1,
                         "mismatched Scheme II operands");
    expectRejectedWindow("col-past", 0, 1, 5, 1,
                         "mismatched Scheme II operands");
    expectRejectedWindow("row-neg", -1, 1, 0, 1,
                         "mismatched Scheme II operands");
}

TEST(SchemeIIInterface, RejectsRunNegativeExtent)
{
    expectRejectedWindow("neg-m", 0, -1, 0, 2, "invalid Scheme II task");
    expectRejectedWindow("neg-n", 0, 2, 0, -1, "invalid Scheme II task");
    expectRejectedWindow("neg-both", 0, -2, 0, -3, "invalid Scheme II task");
}

TEST(SchemeIIInterface, RejectsRunNegativeExtentBeforeAnyStore)
{
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const int m = 2, n = 2, k = 1;
    const s2::Plan plan = context.plan(k);
    const s2::Operand rows = preparedRows(context, m, k, plan);
    const s2::Operand cols = preparedCols(context, n, k, plan);
    std::vector<double> first(static_cast<std::size_t>(m * n), 8.0);
    double second = 8.0;
    const std::vector<s2::Task> tasks{
        {&rows, 0, m, &cols, 0, n, 1.0, 0.5, first.data(), m},
        {&rows, 0, -1, &cols, 0, 1, 1.0, 0.5, &second, 1}};
    try {
        context.run(tasks);
        ADD_FAILURE() << "run returned";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "invalid Scheme II task");
    }
    EXPECT_EQ(first, std::vector<double>(static_cast<std::size_t>(m * n), 8.0));
    EXPECT_EQ(second, 8.0);
}

TEST(SchemeIIInterface, RejectsResidueWindowBeforeAPointer)
{
    const char* mismatch = "mismatched Scheme II operands";
    expectRejectedResidues("row-past", 5, 1, 0, 1, mismatch);
    expectRejectedResidues("col-past", 0, 1, 5, 1, mismatch);
    expectRejectedResidues("row-neg", -1, 1, 0, 1, mismatch);
    const std::int64_t huge = std::numeric_limits<std::int64_t>::max() - 1;
    expectRejectedResidues("row-wrap", huge, 2, 0, 1, mismatch);
    expectRejectedResidues("col-wrap", 0, 1, huge, 2, mismatch);
    expectRejectedResidues("neg-m", 0, -1, 0, 1, "invalid Scheme II task");
    expectRejectedResidues("neg-n", 0, 1, 0, -1, "invalid Scheme II task");
    expectRejectedResidues("neg-both", 0, -2, 0, -3, "invalid Scheme II task");
}

TEST(SchemeIIInterface, EmptyResiduesStayEmpty)
{
    for (const char* spec:
         {"scheme2:fp64:threads=1", "scheme2:int8:threads=1"}) {
        SCOPED_TRACE(spec);
        const s2::Context context(s2::parseOptions(spec));
        const int k = 1;
        const s2::Plan plan = context.plan(k);
        const s2::Operand rows = preparedRows(context, 2, k, plan);
        const s2::Operand cols = preparedCols(context, 2, k, plan);
        const std::int64_t huge = std::numeric_limits<std::int64_t>::max();
        const std::vector<s2::Task> tasks{
            {&rows, 0, 0, &cols, 0, 2, 1.0, 0.0, nullptr, 1},
            {&rows, huge, 0, &cols, 0, 2, 1.0, 0.0, nullptr, 1},
            {&rows, 0, 2, &cols, huge, 0, 1.0, 0.0, nullptr, 1},
            {&rows, 0, 2, &cols, 0, 0, 1.0, 0.0, nullptr, 1},
            {&rows, 100, 0, &cols, 0, 2, 1.0, 0.0, nullptr, 1},
            {&rows, -1, 0, &cols, 0, 2, 1.0, 0.0, nullptr, 1},
            {&rows, 0, -1, &cols, 0, 0, 1.0, 0.0, nullptr, 1},
            {&rows, 0, 0, &cols, 0, -2, 1.0, 0.0, nullptr, 1},
        };
        for (const s2::Task& task: tasks) {
            std::vector<std::uint32_t> out(3, 9);
            context.residues(task, out);
            EXPECT_TRUE(out.empty());
        }
    }
}

TEST(SchemeIIInterface, InteriorWindowMatchesTheProduct)
{
    // row0 + m and col0 + n equal the extent. That window is the last
    // entry of the 2x2 product, and the range check allows it.
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    const int m = 2, n = 2, k = 2;
    Eigen::MatrixXd a(m, k);
    Eigen::MatrixXd b(k, n);
    a << 0.1, 0.2, 0.3, 0.4;
    b << 0.5, 0.6, 0.7, 0.8;
    const s2::Plan plan = context.plan(k);
    const s2::Operand rows =
        context.prepareRows(a.data(), m, false, m, k, plan);
    const s2::Operand cols =
        context.prepareColumns(b.data(), k, false, k, n, plan);
    const Eigen::MatrixXd full = product(context, a, b);
    double slot = 7.0;
    const std::vector<s2::Task> tasks{
        {&rows, 1, 1, &cols, 1, 1, 1.0, 0.0, &slot, 1}};
    context.run(tasks);
    EXPECT_EQ(std::memcmp(&slot, &full(1, 1), sizeof(double)), 0);
    std::vector<std::uint32_t> whole;
    std::vector<std::uint32_t> corner;
    context.residues({&rows, 0, m, &cols, 0, n, 1.0, 0.0, nullptr, m}, whole);
    context.residues({&rows, 1, 1, &cols, 1, 1, 1.0, 0.0, nullptr, 1}, corner);
    ASSERT_EQ(corner.size() * static_cast<std::size_t>(m * n), whole.size());
    for (std::size_t t = 0; t < corner.size(); ++t)
        EXPECT_EQ(corner[t], whole[t * static_cast<std::size_t>(m * n) + 3]);
}
