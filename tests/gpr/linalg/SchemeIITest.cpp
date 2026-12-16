// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <dlfcn.h>
#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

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
    Eigen::MatrixXd c(2, 3);
    c.setConstant(4.0);
    context.gemm(false, false, 2, 3, 0, 1.0, nullptr, 2, nullptr, 3, 0.5,
                 c.data(), 2);
    EXPECT_TRUE((c.array() == 2.0).all());
    c.setConstant(4.0);
    context.gemm(false, false, 2, 3, 0, 1.0, nullptr, 2, nullptr, 3, 0.0,
                 c.data(), 2);
    EXPECT_TRUE((c.array() == 0.0).all());

    // One column of 2^62 doubles is 2^65 bytes. The length wraps, and the
    // optimized store is a no op that leaves C stale.
    double out = 7.0;
    const std::int64_t rows = std::int64_t{1} << 62;
    EXPECT_THROW(context.gemm(false, false, rows, 1, 0, 1.0, nullptr, 1,
                              nullptr, 1, 0.0, &out, rows),
                 std::invalid_argument);
    EXPECT_EQ(out, 7.0);

    // Leading dimension 2^62: the byte stride wraps to zero, so later
    // columns are written over the first.
    double pair[2] = {7.0, 7.0};
    EXPECT_THROW(context.gemm(false, false, 2, 3, 0, 1.0, nullptr, 2, nullptr,
                              3, 0.0, pair, rows),
                 std::invalid_argument);
    EXPECT_EQ(pair[0], 7.0);
    EXPECT_EQ(pair[1], 7.0);

    // Leading dimension 2^61. The column-major element index fits in int64,
    // but the byte stride ldc * sizeof(double) is 2^64 and wraps, so the
    // zero-fill lands on column 0.
    double narrow[2] = {7.0, 7.0};
    const std::int64_t byte_wrap = std::int64_t{1} << 61;
    EXPECT_THROW(context.gemm(false, false, 2, 3, 0, 1.0, nullptr, 2, nullptr,
                              3, 0.0, narrow, byte_wrap),
                 std::invalid_argument);
    EXPECT_EQ(narrow[0], 7.0);
    EXPECT_EQ(narrow[1], 7.0);

    // In-range boundary. m = 2, n = 3, ldc = 4 fills the buffer exactly:
    // ((n - 1) * ldc + m) is 10 doubles, the last stored element is the last
    // slot, and that byte length fits in ptrdiff_t and size_t. Padding
    // between the columns stays 7. The k > 0 path writes the same slots.
    constexpr int bm = 2;
    constexpr int bn = 3;
    constexpr int bldc = 4;
    constexpr int bcount = (bn - 1) * bldc + bm;
    double boundary[bcount];
    for (double& value: boundary)
        value = 7.0;
    context.gemm(false, false, bm, bn, 0, 1.0, nullptr, bm, nullptr, bn, 0.0,
                 boundary, bldc);
    for (int j = 0; j < bn; ++j)
        for (int i = 0; i < bm; ++i)
            EXPECT_EQ(boundary[i + j * bldc], 0.0);
    for (int j = 0; j < bn - 1; ++j)
        for (int i = bm; i < bldc; ++i)
            EXPECT_EQ(boundary[i + j * bldc], 7.0);

    for (double& value: boundary)
        value = 7.0;
    const Eigen::MatrixXd left = Eigen::MatrixXd::Ones(bm, 1);
    const Eigen::MatrixXd right = Eigen::MatrixXd::Ones(1, bn);
    const Eigen::MatrixXd packed = product(context, left, right);
    context.gemm(false, false, bm, bn, 1, 1.0, left.data(), left.rows(),
                 right.data(), right.rows(), 0.0, boundary, bldc);
    for (int j = 0; j < bn; ++j)
        for (int i = 0; i < bm; ++i)
            EXPECT_EQ(boundary[i + j * bldc], packed(i, j));
    for (int j = 0; j < bn - 1; ++j)
        for (int i = bm; i < bldc; ++i)
            EXPECT_EQ(boundary[i + j * bldc], 7.0);
}

TEST(SchemeIIInterface, RejectsAnInputSpanThatOverflows)
{
    const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
    // A is nominally 2x2 (m = 2, k = 2) but lda is 2^61: column 1 is read
    // at element index (0 + 1*lda) and (1 + 1*lda). The byte stride
    // lda * sizeof(double) is 2^64 and wraps, so that read lands back on
    // column 0 instead of failing, and the product silently uses column 0
    // twice. a only needs 2 live elements: the wrapped read never reaches
    // anywhere else.
    {
        double a[2] = {1.0, 2.0};
        const std::int64_t lda = std::int64_t{1} << 61;
        double b[2] = {1.0, 1.0};
        double c[2] = {9.0, 9.0};
        EXPECT_THROW(
            context.gemm(false, false, 2, 1, 2, 1.0, a, lda, b, 2, 0.0, c, 2),
            std::invalid_argument);
        EXPECT_EQ(c[0], 9.0);
        EXPECT_EQ(c[1], 9.0);
    }

    // Same wrap on a transposed operand: A is stored k-by-m (k = 1, m = 2),
    // so the overflow-prone stride now multiplies the m extent instead of
    // the k depth.
    {
        double a[2] = {1.0, 2.0};
        const std::int64_t lda = std::int64_t{1} << 61;
        double b[1] = {1.0};
        double c[2] = {9.0, 9.0};
        EXPECT_THROW(
            context.gemm(true, false, 2, 1, 1, 1.0, a, lda, b, 1, 0.0, c, 2),
            std::invalid_argument);
        EXPECT_EQ(c[0], 9.0);
        EXPECT_EQ(c[1], 9.0);
    }

    // The same wrap on ldb: B is nominally 2x2 (k = 2, n = 2) but ldb is
    // 2^61, so column 1 of B also wraps back onto column 0.
    {
        double a[2] = {2.0, 5.0};
        double b[2] = {1.0, 2.0};
        const std::int64_t ldb = std::int64_t{1} << 61;
        double c[2] = {9.0, 9.0};
        EXPECT_THROW(
            context.gemm(false, false, 1, 2, 2, 1.0, a, 1, b, ldb, 0.0, c, 1),
            std::invalid_argument);
        EXPECT_EQ(c[0], 9.0);
        EXPECT_EQ(c[1], 9.0);
    }

    // In-range boundary: lda = m and ldb = k are the tightest legal
    // strides, and the call must still succeed.
    {
        const Eigen::MatrixXd left = Eigen::MatrixXd::Ones(2, 3);
        const Eigen::MatrixXd right = Eigen::MatrixXd::Ones(3, 2);
        const Eigen::MatrixXd expected = product(context, left, right);
        Eigen::MatrixXd actual(2, 2);
        context.gemm(false, false, 2, 2, 3, 1.0, left.data(), left.rows(),
                     right.data(), right.rows(), 0.0, actual.data(),
                     actual.rows());
        EXPECT_TRUE(actual.isApprox(expected));
    }
}

TEST(SchemeIIProviders, LoadingAProviderLeavesGlobalSymbolsAlone)
{
    // A provider's symbols must stay out of the global scope, or MKL's
    // dgemm_ and LAPACK would answer later lookups from ScaLAPACK and LAPACKE.
    for (const auto& spec: engineSpecs()) {
        SCOPED_TRACE(spec);
        const s2::Context context(s2::parseOptions(spec));
        for (const char* symbol: {"MKL_Get_Version", "cblas_gemm_s8u8s32",
                                  "dnnl_gemm_s8s8s32", "dnnl_version"})
            EXPECT_EQ(dlsym(RTLD_DEFAULT, symbol), nullptr) << symbol;
    }
    if (const char* mkl = std::getenv("GPR_SCHEME2_MKL"); mkl && *mkl)
        EXPECT_THROW(s2::Context(s2::parseOptions(
                         "scheme2:int8:provider=mkl:library=libmkl_rt.so")),
                     std::invalid_argument);
}
