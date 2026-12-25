// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// gpr/linalg/ScalarGebpKernel.h must return the bits of Eigen's scalar
// matrix-product kernel. This source builds twice: test_scalar_gebp_kernel
// with the header forced in, and scalar_gebp_reference without it. The test
// runs the reference and compares a hash of every result, over products of
// each transpose and storage order, triangular solves on either side,
// blocked Cholesky factors, triangular and selfadjoint products, rank
// updates and strided views. Depths past two level-1 blocks reach the kernel
// in several calls per entry, whatever the cache size.

#include <Eigen/Dense>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using M = Eigen::MatrixXd;
using RowMajor = Eigen::Matrix<double, -1, -1, Eigen::RowMajor>;

std::uint64_t fnv1a(const double* data, Eigen::Index size)
{
    std::uint64_t hash = 1469598103934665603ull;
    const auto* bytes = reinterpret_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < static_cast<std::size_t>(size) * sizeof(double);
         ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

std::vector<std::string> lines;

template <class Matrix>
void record(const char* what, Eigen::Index a, Eigen::Index b, Eigen::Index c,
            const Matrix& result)
{
    char line[128];
    std::snprintf(
        line, sizeof(line), "%s %td %td %td %016llx", what, a, b, c,
        static_cast<unsigned long long>(fnv1a(result.data(), result.size())));
    lines.emplace_back(line);
}

std::mt19937_64 rng(12345);

// Normal entries with exact zeros, negative zeros and subnormal products.
M random(Eigen::Index rows, Eigen::Index cols)
{
    std::normal_distribution<double> normal;
    M m(rows, cols);
    for (Eigen::Index j = 0; j < cols; ++j)
        for (Eigen::Index i = 0; i < rows; ++i) {
            double v = normal(rng);
            if ((i * 7 + j * 3) % 97 == 0) v = 0.0;
            if ((i * 5 + j * 11) % 101 == 0) v = -0.0;
            if ((i + j) % 89 == 0) v *= 1e-300;
            m(i, j) = v;
        }
    return m;
}

M spd(Eigen::Index n)
{
    const M a = random(n, n);
    M s = a * a.transpose();
    s.diagonal().array() += static_cast<double>(n);
    return s;
}

void products()
{
    const Eigen::Index dims[] = {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 127};
    for (const Eigen::Index m: dims)
        for (const Eigen::Index n: dims)
            for (const Eigen::Index k: {1, 3, 8, 9, 17, 39, 129}) {
                const M A = random(m, k), B = random(k, n);
                M C(m, n);
                C.noalias() = A * B;
                record("gemm_nn", m, n, k, C);
                const M At = A.transpose();
                C.noalias() = At.transpose() * B;
                record("gemm_tn", m, n, k, C);
                const M Bt = B.transpose();
                C.noalias() = A * Bt.transpose();
                record("gemm_nt", m, n, k, C);
                RowMajor R(m, n);
                R.noalias() = A * B;
                record("gemm_rowmajor", m, n, k, R);
                M D = random(m, n);
                D.noalias() -= 2.5 * A * B;
                record("gemm_update", m, n, k, D);
            }
    for (const Eigen::Index k: {1300, 2600}) {
        const M A = random(70, k);
        for (const Eigen::Index n: {3, 6}) {
            const M B = random(k, n);
            M C(70, n);
            C.noalias() = A * B;
            record("deep_nn", 70, n, k, C);
            M Ct(n, 70);
            Ct.noalias() = B.transpose() * A.transpose();
            record("deep_tt", n, 70, k, Ct);
        }
        M G(70, 70);
        G.noalias() = A * A.transpose();
        record("deep_gram", 70, 70, k, G);
    }
}

void factors()
{
    for (const Eigen::Index s: {200, 517, 900, 1300}) {
        const M S = spd(s);
        const Eigen::LLT<M> llt(S);
        const M L = llt.matrixL();
        record("llt", s, s, s, L);
        const M X = L.triangularView<Eigen::Lower>().solve(M::Identity(s, s));
        record("trsm_identity", s, s, s, X);
        M G(s, s);
        G.noalias() = X.transpose() * X;
        record("inverse_gram", s, s, s, G);
        const M B = random(s, 37);
        record("trsm_upper", s, 37, s,
               M(L.transpose().triangularView<Eigen::Upper>().solve(B)));
        record("trsm_unit", s, 37, s,
               M(L.triangularView<Eigen::UnitLower>().solve(B)));
        M Z = random(41, s);
        L.triangularView<Eigen::Lower>().solveInPlace<Eigen::OnTheRight>(Z);
        record("trsm_right", 41, s, s, Z);
        M T(s, 37);
        T.noalias() = L.triangularView<Eigen::Lower>() * B;
        record("trmm", s, 37, s, T);
        M Y(s, 37);
        Y.noalias() = S.selfadjointView<Eigen::Lower>() * B;
        record("symm", s, 37, s, Y);
        M R = M::Zero(s, s);
        R.selfadjointView<Eigen::Lower>().rankUpdate(random(s, 53), -0.75);
        record("syrk", s, s, 53, R);
        M padded = random(s + 9, s + 5);
        Eigen::Ref<M> view = padded.block(3, 2, s, s);
        view.triangularView<Eigen::Lower>() = L;
        M W = random(s, 19);
        view.triangularView<Eigen::Lower>().solveInPlace(W);
        record("trsm_strided", s, 19, s, W);
        view = S;
        const Eigen::LLT<Eigen::Ref<M>> inplace(view);
        record("llt_strided", s, s, s, M(view));
    }
}

}  // namespace

int main(int argc, char** argv)
{
#ifdef GPR_SCALAR_GEBP_KERNEL
    const char* kernel = "gpr";
#else
    const char* kernel = "eigen";
#endif
    lines.emplace_back(std::string("kernel ") + kernel);
    products();
    factors();
#ifndef GPR_SCALAR_GEBP_KERNEL
    (void)argc;
    (void)argv;
    for (const auto& line: lines)
        std::printf("%s\n", line.c_str());
    return 0;
#else
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s REFERENCE\n", argv[0]);
        return 2;
    }
    FILE* reference = popen(argv[1], "r");
    if (reference == nullptr) {
        std::perror("popen");
        return 2;
    }
    std::vector<std::string> expected;
    char buffer[256];
    while (std::fgets(buffer, sizeof(buffer), reference) != nullptr) {
        std::string line(buffer);
        if (!line.empty() && line.back() == '\n') line.pop_back();
        expected.push_back(line);
    }
    if (pclose(reference) != 0) {
        std::fprintf(stderr, "the reference build failed\n");
        return 1;
    }
    if (expected.empty() || expected.front() != "kernel eigen") {
        std::fprintf(stderr,
                     "the reference build does not run Eigen's kernel\n");
        return 1;
    }
    expected.front() = lines.front();
    int mismatches = 0;
    if (expected.size() != lines.size()) {
        std::fprintf(stderr, "%zu results against %zu from the reference\n",
                     lines.size(), expected.size());
        return 1;
    }
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (lines[i] == expected[i]) continue;
        if (++mismatches <= 10)
            std::fprintf(stderr, "differs: %s, Eigen %s\n", lines[i].c_str(),
                         expected[i].c_str());
    }
    std::printf("%zu results, %d differ from Eigen's scalar kernel\n",
                lines.size(), mismatches);
    return mismatches == 0 ? 0 : 1;
#endif
}
