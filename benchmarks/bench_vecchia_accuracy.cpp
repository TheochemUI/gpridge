// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// Would derivative-aware Vecchia help on this kernel?
//
// Wiring it into hyperparameter fitting needs the gradient of the Vecchia
// likelihood, which is real work, so measure the payoff first: how many
// neighbours does the local conditioning need before the log-determinant and
// the quadratic form track the global solve, and how big are the local systems
// at that point?
//
// The number that decides it is the ratio of the largest local solve to the
// global one. Local conditioning is worth having when a few neighbours already
// reproduce the global quantities; if m has to approach n the method has only
// rebuilt the global solve out of smaller pieces.

#include <cmath>
#include <cstdio>
#include <random>

#include "gpr/ml/gp/DerivativeVecchia.h"

namespace {

Eigen::MatrixXd sampleDescriptor(Eigen::Index n, Eigen::Index d, unsigned seed)
{
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> tight(0.5, 0.05);
    std::uniform_real_distribution<double> spread(0.0, 1.0);
    Eigen::MatrixXd x(n, d);
    for (Eigen::Index i = 0; i < n; ++i) {
        const bool clustered = (i % 3) != 0;
        for (Eigen::Index j = 0; j < d; ++j)
            x(i, j) = clustered ? tight(rng) : spread(rng);
    }
    return x;
}

void report(Eigen::Index n, Eigen::Index d, double l, double noise)
{
    const Eigen::MatrixXd x = sampleDescriptor(n, d, 4242);
    const Eigen::Index rows = n * (1 + d);
    Eigen::VectorXd y(rows);
    std::mt19937_64 rng(7);
    std::normal_distribution<double> g(0.0, 1.0);
    for (Eigen::Index i = 0; i < rows; ++i)
        y(i) = g(rng);

    const gpr::vecchia::VecchiaResult exact =
        gpr::vecchia::evaluateExact(x, y, l, noise);
    if (!exact.valid) {
        std::printf("n=%-4lld d=%-2lld l=%-5.2f  exact solve failed\n",
                    (long long)n, (long long)d, l);
        return;
    }
    std::printf("n=%-4lld d=%-2lld l=%-5.2f noise=%-7.0e global rows=%lld\n",
                (long long)n, (long long)d, l, noise,
                (long long)exact.largest_local_solve);
    std::printf("   %4s %12s %12s %10s %8s\n", "m", "logdet err", "quad err",
                "local rows", "vs global");
    for (Eigen::Index m: {1, 2, 4, 8, 16, 32}) {
        if (m >= n) break;
        const gpr::vecchia::VecchiaResult v =
            gpr::vecchia::evaluate(x, y, l, noise, static_cast<int>(m));
        if (!v.valid) {
            std::printf("   %4lld  local factorization failed\n", (long long)m);
            continue;
        }
        const double ld_err =
            std::fabs(v.log_determinant - exact.log_determinant) /
            std::max(1e-30, std::fabs(exact.log_determinant));
        const double q_err =
            std::fabs(v.quadratic_form - exact.quadratic_form) /
            std::max(1e-30, std::fabs(exact.quadratic_form));
        const double ratio = static_cast<double>(v.largest_local_solve) /
                             static_cast<double>(exact.largest_local_solve);
        std::printf("   %4lld %12.2e %12.2e %10lld %7.0f%%\n", (long long)m,
                    ld_err, q_err, (long long)v.largest_local_solve,
                    100.0 * ratio);
    }
    std::printf("\n");
}

}  // namespace

int main()
{
    std::printf("Derivative-aware Vecchia accuracy vs neighbour count\n");
    std::printf("(TERA, DOI 10.48550/arxiv.2606.02909)\n\n");
    for (Eigen::Index d: {2, 4}) {
        for (double l: {0.5, 0.25})
            report(64, d, l, 1e-6);
    }
    report(128, 3, 0.25, 1e-6);
    // A tighter nugget is where the global solve is worst conditioned, which is
    // the regime local conditioning is supposed to help with.
    report(64, 3, 0.25, 1e-10);
    return 0;
}
