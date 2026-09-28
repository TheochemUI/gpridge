// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// Does the D-SKIP product form stay low rank at this problem's scale?
//
// The survey records the D-SKI family as the wrong tool here on flat-spectrum
// grounds. That is a claim about rank growth, and rank growth is measurable:
// fold in one dimension at a time and report the rank needed to hold the
// product to a fixed trace tolerance. If it reaches n, the representation
// costs what the exact matrix costs and the family buys nothing.
//
// Reported for the descriptor dimensions and training sizes the GP-NEB driver
// actually reaches, not for a toy.

#include <cstdio>
#include <random>
#include <vector>

#include "gpr/ml/gp/DerivativeSKI.h"

namespace {

Eigen::MatrixXd sampleDescriptor(Eigen::Index n, Eigen::Index d, unsigned seed)
{
    // Inverse-distance style descriptors cluster rather than filling the cube;
    // a mixture of a tight cluster and a spread reproduces that better than a
    // uniform sample and is harsher on the low-rank claim.
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> tight(0.5, 0.05);
    std::uniform_real_distribution<double> spread(0.0, 1.0);
    Eigen::MatrixXd x(n, d);
    for (Eigen::Index i = 0; i < n; ++i) {
        const bool clustered = (i % 3) != 0;
        for (Eigen::Index j = 0; j < d; ++j) {
            x(i, j) = clustered ? tight(rng) : spread(rng);
        }
    }
    return x;
}

void report(Eigen::Index n, Eigen::Index d, double lengthscale, double tol)
{
    const Eigen::MatrixXd x = sampleDescriptor(n, d, 1234);
    const Eigen::VectorXd ls = Eigen::VectorXd::Constant(d, lengthscale);
    const gpr::ski::DSkipReport r = gpr::ski::dskipProduct(x, ls, tol, 0);
    std::printf(
        "n=%-4lld d=%-3lld l=%-5.2f tol=%-8.0e exact_rank=%-4lld err=%-9.2e "
        "ranks:",
        (long long)n, (long long)d, lengthscale, tol, (long long)r.exact_rank,
        r.relative_error);
    for (Eigen::Index k: r.rank_after_product)
        std::printf(" %lld", (long long)k);
    // Reporting rank >= n as the only saturation is too generous: 199 of 200
    // is not a cheaper representation, it is the exact matrix with a rounding
    // error. Print the ratio and let it be judged.
    const Eigen::Index final_rank =
        r.rank_after_product.empty() ? 0 : r.rank_after_product.back();
    const double fraction =
        (n > 0) ? static_cast<double>(final_rank) / static_cast<double>(n)
                : 0.0;
    const char* verdict = (fraction >= 1.0)   ? "SATURATED (= exact)"
                          : (fraction >= 0.9) ? "near-saturated"
                                              : "bounded";
    std::printf("  -> %s, final rank %.0f%% of n\n", verdict, 100.0 * fraction);
}

}  // namespace

int main()
{
    std::printf("D-SKIP product rank growth (arXiv 1810.12283)\n");
    std::printf(
        "rank after folding in each dimension, at a fixed trace tolerance\n\n");

    std::printf("-- lengthscale sweep at fixed size --\n");
    for (double l: {1.0, 0.5, 0.25, 0.1})
        report(64, 6, l, 1e-8);

    std::printf("\n-- dimension sweep at a descriptor-like lengthscale --\n");
    for (Eigen::Index d: {2, 4, 8, 12})
        report(64, d, 0.25, 1e-8);

    std::printf("\n-- training-size sweep --\n");
    for (Eigen::Index n: {32, 64, 128, 200})
        report(n, 6, 0.25, 1e-8);

    std::printf(
        "\n-- tolerance sweep (how much slack buys how much rank) --\n");
    for (double t: {1e-4, 1e-6, 1e-8, 1e-10})
        report(64, 6, 0.25, t);
    return 0;
}
