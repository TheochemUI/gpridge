// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The configured linear algebra thread count must not change the bits of a
// product, a Cholesky factor or a triangular solve: threaded BLAS blocks the
// depth of a large product differently from a single thread, which changes
// the summation order.

#include <Eigen/Dense>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "gpr/linalg/CholeskyPanels.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/TileParallel.h"

namespace {

std::uint64_t digest(const Eigen::MatrixXd& m)
{
    std::uint64_t h = 1469598103934665603ULL;
    for (Eigen::Index i = 0; i < m.size(); ++i) {
        std::uint64_t bits;
        std::memcpy(&bits, m.data() + i, sizeof(bits));
        h = (h ^ bits) * 1099511628211ULL;
    }
    return h;
}

struct Results {
    std::vector<std::uint64_t> values;
};

Results evaluate(int threads)
{
    gpr::linalg::configureLinalgThreads(threads);
    Results out;
    const int shapes[][3] = {{500, 500, 500},
                             {1500, 26, 300},
                             {300, 20, 300},
                             {130, 130, 130},
                             {2000, 40, 2000}};
    for (const auto& s: shapes) {
        Eigen::MatrixXd a = Eigen::MatrixXd::Random(s[0], s[2]);
        Eigen::MatrixXd b = Eigen::MatrixXd::Random(s[2], s[1]);
        out.values.push_back(digest(a * b));
        out.values.push_back(digest(a.transpose() * a));
        const int k = std::min(s[0], s[2]);
        Eigen::MatrixXd spd =
            a.topLeftCorner(k, k) * a.topLeftCorner(k, k).transpose() +
            Eigen::MatrixXd::Identity(k, k) * s[2];
        Eigen::LLT<Eigen::MatrixXd> llt(spd);
        out.values.push_back(digest(llt.matrixL()));
        out.values.push_back(digest(spd.triangularView<Eigen::Lower>().solve(
            Eigen::MatrixXd::Random(k, 300))));
    }
    return out;
}

// Every item of a parallel loop runs exactly once for any thread count, a
// loop nested in an item runs in order on that item's thread, and an
// exception thrown by an item reaches the caller.
int checkTileParallel()
{
    int failures = 0;
    for (int threads: {1, 2, 4}) {
        gpr::linalg::configureTileThreads(threads);
        for (long count: {0L, 1L, 2L, 7L, 1000L}) {
            std::vector<std::atomic<int>> hits(static_cast<std::size_t>(count));
            std::atomic<long> nested{0};
            gpr::linalg::parallelFor(count, [&](long i) {
                ++hits[static_cast<std::size_t>(i)];
                gpr::linalg::parallelFor(3, [&](long) { ++nested; });
            });
            for (const auto& h: hits)
                if (h.load() != 1) {
                    std::cerr << "FAIL: item run " << h.load() << " times at "
                              << threads << " threads\n";
                    ++failures;
                    break;
                }
            if (nested.load() != 3 * count) {
                std::cerr << "FAIL: nested loop count at " << threads
                          << " threads\n";
                ++failures;
            }
        }
        bool caught = false;
        try {
            gpr::linalg::parallelFor(50, [&](long i) {
                if (i == 17) throw std::runtime_error("item failed");
            });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        if (!caught) {
            std::cerr << "FAIL: exception lost at " << threads << " threads\n";
            ++failures;
        }
        // Items started in the background run once each while the caller
        // works; loops of the caller in between run in order on it, and an
        // exception reaches the caller at the join.
        for (long count: {0L, 1L, 5L, 2000L}) {
            std::vector<std::atomic<int>> hits(static_cast<std::size_t>(count));
            std::vector<long> order;
            {
                gpr::linalg::TileBackground background(count, [&](long i) {
                    ++hits[static_cast<std::size_t>(i)];
                });
                gpr::linalg::parallelFor(40,
                                         [&](long i) { order.push_back(i); });
                background.finish();
            }
            for (const auto& h: hits)
                if (h.load() != 1) {
                    std::cerr << "FAIL: background item run " << h.load()
                              << " times at " << threads << " threads\n";
                    ++failures;
                    break;
                }
            for (long i = 0; i < 40; ++i)
                if (order.size() != 40 ||
                    order[static_cast<std::size_t>(i)] != i) {
                    std::cerr << "FAIL: caller loop out of order during a "
                                 "background loop at "
                              << threads << " threads\n";
                    ++failures;
                    break;
                }
        }
        caught = false;
        try {
            gpr::linalg::TileBackground background(50, [&](long i) {
                if (i == 17) throw std::runtime_error("item failed");
            });
            background.finish();
        } catch (const std::runtime_error&) {
            caught = true;
        }
        if (!caught) {
            std::cerr << "FAIL: background exception lost at " << threads
                      << " threads\n";
            ++failures;
        }
        // The pool still runs ordinary loops after a background loop.
        std::atomic<long> after{0};
        gpr::linalg::parallelFor(100, [&](long) { ++after; });
        if (after.load() != 100) {
            std::cerr << "FAIL: loop after a background loop at " << threads
                      << " threads\n";
            ++failures;
        }
    }
    gpr::linalg::configureTileThreads(1);
    return failures;
}

// Solves against the replicated panels give the same bits at every tile
// thread count, and agree with the dense solve to rounding.
int checkPanelSolves()
{
    int failures = 0;
    std::srand(11);
    const int order = 2300;
    Eigen::MatrixXd a = Eigen::MatrixXd::Random(order, order);
    Eigen::MatrixXd spd =
        a * a.transpose() + Eigen::MatrixXd::Identity(order, order) * order;
    const Eigen::MatrixXd lower = Eigen::LLT<Eigen::MatrixXd>(spd).matrixL();
    const gpr::linalg::CholeskyPanels panels =
        gpr::linalg::CholeskyPanels::fromLower(lower);
    const Eigen::MatrixXd rhs = Eigen::MatrixXd::Random(order, 131);
    std::vector<std::uint64_t> digests;
    Eigen::MatrixXd first_solution;
    for (int threads: {1, 2, 3, 4}) {
        gpr::linalg::configureTileThreads(threads);
        Eigen::MatrixXd x = rhs;
        panels.solveInPlace(x);
        Eigen::MatrixXd y = rhs;
        panels.forwardSolveInPlace(y);
        digests.push_back(digest(x));
        digests.push_back(digest(y));
        if (threads == 1) first_solution = x;
    }
    for (std::size_t i = 2; i < digests.size(); ++i)
        if (digests[i] != digests[i % 2]) {
            std::cerr << "FAIL: panel solve differs between thread counts\n";
            ++failures;
            break;
        }
    const double error = (spd * first_solution - rhs).cwiseAbs().maxCoeff();
    if (!(error < 1e-8)) {
        std::cerr << "FAIL: panel solve residual " << error << "\n";
        ++failures;
    }
    gpr::linalg::configureTileThreads(1);
    return failures;
}

}  // namespace

int main()
{
    int failures = 0;
    if (!gpr::linalg::openBlasCoretypeNeedsPin(nullptr) ||
        !gpr::linalg::openBlasCoretypeNeedsPin("COOPERLAKE") ||
        gpr::linalg::openBlasCoretypeNeedsPin(
            gpr::linalg::kOpenBlasCoretype)) {
        std::cerr << "FAIL: OpenBLAS coretype pin\n";
        ++failures;
    }
    std::srand(7);
    const Results reference = evaluate(1);
    failures += checkTileParallel() + checkPanelSolves();
    for (int threads: {2, 4, 8}) {
        std::srand(7);
        const Results other = evaluate(threads);
        if (other.values != reference.values) {
            std::cerr << "FAIL: results at " << threads
                      << " threads differ from one thread\n";
            ++failures;
        }
    }
    std::cout << (failures == 0 ? "linalg thread invariance: ok\n"
                                : "linalg thread invariance: FAILED\n");
    return failures == 0 ? 0 : 1;
}
