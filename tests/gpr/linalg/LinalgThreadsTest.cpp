// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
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
    const int shapes[][3] = {{500, 500, 500}, {1500, 26, 300}, {300, 20, 300},
                             {130, 130, 130}, {2000, 40, 2000}};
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
        out.values.push_back(digest(
            spd.triangularView<Eigen::Lower>().solve(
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
    }
    gpr::linalg::configureTileThreads(1);
    return failures;
}

}  // namespace

int main()
{
    std::srand(7);
    const Results reference = evaluate(1);
    int failures = checkTileParallel();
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
