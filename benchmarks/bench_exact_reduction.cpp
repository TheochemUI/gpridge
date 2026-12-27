// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/** @file bench_exact_reduction.cpp
 * @brief Cost of replicating independent exact sums over an MPI process group.
 */
#include <mpi.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "../gpr/linalg/MpiCollectives.h"

namespace {
using gpr::linalg::ExactAccumulator;
using gpr::linalg::MpiContext;

// Vary the exponent and sign independently of the rank assignment.
template <int Factors>
void contribute(ExactAccumulator<Factors>& sum, int i, int j)
{
    const double x = std::ldexp(i + 0.5, (j * 37) % 1050 - 520);
    const double y = std::ldexp(j - 41.0, (j * 19) % 940 - 475);
    if constexpr (Factors == 1) {
        sum.add(x);
        sum.add(-x);
        sum.add(y);
    } else if constexpr (Factors == 2) {
        sum.addProduct(x, y);
        sum.addProduct(-x, y);
    } else {
        sum.addTripleProduct(x, y, -0.667);
        sum.addTripleProduct(x, y, 0.667);
    }
    sum.add((j % 2 ? -1.0 : 1.0) / (j + 1.0) * (i + 1.0) / 11.0);
}

template <int Factors>
void measure(const MpiContext& group)
{
    using Sum = ExactAccumulator<Factors>;
    for (const int count: {1, 4, 8, 16, 64, 256, 4097}) {
        std::vector<Sum> local(count), serial(count), work(count);
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < 83; ++j) {
                if ((j + i) % group.nprocs == group.rank)
                    contribute(local[i], i, j);
                contribute(serial[i], i, j);
            }
            if (i % 11 == 7) {
                constexpr double inf = std::numeric_limits<double>::infinity();
                if (group.rank == 0) local[i].add(inf);
                serial[i].add(inf);
                if (i % 3 == 0) {
                    if (group.rank == group.nprocs - 1) local[i].add(-inf);
                    serial[i].add(-inf);
                }
            }
        }
        const auto reduce = [&]() {
            work = local;
            gpr::linalg::exact_sum_bcast(work.data(), count, group);
        };
        reduce();
        // Check all finite digits, even on entries with an exceptional result.
        for (int i = 0; i < count; ++i) {
            work[i].normalize();
            serial[i].normalize();
            const double a = work[i].value(), b = serial[i].value();
            const bool same = (std::isnan(a) && std::isnan(b)) ||
                              std::bit_cast<std::uint64_t>(a) ==
                                  std::bit_cast<std::uint64_t>(b);
            if (!same || !std::equal(work[i].limbs(),
                                     work[i].limbs() + Sum::kLimbs,
                                     serial[i].limbs())) {
                std::fprintf(stderr, "reduction mismatch at rank %d, factor %d, "
                                     "count %d, index %d\n",
                             group.rank, Factors, count, i);
                MPI_Abort(group.comm, 1);
            }
        }

        const int iterations = std::max(2, 1400 / (1 + count / 3));
        for (int sample = -2; sample < 16; ++sample) {
            MPI_Barrier(group.comm);
            const double start = MPI_Wtime();
            for (int i = 0; i < iterations; ++i)
                reduce();
            const double local_us = (MPI_Wtime() - start) * 1.e6 / iterations;
            double slowest_us = 0.0;
            MPI_Reduce(&local_us, &slowest_us, 1, MPI_DOUBLE, MPI_MAX, 0,
                       group.comm);
            if (group.rank == 0 && sample >= 0)
                std::printf("%d,%d,%d,%d,%d,%.9g\n", group.nprocs, Factors,
                            count, sample, iterations, slowest_us);
        }
    }
}
}  // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    const auto group = MpiContext::world();
    if (group.rank == 0)
        std::puts("ranks,factors,count,sample,iterations,max_rank_us");
    measure<1>(group);
    measure<2>(group);
    measure<3>(group);
    MPI_Finalize();
}
