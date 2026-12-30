// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <Eigen/Core>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <rgsafemath_gram.hpp>
#include <stdexcept>
#include <string>

#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/TrainingProduct.h"

namespace {
Eigen::MatrixXd features(int n, int k)
{
    Eigen::MatrixXd x(n, k);
    std::uint64_t seed = 9041;
    for (auto& value: x.reshaped()) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        value = std::ldexp(static_cast<double>(seed >> 11) - 0x1p52, -52);
    }
    for (int t = 0; t < k; ++t) {
        x(0, t) = t % 2 ? -1.0 : 1.0;
        x(1, t) = 1.0;
        x(2, t) = 0.0;
    }
    return x;
}

Eigen::MatrixXd strided(const Eigen::MatrixXd& x)
{
    const auto n = x.rows();
    Eigen::MatrixXd y(n, n);
    for (int j = 0; j < n; ++j) {
        rgsafemath::exact_gram_column(n, x.cols(), x.data(), x.rowStride(),
                                     x.colStride(), y.data(), n, j, false);
    }
    return y;
}

void measure(int n, int k, int workers, int repeats)
{
    using Clock = std::chrono::steady_clock;
    using Nanoseconds = std::chrono::nanoseconds;
    const auto x = features(n, k);
    const auto reference = strided(x);
    gpr::linalg::configureTileThreads(workers);
    for (int rep = -1; rep < repeats; ++rep) {
        for (int order: {0, 1}) {
            const bool packed = order != (rep & 1);
            const auto start = Clock::now();
            const auto y = packed ? gpr::linalg::certifiedTrainingGram(x)
                                  : strided(x);
            const auto elapsed = Clock::now() - start;
            if (y.rows() != n || y.cols() != n ||
                std::memcmp(y.data(), reference.data(),
                            reference.size() * sizeof(double)) != 0) {
                throw std::runtime_error("certified Gram bits differ");
            }
            if (rep >= 0) {
                std::cout << n << ' ' << k << ' ' << workers << ' ' << rep
                          << ' ' << packed << ' '
                          << std::chrono::duration_cast<Nanoseconds>(elapsed)
                                 .count()
                          << '\n';
            }
        }
    }
    std::cout.flush();
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        if (argc != 3)
            throw std::invalid_argument(
                "usage: bench_certified_gram max_workers even_repeats");
        const int workers = std::stoi(argv[1]);
        const int repeats = std::stoi(argv[2]);
        if (workers < 1 || workers > 1024 || repeats < 2 || repeats > 100 ||
            repeats % 2)
            throw std::invalid_argument("invalid worker or repeat count");
        gpr::linalg::configureTrainingProductLibrary("");
        for (int n: {32, 96, 256, 512}) {
            for (int k: {16, 128, 512}) {
                for (int t = 1; t <= workers; t *= 2)
                    measure(n, k, t, repeats);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
