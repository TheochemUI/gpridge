// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "gpr/linalg/CusolverEigh.h"
#include "gpr/linalg/TrainingProduct.h"

int main(int argc, char** argv)
{
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: bench_training_product order repeats library");
        const int order = std::stoi(argv[1]), repeats = std::stoi(argv[2]);
        if (order < 128 || order > 8192 || repeats < 1 || repeats > 100)
            throw std::invalid_argument(
                "invalid benchmark dimensions or repeats");
        const Eigen::MatrixXd a = Eigen::MatrixXd::NullaryExpr(
            order, order,
            [](int i, int j) { return std::sin(i * 0.19 + j * 0.27); });
        const Eigen::MatrixXd b = Eigen::MatrixXd::NullaryExpr(
            order, order,
            [](int i, int j) { return std::cos(i * 0.33 - j * 0.21); });
        Eigen::MatrixXd c(order, order);
        auto& native_gpu = gpr::linalg::CusolverEighLib::instance();
        if (!native_gpu.available())
            throw std::runtime_error("GPU is required");
        std::cout
            << "mode,order,repeat,wall_seconds,max_sample_absolute_error\n";
        for (const std::string mode: {"host", "binary64_gpu", "scheme2_gpu"}) {
            gpr::linalg::configureTrainingProductLibrary(
                mode == "scheme2_gpu" ? argv[3] : "");
            for (int iteration = -1; iteration < repeats; ++iteration) {
                const auto start = std::chrono::steady_clock::now();
                if (mode == "host")
                    c.noalias() = a * b;
                else if (mode == "binary64_gpu") {
                    if (!native_gpu.gemmNN(a, b, c))
                        throw std::runtime_error(
                            "binary64 GPU product did not execute");
                } else if (!gpr::linalg::tryTrainingProduct(a, b, c)) {
                    throw std::runtime_error(
                        "Scheme II product did not execute");
                }
                const double seconds =
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - start)
                        .count();
                if (!c.allFinite())
                    throw std::runtime_error("nonfinite product");
                double maximum = 0;
                for (int i: {0, order / 2, order - 1}) {
                    for (int j: {0, order / 2, order - 1}) {
                        __float128 reference = 0, magnitude = 0;
                        for (int k = 0; k < order; ++k) {
                            const __float128 term =
                                static_cast<__float128>(a(i, k)) * b(k, j);
                            reference += term;
                            magnitude += term < 0 ? -term : term;
                        }
                        const __float128 error =
                            static_cast<__float128>(c(i, j)) - reference;
                        const double absolute =
                            static_cast<double>(error < 0 ? -error : error);
                        maximum = std::max(maximum, absolute);
                        if (absolute >
                            16 * std::numeric_limits<double>::epsilon() *
                                static_cast<double>(magnitude))
                            throw std::runtime_error(
                                "matrix product exceeds binary64 error bound");
                    }
                }
                if (iteration >= 0)
                    std::cout << mode << ',' << order << ',' << iteration << ','
                              << std::setprecision(17) << seconds << ','
                              << maximum << '\n';
            }
        }
        gpr::linalg::configureTrainingProductLibrary("");
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}
