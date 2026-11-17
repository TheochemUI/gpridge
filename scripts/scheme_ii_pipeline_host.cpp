// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "gpr/linalg/schemeii/SchemeII.h"

#ifndef CUDA_COLUMN_THREADS
#define CUDA_COLUMN_THREADS 256
#endif
#ifndef CUDA_RECON_THREADS
#define CUDA_RECON_THREADS 128
#endif

namespace s2 = gpr::linalg::schemeii;

namespace {
void multiply(const s2::Context& context, const double* a, const double* b,
              double* c, int m, int k, int n)
{
    context.gemm(false, false, m, n, k, 1.0, a, m, b, k, 0.0, c, m);
}

bool finite(const double* values, std::size_t count)
{
    return std::all_of(values, values + count,
                       [](double x) { return std::isfinite(x); });
}

const s2::Context& deviceContext()
{
    static const s2::Context context([] {
        const char* directory = std::getenv("GPR_SCHEME2_CUDA_VARIANTS");
        if (!directory || !*directory) {
            throw std::runtime_error("GPR_SCHEME2_CUDA_VARIANTS is required");
        }
        const std::string library = std::string(directory) +
                                    "/libgpr_scheme2_cuda_c" +
                                    std::to_string(CUDA_COLUMN_THREADS) + "_r" +
                                    std::to_string(CUDA_RECON_THREADS) + ".so";
        auto options = s2::parseOptions(
            std::string(
                "scheme2:int8:provider=cuda:device_min=0:threads=1:library=") +
            library);
        return options;
    }());
    return context;
}
}  // namespace

extern "C" int gpr_scheme2_reference(const double* a, const double* b,
                                     double* c, int m, int k, int n) noexcept
{
    try {
        const s2::Context context(s2::parseOptions("scheme2:fp64:threads=1"));
        multiply(context, a, b, c, m, k, n);
        return finite(c, std::size_t(m) * n) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Scheme II reference: %s\n", e.what());
        return 1;
    } catch (...) {
        return 1;
    }
}

// The C backend interprets the returned float as its objective. Host operand
// preparation, transfers, device work and output transfer are inside the clock.
// Context initialization, warm-up and exact validation are outside the clock.
extern "C" float gpr_scheme2_pipeline(const double* a, const double* b,
                                      const double* reference, double* c, int m,
                                      int k, int n) noexcept
{
    const std::size_t count = std::size_t(m) * n;
    try {
        const auto& context = deviceContext();
        for (int repeat = 0; repeat < 5; ++repeat) {
            multiply(context, a, b, c, m, k, n);
        }
        const auto start = std::chrono::steady_clock::now();
        multiply(context, a, b, c, m, k, n);
        const auto stop = std::chrono::steady_clock::now();
        if (!finite(c, count) || !finite(reference, count) ||
            std::memcmp(c, reference, count * sizeof(double)) != 0) {
            throw std::runtime_error("CPU and CUDA Scheme II bits differ");
        }
        return std::chrono::duration<float, std::milli>(stop - start).count();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Scheme II pipeline: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "Scheme II pipeline failed\n");
    }
    std::fill(c, c + count, std::numeric_limits<double>::quiet_NaN());
    return std::numeric_limits<float>::quiet_NaN();
}
