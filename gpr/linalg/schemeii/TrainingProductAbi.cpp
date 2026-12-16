// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

// The v1 training-product C ABI (TrainingProductApi.h) over the CPU Scheme II
// engines, for programs that load a product library by path. GPR_SCHEME2
// selects the engine with the specification of schemeii::parseOptions
// (default "scheme2:fp64"); GPR_SCHEME2_THREADS sets the worker count when
// the specification has none.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../TrainingProductApi.h"
#include "SchemeII.h"
#include "SchemeIISpan.h"

namespace {
void diagnostic(char* error, size_t capacity, const char* text)
{
    if (error && capacity) std::snprintf(error, capacity, "%s", text);
}
}  // namespace

extern "C" __attribute__((visibility("default"))) void*
gpr_training_product_create_v1(char* error, size_t capacity)
{
    try {
        const char* spec = std::getenv("GPR_SCHEME2");
        auto options = gpr::linalg::schemeii::parseOptions(
            spec && *spec ? spec : "scheme2:fp64");
        if (options.threads == 0) {
            const char* threads = std::getenv("GPR_SCHEME2_THREADS");
            options.threads = threads && *threads ? std::atoi(threads) : 1;
            if (options.threads < 1) options.threads = 1;
        }
        auto context = std::make_unique<gpr::linalg::schemeii::Context>(
            std::move(options));
        std::fprintf(stderr, "[training-product] scheme2 %s\n",
                     context->describe(256).c_str());
        return context.release();
    } catch (const std::exception& exception) {
        diagnostic(error, capacity, exception.what());
        return nullptr;
    }
}

extern "C" __attribute__((visibility("default"))) void
gpr_training_product_destroy_v1(void* workspace)
{
    delete static_cast<gpr::linalg::schemeii::Context*>(workspace);
}

extern "C" __attribute__((visibility("default"))) int
gpr_training_product_gemm_v1(void* workspace, int transpose_a, int transpose_b,
                             int64_t m, int64_t n, int64_t k, double alpha,
                             const double* a, int64_t lda, const double* b,
                             int64_t ldb, double beta, double* c, int64_t ldc,
                             char* error, size_t capacity)
{
    try {
        if (!workspace || (transpose_a != 0 && transpose_a != 1) ||
            (transpose_b != 0 && transpose_b != 1))
            throw std::invalid_argument("invalid Scheme II training product");
        if (m < 0 || n < 0 || !c || ldc < m ||
            !gpr::linalg::schemeii::columnMajorSpanFits(m, n, ldc))
            throw std::invalid_argument("invalid Scheme II training output");
        // An empty span stores nothing. The copies below still evaluate
        // c + j * ldc, and a zero row count with several columns can
        // overflow that pointer when the span check accepts the leading
        // dimension. gemm returns before any store. Calling it here keeps
        // its argument checks, then neither copy runs.
        if (m == 0 || n == 0) {
            static_cast<const gpr::linalg::schemeii::Context*>(workspace)->gemm(
                transpose_a, transpose_b, m, n, k, alpha, a, lda, b, ldb, beta,
                c, std::max<int64_t>(1, m));
            return 0;
        }
        // A failed call leaves C untouched: compute into a copy. The span
        // check above is what makes this product, and the copies below,
        // defined. Those copies address C as c + j * ldc.
        std::vector<double> result(static_cast<std::size_t>(m) *
                                   static_cast<std::size_t>(n));
        if (beta != 0.0)
            for (int64_t j = 0; j < n; ++j)
                std::copy_n(c + j * ldc, m, result.data() + j * m);
        static_cast<const gpr::linalg::schemeii::Context*>(workspace)->gemm(
            transpose_a, transpose_b, m, n, k, alpha, a, lda, b, ldb, beta,
            result.data(), std::max<int64_t>(1, m));
        for (int64_t j = 0; j < n; ++j)
            std::copy_n(result.data() + j * m, m, c + j * ldc);
        return 0;
    } catch (const std::exception& exception) {
        diagnostic(error, capacity, exception.what());
        return 1;
    }
}
