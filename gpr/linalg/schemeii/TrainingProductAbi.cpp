// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

// The v1 training-product C ABI (TrainingProductApi.h) over the CPU Scheme II
// engines, for programs that load a product library by path. GPR_SCHEME2
// selects the engine with the specification of schemeii::parseOptions
// (default "scheme2:fp64"); GPR_SCHEME2_THREADS sets the worker count when
// the specification has none.

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <rgsafemath_exact.hpp>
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

extern "C" __attribute__((visibility("default"))) int rgsafemath_gram_filter_v1(
    void* workspace, int64_t n, int64_t k, const double* x, int64_t ldx,
    int correction, double* out, int64_t ldout, uint64_t* undecided,
    char* error, size_t capacity)
{
    try {
        constexpr int64_t kMaxK = 131068;
        if (!workspace || !undecided || (correction != 0 && correction != 1))
            throw std::invalid_argument(
                "invalid rgsafemath_gram_filter_v1 arguments");
        if (n < 0 || k < 1 || k > kMaxK)
            throw std::invalid_argument(
                "invalid rgsafemath_gram_filter_v1 dimensions");
        if (std::fegetround() != FE_TONEAREST)
            throw std::runtime_error(
                "rgsafemath_gram_filter_v1 requires FE_TONEAREST");
        if (n == 0) {
            *undecided = 0;
            return 0;
        }
        if (!x || !out || ldx < n || ldout < n ||
            !gpr::linalg::schemeii::columnMajorSpanFits(n, k, ldx) ||
            !gpr::linalg::schemeii::columnMajorSpanFits(n, n, ldout))
            throw std::invalid_argument(
                "invalid rgsafemath_gram_filter_v1 storage layout");
        const auto x_span = static_cast<std::size_t>(k - 1) *
                                static_cast<std::size_t>(ldx) +
                            static_cast<std::size_t>(n);
        const auto out_span = static_cast<std::size_t>(n - 1) *
                                  static_cast<std::size_t>(ldout) +
                              static_cast<std::size_t>(n);
        std::less<const double*> less;
        if (less(x, out + out_span) && less(out, x + x_span))
            throw std::invalid_argument(
                "rgsafemath_gram_filter_v1 requires disjoint input and output");

        const auto un = static_cast<std::size_t>(n);
        const auto uk = static_cast<std::size_t>(k);
        std::vector<double> rows(un * uk);
        for (int64_t t = 0; t < k; ++t) {
            const double* col = x + t * ldx;
            for (int64_t i = 0; i < n; ++i) {
                const double v = col[i];
                if (!std::isfinite(v))
                    throw std::invalid_argument(
                        "rgsafemath_gram_filter_v1 requires finite inputs");
                rows[static_cast<std::size_t>(i) * uk +
                     static_cast<std::size_t>(t)] = v;
            }
        }

        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> result(un * un, qnan);
        uint64_t undecided_count = 0;
        for (std::size_t j = 0; j < un; ++j) {
            const double* row_j = rows.data() + j * uk;
            for (std::size_t i = j; i < un; ++i) {
                const double* row_i = rows.data() + i * uk;
                double certified = 0.0;
                if (rgsafemath::portable::try_certified_dot(row_i, row_j, uk,
                                                            certified)) {
                    result[j * un + i] = certified;
                    result[i * un + j] = certified;
                } else {
                    result[j * un + i] = qnan;
                    result[i * un + j] = qnan;
                    undecided_count += (i == j) ? 1u : 2u;
                }
            }
        }
        for (int64_t j = 0; j < n; ++j) {
            std::copy_n(result.data() + static_cast<std::size_t>(j) * un, un,
                        out + j * ldout);
        }
        *undecided = undecided_count;
        return 0;
    } catch (const std::exception& exception) {
        diagnostic(error, capacity, exception.what());
        return 1;
    }
}
