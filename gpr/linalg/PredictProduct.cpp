// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#include "gpr/linalg/CompensatedSum.h"

#include "gpr/linalg/OzakiScheme.h"
#include "gpr/linalg/OzakiSchemeII.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace gpr::linalg {
namespace {

constexpr int kChunk = 128;

double schemeTwoChunked(const double* left, const double* right, int length)
{
    double total = 0.0;
    for (int offset = 0; offset < length; offset += kChunk) {
        const int count = std::min(kChunk, length - offset);
        total += schemeIIProductRaw(left + offset, right + offset, count);
    }
    return total;
}

double kernelFloatChunked(const double* left, const double* right, int length)
{
    using Launch = int (*)(const double*, const double*, int, double*);
    static Launch launch = nullptr;
    static bool opened = false;
    if (!opened) {
        opened = true;
        const char* path = std::getenv("GPR_KERNEL_FLOAT_LIB");
        if (path == nullptr || path[0] == '\0') path = "libscheme_ii_product.so";
        void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) {
            std::fprintf(stderr, "GPR_PREDICT_SUM=kernel_float: %s\n", dlerror());
            std::abort();
        }
        launch = reinterpret_cast<Launch>(dlsym(library, "scheme_ii_product_launch"));
        if (launch == nullptr) {
            std::fprintf(stderr, "GPR_PREDICT_SUM=kernel_float: %s\n", dlerror());
            std::abort();
        }
    }
    double total = 0.0;
    for (int offset = 0; offset < length; offset += kChunk) {
        const int count = std::min(kChunk, length - offset);
        double part = 0.0;
        if (launch(left + offset, right + offset, count, &part) != 0) {
            std::fprintf(stderr, "GPR_PREDICT_SUM=kernel_float: device product failed\n");
            std::abort();
        }
        total += part;
    }
    return total;
}

}  // namespace

double evaluateStoredProduct(const double* left, const double* right, int length, ProductMode mode)
{
    if (length <= 0) return 0.0;
    if (mode == ProductMode::SchemeI) {
        Eigen::Map<const Eigen::VectorXd> left_terms(left, length);
        Eigen::Map<const Eigen::VectorXd> right_terms(right, length);
        return schemeIProduct(left_terms, right_terms);
    }
    if (mode == ProductMode::SchemeII) return schemeTwoChunked(left, right, length);
    if (mode == ProductMode::KernelFloat) return kernelFloatChunked(left, right, length);
    CompensatedSum sum;
    for (int i = 0; i < length; ++i) sum.addProduct(left[i], right[i]);
    return sum.value();
}

}  // namespace gpr::linalg
