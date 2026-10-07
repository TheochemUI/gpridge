// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "gpr/linalg/CompensatedSum.h"
#include "gpr/linalg/OzakiScheme.h"
#include "gpr/linalg/OzakiSchemeII.h"

namespace gpr::linalg {
namespace {

double kernelFloatProduct(const double* left, const double* right, int length)
{
    using Launch = int (*)(const double*, const double*, int, double*);
    static const Launch launch = []() -> Launch {
        const char* path = std::getenv("GPR_KERNEL_FLOAT_LIB");
        if (path == nullptr || path[0] == '\0')
            path = "libscheme_ii_product.so";
        void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) {
            std::fprintf(stderr, "GPR_PREDICT_SUM=kernel_float: %s\n",
                         dlerror());
            std::abort();
        }
        const auto entry = reinterpret_cast<Launch>(
            dlsym(library, "scheme_ii_product_launch_v2"));
        if (entry == nullptr) {
            std::fprintf(stderr, "GPR_PREDICT_SUM=kernel_float: %s\n",
                         dlerror());
            std::abort();
        }
        return entry;
    }();
    double total = 0.0;
    if (launch(left, right, length, &total) != 0) {
        std::fprintf(stderr,
                     "GPR_PREDICT_SUM=kernel_float: device product failed\n");
        std::abort();
    }
    return total;
}

}  // namespace

double evaluateStoredProduct(const double* left, const double* right,
                             int length, ProductMode mode)
{
    if (length <= 0) return 0.0;
    if (mode == ProductMode::SchemeI) {
        Eigen::Map<const Eigen::VectorXd> left_terms(left, length);
        Eigen::Map<const Eigen::VectorXd> right_terms(right, length);
        return schemeIProduct(left_terms, right_terms);
    }
    if (mode == ProductMode::SchemeII)
        return schemeIIProductRaw(left, right, length);
    if (mode == ProductMode::KernelFloat)
        return kernelFloatProduct(left, right, length);
    CompensatedSum sum;
    for (int i = 0; i < length; ++i)
        sum.addProduct(left[i], right[i]);
    return sum.value();
}

}  // namespace gpr::linalg
