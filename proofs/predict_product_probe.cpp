// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <algorithm>

#include "gpr/linalg/CertifiedProduct.h"
#include "gpr/linalg/CompensatedSum.h"

extern "C" int certified_product(const double* a, const double* b, int n,
                                 double* out)
{
    return gpr::linalg::tryCertifiedProduct(a, b, n, *out);
}
extern "C" double product(const double* a, const double* b, int n, int mode)
{
    return gpr::linalg::evaluateStoredProduct(
        a, b, n, static_cast<gpr::linalg::ProductMode>(mode));
}

extern "C" void prediction_batch(const double* const* left,
                                 const double* const* right, const int* lengths,
                                 int count, int mode, double* values)
{
    std::vector<gpr::linalg::PredictProduct> products;
    products.reserve(count);
    std::vector<const gpr::linalg::PredictProduct*> views;
    for (int i = 0; i < count; ++i) {
        products.emplace_back(static_cast<gpr::linalg::ProductMode>(mode));
        for (int j = 0; j < lengths[i]; ++j)
            products.back().addProduct(left[i][j], right[i][j]);
        views.push_back(&products.back());
    }
    std::vector<double> results;
    gpr::linalg::PredictProduct::evaluateTogether(views, results);
    std::copy(results.begin(), results.end(), values);
}
