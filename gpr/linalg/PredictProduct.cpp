// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <rgsafemath_exact.hpp>
#include <stdexcept>
#include <string>

#include "gpr/linalg/CompensatedSum.h"
#include "gpr/linalg/LocalExecutor.h"
#include "gpr/linalg/OzakiScheme.h"
#include "gpr/linalg/OzakiSchemeII.h"

namespace gpr::linalg {
namespace {

constexpr const char* kernelContext = "GPR_PREDICT_SUM=kernel_float";
constexpr const char* emulatedContext = "GPR_EMULATED_PRODUCT_LIB";
using ProductLaunch = int (*)(const double*, const double*, int, double*);

void* openProductLibrary(const char* path, const char* context)
{
    void* const handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* reason = dlerror();
        throw std::runtime_error(std::string(context) + ": " +
                                 (reason ? reason : path));
    }
    return handle;
}

// Selection probes this optional library. Report a failed probe once.
void* kernelFloatLibrary()
{
    static void* const handle = []() -> void* {
        const char* path = std::getenv("GPR_KERNEL_FLOAT_LIB");
        if (path == nullptr || path[0] == '\0')
            path = "libscheme_ii_product.so";
        try {
            return openProductLibrary(path, kernelContext);
        } catch (const std::runtime_error& error) {
            std::fprintf(stderr, "%s\n", error.what());
            return nullptr;
        }
    }();
    return handle;
}

template <class Launch>
Launch productEntry(void* library, const char* context, const char* name)
{
    if (library == nullptr)
        throw std::runtime_error(std::string(context) +
                                 ": the device product library is not "
                                 "loadable on this host");
    const auto entry = reinterpret_cast<Launch>(dlsym(library, name));
    if (entry == nullptr) {
        const char* reason = dlerror();
        throw std::runtime_error(std::string(context) + ": " +
                                 (reason ? reason : name));
    }
    return entry;
}

double launchProduct(ProductLaunch launch, const char* context,
                     const char* symbol, const double* left,
                     const double* right, int length)
{
    double total = 0.0;
    const int status = launch(left, right, length, &total);
    if (status != 0)
        throw std::runtime_error(std::string(context) + ": " + symbol +
                                 " failed (" + std::to_string(status) + ")");
    return total;
}

// Nonfinite operands use binary64 exception propagation. An all-zero product
// keeps its native zero sign. Finite nonzero terms require exact accumulation
// even when individual binary64 products overflow or underflow.
bool nativeBinary64Fallback(const double* left, const double* right, int length,
                            double& native)
{
    if (length <= 0) {
        native = 0.0;
        return false;
    }
    bool nonfinite = false;
    bool all_zero = true;
    for (int i = 0; i < length; ++i) {
        nonfinite =
            nonfinite || !std::isfinite(left[i]) || !std::isfinite(right[i]);
        all_zero = all_zero && (left[i] == 0.0 || right[i] == 0.0);
    }
    if (!nonfinite && !all_zero) return false;
    native = left[0] * right[0];
    for (int i = 1; i < length; ++i)
        native += left[i] * right[i];
    return true;
}

double deviceSchemeProduct(ProductMode mode, const char* path,
                           const double* left, const double* right, int length)
{
    // Load only the selected scheme. A throwing initializer can be retried.
    static void* const library = openProductLibrary(path, emulatedContext);
    if (mode == ProductMode::SchemeI) {
        constexpr auto name = "scheme_i_product_launch_v1";
        static const auto launch =
            productEntry<ProductLaunch>(library, emulatedContext, name);
        return launchProduct(launch, emulatedContext, name, left, right,
                             length);
    }
    constexpr auto name = "scheme_ii_native_launch_v1";
    static const auto launch =
        productEntry<ProductLaunch>(library, emulatedContext, name);
    return launchProduct(launch, emulatedContext, name, left, right, length);
}

double kernelFloatProduct(const double* left, const double* right, int length)
{
    constexpr auto name = "scheme_ii_product_launch_v2";
    static const auto launch =
        productEntry<ProductLaunch>(kernelFloatLibrary(), kernelContext, name);
    return launchProduct(launch, kernelContext, name, left, right, length);
}

void kernelFloatProducts(const StoredProduct* products, int count,
                         double* values)
{
    using Launch = int (*)(const double* const*, const double* const*,
                           const int*, int, double*);
    static const Launch launch =
        productEntry<Launch>(kernelFloatLibrary(), kernelContext,
                             "scheme_ii_products_launch_v1");
    std::vector<const double*> left(count), right(count);
    std::vector<int> lengths(count);
    for (int i = 0; i < count; ++i) {
        left[i] = products[i].left;
        right[i] = products[i].right;
        lengths[i] = products[i].length;
    }
    const int status =
        launch(left.data(), right.data(), lengths.data(), count, values);
    if (status != 0)
        throw std::runtime_error(
            "GPR_PREDICT_SUM=kernel_float: device batch failed (" +
            std::to_string(status) + ")");
}

}  // namespace

bool kernelFloatProductAvailable()
{
    return kernelFloatLibrary() != nullptr;
}

void evaluateStoredProducts(const StoredProduct* products, int count,
                            ProductMode mode, double* values)
{
    if (count < 0 || (count > 0 && (products == nullptr || values == nullptr)))
        throw std::invalid_argument("invalid product batch");
    if (count == 0) return;
    for (int i = 0; i < count; ++i) {
        const auto& p = products[i];
        if (p.length < 0 || (p.length > 0 && (!p.left || !p.right)))
            throw std::invalid_argument("invalid operands in product batch");
    }
    if (mode == ProductMode::KernelFloat) {
        // An empty batch has nothing for the device; its products are zero
        // whether or not the library is present.
        bool any_terms = false;
        for (int i = 0; i < count; ++i)
            any_terms = any_terms || products[i].length > 0;
        if (!any_terms) {
            std::fill(values, values + count, 0.0);
            return;
        }
        bool exceptional = false;
        for (int i = 0; i < count; ++i) {
            if (products[i].length <= 0) continue;
            double native = 0.0;
            if (nativeBinary64Fallback(products[i].left, products[i].right,
                                       products[i].length, native))
                exceptional = true;
        }
        if (!exceptional)
            kernelFloatProducts(products, count, values);
        else {
            for (int i = 0; i < count; ++i)
                values[i] =
                    evaluateStoredProduct(products[i].left, products[i].right,
                                          products[i].length, mode);
        }
    } else {
        for (int i = 0; i < count; ++i)
            values[i] = evaluateStoredProduct(
                products[i].left, products[i].right, products[i].length, mode);
    }
}

void PredictProduct::evaluateTogether(
    const std::vector<const PredictProduct*>& products,
    std::vector<double>& values)
{
    if (products.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("too many prediction products");
    bool device_batch = true;
    for (const auto* product: products) {
        if (product == nullptr)
            throw std::invalid_argument("null prediction product");
        device_batch =
            device_batch && product->mode_ == ProductMode::KernelFloat;
    }
    values.resize(products.size());
    if (!device_batch) {
        for (size_t i = 0; i < products.size(); ++i)
            values[i] = products[i]->value();
        return;
    }
    std::vector<StoredProduct> operands;
    operands.reserve(products.size());
    for (const auto* product: products) {
        const auto* terms = product->terms_.get();
        if (!terms) {
            operands.push_back({nullptr, nullptr, 0});
            continue;
        }
        if (terms->left.size() >
            static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("prediction product is too long");
        operands.push_back({terms->left.data(), terms->right.data(),
                            static_cast<int>(terms->left.size())});
    }
    evaluateStoredProducts(operands.data(), static_cast<int>(operands.size()),
                           ProductMode::KernelFloat, values.data());
}

void contractPredictionMatrix(const double* column_major, int rows, int cols,
                              const double* coefficients, double* output,
                              ProductMode mode)
{
    if (cols < 0 || rows < 0 ||
        (cols > 0 && (column_major == nullptr || output == nullptr)) ||
        (rows > 0 && coefficients == nullptr))
        throw std::invalid_argument("invalid prediction contraction");

    // Each column owns its output and keeps the complete dot product on
    // one worker. A provider can use the calling thread's device context.
    const auto contract = [&](std::size_t col) {
        output[col] = evaluateStoredProduct(column_major + col * rows,
                                            coefficients, rows, mode);
    };
    const char* path = mode == ProductMode::Compensated
                           ? nullptr
                           : std::getenv(emulatedContext);
    if (mode == ProductMode::KernelFloat || (path && *path)) {
        for (int col = 0; col < cols; ++col)
            contract(col);
        return;
    }
    // Count scalar products, not columns alone. A tall block of seven
    // columns can occupy seven workers while a short wide block stays local.
    constexpr std::int64_t productsPerWorker = 2048;
    const auto work = static_cast<std::int64_t>(rows) * cols;
    const auto workers = std::min<std::int64_t>(
        {LocalExecutor().concurrency(), cols, work / productsPerWorker});
    LocalExecutor(static_cast<int>(std::max<std::int64_t>(workers, 1)))
        .forEach(static_cast<std::size_t>(cols), contract,
                 LocalExecutor::Grain::Coarse);
}

double evaluateStoredProduct(const double* left, const double* right,
                             int length, ProductMode mode)
{
    if (length <= 0) return 0.0;
    const bool emulated = mode == ProductMode::SchemeI ||
                          mode == ProductMode::SchemeII ||
                          mode == ProductMode::KernelFloat;
    if (emulated) {
        double native = 0.0;
        if (nativeBinary64Fallback(left, right, length, native)) return native;
    }
    if (mode == ProductMode::SchemeI || mode == ProductMode::SchemeII) {
        double certified;
        if (rgsafemath::portable::try_certified_dot(
                left, right, static_cast<std::size_t>(length), certified))
            return certified;
        const char* path = std::getenv(emulatedContext);
        if (path != nullptr && path[0] != '\0')
            return deviceSchemeProduct(mode, path, left, right, length);
        if (mode == ProductMode::SchemeI) {
            Eigen::Map<const Eigen::VectorXd> left_terms(left, length);
            Eigen::Map<const Eigen::VectorXd> right_terms(right, length);
            return schemeIProduct(left_terms, right_terms);
        }
        return schemeIIProductRaw(left, right, length);
    }
    if (mode == ProductMode::KernelFloat)
        return kernelFloatProduct(left, right, length);
    return rgsafemath::portable::repro_dot(left, right,
                                           static_cast<std::size_t>(length));
}

}  // namespace gpr::linalg
