// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

#include "gpr/linalg/CertifiedProduct.h"
#include "gpr/linalg/CompensatedSum.h"
#include "gpr/linalg/ExactSum.h"
#include "gpr/linalg/OzakiScheme.h"
#include "gpr/linalg/OzakiSchemeII.h"
#include "gpr/linalg/TeamFactor.h"

#if defined(USE_OPENMP)
#include <omp.h>
#endif

namespace gpr::linalg {
namespace {

// The kernel_float product lives in a device library that meson does not
// build (scheme_ii_product.cu). A host without it refuses the mode at
// selection and reports the loader's reason once; it never aborts.
void* kernelFloatLibrary()
{
    static void* const handle = []() -> void* {
        const char* path = std::getenv("GPR_KERNEL_FLOAT_LIB");
        if (path == nullptr || path[0] == '\0')
            path = "libscheme_ii_product.so";
        void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) {
            std::fprintf(stderr, "GPR_PREDICT_SUM=kernel_float: %s\n",
                         dlerror());
        }
        return library;
    }();
    return handle;
}

template <class Launch>
Launch kernelFloatEntry(const char* name)
{
    void* const library = kernelFloatLibrary();
    if (library == nullptr)
        throw std::runtime_error(
            "GPR_PREDICT_SUM=kernel_float: the device product library is "
            "not loadable on this host");
    const auto entry = reinterpret_cast<Launch>(dlsym(library, name));
    if (entry == nullptr) {
        const char* reason = dlerror();
        throw std::runtime_error(std::string("GPR_PREDICT_SUM=kernel_float: ") +
                                 (reason ? reason : name));
    }
    return entry;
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

void* emulatedProductLibrary()
{
    static void* const handle = []() -> void* {
        const char* path = std::getenv("GPR_EMULATED_PRODUCT_LIB");
        if (path == nullptr || path[0] == '\0') return nullptr;
        void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) {
            std::fprintf(stderr, "GPR_EMULATED_PRODUCT_LIB: %s\n", dlerror());
            std::abort();
        }
        return library;
    }();
    return handle;
}

template <class Launch>
Launch emulatedEntry(const char* name)
{
    const auto entry =
        reinterpret_cast<Launch>(dlsym(emulatedProductLibrary(), name));
    if (entry == nullptr) {
        std::fprintf(stderr, "GPR_EMULATED_PRODUCT_LIB: %s\n", dlerror());
        std::abort();
    }
    return entry;
}

double deviceSchemeProduct(const char* symbol, const double* left,
                           const double* right, int length)
{
    using Launch = int (*)(const double*, const double*, int, double*);
    const Launch launch = emulatedEntry<Launch>(symbol);
    double total = 0.0;
    if (launch(left, right, length, &total) != 0) {
        std::fprintf(stderr, "%s: device product failed\n", symbol);
        std::abort();
    }
    return total;
}

double kernelFloatProduct(const double* left, const double* right, int length)
{
    using Launch = int (*)(const double*, const double*, int, double*);
    static const Launch launch =
        kernelFloatEntry<Launch>("scheme_ii_product_launch_v2");
    double total = 0.0;
    if (launch(left, right, length, &total) != 0)
        throw std::runtime_error(
            "GPR_PREDICT_SUM=kernel_float: device product failed");
    return total;
}

void kernelFloatProducts(const StoredProduct* products, int count,
                         double* values)
{
    using Launch = int (*)(const double* const*, const double* const*,
                           const int*, int, double*);
    static const Launch launch =
        kernelFloatEntry<Launch>("scheme_ii_products_launch_v1");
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
        // One column is one energy or one force component of one test point.
        // Each column is an exact sum of products rounded once, so the column
        // a thread owns does not depend on the team. Kernel-float launches stay
        // on the calling thread.
#if defined(USE_OPENMP)
    const double flops =
        2.0 * static_cast<double>(rows) * static_cast<double>(cols);
    const bool parallel =
        mode != ProductMode::KernelFloat && teamParallelPays(flops);
    // GCC calls std::terminate when an exception leaves an OpenMP
    // structured block, and a false if clause is still that block.
    // Keep the first exception, skip columns that have not started,
    // and rethrow once the region has joined.
    std::exception_ptr failure;
    std::atomic<int> failed{0};
#pragma omp parallel for schedule(static) if (parallel)
#else
    // The loop below is shared with the OpenMP build, so the same
    // names have to exist when the guard is false.
    std::exception_ptr failure;
    std::atomic<int> failed{0};
#endif
    for (int col = 0; col < cols; ++col) {
        if (failed.load(std::memory_order_relaxed) != 0) continue;
        try {
            output[col] = evaluateStoredProduct(
                column_major + static_cast<std::ptrdiff_t>(col) * rows,
                coefficients, rows, mode);
        } catch (...) {
#if defined(USE_OPENMP)
#pragma omp critical(gpr_predict_contract_error)
#endif
            {
                if (!failure) {
                    failure = std::current_exception();
                    failed.store(1, std::memory_order_relaxed);
                }
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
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
        if (tryCertifiedProduct(left, right, length, certified))
            return certified;
    }
    const char* device_library = std::getenv("GPR_EMULATED_PRODUCT_LIB");
    const bool on_device =
        device_library != nullptr && device_library[0] != '\0';
    if (mode == ProductMode::SchemeI) {
        if (on_device)
            return deviceSchemeProduct("scheme_i_product_launch_v1", left,
                                       right, length);
        Eigen::Map<const Eigen::VectorXd> left_terms(left, length);
        Eigen::Map<const Eigen::VectorXd> right_terms(right, length);
        return schemeIProduct(left_terms, right_terms);
    }
    if (mode == ProductMode::SchemeII) {
        if (on_device)
            return deviceSchemeProduct("scheme_ii_native_launch_v1", left,
                                       right, length);
        return schemeIIProductRaw(left, right, length);
    }
    if (mode == ProductMode::KernelFloat)
        return kernelFloatProduct(left, right, length);
    // Eigen KK'*a and cutoff Sexpat energy. ExactSum stores the
    // TwoProductFMA split and value() rounds once. CompensatedSum::addProduct
    // sums that split with Neumaier, which returns 0 for the Ozaki window
    // residual 2^-300 and moves the alternating-pi dots off the cell.
    ExactSum sum;
    for (int i = 0; i < length; ++i)
        sum.addProduct(left[i], right[i]);
    return sum.value();
}

}  // namespace gpr::linalg
