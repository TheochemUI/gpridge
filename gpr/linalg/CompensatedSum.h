// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "ExactSum.h"

namespace gpr::linalg {

enum class ProductMode { Compensated, SchemeI, SchemeII, KernelFloat };

// GPR_PREDICT_SUM selects prediction contractions. Training and distributed
// compensated accumulators keep their sum/correction representation.
inline ProductMode productMode()
{
    const char* value = std::getenv("GPR_PREDICT_SUM");
    if (value == nullptr || value[0] == '\0' ||
        std::strcmp(value, "compensated") == 0) {
        return ProductMode::Compensated;
    }
    if (std::strcmp(value, "scheme1") == 0) return ProductMode::SchemeI;
    if (std::strcmp(value, "scheme2") == 0) return ProductMode::SchemeII;
    if (std::strcmp(value, "kernel_float") == 0)
        return ProductMode::KernelFloat;
    return ProductMode::Compensated;
}

// True when the kernel_float device library (GPR_KERNEL_FLOAT_LIB, else
// libscheme_ii_product.so) loads on this host.
bool kernelFloatProductAvailable();

// User-facing choice for --predict-sum. Null, empty, and compensated clear the
// variable so the product stays the TwoProductFMA sum. Unknown names are
// refused, and so is kernel_float on a host without its device library.
inline bool selectPredictProduct(const char* value)
{
    if (value == nullptr || value[0] == '\0' ||
        std::strcmp(value, "compensated") == 0) {
        return unsetenv("GPR_PREDICT_SUM") == 0;
    }
    if (std::strcmp(value, "kernel_float") == 0 &&
        !kernelFloatProductAvailable())
        return false;
    if (std::strcmp(value, "scheme1") == 0 ||
        std::strcmp(value, "scheme2") == 0 ||
        std::strcmp(value, "kernel_float") == 0) {
        return setenv("GPR_PREDICT_SUM", value, 1) == 0;
    }
    return false;
}

inline constexpr const char* kPredictSumOption =
    "--predict-sum <compensated|scheme1|scheme2|kernel_float>";
inline constexpr const char* kPredictSumHelp =
    "Predict product. compensated sums each TwoProductFMA expansion and "
    "rounds once, and is the default. scheme1 is Ozaki Scheme I, scheme2 is "
    "Ozaki Scheme II, and kernel_float is the Scheme II product formed with "
    "kernel_float vectors.";

double evaluateStoredProduct(const double* left, const double* right,
                             int length, ProductMode mode);

// Column-major matrix-vector product. Every mode, including compensated,
// evaluates each column with evaluateStoredProduct.
void contractPredictionMatrix(const double* column_major, int rows, int cols,
                              const double* coefficients, double* output,
                              ProductMode mode);

struct StoredProduct {
    const double* left;
    const double* right;
    int length;
};

void evaluateStoredProducts(const StoredProduct* products, int count,
                            ProductMode mode, double* values);

/// @brief Zero-instruction register barrier preventing FMA contraction across
/// an intermediate binary64 rounding in inline EFT kernels.
inline double roundBarrier(double x) noexcept
{
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__)) && \
    defined(__SSE2__)
    __asm__ volatile("" : "+x"(x));
    return x;
#elif defined(__GNUC__) && defined(__aarch64__)
    __asm__ volatile("" : "+w"(x));
    return x;
#elif defined(__GNUC__)
    volatile double v = x;
    return v;
#else
    return x;
#endif
}

/// Neumaier summation with explicit product residuals. The two components
/// remain separate across distributed reductions until the final rounding.
struct CompensatedSum {
    double sum = 0.0;
    double corr = 0.0;

    void add(double value)
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const double next = roundBarrier(sum + value);
        corr += std::fabs(sum) >= std::fabs(value)
                    ? (roundBarrier(sum - next) + value)
                    : (roundBarrier(value - next) + sum);
        sum = next;
    }

    /// TwoProductFMA (Ogita, Rump, Oishi, 2005, Algorithm 3.5).
    /// The residual is exact when no intermediate operation overflows or
    /// underflows.
    void addProduct(double left, double right)
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const double product = roundBarrier(left * right);
        add(product);
        add(std::fma(left, right, -product));
    }

    double value() const
    {
        return sum + corr;
    }
};

// Compensated mode sums the TwoProductFMA expansion (rounded product and
// FMA residual, the same split as CompensatedSum::addProduct) in ExactSum
// and rounds once. A Neumaier sum of that expansion keeps -2^-104 and drops
// a residual that sits far below the running correction; it also moves the
// alternating-pi dots off the certified cell. Other modes retain the
// operands until value(). The mode is fixed for the accumulator's lifetime;
// no environment lookup occurs inside the sum.
class PredictProduct {
    struct StoredTerms {
        std::vector<double> left;
        std::vector<double> right;
    };
    ProductMode mode_;
    ExactSum exact_;
    std::unique_ptr<StoredTerms> terms_;

public:
    // Independent products share a device launch without sharing an
    // accumulator.
    static void evaluateTogether(
        const std::vector<const PredictProduct*>& products,
        std::vector<double>& values);

    explicit PredictProduct(ProductMode mode = productMode()) : mode_(mode) { }
    PredictProduct(const PredictProduct& other)
        : mode_(other.mode_),
          exact_(other.exact_),
          terms_(other.terms_ ? std::make_unique<StoredTerms>(*other.terms_)
                              : nullptr)
    {
    }
    PredictProduct& operator=(const PredictProduct& other)
    {
        if (this != &other) {
            mode_ = other.mode_;
            exact_ = other.exact_;
            terms_ = other.terms_ ? std::make_unique<StoredTerms>(*other.terms_)
                                  : nullptr;
        }
        return *this;
    }
    PredictProduct(PredictProduct&&) noexcept = default;
    PredictProduct& operator=(PredictProduct&&) noexcept = default;

    void addProduct(double left, double right)
    {
        if (mode_ == ProductMode::Compensated) {
            exact_.addProduct(left, right);
        } else {
            if (!terms_) terms_ = std::make_unique<StoredTerms>();
            terms_->left.push_back(left);
            terms_->right.push_back(right);
        }
    }

    void clear()
    {
        exact_ = {};
        if (terms_) {
            terms_->left.clear();
            terms_->right.clear();
        }
    }

    double value() const
    {
        if (!terms_ || terms_->left.empty()) return exact_.value();
        return evaluateStoredProduct(terms_->left.data(), terms_->right.data(),
                                     static_cast<int>(terms_->left.size()),
                                     mode_);
    }
};

}  // namespace gpr::linalg
