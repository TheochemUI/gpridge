// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace gpr::linalg {

enum class ProductMode { Compensated, SchemeI, SchemeII, KernelFloat };

// GPR_PREDICT_SUM selects the product used by every addProduct. Unset keeps
// the Neumaier sum. scheme1, scheme2, and kernel_float are the production trials.
inline ProductMode productMode()
{
    const char* value = std::getenv("GPR_PREDICT_SUM");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "compensated") == 0) {
        return ProductMode::Compensated;
    }
    if (std::strcmp(value, "scheme1") == 0) return ProductMode::SchemeI;
    if (std::strcmp(value, "scheme2") == 0) return ProductMode::SchemeII;
    if (std::strcmp(value, "kernel_float") == 0) return ProductMode::KernelFloat;
    return ProductMode::Compensated;
}

// User-facing choice for --predict-sum. Null, empty, and compensated clear the
// variable so the product stays the Neumaier sum. Unknown names are refused.
inline bool selectPredictProduct(const char* value)
{
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "compensated") == 0) {
        unsetenv("GPR_PREDICT_SUM");
        return true;
    }
    if (std::strcmp(value, "scheme1") == 0 || std::strcmp(value, "scheme2") == 0 ||
        std::strcmp(value, "kernel_float") == 0) {
        setenv("GPR_PREDICT_SUM", value, 1);
        return true;
    }
    return false;
}

inline constexpr const char* kPredictSumOption =
    "--predict-sum <compensated|scheme1|scheme2|kernel_float>";
inline constexpr const char* kPredictSumHelp =
    "Predict product. compensated is the Neumaier sum and the default. "
    "scheme1 is Ozaki Scheme I, scheme2 is Ozaki Scheme II, and kernel_float "
    "is the Scheme II product formed with kernel_float vectors.";

double evaluateStoredProduct(const double* left, const double* right, int length, ProductMode mode);

/// Neumaier summation with explicit product residuals. The two components
/// remain separate across distributed reductions until the final rounding.
struct CompensatedSum {
    double sum = 0.0;
    double corr = 0.0;

    struct StoredTerms {
        std::vector<double> left;
        std::vector<double> right;
    };
    std::unique_ptr<StoredTerms> terms;

    CompensatedSum() = default;
    CompensatedSum(const CompensatedSum& other) : sum(other.sum), corr(other.corr)
    {
        if (other.terms) terms = std::make_unique<StoredTerms>(*other.terms);
    }
    CompensatedSum& operator=(const CompensatedSum& other)
    {
        if (this != &other) {
            sum = other.sum;
            corr = other.corr;
            terms = other.terms ? std::make_unique<StoredTerms>(*other.terms) : nullptr;
        }
        return *this;
    }
    CompensatedSum(CompensatedSum&&) noexcept = default;
    CompensatedSum& operator=(CompensatedSum&&) noexcept = default;

    void add(double value)
    {
        const double next = sum + value;
        corr += std::fabs(sum) >= std::fabs(value) ? (sum - next) + value
                                                   : (value - next) + sum;
        sum = next;
    }

    /// TwoProductFMA (Ogita, Rump, Oishi, 2005, Algorithm 3.5).
    /// The residual is exact when no intermediate operation overflows or
    /// underflows. An alternate GPR_PREDICT_SUM stores the factors instead.
    void addProduct(double left, double right)
    {
        if (productMode() != ProductMode::Compensated) {
            if (!terms) terms = std::make_unique<StoredTerms>();
            terms->left.push_back(left);
            terms->right.push_back(right);
            return;
        }
        const double product = left * right;
        add(product);
        add(std::fma(left, right, -product));
    }

    double value() const
    {
        if (terms && !terms->left.empty()) {
            return sum + corr +
                   evaluateStoredProduct(terms->left.data(), terms->right.data(),
                                         static_cast<int>(terms->left.size()), productMode());
        }
        return sum + corr;
    }
};

}  // namespace gpr::linalg
