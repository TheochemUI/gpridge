// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "OzakiScheme.h"

#include <algorithm>
#include <cstdlib>
#include <limits>

#include "OzakiSchemeII.h"

namespace gpr::linalg {
namespace {

int ceilLog2(Eigen::Index length)
{
    if (length <= 1) return 0;
    int bits = 0;
    auto rest = static_cast<unsigned long long>(length);
    while (rest > 1) {
        rest >>= 1;
        ++bits;
    }
    if ((static_cast<unsigned long long>(length) &
         (static_cast<unsigned long long>(length) - 1ULL)) != 0) {
        ++bits;
    }
    return bits;
}

}  // namespace

int schemeISliceBits(Eigen::Index length)
{
    // 2*tau + ceil(log2(length)) <= 52 leaves the sum of `length` slice
    // products inside the binary64 significand.
    const int room = 52 - ceilLog2(length < 1 ? 1 : length);
    const int width = room / 2;
    return width < 1 ? 1 : width;
}

SchemeISlices splitSchemeI(const Eigen::Ref<const Eigen::VectorXd>& values)
{
    SchemeISlices out;
    out.bits = schemeISliceBits(values.size());
    const Eigen::Index length = values.size();
    double max_abs = 0.0;
    bool finite = true;
    for (Eigen::Index i = 0; i < length; ++i) {
        const double value = values(i);
        if (!std::isfinite(value)) finite = false;
        max_abs = std::max(max_abs, std::fabs(value));
    }
    if (!finite || length == 0) {
        out.bits = 0;
        return out;
    }
    if (max_abs == 0.0) {
        out.slices.push_back(Eigen::VectorXd::Zero(length));
        return out;
    }

    Eigen::VectorXd residual = values;
    while (true) {
        double residual_max = 0.0;
        for (Eigen::Index i = 0; i < length; ++i)
            residual_max = std::max(residual_max, std::fabs(residual(i)));
        if (residual_max == 0.0) break;
        int exponent = 0;
        std::frexp(residual_max, &exponent);
        const int shift = exponent - out.bits;
        Eigen::VectorXd slice(length);
        bool any = false;
        for (Eigen::Index i = 0; i < length; ++i) {
            const double value = residual(i);
            if (value == 0.0) {
                slice(i) = 0.0;
                continue;
            }
            int value_exponent = 0;
            std::frexp(std::fabs(value), &value_exponent);
            // A term below this slice's unit is left for a later slice.
            // Scaling it here would overflow the exponent range.
            if (value_exponent <= shift) {
                slice(i) = 0.0;
                continue;
            }
            const double scaled = std::ldexp(value, -shift);
            const double digits = std::trunc(scaled);
            const double piece = std::ldexp(digits, shift);
            slice(i) = piece;
            residual(i) = value - piece;
            if (piece != 0.0) any = true;
        }
        if (!any) break;
        out.slices.push_back(std::move(slice));
    }
    if (out.slices.empty()) out.slices.push_back(Eigen::VectorXd::Zero(length));
    return out;
}

double accumulateSchemeI(const SchemeISlices& left, const SchemeISlices& right)
{
    if (left.bits == 0 || right.bits == 0 || left.slices.empty() ||
        right.slices.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    struct NormalizedSlice {
        Eigen::VectorXd values;
        int exponent;
    };
    const auto normalize = [](const SchemeISlices& input) {
        std::vector<NormalizedSlice> result;
        result.reserve(input.slices.size());
        for (const auto& slice: input.slices) {
            int exponent = 0;
            if (slice.size() > 0)
                std::frexp(slice.cwiseAbs().maxCoeff(), &exponent);
            const int unit = exponent - input.bits;
            Eigen::VectorXd values(slice.size());
            for (Eigen::Index i = 0; i < slice.size(); ++i)
                values(i) = std::ldexp(slice(i), -unit);
            result.push_back({std::move(values), unit});
        }
        return result;
    };
    const auto left_normalized = normalize(left);
    const auto right_normalized = normalize(right);
    ExactProductAccumulator total;
    for (const auto& a: left_normalized) {
        for (const auto& b: right_normalized) {
            if (a.values.size() != b.values.size())
                return std::numeric_limits<double>::quiet_NaN();
            // Slice integers and their partial sums fit in 52 bits. Keeping
            // the scale separate prevents floating overflow and underflow.
            double dot = 0.0;
            for (Eigen::Index i = 0; i < a.values.size(); ++i)
                dot += a.values(i) * b.values(i);
            SchemeIIWide coefficient{};
            coefficient.negative = dot < 0;
            coefficient.limb[0] = static_cast<uint64_t>(std::fabs(dot));
            total.add(coefficient, a.exponent + b.exponent);
        }
    }
    return total.value();
}

#define SCHEME_I_HD
#include "SchemeIProduct.inl"
#undef SCHEME_I_HD

}  // namespace gpr::linalg
