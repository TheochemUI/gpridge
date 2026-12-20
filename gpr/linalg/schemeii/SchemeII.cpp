// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

// The residue and reconstruction loops round, floor and select on every
// entry. GCC vectorizes those only when it may assume that floating-point
// operations do not trap; the computed values are the same IEEE results.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-trapping-math")
#endif

#include "SchemeII.h"

#include <dlfcn.h>

#include <Eigen/Core>

#include "SchemeIISpan.h"
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <tuple>

#include "../TileParallel.h"
#include "CudaEngine.h"

namespace gpr::linalg::schemeii {
namespace {

#if defined(__x86_64__) && defined(__GNUC__)
bool signedResidueSimdAvailable()
{
    static const bool supported =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    // Scalar execution preserves the order of unmasked floating-point traps.
    return supported && (_mm_getcsr() & _MM_MASK_MASK) == _MM_MASK_MASK;
}

// Rounding follows MXCSR, and neither reduction suppresses inexact exceptions.
// Both fused reductions precede the two ordered centering operations.
#define GPR_SIGNED_RESIDUE_PACKET(Result, Values)                            \
    do {                                                                     \
        Result = _mm256_loadu_pd(Values);                                    \
        __m256d nearest = _mm256_round_pd(_mm256_mul_pd(Result, reciprocal), \
                                          _MM_FROUND_CUR_DIRECTION);         \
        Result = _mm256_fmadd_pd(_mm256_xor_pd(nearest, negative_zero),      \
                                 modulus, Result);                           \
        nearest = _mm256_round_pd(_mm256_mul_pd(Result, reciprocal),         \
                                  _MM_FROUND_CUR_DIRECTION);                 \
        Result = _mm256_fmadd_pd(_mm256_xor_pd(nearest, negative_zero),      \
                                 modulus, Result);                           \
        Result = _mm256_blendv_pd(Result, _mm256_sub_pd(Result, modulus),    \
                                  _mm256_cmp_pd(Result, upper, _CMP_GT_OQ)); \
        Result = _mm256_blendv_pd(Result, _mm256_add_pd(Result, modulus),    \
                                  _mm256_cmp_pd(Result, lower, _CMP_LT_OQ)); \
    } while (false)

__attribute__((target("avx2,fma"))) std::int64_t signedFp64ResiduesAvx2(
    const double* values, double* output, std::int64_t length, double p,
    double inverse, double low, double high)
{
    const __m256d modulus = _mm256_set1_pd(p);
    const __m256d reciprocal = _mm256_set1_pd(inverse);
    const __m256d lower = _mm256_set1_pd(low);
    const __m256d upper = _mm256_set1_pd(high);
    const __m256d negative_zero = _mm256_set1_pd(-0.0);
    std::int64_t q = 0;
    for (; length - q >= 4; q += 4) {
        __m256d residue;
        GPR_SIGNED_RESIDUE_PACKET(residue, values + q);
        _mm256_storeu_pd(output + q, residue);
    }
    return q;
}

__attribute__((target("avx2,fma"))) std::int64_t signedInt8ResiduesAvx2(
    const double* values, std::int8_t* output, std::int64_t length, double p,
    double inverse, double low, double high)
{
    const __m256d modulus = _mm256_set1_pd(p);
    const __m256d reciprocal = _mm256_set1_pd(inverse);
    const __m256d lower = _mm256_set1_pd(low);
    const __m256d upper = _mm256_set1_pd(high);
    const __m256d negative_zero = _mm256_set1_pd(-0.0);
    // packs_epi16 saturates. +128 and -128 are the same residue modulo
    // 256, and a non-finite value must not become a finite int8.
    const bool wrap128 = p == 256.0;
    const __m256d pos128 = _mm256_set1_pd(128.0);
    const __m256d neg128d = _mm256_set1_pd(-128.0);
    const __m128i lowest = _mm_set1_epi32(-128);
    const __m128i highest = _mm_set1_epi32(127);
    std::int64_t q = 0;
    for (; length - q >= 8; q += 8) {
        __m256d first, second;
        GPR_SIGNED_RESIDUE_PACKET(first, values + q);
        GPR_SIGNED_RESIDUE_PACKET(second, values + q + 4);
        if ((_mm256_movemask_pd(_mm256_cmp_pd(first, first, _CMP_UNORD_Q)) |
             _mm256_movemask_pd(_mm256_cmp_pd(second, second, _CMP_UNORD_Q))) !=
            0)
            throw std::invalid_argument(
                "Scheme II INT8 residue input is not finite");
        if (wrap128) {
            first = _mm256_blendv_pd(first, neg128d,
                                     _mm256_cmp_pd(first, pos128, _CMP_EQ_OQ));
            second = _mm256_blendv_pd(
                second, neg128d, _mm256_cmp_pd(second, pos128, _CMP_EQ_OQ));
        }
        const __m128i first_ints = _mm256_cvttpd_epi32(first);
        const __m128i second_ints = _mm256_cvttpd_epi32(second);
        const int outside = _mm_movemask_ps(_mm_castsi128_ps(
            _mm_or_si128(_mm_or_si128(_mm_cmpgt_epi32(lowest, first_ints),
                                      _mm_cmpgt_epi32(first_ints, highest)),
                         _mm_or_si128(_mm_cmpgt_epi32(lowest, second_ints),
                                      _mm_cmpgt_epi32(second_ints, highest)))));
        if (outside != 0)
            throw std::invalid_argument(
                "Scheme II INT8 residue is outside int8");
        const __m128i words = _mm_packs_epi32(first_ints, second_ints);
        const __m128i bytes = _mm_packs_epi16(words, _mm_setzero_si128());
        _mm_storeu_si64(output + q, bytes);
    }
    return q;
}
#undef GPR_SIGNED_RESIDUE_PACKET
#endif

#if defined(__x86_64__) && defined(__GNUC__) && !defined(EIGEN_USE_BLAS) && \
    !defined(EIGEN_USE_MKL_ALL)
using Fp64ResidueKernel = void (*)(std::int64_t, const double*, std::int64_t,
                                   const double*, std::int64_t, double*,
                                   std::int64_t);

// Registers hold independent output rows; each dot product advances through
// the inner dimension in order. Only complete row vectors enter these kernels.
#define GPR_FP64_RESIDUE_KERNEL(Name, Isa, Vector, Width, Load, Broadcast,   \
                                Fma, Store)                                  \
    template <int Columns, int Rows>                                         \
    __attribute__((target(Isa))) void Name(                                  \
        std::int64_t depth, const double* left, std::int64_t left_stride,    \
        const double* right, std::int64_t right_stride, double* output,      \
        std::int64_t output_stride)                                          \
    {                                                                        \
        static_assert((Columns == 1 || Columns == 4) &&                      \
                      (Rows == 1 || Rows == 2));                             \
        Vector sum00{};                                                      \
        [[maybe_unused]] Vector sum01{}, sum10{}, sum11{}, sum20{}, sum21{}, \
            sum30{}, sum31{};                                                \
        for (std::int64_t l = 0; l < depth; ++l) {                           \
            const Vector a0 = Load(left + l * left_stride);                  \
            [[maybe_unused]] Vector a1;                                      \
            if constexpr (Rows == 2)                                         \
                a1 = Load(left + Width + l * left_stride);                   \
            const Vector b0 = Broadcast(right[l]);                           \
            sum00 = Fma(a0, b0, sum00);                                      \
            if constexpr (Rows == 2) sum01 = Fma(a1, b0, sum01);             \
            if constexpr (Columns == 4) {                                    \
                const Vector b1 = Broadcast(right[l + right_stride]);        \
                const Vector b2 = Broadcast(right[l + 2 * right_stride]);    \
                const Vector b3 = Broadcast(right[l + 3 * right_stride]);    \
                sum10 = Fma(a0, b1, sum10);                                  \
                if constexpr (Rows == 2) sum11 = Fma(a1, b1, sum11);         \
                sum20 = Fma(a0, b2, sum20);                                  \
                if constexpr (Rows == 2) sum21 = Fma(a1, b2, sum21);         \
                sum30 = Fma(a0, b3, sum30);                                  \
                if constexpr (Rows == 2) sum31 = Fma(a1, b3, sum31);         \
            }                                                                \
        }                                                                    \
        Store(output, sum00);                                                \
        if constexpr (Rows == 2) Store(output + Width, sum01);               \
        if constexpr (Columns == 4) {                                        \
            Store(output + output_stride, sum10);                            \
            if constexpr (Rows == 2)                                         \
                Store(output + Width + output_stride, sum11);                \
            Store(output + 2 * output_stride, sum20);                        \
            if constexpr (Rows == 2)                                         \
                Store(output + Width + 2 * output_stride, sum21);            \
            Store(output + 3 * output_stride, sum30);                        \
            if constexpr (Rows == 2)                                         \
                Store(output + Width + 3 * output_stride, sum31);            \
        }                                                                    \
    }

GPR_FP64_RESIDUE_KERNEL(fp64ResidueAvx2, "avx2,fma", __m256d, 4,
                        _mm256_loadu_pd, _mm256_set1_pd, _mm256_fmadd_pd,
                        _mm256_storeu_pd)
GPR_FP64_RESIDUE_KERNEL(fp64ResidueAvx512, "avx512f,fma", __m512d, 8,
                        _mm512_loadu_pd, _mm512_set1_pd, _mm512_fmadd_pd,
                        _mm512_storeu_pd)
#undef GPR_FP64_RESIDUE_KERNEL
#endif

// Prepared residues are integers with depth * max_abs(left) * max_abs(right)
// at most 2^53. Every partial sum is exact, including fused accumulation.
void fp64ResidueProduct(std::int64_t m, std::int64_t n, std::int64_t depth,
                        const double* left, std::int64_t left_stride,
                        const double* right, std::int64_t right_stride,
                        double* output)
{
#if defined(__x86_64__) && defined(__GNUC__) && !defined(EIGEN_USE_BLAS) && \
    !defined(EIGEN_USE_MKL_ALL)
    struct Kernels {
        std::int64_t width;
        Fp64ResidueKernel four_two, four_one, one_two, one_one;
    };
    static const Kernels avx2{4, fp64ResidueAvx2<4, 2>, fp64ResidueAvx2<4, 1>,
                              fp64ResidueAvx2<1, 2>, fp64ResidueAvx2<1, 1>};
    static const Kernels avx512{
        8, fp64ResidueAvx512<4, 2>, fp64ResidueAvx512<4, 1>,
        fp64ResidueAvx512<1, 2>, fp64ResidueAvx512<1, 1>};
    static const bool has_avx2 =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    static const bool has_avx512 =
        has_avx2 && __builtin_cpu_supports("avx512f");
    const Kernels* kernels = has_avx512 && m >= 16 ? &avx512
                             : has_avx2 && m >= 4  ? &avx2
                                                   : nullptr;
    if (kernels) {
        const auto columns = [&](std::int64_t j, int count) {
            const auto two = count == 4 ? kernels->four_two : kernels->one_two;
            const auto one = count == 4 ? kernels->four_one : kernels->one_one;
            std::int64_t i = 0;
            for (; m - i >= 2 * kernels->width; i += 2 * kernels->width)
                two(depth, left + i, left_stride, right + j * right_stride,
                    right_stride, output + i + j * m, m);
            if (m - i >= kernels->width) {
                one(depth, left + i, left_stride, right + j * right_stride,
                    right_stride, output + i + j * m, m);
                i += kernels->width;
            }
            if (kernels->width == 8 && m - i >= 4) {
                const auto tail = count == 4 ? avx2.four_one : avx2.one_one;
                tail(depth, left + i, left_stride, right + j * right_stride,
                     right_stride, output + i + j * m, m);
                i += 4;
            }
            // Scalar rows keep every load inside its operand's active extent.
            for (; i < m; ++i)
                for (int column = 0; column < count; ++column) {
                    double sum = 0.0;
                    for (std::int64_t l = 0; l < depth; ++l)
                        sum = std::fma(left[i + l * left_stride],
                                       right[l + (j + column) * right_stride],
                                       sum);
                    output[i + (j + column) * m] = sum;
                }
        };
        std::int64_t j = 0;
        for (; n - j >= 4; j += 4)
            columns(j, 4);
        for (; j < n; ++j)
            columns(j, 1);
        return;
    }
#endif
    using Map = Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
    const Map a(left, m, depth, Eigen::OuterStride<>(left_stride));
    const Map b(right, depth, n, Eigen::OuterStride<>(right_stride));
    Eigen::Map<Eigen::MatrixXd> out(output, m, n);
    out.noalias() = a * b;
}

// ---------------------------------------------------------------------------
// Unsigned integers of arbitrary width, only for the setup of the moduli
// tables (products, inverses, bounds). Little-endian 32-bit limbs.
struct BigUInt {
    std::vector<std::uint32_t> limb;

    static BigUInt from(std::uint64_t value)
    {
        BigUInt r;
        while (value) {
            r.limb.push_back(static_cast<std::uint32_t>(value));
            value >>= 32;
        }
        return r;
    }
    void trim()
    {
        while (!limb.empty() && limb.back() == 0)
            limb.pop_back();
    }
    BigUInt times(std::uint64_t factor) const  // factor < 2^32
    {
        BigUInt r;
        std::uint64_t carry = 0;
        for (const std::uint32_t l: limb) {
            const std::uint64_t v = std::uint64_t{l} * factor + carry;
            r.limb.push_back(static_cast<std::uint32_t>(v));
            carry = v >> 32;
        }
        while (carry) {
            r.limb.push_back(static_cast<std::uint32_t>(carry));
            carry >>= 32;
        }
        r.trim();
        return r;
    }
    // Quotient by a divisor below 2^32; remainder returned.
    std::uint64_t divide(std::uint64_t divisor, BigUInt& quotient) const
    {
        quotient.limb.assign(limb.size(), 0);
        std::uint64_t rem = 0;
        for (std::size_t i = limb.size(); i-- > 0;) {
            const std::uint64_t cur = (rem << 32) | limb[i];
            quotient.limb[i] = static_cast<std::uint32_t>(cur / divisor);
            rem = cur % divisor;
        }
        quotient.trim();
        return rem;
    }
    BigUInt shifted(int bits) const
    {
        BigUInt r;
        const int words = bits / 32, rest = bits % 32;
        r.limb.assign(words, 0);
        std::uint32_t carry = 0;
        for (const std::uint32_t l: limb) {
            r.limb.push_back(rest ? (l << rest) | carry : l);
            carry = rest ? l >> (32 - rest) : 0;
        }
        if (carry) r.limb.push_back(carry);
        r.trim();
        return r;
    }
    BigUInt plus(const BigUInt& other) const
    {
        BigUInt r;
        std::uint64_t carry = 0;
        for (std::size_t i = 0; i < std::max(limb.size(), other.limb.size());
             ++i) {
            const std::uint64_t v =
                carry + (i < limb.size() ? limb[i] : 0u) +
                (i < other.limb.size() ? other.limb[i] : 0u);
            r.limb.push_back(static_cast<std::uint32_t>(v));
            carry = v >> 32;
        }
        if (carry) r.limb.push_back(static_cast<std::uint32_t>(carry));
        r.trim();
        return r;
    }
    int compare(const BigUInt& other) const
    {
        if (limb.size() != other.limb.size())
            return limb.size() < other.limb.size() ? -1 : 1;
        for (std::size_t i = limb.size(); i-- > 0;)
            if (limb[i] != other.limb[i])
                return limb[i] < other.limb[i] ? -1 : 1;
        return 0;
    }
    std::uint64_t modulo(std::uint64_t divisor) const
    {
        BigUInt q;
        return divide(divisor, q);
    }
    // Bits [first, first + count) as an integer, count <= 52.
    std::uint64_t bits(int first, int count) const
    {
        std::uint64_t v = 0;
        for (int b = 0; b < count; ++b) {
            const int at = first + b;
            const std::size_t word = static_cast<std::size_t>(at / 32);
            if (word < limb.size() && ((limb[word] >> (at % 32)) & 1u))
                v |= std::uint64_t{1} << b;
        }
        return v;
    }
    int bitLength() const
    {
        if (limb.empty()) return 0;
        return static_cast<int>(32 * (limb.size() - 1)) +
               std::bit_width(limb.back());
    }
    double log2() const
    {
        if (limb.empty()) return -std::numeric_limits<double>::infinity();
        const int length = bitLength();
        const int start = std::max(0, length - 52);
        return std::log2(static_cast<double>(bits(start, length - start))) +
               start;
    }
};

std::uint64_t inverseModulo(std::uint64_t a, std::uint64_t p)
{
    // Extended Euclid on signed 64-bit; p < 2^32.
    std::int64_t t = 0, new_t = 1;
    std::int64_t r = static_cast<std::int64_t>(p),
                 new_r = static_cast<std::int64_t>(a % p);
    while (new_r != 0) {
        const std::int64_t q = r / new_r;
        std::tie(t, new_t) = std::make_pair(new_t, t - q * new_t);
        std::tie(r, new_r) = std::make_pair(new_r, r - q * new_r);
    }
    if (r != 1) throw std::logic_error("Scheme II moduli are not coprime");
    return static_cast<std::uint64_t>(t < 0 ? t + static_cast<std::int64_t>(p)
                                            : t);
}

bool isPrime(std::uint64_t value)
{
    if (value < 2) return false;
    for (std::uint64_t d = 2; d * d <= value; ++d)
        if (value % d == 0) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Moduli tables.

constexpr int kMaxModuli = 24;
constexpr std::int64_t kInt8Chunk = 65536;  // 128 * 255 * 2^16 < 2^31
constexpr std::int64_t kFp64MaxChunk = 4096;

// INT8: the largest pairwise coprime integers not above 256 (Section 3.1 of
// arXiv:2504.08009), chosen greedily from 256 down. Their residues in the
// symmetric range lie in [-128, 127].
const std::vector<std::uint32_t>& int8Moduli()
{
    static const std::vector<std::uint32_t> table = [] {
        std::vector<std::uint32_t> chosen;
        for (std::uint32_t c = 256; c >= 2 && chosen.size() < kMaxModuli; --c)
            if (std::all_of(chosen.begin(), chosen.end(), [&](std::uint32_t p) {
                    return std::gcd(p, c) == 1;
                }))
                chosen.push_back(c);
        return chosen;
    }();
    return table;
}

// FP64: primes p with chunk ((p - 1) / 2)^2 <= 2^53, largest first (the
// condition (20) of arXiv:2504.08009 written for symmetric residues). Every
// partial sum of one GEMM over at most `chunk` terms is then an integer of
// magnitude at most 2^53 and is exact in binary64.
std::vector<std::uint32_t> fp64Moduli(std::int64_t chunk)
{
    if (chunk < 1)
        throw std::invalid_argument("Scheme II FP64 chunk must be positive");
    const long double half = std::floor(
        std::sqrt(std::ldexp(1.0L, 53) / static_cast<long double>(chunk)));
    std::uint64_t p = static_cast<std::uint64_t>(2 * half + 1);
    while (static_cast<long double>(chunk) * std::pow((p - 1) / 2.0L, 2) >
           std::ldexp(1.0L, 53))
        --p;
    p = std::min<std::uint64_t>(p, (std::uint64_t{1} << 31) - 1);
    std::vector<std::uint32_t> chosen;
    for (; p > 2 && chosen.size() < kMaxModuli; --p)
        if (isPrime(p)) chosen.push_back(static_cast<std::uint32_t>(p));
    return chosen;
}

}  // namespace

std::int64_t engineChunk(Engine engine, std::int64_t k)
{
    return std::max<std::int64_t>(
        1, std::min(k, engine == Engine::Int8 ? kInt8Chunk : kFp64MaxChunk));
}

std::vector<std::uint32_t> engineModuli(Engine engine, std::int64_t chunk)
{
    return engine == Engine::Int8 ? int8Moduli() : fp64Moduli(chunk);
}

int scaleExponent(double max_abs, int bits) noexcept
{
    if (!(max_abs > 0.0) || !std::isfinite(max_abs)) return 0;
    // max_abs in [2^(E-1), 2^E); then max_abs 2^(bits-1-E) < 2^(bits-1).
    const int e = std::ilogb(max_abs) + 1;
    return bits - 1 - e;
}

bool isSpec(std::string_view spec) noexcept
{
    return spec.substr(0, 7) == "scheme2";
}

Options parseOptions(std::string_view spec)
{
    if (!isSpec(spec))
        throw std::invalid_argument("not a Scheme II specification");
    Options options;
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= spec.size()) {
        const std::size_t end = std::min(spec.find(':', start), spec.size());
        parts.emplace_back(spec.substr(start, end - start));
        start = end + 1;
    }
    if (parts.front() != "scheme2")
        throw std::invalid_argument(
            "Scheme II specification must start with scheme2");
    bool engine_seen = false;
    const auto integer = [](const std::string& text, const char* what,
                            long limit = std::numeric_limits<long>::max()) {
        std::size_t used = 0;
        const long value = std::stol(text, &used);
        if (used != text.size() || value < 0 || value > limit)
            throw std::invalid_argument(std::string("invalid Scheme II ") +
                                        what);
        return value;
    };
    for (std::size_t i = 1; i < parts.size(); ++i) {
        const std::string& part = parts[i];
        const std::size_t eq = part.find('=');
        if (eq == std::string::npos) {
            if (part == "fp64")
                options.engine = Engine::Fp64;
            else if (part == "int8")
                options.engine = Engine::Int8;
            else
                throw std::invalid_argument("unknown Scheme II engine " + part);
            engine_seen = true;
            continue;
        }
        const std::string key = part.substr(0, eq), value = part.substr(eq + 1);
        if (key == "bits")
            options.bits = static_cast<int>(
                integer(value, "bits", std::numeric_limits<int>::max()));
        else if (key == "moduli")
            options.moduli = static_cast<int>(
                integer(value, "moduli", std::numeric_limits<int>::max()));
        else if (key == "threads")
            options.threads = static_cast<int>(
                integer(value, "threads", std::numeric_limits<int>::max()));
        else if (key == "library")
            options.library = value;
        else if (key == "device")
            options.device = static_cast<int>(
                integer(value, "device", std::numeric_limits<int>::max()));
        else if (key == "device_min")
            options.device_min =
                static_cast<double>(integer(value, "device_min"));
        else if (key == "block_rows")
            options.block_rows = integer(value, "block_rows");
        else if (key == "block_cols")
            options.block_cols = integer(value, "block_cols");
        else if (key == "provider") {
            if (value == "auto")
                options.provider = Int8Provider::Auto;
            else if (value == "builtin")
                options.provider = Int8Provider::Builtin;
            else if (value == "mkl")
                options.provider = Int8Provider::Mkl;
            else if (value == "onednn")
                options.provider = Int8Provider::Onednn;
            else if (value == "cuda")
                options.provider = Int8Provider::Cuda;
            else
                throw std::invalid_argument("unknown INT8 provider " + value);
        } else
            throw std::invalid_argument("unknown Scheme II option " + key);
    }
    if (!engine_seen && parts.size() > 1 &&
        parts[1].find('=') != std::string::npos)
        options.engine = Engine::Fp64;
    if (options.bits != 0 && (options.bits < 2 || options.bits > kMaxBits))
        throw std::invalid_argument("Scheme II bits must lie in [2, 62]");
    if (options.moduli > kMaxModuli)
        throw std::invalid_argument("too many Scheme II moduli");
    if (options.block_rows < 1 || options.block_cols < 1)
        throw std::invalid_argument("invalid Scheme II block size");
    return options;
}

// ---------------------------------------------------------------------------
// INT8 GEMM providers. All compute the column-major INT32 product
// C (m x n) = R (m x k, signed) * S (k x n), where S holds signed residues,
// or unsigned residues in [0, p) when the provider wants them.

namespace {

struct Int8Gemm {
    virtual ~Int8Gemm() = default;
    [[nodiscard]] virtual bool unsignedColumns() const = 0;
    [[nodiscard]] virtual std::string name() const = 0;
    virtual void prepareThread() const { }
    virtual void gemm(std::int64_t m, std::int64_t n, std::int64_t k,
                      const std::int8_t* r, std::int64_t ldr, const void* s,
                      std::int64_t lds, std::int32_t* c,
                      std::int64_t ldc) const = 0;
};

#if defined(__x86_64__) && defined(__GNUC__)
// Signed products have magnitude at most 128 * 128. A chunk contains at
// most 65536 terms, so every partial sum fits in [-2^30, 2^30].
__attribute__((target("avx2"))) void builtinInt8Avx2(
    std::int64_t m, std::int64_t n, std::int64_t k, const std::int8_t* r,
    std::int64_t ldr, const std::int8_t* s, std::int64_t lds, std::int32_t* c,
    std::int64_t ldc)
{
    for (std::int64_t j = 0; j < n; ++j) {
        std::int32_t* out = c + j * ldc;
        std::fill_n(out, m, 0);
        for (std::int64_t l = 0; l < k; ++l) {
            const std::int32_t b = s[l + j * lds];
            if (b == 0) continue;
            const std::int8_t* a = r + l * ldr;
            const __m256i scale = _mm256_set1_epi32(b);
            std::int64_t i = 0;
            for (; m - i >= 8; i += 8) {
                const __m256i values =
                    _mm256_cvtepi8_epi32(_mm_loadu_si64(a + i));
                const __m256i sum = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i_u*>(out + i));
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i_u*>(out + i),
                    _mm256_add_epi32(sum, _mm256_mullo_epi32(values, scale)));
            }
            for (; i < m; ++i)
                out[i] += static_cast<std::int32_t>(a[i]) * b;
        }
    }
}

// The sixteen-row conversion and arithmetic require AVX512F; the
// eight-row tail uses AVX2. Each byte load covers only its active rows.
__attribute__((target("avx512f,avx2"))) void builtinInt8Avx512(
    std::int64_t m, std::int64_t n, std::int64_t k, const std::int8_t* r,
    std::int64_t ldr, const std::int8_t* s, std::int64_t lds, std::int32_t* c,
    std::int64_t ldc)
{
    for (std::int64_t j = 0; j < n; ++j) {
        std::int32_t* out = c + j * ldc;
        std::fill_n(out, m, 0);
        for (std::int64_t l = 0; l < k; ++l) {
            const std::int32_t b = s[l + j * lds];
            if (b == 0) continue;
            const std::int8_t* a = r + l * ldr;
            const __m512i scale = _mm512_set1_epi32(b);
            std::int64_t i = 0;
            for (; m - i >= 16; i += 16) {
                const __m512i values = _mm512_cvtepi8_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i_u*>(a + i)));
                const __m512i sum = _mm512_loadu_si512(out + i);
                _mm512_storeu_si512(
                    out + i,
                    _mm512_add_epi32(sum, _mm512_mullo_epi32(values, scale)));
            }
            if (m - i >= 8) {
                const __m256i values =
                    _mm256_cvtepi8_epi32(_mm_loadu_si64(a + i));
                const __m256i sum = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i_u*>(out + i));
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i_u*>(out + i),
                    _mm256_add_epi32(
                        sum, _mm256_mullo_epi32(values, _mm256_set1_epi32(b))));
                i += 8;
            }
            for (; i < m; ++i)
                out[i] += static_cast<std::int32_t>(a[i]) * b;
        }
    }
}
#endif

// Portable exact kernel: one column of C at a time, k ascending; the
// widening multiply-add vectorizes over the rows.
struct BuiltinInt8 final : Int8Gemm {
    bool unsignedColumns() const override
    {
        return false;
    }
    std::string name() const override
    {
        return "builtin";
    }
    void gemm(std::int64_t m, std::int64_t n, std::int64_t k,
              const std::int8_t* r, std::int64_t ldr, const void* s_raw,
              std::int64_t lds, std::int32_t* c,
              std::int64_t ldc) const override
    {
        const auto* s = static_cast<const std::int8_t*>(s_raw);
#if defined(__x86_64__) && defined(__GNUC__)
        static const bool has_avx2 = __builtin_cpu_supports("avx2");
        static const bool has_avx512 =
            has_avx2 && __builtin_cpu_supports("avx512f");
        if (has_avx512 && m >= 16) {
            builtinInt8Avx512(m, n, k, r, ldr, s, lds, c, ldc);
            return;
        }
        if (has_avx2 && m >= 8) {
            builtinInt8Avx2(m, n, k, r, ldr, s, lds, c, ldc);
            return;
        }
#endif
        for (std::int64_t j = 0; j < n; ++j) {
            std::int32_t* out = c + j * ldc;
            std::fill_n(out, m, 0);
            for (std::int64_t l = 0; l < k; ++l) {
                const std::int32_t b = s[l + j * lds];
                if (b == 0) continue;
                const std::int8_t* a = r + l * ldr;
                for (std::int64_t i = 0; i < m; ++i)
                    out[i] += static_cast<std::int32_t>(a[i]) * b;
            }
        }
    }
};

void* openFirst(const std::string& requested,
                std::initializer_list<const char*> defaults, std::string& used)
{
    if (!requested.empty()) {
        void* handle = dlopen(requested.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(dlerror());
        used = requested;
        return handle;
    }
    for (const char* name: defaults) {
        if (void* handle = dlopen(name, RTLD_NOW | RTLD_LOCAL)) {
            used = name;
            return handle;
        }
    }
    return nullptr;
}

// vpmaddubsw adds a pair of u8*s8 products in int16 and saturates.
// oneDNN s8s8s32 and MKL s8u8s32 use that sequence on AVX2 and on
// AVX-512 without VNNI. Full-range Scheme II residues overflow it.
// VPDPBUSD accumulates in int32, so either VNNI form is exact.
bool vendorInt8GemmSaturates()
{
#if defined(__x86_64__) && defined(__GNUC__)
    if (!__builtin_cpu_supports("avx2") && !__builtin_cpu_supports("avx512f"))
        return false;
    if (__builtin_cpu_supports("avx512vnni")) return false;
    unsigned int eax = 7, ebx = 0, ecx = 0, edx = 0;
    __asm__ volatile("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
    if (eax >= 1) {
        eax = 7;
        ecx = 1;
        __asm__ volatile("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
        // CPUID.(EAX=07H, ECX=1):EAX[4] is AVX-VNNI.
        if ((eax & 0x10u) != 0) return false;
    }
    return true;
#else
    return false;
#endif
}

// oneDNN dnnl_gemm_s8s8s32 (row-major). The column-major product
// C = R S is the row-major C^T = S^T R^T, so S is passed first.
struct OnednnInt8 final : Int8Gemm {
    using Fn = int (*)(char, char, char, std::int64_t, std::int64_t,
                       std::int64_t, float, const std::int8_t*, std::int64_t,
                       std::int8_t, const std::int8_t*, std::int64_t,
                       std::int8_t, float, std::int32_t*, std::int64_t,
                       const std::int32_t*);
    void* handle = nullptr;
    Fn fn = nullptr;
    void (*set_threads)(int) = nullptr;
    std::string path;

    explicit OnednnInt8(const std::string& library)
    {
        if (vendorInt8GemmSaturates())
            throw std::runtime_error(
                "oneDNN s8s8s32 saturates full-range INT8 products on this "
                "CPU");
        handle = openFirst(library, {"libdnnl.so.3", "libdnnl.so"}, path);
        if (!handle) throw std::runtime_error("oneDNN library not found");
        fn = reinterpret_cast<Fn>(dlsym(handle, "dnnl_gemm_s8s8s32"));
        if (!fn) throw std::runtime_error("oneDNN lacks dnnl_gemm_s8s8s32");
        // The OpenMP runtime oneDNN was built with: each worker of the
        // Scheme II pool runs a one-thread team.
        set_threads = reinterpret_cast<void (*)(int)>(
            dlsym(handle, "omp_set_num_threads"));
    }
    ~OnednnInt8() override
    { /* kept loaded: OpenMP teams may hold it */
    }
    bool unsignedColumns() const override
    {
        return false;
    }
    std::string name() const override
    {
        return "onednn " + path;
    }
    void prepareThread() const override
    {
        if (set_threads) set_threads(1);
    }
    void gemm(std::int64_t m, std::int64_t n, std::int64_t k,
              const std::int8_t* r, std::int64_t ldr, const void* s,
              std::int64_t lds, std::int32_t* c,
              std::int64_t ldc) const override
    {
        const std::int32_t zero = 0;
        const int status =
            fn('N', 'N', 'F', n, m, k, 1.0f, static_cast<const std::int8_t*>(s),
               lds, 0, r, ldr, 0, 0.0f, c, ldc, &zero);
        if (status != 0)
            throw std::runtime_error("dnnl_gemm_s8s8s32 returned " +
                                     std::to_string(status));
    }
};

// MKL cblas_gemm_s8u8s32. One operand is unsigned; which one depends on the
// layout, so the layout is probed once and the column residues are stored
// unsigned.
//
// MKL is reached only through the shim libgpr_scheme2_mkl.so, which lists
// the LP64 interface, sequential threading and core libraries as its own
// dependencies. Opened with RTLD_LOCAL, their symbols stay in the shim's
// local scope. libmkl_rt instead loads those libraries into the global
// scope, where the MKL dgemm_, dpotrf_ and the rest would answer every later
// lookup from ScaLAPACK or LAPACKE and change arithmetic that never passes
// through Scheme II; it is refused.
struct MklInt8 final : Int8Gemm {
    // The LP64 interface: MKL_INT is int.
    using Fn = void (*)(int, int, int, int, int, int, int, float, const void*,
                        int, std::int8_t, const void*, int, std::int8_t, float,
                        std::int32_t*, int, const std::int32_t*);
    static constexpr int kColMajor = 102, kRowMajor = 101, kNoTrans = 111,
                         kFixOffset = 173;
    void* handle = nullptr;
    Fn fn = nullptr;
    bool row_major_swap = false;  // column residues as MKL's A operand
    std::string path;

    explicit MklInt8(const std::string& library)
    {
        // libmkl_rt is refused before the CPU check so the symbol-isolation
        // test still sees invalid_argument on a saturating CPU.
        if (library.find("mkl_rt") != std::string::npos)
            throw std::invalid_argument(
                "libmkl_rt loads MKL's BLAS into the global symbol scope; "
                "select the libgpr_scheme2_mkl.so shim instead");
        if (vendorInt8GemmSaturates())
            throw std::runtime_error(
                "MKL s8u8s32 saturates full-range INT8 products on this CPU");
        handle = openFirst(library, {"libgpr_scheme2_mkl.so"}, path);
        if (!handle) throw std::runtime_error("MKL shim library not found");
        fn = reinterpret_cast<Fn>(dlsym(handle, "cblas_gemm_s8u8s32"));
        if (!fn) throw std::runtime_error("MKL lacks cblas_gemm_s8u8s32");
        // Probe: a row residue byte 0xFF must read -1 and a column residue
        // byte 0xFF must read 255.
        const std::uint8_t ff = 0xFF, one = 0x01;
        const std::int32_t zero = 0;
        for (const bool swap: {false, true}) {
            std::int32_t row_signed = 0, column_unsigned = 0;
            call(swap, 1, 1, 1, &ff, 1, &one, 1, &row_signed, 1, &zero);
            call(swap, 1, 1, 1, &one, 1, &ff, 1, &column_unsigned, 1, &zero);
            if (row_signed == -1 && column_unsigned == 255) {
                row_major_swap = swap;
                return;
            }
        }
        throw std::runtime_error("cblas_gemm_s8u8s32 signedness probe failed");
    }
    void call(bool swap, std::int64_t m, std::int64_t n, std::int64_t k,
              const void* r, std::int64_t ldr, const void* s, std::int64_t lds,
              std::int32_t* c, std::int64_t ldc, const std::int32_t* zero) const
    {
        constexpr std::int64_t limit = std::numeric_limits<int>::max();
        if (m < 0 || n < 0 || k < 0 || ldr < 0 || lds < 0 || ldc < 0 ||
            std::max({m, n, k, ldr, lds, ldc}) > limit)
            throw std::length_error("MKL LP64 dimension overflow");
        const auto i = [](std::int64_t v) { return static_cast<int>(v); };
        if (!swap)
            fn(kColMajor, kNoTrans, kNoTrans, kFixOffset, i(m), i(n), i(k),
               1.0f, r, i(ldr), 0, s, i(lds), 0, 0.0f, c, i(ldc), zero);
        else
            fn(kRowMajor, kNoTrans, kNoTrans, kFixOffset, i(n), i(m), i(k),
               1.0f, s, i(lds), 0, r, i(ldr), 0, 0.0f, c, i(ldc), zero);
    }
    bool unsignedColumns() const override
    {
        return true;
    }
    std::string name() const override
    {
        return "mkl " + path;
    }
    void gemm(std::int64_t m, std::int64_t n, std::int64_t k,
              const std::int8_t* r, std::int64_t ldr, const void* s,
              std::int64_t lds, std::int32_t* c,
              std::int64_t ldc) const override
    {
        const std::int32_t zero = 0;
        call(row_major_swap, m, n, k, r, ldr, s, lds, c, ldc, &zero);
    }
};

// INT8 tensor cores through libgpr_scheme2_cuda.so (CudaEngine.h). gemm()
// serves single block products (Context::residues); Context::run hands
// whole tasks to run() instead, so a run crosses the bus once per operand.
struct CudaInt8 final : Int8Gemm {
    void* handle = nullptr;
    void* engine = nullptr;
    std::string path, device;
    decltype(&gpr_scheme2_cuda_destroy_v1) destroy = nullptr;
    decltype(&gpr_scheme2_cuda_run_v1) run_fn = nullptr;
    decltype(&gpr_scheme2_cuda_gemm_s8_v1) gemm_fn = nullptr;

    CudaInt8(const std::string& library, int device_index)
    {
        handle = openFirst(library, {"libgpr_scheme2_cuda.so"}, path);
        if (!handle)
            throw std::runtime_error("CUDA Scheme II library not found");
        const auto create =
            reinterpret_cast<decltype(&gpr_scheme2_cuda_create_v1)>(
                dlsym(handle, "gpr_scheme2_cuda_create_v1"));
        const auto describe =
            reinterpret_cast<decltype(&gpr_scheme2_cuda_describe_v1)>(
                dlsym(handle, "gpr_scheme2_cuda_describe_v1"));
        destroy = reinterpret_cast<decltype(&gpr_scheme2_cuda_destroy_v1)>(
            dlsym(handle, "gpr_scheme2_cuda_destroy_v1"));
        run_fn = reinterpret_cast<decltype(&gpr_scheme2_cuda_run_v1)>(
            dlsym(handle, "gpr_scheme2_cuda_run_v1"));
        gemm_fn = reinterpret_cast<decltype(&gpr_scheme2_cuda_gemm_s8_v1)>(
            dlsym(handle, "gpr_scheme2_cuda_gemm_s8_v1"));
        if (!create || !describe || !destroy || !run_fn || !gemm_fn)
            throw std::runtime_error("incompatible CUDA Scheme II library");
        char error[1024]{};
        engine = create(device_index, error, sizeof(error));
        if (!engine) throw std::runtime_error(error);
        char text[256]{};
        describe(engine, text, sizeof(text));
        device = text;
    }
    ~CudaInt8() override
    {
        if (engine) destroy(engine);
        // The CUDA runtime stays loaded: its teardown at exit expects it.
    }
    bool unsignedColumns() const override
    {
        return false;
    }
    std::string name() const override
    {
        return "cuda " + device;
    }
    void gemm(std::int64_t m, std::int64_t n, std::int64_t k,
              const std::int8_t* r, std::int64_t ldr, const void* s,
              std::int64_t lds, std::int32_t* c,
              std::int64_t ldc) const override
    {
        char error[1024]{};
        if (gemm_fn(engine, m, n, k, r, ldr, static_cast<const std::int8_t*>(s),
                    lds, c, ldc, error, sizeof(error)))
            throw std::runtime_error(error);
    }
};

std::unique_ptr<Int8Gemm> makeInt8(const Options& options)
{
    switch (options.provider) {
        case Int8Provider::Builtin:
            return std::make_unique<BuiltinInt8>();
        case Int8Provider::Mkl:
            return std::make_unique<MklInt8>(options.library);
        case Int8Provider::Onednn:
            return std::make_unique<OnednnInt8>(options.library);
        case Int8Provider::Cuda:
            return std::make_unique<CudaInt8>(options.library, options.device);
        case Int8Provider::Auto:
            break;
    }
    try {
        return std::make_unique<MklInt8>(options.library);
    } catch (const std::exception&) {
    }
    try {
        return std::make_unique<OnednnInt8>(options.library);
    } catch (const std::exception&) {
    }
    return std::make_unique<BuiltinInt8>();
}

// OpenBLAS keeps its thread count in a global; the pool calls BLAS from its
// own workers, each with one BLAS thread.
struct BlasThreads {
    void (*set)(int) = nullptr;
    int (*get)() = nullptr;
    BlasThreads()
    {
        set = reinterpret_cast<void (*)(int)>(
            dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));
        get = reinterpret_cast<int (*)()>(
            dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
    }
};

const BlasThreads& blasThreads()
{
    static const BlasThreads threads;
    return threads;
}

}  // namespace

// ---------------------------------------------------------------------------

namespace {
enum class Phase {
    Prepare,
    Gemm,
    Reduce,
    Reconstruct,
    PrepareWall,
    RunWall,
    Count
};

// Thread-seconds per phase, collected when GPR_SCHEME2_PROFILE is set and
// printed when the context is destroyed.
struct Profile {
    bool enabled = false;
    std::atomic<std::int64_t> nanoseconds[static_cast<int>(Phase::Count)]{};
    std::atomic<std::int64_t> products{0};
};

class PhaseTimer {
public:
    PhaseTimer(const Profile& profile, Phase phase)
        : profile_(profile.enabled ? &const_cast<Profile&>(profile) : nullptr),
          phase_(phase)
    {
        if (profile_) start_ = std::chrono::steady_clock::now();
    }
    ~PhaseTimer()
    {
        if (!profile_) return;
        profile_->nanoseconds[static_cast<int>(phase_)] +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start_)
                .count();
    }
    PhaseTimer(const PhaseTimer&) = delete;
    PhaseTimer& operator=(const PhaseTimer&) = delete;

private:
    Profile* profile_;
    Phase phase_;
    std::chrono::steady_clock::time_point start_;
};

// True when 0 <= offset, 0 <= count and offset + count <= extent.
// offset + count is not formed. A large offset and count wrap in int64
// and in size_t, and the wrapped sum can pass a later compare.
bool indexRangeFits(std::int64_t offset, std::int64_t count,
                    std::int64_t extent)
{
    if (offset < 0 || count < 0 || extent < 0) return false;
    const auto uoffset = static_cast<std::uint64_t>(offset);
    const auto ucount = static_cast<std::uint64_t>(count);
    const auto uextent = static_cast<std::uint64_t>(extent);
    if (uoffset > uextent) return false;
    return ucount <= uextent - uoffset;
}

}  // namespace

struct Operand::Data {
    bool rows = true;  // row operand (m x k) or column operand (k x n)
    std::int64_t extent = 0, depth = 0;
    std::int64_t plan_k = 0;  // inner dimension of the plan
    int moduli = 0;
    std::vector<int> exponents;
    std::vector<double> f64;      // Engine::Fp64 residues
    std::vector<std::int8_t> i8;  // Engine::Int8 residues
    // Column residues for a provider with unsigned columns, in [0, p).
    bool unsigned_values = false;
    // provider=cuda: the operand values instead of residues, in the
    // orientation of the source: element (e, l) at source[l * ld + e], or at
    // source[e * ld + l] when l_contiguous. `source` points into `values`, or
    // into the caller's matrix for the operands of one Context::gemm call.
    // The device forms the residues; the host forms them (into i8) only
    // when a single block product asks for them.
    bool deferred = false;
    bool l_contiguous = false;
    const double* source = nullptr;
    std::int64_t source_ld = 0;
    std::vector<double> values;
    std::mutex materialize_mutex;
    std::size_t stride() const
    {
        if (extent < 0 || depth < 0)
            throw std::length_error("Scheme II operand size is negative");
        if (extent == 0 || depth == 0) return 0;
        const auto rows = static_cast<std::uint64_t>(extent);
        const auto cols = static_cast<std::uint64_t>(depth);
        if (rows > std::numeric_limits<std::size_t>::max() / cols)
            throw std::length_error("Scheme II operand stride overflows");
        return static_cast<std::size_t>(rows * cols);
    }
};

Operand::Operand() = default;
Operand::Operand(Operand&&) noexcept = default;
Operand& Operand::operator=(Operand&&) noexcept = default;
Operand::~Operand() = default;
std::int64_t Operand::extent() const noexcept
{
    return data_ ? data_->extent : 0;
}
std::int64_t Operand::depth() const noexcept
{
    return data_ ? data_->depth : 0;
}
const std::vector<int>& Operand::exponents() const noexcept
{
    static const std::vector<int> none;
    return data_ ? data_->exponents : none;
}
std::size_t Operand::bytes() const noexcept
{
    return data_ ? (data_->f64.size() + data_->values.size()) * sizeof(double) +
                       data_->i8.size()
                 : 0;
}

struct Context::Impl {
    Options options;
    std::unique_ptr<Int8Gemm> int8;
    int (*thread_source)() = nullptr;
    mutable Profile profile;
    // GPR_SCHEME2_VERIFY: every INT8 provider product is compared with an
    // INT64 evaluation; a mismatch throws with its shape.
    bool verify = false;

    static void verifyInt8(std::int64_t m, std::int64_t n, std::int64_t k,
                           const std::int8_t* r, std::int64_t ldr,
                           const std::int8_t* s, std::int64_t lds,
                           bool unsigned_columns, const std::int32_t* c)
    {
        for (std::int64_t j = 0; j < n; ++j)
            for (std::int64_t i = 0; i < m; ++i) {
                std::int64_t sum = 0;
                for (std::int64_t l = 0; l < k; ++l) {
                    const std::int64_t b =
                        unsigned_columns
                            ? static_cast<std::int64_t>(
                                  static_cast<std::uint8_t>(s[l + j * lds]))
                            : static_cast<std::int64_t>(s[l + j * lds]);
                    sum += static_cast<std::int64_t>(r[i + l * ldr]) * b;
                }
                if (sum != c[i + j * m])
                    throw std::runtime_error(
                        "INT8 provider product differs at (" +
                        std::to_string(i) + ", " + std::to_string(j) +
                        ") of m=" + std::to_string(m) +
                        " n=" + std::to_string(n) + " k=" + std::to_string(k) +
                        " ldr=" + std::to_string(ldr) +
                        " lds=" + std::to_string(lds) + ": " +
                        std::to_string(c[i + j * m]) + " for " +
                        std::to_string(sum));
            }
    }

    ~Impl()
    {
        if (!profile.enabled) return;
        const char* names[] = {"prepare",     "gemm",         "reduce",
                               "reconstruct", "prepare_wall", "run_wall"};
        std::fprintf(stderr, "[scheme2] runs=%lld",
                     static_cast<long long>(profile.products.load()));
        for (int i = 0; i < static_cast<int>(Phase::Count); ++i)
            std::fprintf(stderr, " %s=%.3fs", names[i],
                         profile.nanoseconds[i].load() * 1e-9);
        std::fprintf(stderr, " (thread-seconds)\n");
    }

    struct Table {
        Plan plan;
        int beta_bits = 0;  // limb width of the CRT weights
        int limbs = 0;
        std::vector<double> weight;   // weight[t * limbs + j]
        std::vector<double> modulus;  // limbs of M
        double inverse_modulus = 0.0;
        std::vector<double> inverse_p;
    };
    mutable std::mutex tables_mutex;
    mutable std::vector<std::shared_ptr<const Table>> tables;

    int threads() const
    {
        if (options.threads > 0) return options.threads;
        return thread_source ? std::max(1, thread_source()) : 1;
    }

    std::shared_ptr<const Table> table(std::int64_t k) const
    {
        const std::int64_t chunk = engineChunk(options.engine, k);
        std::lock_guard lock(tables_mutex);
        for (const auto& t: tables)
            if (t->plan.k == k) return t;
        auto t = std::make_shared<Table>(build(k, chunk));
        tables.push_back(t);
        return t;
    }

    Table build(std::int64_t k, std::int64_t chunk) const
    {
        const std::vector<std::uint32_t> all =
            engineModuli(options.engine, chunk);
        const auto product = [&](int count) {
            BigUInt m = BigUInt::from(1);
            for (int i = 0; i < count; ++i)
                m = m.times(all[static_cast<std::size_t>(i)]);
            return m;
        };
        // Unique reconstruction with a margin for the floating-point
        // quotient estimate: 2 k 2^(2 bits - 2) (1 + 2^-16) < M.
        const auto supports = [&](int bits, const BigUInt& m) {
            if (bits <= 0 || bits > 1024) return false;
            const BigUInt bound = BigUInt::from(static_cast<std::uint64_t>(k))
                                      .shifted(2 * bits - 1);
            return bound.shifted(16).plus(bound).compare(m.shifted(16)) < 0;
        };
        int count = options.moduli;
        int bits = options.bits;
        if (count == 0) {
            if (bits == 0) bits = kDefaultBits;
            count = 1;
            while (count <= static_cast<int>(all.size()) &&
                   !supports(bits, product(count)))
                ++count;
            if (count > static_cast<int>(all.size()))
                throw std::invalid_argument(
                    "Scheme II moduli cannot support the requested bits");
        } else {
            if (count > static_cast<int>(all.size()))
                throw std::invalid_argument("too many Scheme II moduli");
            const BigUInt m = product(count);
            if (bits == 0) {
                bits = kMaxBits;
                while (bits >= 2 && !supports(bits, m))
                    --bits;
                if (bits < 2)
                    throw std::invalid_argument("too few Scheme II moduli");
            } else if (!supports(bits, m))
                throw std::invalid_argument(
                    "Scheme II moduli cannot support the requested bits");
        }
        Table t;
        t.plan.bits = bits;
        t.plan.k = k;
        t.plan.chunk = chunk;
        t.plan.moduli.assign(all.begin(), all.begin() + count);
        const BigUInt m = product(count);
        t.plan.log2_modulus_product = m.log2();
        // Limb width beta: N p_max 2^beta <= 2^52 keeps every limb sum
        // T_j = sum_t r_t w_tj, and T_j - q M_j, exact in binary64 with one
        // bit to spare for the carries.
        const int log_n = std::bit_width(static_cast<unsigned>(count - 1));
        const int log_p = std::bit_width(t.plan.moduli.front() - 1u);
        t.beta_bits = 52 - log_n - log_p;
        t.limbs = (m.bitLength() + t.beta_bits - 1) / t.beta_bits;
        t.weight.resize(static_cast<std::size_t>(count * t.limbs));
        for (int i = 0; i < count; ++i) {
            const std::uint32_t p = t.plan.moduli[static_cast<std::size_t>(i)];
            BigUInt cofactor;
            m.divide(p, cofactor);
            const std::uint64_t y = inverseModulo(cofactor.modulo(p), p);
            const BigUInt w = cofactor.times(y);  // < M
            for (int j = 0; j < t.limbs; ++j)
                t.weight[static_cast<std::size_t>(i * t.limbs + j)] =
                    static_cast<double>(w.bits(j * t.beta_bits, t.beta_bits));
        }
        t.modulus.resize(static_cast<std::size_t>(t.limbs));
        for (int j = 0; j < t.limbs; ++j)
            t.modulus[static_cast<std::size_t>(j)] =
                static_cast<double>(m.bits(j * t.beta_bits, t.beta_bits));
        t.inverse_modulus = std::exp2(-t.plan.log2_modulus_product);
        for (const std::uint32_t p: t.plan.moduli)
            t.inverse_p.push_back(1.0 / p);
        return t;
    }

    // ---- operand preparation ------------------------------------------------

    Operand prepare(bool rows, const double* x, std::int64_t ld, bool transpose,
                    std::int64_t extent, std::int64_t depth, const Plan& plan,
                    const int* exponents, bool host_residues = false,
                    bool borrow = false) const
    {
        // extent * depth is a signed product. When it wraps, the null check
        // below would skip a null operand and the residue allocation would
        // wrap. Reject that before either happens.
        if (extent < 0 || depth < 0 || !productFits(extent, depth) ||
            (extent > 0 && depth > 0 && !x))
            throw std::invalid_argument("invalid Scheme II operand");
        const PhaseTimer timer(profile, Phase::PrepareWall);
        // Element (e, l): e indexes rows of op(A) or columns of op(B), l the
        // inner dimension. Row operand: op(A)(e, l), which is A(e, l) or
        // A(l, e). Column operand: op(B)(l, e), which is B(l, e) or B(e, l).
        // `contiguous_e` says whether consecutive e are adjacent in memory.
        const bool element_major = rows ? transpose : !transpose;
        // The loops below index x[e + l * ld] or x[l + e * ld]. The byte
        // step ld * sizeof(double) has to fit, or a later column lands on
        // column 0.
        if (!(element_major ? columnMajorSpanFits(depth, extent, ld)
                            : columnMajorSpanFits(extent, depth, ld)))
            throw std::invalid_argument("invalid Scheme II operand");
        const auto at = [&](std::int64_t e, std::int64_t l) {
            return element_major ? x[l + e * ld] : x[e + l * ld];
        };
        Operand out;
        out.data_ = std::make_unique<Operand::Data>();
        auto& d = *out.data_;
        d.rows = rows;
        d.extent = extent;
        d.depth = depth;
        d.moduli = static_cast<int>(plan.moduli.size());
        d.plan_k = plan.k;
        if (table(plan.k)->plan.moduli != plan.moduli || depth > plan.k)
            throw std::invalid_argument("Scheme II plan from another context");
        d.exponents.resize(static_cast<std::size_t>(extent));
        const int count = d.moduli;
        const bool int8_engine = options.engine == Engine::Int8;
        d.unsigned_values = int8_engine && !rows && int8->unsignedColumns();
        d.deferred = int8_engine && options.provider == Int8Provider::Cuda &&
                     !host_residues;
        // Residue storage is `count` planes of extent * depth entries.
        // productFits keeps that product in int64; the plane count can
        // still wrap the size_t length passed to resize.
        if (extent > 0 && depth > 0 && count > 0) {
            const std::uint64_t entries = static_cast<std::uint64_t>(extent) *
                                          static_cast<std::uint64_t>(depth);
            if (entries > std::numeric_limits<std::size_t>::max() /
                              static_cast<std::uint64_t>(count))
                throw std::invalid_argument("invalid Scheme II operand");
        }
        if (d.deferred)
            d.l_contiguous = element_major;
        else if (int8_engine)
            d.i8.resize(static_cast<std::size_t>(count) * d.stride());
        else
            d.f64.resize(static_cast<std::size_t>(count) * d.stride());
        if (extent == 0 || depth == 0) return out;
        const int threads = this->threads();

        // Pass 1: the exponent of every row of op(A) or column of op(B).
        // Maxima of slices of the inner dimension are combined afterwards;
        // a maximum does not depend on the order of its terms.
        if (exponents) {
            std::copy_n(exponents, extent, d.exponents.begin());
        } else {
            const std::int64_t e_span = 512;
            const long e_pieces =
                static_cast<long>((extent + e_span - 1) / e_span);
            const long wanted = 4L * threads;
            const long l_pieces = static_cast<long>(std::clamp<std::int64_t>(
                (wanted + e_pieces - 1) / e_pieces, 1, (depth + 255) / 256));
            const std::int64_t l_span = (depth + l_pieces - 1) / l_pieces;
            std::vector<double> partial(
                static_cast<std::size_t>(l_pieces * extent), 0.0);
            std::atomic<bool> finite{true};
            TilePool::instance().runWith(
                threads, e_pieces * l_pieces, [&](long piece) {
                    const PhaseTimer piece_timer(profile, Phase::Prepare);
                    const long ep = piece % e_pieces, lp = piece / e_pieces;
                    const std::int64_t first = ep * e_span;
                    const std::int64_t count_e =
                        std::min(extent, first + e_span) - first;
                    const std::int64_t l0 = lp * l_span;
                    const std::int64_t l1 = std::min(depth, l0 + l_span);
                    double* largest = partial.data() + static_cast<std::size_t>(
                                                           lp * extent + first);
                    bool ok = true;
                    if (element_major) {
                        for (std::int64_t q = 0; q < count_e; ++q) {
                            const double* v = x + (first + q) * ld;
                            double big = 0.0;
                            for (std::int64_t l = l0; l < l1; ++l) {
                                ok = ok & std::isfinite(v[l]);
                                big = std::max(big, std::abs(v[l]));
                            }
                            largest[q] = big;
                        }
                    } else {
                        for (std::int64_t l = l0; l < l1; ++l) {
                            const double* v = x + first + l * ld;
                            for (std::int64_t q = 0; q < count_e; ++q) {
                                ok = ok & std::isfinite(v[q]);
                                largest[q] =
                                    std::max(largest[q], std::abs(v[q]));
                            }
                        }
                    }
                    if (!ok) finite = false;
                });
            if (!finite)
                throw std::invalid_argument("nonfinite Scheme II operand");
            for (std::int64_t e = 0; e < extent; ++e) {
                double big = 0.0;
                for (long lp = 0; lp < l_pieces; ++lp)
                    big = std::max(
                        big,
                        partial[static_cast<std::size_t>(lp * extent + e)]);
                d.exponents[static_cast<std::size_t>(e)] =
                    scaleExponent(big, plan.bits);
            }
        }

        // Pass 2: scaled integers and their residues, one storage column at
        // a time. A row operand is stored m x k (storage column l), a column
        // operand k x n (storage column e).
        const std::int64_t length = rows ? extent : depth;   // storage rows
        const std::int64_t columns = rows ? depth : extent;  // storage columns
        const std::int64_t group = std::max<std::int64_t>(
            1, 16384 / std::max<std::int64_t>(1, length));
        const long pieces = static_cast<long>((columns + group - 1) / group);
        const double limit = std::ldexp(1.0, plan.bits - 1);
        // 2^s as two exact factors, so |s| up to about 2000 stays finite.
        std::vector<double> half_scale(static_cast<std::size_t>(extent)),
            rest_scale(static_cast<std::size_t>(extent));
        for (std::int64_t e = 0; e < extent; ++e) {
            const int sh = d.exponents[static_cast<std::size_t>(e)];
            const int h = sh / 2;
            half_scale[static_cast<std::size_t>(e)] = std::ldexp(1.0, h);
            rest_scale[static_cast<std::size_t>(e)] = std::ldexp(1.0, sh - h);
        }
        if (d.deferred) {
            // The values in the orientation of the source, compacted unless
            // borrowed; exponents supplied by the caller are checked here as
            // the residue pass would check them.
            const std::int64_t outer = element_major ? extent : depth;
            const std::int64_t inner = element_major ? depth : extent;
            if (borrow) {
                d.source = x;
                d.source_ld = ld;
            } else {
                d.values.resize(d.stride());
                d.source = d.values.data();
                d.source_ld = inner;
            }
            const std::int64_t span = std::max<std::int64_t>(
                1, 65536 / std::max<std::int64_t>(1, inner));
            const long parts = static_cast<long>((outer + span - 1) / span);
            std::atomic<bool> within_all{true};
            TilePool::instance().runWith(threads, parts, [&](long part) {
                const PhaseTimer piece_timer(profile, Phase::Prepare);
                const std::int64_t first = part * span;
                const std::int64_t last = std::min(outer, first + span);
                bool within = true;
                for (std::int64_t o = first; o < last; ++o) {
                    const double* in = x + o * ld;
                    if (!borrow)
                        std::copy_n(in, inner,
                                    d.values.data() +
                                        static_cast<std::size_t>(o * inner));
                    if (!exponents) continue;
                    for (std::int64_t q = 0; q < inner; ++q) {
                        const std::size_t e =
                            static_cast<std::size_t>(element_major ? o : q);
                        within = within &
                                 (std::abs(std::rint(in[q] * half_scale[e] *
                                                     rest_scale[e])) <= limit);
                    }
                }
                if (!within) within_all = false;
            });
            if (!within_all)
                throw std::invalid_argument(
                    "Scheme II operand exceeds its scale exponent");
            return out;
        }
        // Two fma steps are exact only while |v| <= 2^53. Larger slices
        // rebuild the integer from its significand and reduce mod p.
        const auto modularResidue = [](double v, double p, double inverse,
                                       double low, double high, bool positive) {
            const auto center = [&](double r) {
                if (positive) return r < 0.0 ? r + p : r;
                r = r > high ? r - p : r;
                r = r < low ? r + p : r;
                return r;
            };
            if (!std::isfinite(v) || std::abs(v) <= std::ldexp(1.0, 53)) {
                double r = std::fma(-std::rint(v * inverse), p, v);
                r = std::fma(-std::rint(r * inverse), p, r);
                return center(r);
            }
            int exp2 = 0;
            const double mag = std::frexp(std::abs(v), &exp2);
            std::uint64_t sig = static_cast<std::uint64_t>(std::ldexp(mag, 53));
            int shift = exp2 - 53;
            if (shift < 0) {
                const int drop = -shift;
                sig = drop >= 64 ? 0 : sig >> static_cast<unsigned>(drop);
                shift = 0;
            }
            const auto mod = static_cast<std::uint64_t>(p);
            std::uint64_t reduced = sig % mod;
            std::uint64_t base = 2 % mod;
            while (shift > 0) {
                if ((shift & 1) != 0) reduced = (reduced * base) % mod;
                shift >>= 1;
                if (shift != 0) base = (base * base) % mod;
            }
            if (v < 0.0 && reduced != 0) reduced = mod - reduced;
            return center(static_cast<double>(reduced));
        };
        TilePool::instance().runWith(threads, pieces, [&](long piece) {
            const PhaseTimer piece_timer(profile, Phase::Prepare);
            std::vector<double>& y = scratch();
            y.resize(static_cast<std::size_t>(length));
            const std::int64_t first = piece * group;
            const std::int64_t last = std::min(columns, first + group);
            for (std::int64_t col = first; col < last; ++col) {
                bool within = true;
                if (rows) {
                    // y[e] = A'(e, l) for l = col.
                    const std::int64_t l = col;
                    for (std::int64_t e = 0; e < length; ++e) {
                        const double v = at(e, l);
                        const double scaled = std::rint(
                            v * half_scale[static_cast<std::size_t>(e)] *
                            rest_scale[static_cast<std::size_t>(e)]);
                        within = within & (std::abs(scaled) <= limit);
                        y[static_cast<std::size_t>(e)] = scaled;
                    }
                } else {
                    // y[l] = B'(l, e) for e = col.
                    const std::int64_t e = col;
                    const double f1 = half_scale[static_cast<std::size_t>(e)];
                    const double f2 = rest_scale[static_cast<std::size_t>(e)];
                    for (std::int64_t l = 0; l < length; ++l) {
                        const double scaled = std::rint(at(e, l) * f1 * f2);
                        within = within & (std::abs(scaled) <= limit);
                        y[static_cast<std::size_t>(l)] = scaled;
                    }
                }
                if (!within)
                    throw std::invalid_argument(
                        "Scheme II operand exceeds its scale exponent");
                for (int t = 0; t < count; ++t) {
                    const double p = plan.moduli[static_cast<std::size_t>(t)];
                    const double inverse = 1.0 / p;
                    const double low = -std::floor(p / 2);  // symmetric range
                    const double high = p - 1 + low;
                    const std::size_t base =
                        static_cast<std::size_t>(t) * d.stride() +
                        static_cast<std::size_t>(col * length);
                    // |y| <= 2^53 keeps the two fma steps. Larger slices reduce
                    // the significand modulo p.
                    if (int8_engine) {
                        std::int8_t* out_i8 = d.i8.data() + base;
                        const bool positive = d.unsigned_values;
                        std::int64_t q = 0;
#if defined(__x86_64__) && defined(__GNUC__)
                        if (!positive && length >= 8 &&
                            limit <= std::ldexp(1.0, 53) &&
                            signedResidueSimdAvailable())
                            q = signedInt8ResiduesAvx2(y.data(), out_i8, length,
                                                       p, inverse, low, high);
#endif
                        for (; q < length; ++q) {
                            const double v = y[static_cast<std::size_t>(q)];
                            const double r = modularResidue(v, p, inverse, low,
                                                            high, positive);
                            out_i8[q] = static_cast<std::int8_t>(
                                static_cast<std::uint8_t>(static_cast<int>(r)));
                        }
                    } else {
                        double* out_f64 = d.f64.data() + base;
                        std::int64_t q = 0;
#if defined(__x86_64__) && defined(__GNUC__)
                        if (length >= 4 && limit <= std::ldexp(1.0, 53) &&
                            signedResidueSimdAvailable())
                            q = signedFp64ResiduesAvx2(y.data(), out_f64,
                                                       length, p, inverse, low,
                                                       high);
#endif
                        for (; q < length; ++q) {
                            const double v = y[static_cast<std::size_t>(q)];
                            out_f64[q] =
                                modularResidue(v, p, inverse, low, high, false);
                        }
                    }
                }
            }
        });
        return out;
    }

    // Host residues of a deferred operand, formed once from its values and
    // exponents by the residue pass of prepare().
    void materialize(const Operand::Data& d) const
    {
        if (!d.deferred) return;
        auto& m = const_cast<Operand::Data&>(d);
        std::lock_guard lock(m.materialize_mutex);
        if (!m.i8.empty() || m.stride() == 0) return;
        const Plan plan = table(d.plan_k)->plan;
        // Rows read op(A)(e, l) l-contiguously when transposed, columns
        // read op(B)(l, e) l-contiguously when not transposed.
        const bool transpose = d.rows ? d.l_contiguous : !d.l_contiguous;
        const Operand host =
            prepare(d.rows, d.source, d.source_ld, transpose, d.extent, d.depth,
                    plan, d.exponents.data(), true);
        m.i8 = std::move(host.data_->i8);
    }

    static std::vector<double>& scratch()
    {
        thread_local std::vector<double> buffer;
        return buffer;
    }

    // ---- block products
    // -------------------------------------------------------

    struct Workspace {
        std::vector<double> residue;        // N x (m x n)
        std::vector<double> product;        // m x n
        std::vector<std::int32_t> integer;  // m x n
        std::vector<double> limbs;          // L x m
    };

    static Workspace& workspace()
    {
        thread_local Workspace w;
        return w;
    }

    // Residues of A'B' in [0, p_t) for a block, as doubles, in
    // w.residue[t * m * n + i + j * m].
    void blockResidues(const Table& table, const Operand::Data& r,
                       std::int64_t row0, const Operand::Data& s,
                       std::int64_t col0, std::int64_t m, std::int64_t n,
                       Workspace& w) const
    {
        const Plan& plan = table.plan;
        const int count = static_cast<int>(plan.moduli.size());
        const std::int64_t k = r.depth;
        if (m < 0 || n < 0 || (m > 0 && n > 0 && !productFits(m, n)))
            throw std::invalid_argument("invalid Scheme II task");
        const std::size_t size =
            m > 0 && n > 0 ? static_cast<std::size_t>(m * n) : 0;
        if (count < 0 ||
            (count > 0 && size > std::numeric_limits<std::size_t>::max() /
                                     static_cast<std::size_t>(count)))
            throw std::invalid_argument("invalid Scheme II task");
        w.residue.assign(static_cast<std::size_t>(count) * size, 0.0);
        if (k == 0) return;
        const bool int8_engine = options.engine == Engine::Int8;
        if (int8_engine) {
            materialize(r);
            materialize(s);
            int8->prepareThread();
            w.integer.resize(size);
        }
        w.product.resize(size);
        // Signed int8 products reach 128*128; an unsigned column reaches
        // 128*255. Keep each int32 dot product inside INT32_MAX.
        std::int64_t step = plan.chunk < 1 ? k : plan.chunk;
        if (int8_engine) {
            const std::int64_t term =
                128 * (s.unsigned_values ? static_cast<std::int64_t>(255)
                                         : static_cast<std::int64_t>(128));
            const std::int64_t safe =
                std::numeric_limits<std::int32_t>::max() / term;
            if (step > safe) step = safe;
        }
        if (step < 1) step = 1;
        for (int t = 0; t < count; ++t) {
            const double p = plan.moduli[static_cast<std::size_t>(t)];
            const double inverse = table.inverse_p[static_cast<std::size_t>(t)];
            double* acc = w.residue.data() + static_cast<std::size_t>(t) * size;
            for (std::int64_t first = 0;
                 first<k; first = first> k - step ? k : first + step) {
                const std::int64_t depth = std::min(step, k - first);
                const double* values;
                {
                    const PhaseTimer gemm_timer(profile, Phase::Gemm);
                    if (int8_engine) {
                        const std::int8_t* a =
                            r.i8.data() +
                            static_cast<std::size_t>(t) * r.stride() + row0 +
                            first * r.extent;
                        const std::int8_t* b =
                            s.i8.data() +
                            static_cast<std::size_t>(t) * s.stride() + first +
                            col0 * s.depth;
                        int8->gemm(m, n, depth, a, r.extent, b, s.depth,
                                   w.integer.data(), m);
                        if (verify)
                            verifyInt8(m, n, depth, a, r.extent, b, s.depth,
                                       s.unsigned_values, w.integer.data());
                        for (std::size_t i = 0; i < size; ++i)
                            w.product[i] = w.integer[i];
                        values = w.product.data();
                    } else {
                        fp64ResidueProduct(
                            m, n, depth,
                            r.f64.data() +
                                static_cast<std::size_t>(t) * r.stride() +
                                row0 + first * r.extent,
                            r.extent,
                            s.f64.data() +
                                static_cast<std::size_t>(t) * s.stride() +
                                first + col0 * s.depth,
                            s.depth, w.product.data());
                        values = w.product.data();
                    }
                }
                const PhaseTimer reduce_timer(profile, Phase::Reduce);
                // Reduce to [0, p); the quotient estimate is corrected by one
                // step each way, and fma returns x - q p exactly.
                for (std::size_t i = 0; i < size; ++i) {
                    const double x = values[i];
                    const double q = std::floor(x * inverse);
                    double v = std::fma(-q, p, x);
                    v = v < 0.0 ? v + p : v;
                    v = v >= p ? v - p : v;
                    const double sum = acc[i] + v;
                    acc[i] = sum >= p ? sum - p : sum;
                }
            }
        }
    }

    // Writes C from residues stored as w.residue (doubles in [0, p_t)).
    void blockReconstruct(const Table& table, const double* residue,
                          const int* row_exp, const int* col_exp,
                          std::int64_t m, std::int64_t n, double alpha,
                          double beta, double* c, std::int64_t ldc,
                          Workspace& w) const
    {
        const PhaseTimer timer(profile, Phase::Reconstruct);
        const int count = static_cast<int>(table.plan.moduli.size());
        const int limbs = table.limbs;
        const double radix = std::ldexp(1.0, table.beta_bits);
        const double inverse_radix = std::ldexp(1.0, -table.beta_bits);
        const std::int64_t limb_rows = static_cast<std::int64_t>(limbs) + 4;
        if (m < 0 || n < 0 || limbs < 1 ||
            (m > 0 && n > 0 && !productFits(m, n)) ||
            (m > 0 && m > std::numeric_limits<std::int64_t>::max() / limb_rows))
            throw std::invalid_argument("invalid Scheme II reconstruction");
        const std::size_t size =
            m > 0 && n > 0 ? static_cast<std::size_t>(m * n) : 0;
        // Limb arrays x[l * m + i], plus sign, scale and value per row.
        w.limbs.resize(static_cast<std::size_t>(limb_rows) *
                       static_cast<std::size_t>(m > 0 ? m : 0));
        double* x = w.limbs.data();
        double* sign = x + limbs * m;
        double* hi = sign + m;
        double* lo = hi + m;
        double* est = lo + m;
        std::vector<double> place(static_cast<std::size_t>(limbs));
        for (int l = 0; l < limbs; ++l)
            place[static_cast<std::size_t>(l)] =
                std::ldexp(1.0, l * table.beta_bits);
        bool finite = true;
        for (std::int64_t j = 0; j < n; ++j) {
            std::fill(x, x + limbs * m, 0.0);
            // T_l = sum_t r_t w_tl, exact (every term and sum below 2^52).
            for (int t = 0; t < count; ++t) {
                const double* r =
                    residue + static_cast<std::size_t>(t) * size + j * m;
                for (int l = 0; l < limbs; ++l) {
                    const double weight =
                        table.weight[static_cast<std::size_t>(t * limbs + l)];
                    double* out = x + l * m;
                    for (std::int64_t i = 0; i < m; ++i)
                        out[i] += r[i] * weight;
                }
            }
            // q = round(S / M) from S = sum_l T_l radix^l; then X = S - q M
            // limb by limb (exact: q M_l < 2^52).
            std::copy_n(x + (limbs - 1) * m, m, est);
            for (int l = limbs - 2; l >= 0; --l) {
                const double* t_l = x + l * m;
                for (std::int64_t i = 0; i < m; ++i)
                    est[i] = est[i] * radix + t_l[i];
            }
            for (std::int64_t i = 0; i < m; ++i)
                est[i] = std::rint(est[i] * table.inverse_modulus);
            for (int l = 0; l < limbs; ++l) {
                const double mod = table.modulus[static_cast<std::size_t>(l)];
                double* x_l = x + l * m;
                for (std::int64_t i = 0; i < m; ++i)
                    x_l[i] -= est[i] * mod;
            }
            const auto normalize = [&] {
                for (int l = 0; l + 1 < limbs; ++l) {
                    double* x_l = x + l * m;
                    double* x_next = x_l + m;
                    for (std::int64_t i = 0; i < m; ++i) {
                        const double carry = std::floor(x_l[i] * inverse_radix);
                        x_l[i] -= carry * radix;
                        x_next[i] += carry;
                    }
                }
            };
            normalize();
            // Lower limbs now lie in [0, radix); the top limb has the sign.
            const double* top = x + (limbs - 1) * m;
            for (std::int64_t i = 0; i < m; ++i)
                sign[i] = top[i] < 0.0 ? -1.0 : 1.0;
            for (int l = 0; l < limbs; ++l) {
                double* x_l = x + l * m;
                for (std::int64_t i = 0; i < m; ++i)
                    x_l[i] *= sign[i];
            }
            normalize();
            // Nonnegative limbs summed from the top in double-word
            // arithmetic (TwoSum), then rounded once.
            const double top_place = place[static_cast<std::size_t>(limbs - 1)];
            for (std::int64_t i = 0; i < m; ++i) {
                hi[i] = top[i] * top_place;
                lo[i] = 0.0;
            }
            for (int l = limbs - 2; l >= 0; --l) {
                const double* x_l = x + l * m;
                const double pl = place[static_cast<std::size_t>(l)];
                for (std::int64_t i = 0; i < m; ++i) {
                    const double term = x_l[i] * pl;
                    const double s = hi[i] + term;
                    const double bb = s - hi[i];
                    const double e = (hi[i] - (s - bb)) + (term - bb);
                    hi[i] = s;
                    lo[i] += e;
                }
            }
            // Unscale by 2^-(s_i + t_j) through the exponent field when the
            // result stays normal; other entries take ldexp.
            double* output = c + j * ldc;
            const std::int64_t t_j = col_exp[j];
            for (std::int64_t i = 0; i < m; ++i) {
                const double v = hi[i] + lo[i];
                const std::int64_t shift = -(row_exp[i] + t_j);
                const auto bits = std::bit_cast<std::uint64_t>(v);
                const std::int64_t biased =
                    static_cast<std::int64_t>((bits >> 52) & 0x7FF);
                const std::int64_t target = biased + shift;
                double scaled;
                if (v != 0.0 && biased > 0 && biased < 0x7FF && target > 0 &&
                    target < 0x7FF)
                    scaled = std::bit_cast<double>(
                        bits + (static_cast<std::uint64_t>(shift) << 52));
                else {
                    const std::int64_t exp =
                        shift > 2098 ? 2098 : (shift < -2099 ? -2099 : shift);
                    scaled = std::ldexp(v, static_cast<int>(exp));
                }
                hi[i] = scaled * sign[i];
            }
            finite = finishColumn(hi, m, alpha, beta, output) & finite;
        }
        if (!finite) throw std::runtime_error("nonfinite Scheme II result");
    }

    // output = alpha P + beta output for one column of unscaled products P;
    // false when an output entry is not finite. Shared by the host and the
    // device reconstructions.
    static bool finishColumn(const double* p, std::int64_t m, double alpha,
                             double beta, double* output)
    {
        if (beta == 0.0) {
            if (alpha == 1.0)
                std::copy_n(p, m, output);
            else
                for (std::int64_t i = 0; i < m; ++i)
                    output[i] = alpha * p[i];
        } else {
            for (std::int64_t i = 0; i < m; ++i) {
                const double scaled = alpha == 1.0 ? p[i] : alpha * p[i];
                output[i] = scaled + beta * output[i];
            }
        }
        bool finite = true;
        for (std::int64_t i = 0; i < m; ++i)
            finite = finite & std::isfinite(output[i]);
        return finite;
    }

    // A small run of the CUDA provider on the host: an FP64 engine with the
    // same bits prepares the operands from their values and exponents and
    // returns the same entries (SchemeII.h: an entry depends on its row, its
    // column and bits only).
    mutable std::mutex host_mutex;
    mutable std::vector<std::pair<int, std::unique_ptr<Context>>> host_engines;

    const Context& hostEngine(int bits) const
    {
        std::lock_guard lock(host_mutex);
        for (const auto& [b, engine]: host_engines)
            if (b == bits) return *engine;
        Options fp64;
        fp64.engine = Engine::Fp64;
        fp64.bits = bits;
        fp64.threads = options.threads;
        fp64.block_rows = options.block_rows;
        fp64.block_cols = options.block_cols;
        auto engine = std::make_unique<Context>(fp64);
        engine->setThreadSource(thread_source);
        host_engines.emplace_back(bits, std::move(engine));
        return *host_engines.back().second;
    }

    void runHost(std::span<const Task> tasks, const Table& tab) const
    {
        const Context& host = hostEngine(tab.plan.bits);
        const Plan plan = host.plan(tab.plan.k);
        if (plan.bits != tab.plan.bits)
            throw std::logic_error("Scheme II host engine with other bits");
        std::vector<const Operand::Data*> unique;
        std::vector<Operand> prepared;
        const auto operand = [&](const Operand::Data* d) -> const Operand* {
            for (std::size_t q = 0; q < unique.size(); ++q)
                if (unique[q] == d) return &prepared[q];
            const bool transpose = d->rows ? d->l_contiguous : !d->l_contiguous;
            unique.push_back(d);
            prepared.push_back(host.impl_->prepare(
                d->rows, d->source, d->source_ld, transpose, d->extent,
                d->depth, plan, d->exponents.data(), false, true));
            return &prepared.back();
        };
        prepared.reserve(2 * tasks.size());
        std::vector<Task> mapped;
        for (const Task& task: tasks) {
            if (task.m <= 0 || task.n <= 0) continue;
            Task t = task;
            t.rows = operand(task.rows->data_.get());
            t.cols = operand(task.cols->data_.get());
            mapped.push_back(t);
        }
        host.run(mapped);
    }

    // Every task of a run on the device: operands cross the bus once, the
    // device returns the unscaled products and the host applies alpha and
    // beta with finishColumn.
    void runDevice(std::span<const Task> tasks, const Table& tab) const
    {
        const auto* device = static_cast<const CudaInt8*>(int8.get());
        std::vector<const Operand::Data*> unique;
        const auto index = [&](const Operand::Data* d) {
            const auto at = std::find(unique.begin(), unique.end(), d);
            if (at != unique.end())
                return static_cast<std::int32_t>(at - unique.begin());
            unique.push_back(d);
            return static_cast<std::int32_t>(unique.size() - 1);
        };
        // With alpha = 1 and beta = 0 the device writes C itself; otherwise
        // it writes P to a buffer and the host forms alpha P + beta C.
        std::vector<gpr_scheme2_cuda_task_v1> device_tasks;
        std::vector<std::unique_ptr<double[]>> values;
        std::vector<const Task*> sources;
        for (const Task& task: tasks) {
            if (task.m <= 0 || task.n <= 0) continue;
            const bool direct = task.alpha == 1.0 && task.beta == 0.0;
            values.emplace_back(
                direct ? nullptr
                       : new double[static_cast<std::size_t>(task.m * task.n)]);
            sources.push_back(&task);
            device_tasks.push_back({index(task.rows->data_.get()),
                                    index(task.cols->data_.get()), task.row0,
                                    task.m, task.col0, task.n,
                                    direct ? task.c : values.back().get(),
                                    direct ? task.ldc : task.m});
        }
        if (device_tasks.empty()) return;
        std::vector<gpr_scheme2_cuda_operand_v1> operands;
        for (const Operand::Data* d: unique) {
            if (d->unsigned_values)
                throw std::invalid_argument(
                    "Scheme II operand prepared for another provider");
            operands.push_back(
                {d->deferred ? d->source : nullptr, d->source_ld,
                 d->l_contiguous ? 1 : 0, d->deferred ? nullptr : d->i8.data(),
                 d->extent, d->depth, d->rows ? 1 : 0, d->exponents.data()});
        }
        const gpr_scheme2_cuda_table_v1 table{
            static_cast<std::int32_t>(tab.plan.moduli.size()),
            tab.limbs,
            tab.beta_bits,
            tab.plan.chunk,
            tab.plan.moduli.data(),
            tab.weight.data(),
            tab.modulus.data(),
            tab.inverse_modulus,
            tab.inverse_p.data()};
        char error[1024]{};
        {
            const PhaseTimer gemm_timer(profile, Phase::Gemm);
            if (device->run_fn(device->engine, &table, operands.data(),
                               static_cast<std::int32_t>(operands.size()),
                               device_tasks.data(),
                               static_cast<std::int32_t>(device_tasks.size()),
                               error, sizeof(error)))
                throw std::runtime_error(error);
        }
        const PhaseTimer timer(profile, Phase::Reconstruct);
        // Column groups of the tasks; every entry is independent.
        struct Group {
            std::size_t task;
            std::int64_t j0, j1;
        };
        std::vector<Group> groups;
        for (std::size_t u = 0; u < sources.size(); ++u) {
            const Task& task = *sources[u];
            const std::int64_t span = std::max<std::int64_t>(
                1, 65536 / std::max<std::int64_t>(1, task.m));
            for (std::int64_t j = 0; j < task.n; j += span)
                groups.push_back({u, j, std::min(task.n, j + span)});
        }
        std::atomic<bool> finite{true};
        TilePool::instance().runWith(
            threads(), static_cast<long>(groups.size()), [&](long g) {
                const Group& group = groups[static_cast<std::size_t>(g)];
                const Task& task = *sources[group.task];
                const double* p = values[group.task].get();
                bool ok = true;
                for (std::int64_t j = group.j0; j < group.j1; ++j) {
                    double* out = task.c + j * task.ldc;
                    if (p)
                        ok = finishColumn(p + j * task.m, task.m, task.alpha,
                                          task.beta, out) &
                             ok;
                    else
                        for (std::int64_t i = 0; i < task.m; ++i)
                            ok = ok & std::isfinite(out[i]);
                }
                if (!ok) finite = false;
            });
        if (!finite) throw std::runtime_error("nonfinite Scheme II result");
    }

    void runBlocks(std::span<const Task> tasks) const
    {
        struct Item {
            const Task* task;
            std::int64_t i0, j0, m, n;
        };
        std::vector<Item> items;
        std::int64_t depth = -1;
        for (const Task& task: tasks) {
            // An empty factor stores nothing, even when the other factor
            // is negative or the offsets do not fit. A negative factor of
            // a task that would write is rejected before any pointer.
            if (task.m == 0 || task.n == 0) continue;
            if (task.m < 0 || task.n < 0)
                throw std::invalid_argument("invalid Scheme II task");
            // Column j is stored at c + j * ldc, on the host and on the
            // device path that applies alpha and beta. The byte step has
            // to fit in a pointer offset. A leading dimension of 2^61
            // wraps that step onto column 0. An empty task is skipped
            // above and forms no pointer.
            if (!task.rows || !task.cols || !task.rows->data_ ||
                !task.cols->data_ || !task.c || task.ldc < task.m ||
                !productFits(task.m, task.n) ||
                !columnMajorSpanFits(task.m, task.n, task.ldc))
                throw std::invalid_argument("invalid Scheme II task");
            const auto& r = *task.rows->data_;
            const auto& s = *task.cols->data_;
            if (!r.rows || s.rows || r.depth != s.depth ||
                !indexRangeFits(task.row0, task.m, r.extent) ||
                !indexRangeFits(task.col0, task.n, s.extent) ||
                r.moduli != s.moduli)
                throw std::invalid_argument("mismatched Scheme II operands");
            if (r.plan_k != s.plan_k || (depth >= 0 && depth != r.plan_k))
                throw std::invalid_argument(
                    "Scheme II tasks of one run share k");
            depth = r.plan_k;
        }
        if (depth < 0) return;
        // Blocks small enough that every thread has about three, no larger
        // than the configured block, no smaller than 64 x 32.
        const int workers = threads();
        double entries = 0.0;
        for (const Task& task: tasks)
            if (task.m > 0 && task.n > 0)
                entries +=
                    static_cast<double>(task.m) * static_cast<double>(task.n);
        if (options.block_rows < 1 || options.block_cols < 1)
            throw std::invalid_argument("invalid Scheme II task");
        const double block_area = static_cast<double>(options.block_rows) *
                                  static_cast<double>(options.block_cols);
        const double area_floor = 64.0 * 32.0;
        const double area =
            std::clamp(entries / (3.0 * workers),
                       std::min(area_floor, block_area), block_area);
        for (const Task& task: tasks) {
            if (task.m <= 0 || task.n <= 0) continue;
            const std::int64_t rows = std::min<std::int64_t>(
                {task.m, options.block_rows,
                 std::max<std::int64_t>(
                     64, static_cast<std::int64_t>(
                             std::min(9.0e18, 2.0 * std::sqrt(area))))});
            const std::int64_t cols = std::min<std::int64_t>(
                {task.n, options.block_cols,
                 std::max<std::int64_t>(32, static_cast<std::int64_t>(std::min(
                                                9.0e18, area / rows)))});
            for (std::int64_t i = 0; i < task.m; i += rows)
                for (std::int64_t j = 0; j < task.n; j += cols)
                    items.push_back({&task, i, j, std::min(rows, task.m - i),
                                     std::min(cols, task.n - j)});
        }
        if (items.empty()) return;
        ++profile.products;
        const PhaseTimer wall(profile, Phase::RunWall);
        const auto table_ptr = table(depth);
        const Table& tab = *table_ptr;
        for (const Task& task: tasks)
            if (task.m > 0 && task.n > 0 &&
                task.rows->data_->moduli !=
                    static_cast<int>(tab.plan.moduli.size()))
                throw std::invalid_argument(
                    "Scheme II operand from another plan");
        if (options.engine == Engine::Int8 &&
            options.provider == Int8Provider::Cuda) {
            double work = 0.0;
            for (const Task& task: tasks)
                if (task.m > 0 && task.n > 0)
                    work += static_cast<double>(task.m) *
                            static_cast<double>(task.n) *
                            static_cast<double>(depth);
            if (work < options.device_min)
                runHost(tasks, tab);
            else
                runDevice(tasks, tab);
            return;
        }
        const BlasThreads& blas = blasThreads();
        const int saved = blas.get ? blas.get() : 0;
        if (blas.set && saved != 1) blas.set(1);
        try {
            TilePool::instance().runWith(
                threads(), static_cast<long>(items.size()), [&](long u) {
                    const Item& item = items[static_cast<std::size_t>(u)];
                    const Task& task = *item.task;
                    const auto& r = *task.rows->data_;
                    const auto& s = *task.cols->data_;
                    Workspace& w = workspace();
                    blockResidues(tab, r, task.row0 + item.i0, s,
                                  task.col0 + item.j0, item.m, item.n, w);
                    blockReconstruct(tab, w.residue.data(),
                                     r.exponents.data() + task.row0 + item.i0,
                                     s.exponents.data() + task.col0 + item.j0,
                                     item.m, item.n, task.alpha, task.beta,
                                     task.c + item.i0 + item.j0 * task.ldc,
                                     task.ldc, w);
                });
        } catch (...) {
            if (blas.set && saved != 1) blas.set(saved);
            throw;
        }
        if (blas.set && saved != 1) blas.set(saved);
    }
};

Context::Context(Options options) : impl_(std::make_unique<Impl>())
{
    impl_->options = std::move(options);
    if (const char* flag = std::getenv("GPR_SCHEME2_PROFILE"); flag && *flag)
        impl_->profile.enabled = true;
    if (const char* flag = std::getenv("GPR_SCHEME2_VERIFY"); flag && *flag)
        impl_->verify = true;
    if (impl_->options.engine == Engine::Int8)
        impl_->int8 = makeInt8(impl_->options);
    impl_->table(1);  // validates bits and moduli
}

Context::~Context() = default;

const Options& Context::options() const noexcept
{
    return impl_->options;
}

void Context::setThreadSource(int (*source)())
{
    impl_->thread_source = source;
}

Plan Context::plan(std::int64_t k) const
{
    if (k < 0) throw std::invalid_argument("invalid Scheme II inner dimension");
    return impl_->table(k)->plan;
}

std::string Context::describe(std::int64_t k) const
{
    const Plan p = plan(k);
    std::string text = impl_->options.engine == Engine::Int8 ? "int8" : "fp64";
    if (impl_->int8) text += " provider=" + impl_->int8->name();
    text += " bits=" + std::to_string(p.bits) +
            " moduli=" + std::to_string(p.moduli.size()) +
            " chunk=" + std::to_string(p.chunk) +
            " log2M=" + std::to_string(p.log2_modulus_product);
    return text;
}

Operand Context::prepareRows(const double* a, std::int64_t lda, bool transpose,
                             std::int64_t m, std::int64_t k, const Plan& plan,
                             const int* exponents) const
{
    return impl_->prepare(true, a, lda, transpose, m, k, plan, exponents);
}

Operand Context::prepareColumns(const double* b, std::int64_t ldb,
                                bool transpose, std::int64_t k, std::int64_t n,
                                const Plan& plan, const int* exponents) const
{
    return impl_->prepare(false, b, ldb, transpose, n, k, plan, exponents);
}

void Context::run(std::span<const Task> tasks) const
{
    impl_->runBlocks(tasks);
}

void Context::gemm(bool transpose_a, bool transpose_b, std::int64_t m,
                   std::int64_t n, std::int64_t k, double alpha,
                   const double* a, std::int64_t lda, const double* b,
                   std::int64_t ldb, double beta, double* c,
                   std::int64_t ldc) const
{
    if (m < 0 || n < 0 || k < 0 || ldc < std::max<std::int64_t>(1, m) ||
        !std::isfinite(alpha) || !std::isfinite(beta) ||
        !columnMajorSpanFits(m, n, ldc) || (m > 0 && n > 0 && !c))
        throw std::invalid_argument("invalid Scheme II product");
    if (m == 0 || n == 0) return;
    if (k == 0 || alpha == 0.0) {
        for (std::int64_t j = 0; j < n; ++j)
            for (std::int64_t i = 0; i < m; ++i)
                c[i + j * ldc] = beta == 0.0 ? 0.0 : beta * c[i + j * ldc];
        return;
    }
    // op(A) is m x k and op(B) is k x n. Stored A is indexed with lda and
    // stored B with ldb, including the panel pointers below. A byte step
    // that wraps writes a later column on top of the first.
    if (!productFits(m, k) || !productFits(n, k) ||
        !(transpose_a ? columnMajorSpanFits(k, m, lda)
                      : columnMajorSpanFits(m, k, lda)) ||
        !(transpose_b ? columnMajorSpanFits(n, k, ldb)
                      : columnMajorSpanFits(k, n, ldb)))
        throw std::invalid_argument("invalid Scheme II product");
    const Plan p = plan(k);
    const std::size_t mod_n = p.moduli.size();
    const std::size_t elem =
        impl_->options.engine == Engine::Int8 ? 1 : sizeof(double);
    const std::size_t kk = static_cast<std::size_t>(k);
    if (mod_n == 0 ||
        kk > std::numeric_limits<std::size_t>::max() / mod_n / elem)
        throw std::invalid_argument("invalid Scheme II product");
    const std::size_t per_entry = mod_n * elem * kk;
    // Panels of op(A) rows and op(B) columns whose residues fit the budget:
    // whole operands when they fit, else one whole operand and panels of
    // the other, else panels of both (op(B) panels are then prepared once
    // per op(A) panel).
    const std::size_t budget = impl_->options.panel_bytes;
    const auto byte_count = [](std::int64_t count, std::size_t each) {
        const std::size_t n = static_cast<std::size_t>(count);
        if (each != 0 && n > std::numeric_limits<std::size_t>::max() / each)
            return std::numeric_limits<std::size_t>::max();
        return n * each;
    };
    const std::size_t a_bytes = byte_count(m, per_entry);
    const std::size_t b_bytes = byte_count(n, per_entry);
    const auto entries = [&](std::size_t bytes, std::int64_t floor) {
        return std::max<std::int64_t>(
            floor, static_cast<std::int64_t>(bytes / per_entry));
    };
    std::int64_t row_panel = m, col_panel = n;
    if (a_bytes > budget || b_bytes > budget - a_bytes) {
        if (a_bytes <= budget / 2)
            col_panel = entries(budget - a_bytes, impl_->options.block_cols);
        else if (b_bytes <= budget / 2)
            row_panel = entries(budget - b_bytes, impl_->options.block_rows);
        else {
            row_panel = entries(budget / 2, impl_->options.block_rows);
            col_panel = entries(budget / 2, impl_->options.block_cols);
        }
    }
    row_panel = std::min(row_panel, m);
    col_panel = std::min(col_panel, n);
    const auto prepare_columns = [&](std::int64_t j, std::int64_t cols) {
        const double* b_panel = transpose_b ? b + j : b + j * ldb;
        return impl_->prepare(false, b_panel, ldb, transpose_b, cols, k, p,
                              nullptr, false, true);
    };
    Operand whole_right;
    if (col_panel == n) whole_right = prepare_columns(0, n);
    for (std::int64_t i = 0; i < m; i += row_panel) {
        const std::int64_t rows = std::min(row_panel, m - i);
        const double* a_panel = transpose_a ? a + i * lda : a + i;
        const Operand left = impl_->prepare(true, a_panel, lda, transpose_a,
                                            rows, k, p, nullptr, false, true);
        for (std::int64_t j = 0; j < n; j += col_panel) {
            const std::int64_t cols = std::min(col_panel, n - j);
            Operand panel_right;
            if (col_panel != n) panel_right = prepare_columns(j, cols);
            const Operand& right = col_panel == n ? whole_right : panel_right;
            const Task task{&left, 0,     rows, &right,          0,
                            cols,  alpha, beta, c + i + j * ldc, ldc};
            run(std::span<const Task>(&task, 1));
        }
    }
}

void Context::residues(const Task& task, std::vector<std::uint32_t>& out) const
{
    if (!task.rows || !task.cols || !task.rows->data_ || !task.cols->data_)
        throw std::invalid_argument("invalid Scheme II task");
    if (task.rows->data_->plan_k != task.cols->data_->plan_k ||
        task.rows->data_->depth != task.cols->data_->depth)
        throw std::invalid_argument("mismatched Scheme II operands");
    // An empty factor returns no words, including a negative partner or
    // an offset past the operand. It returns here because blockResidues
    // forms operand pointers from row0 and col0 and passes m and n to the
    // residue product. A negative factor of a non-empty block is rejected
    // before m * n sizes the residue vector, and the window is checked
    // before blockResidues forms an operand pointer.
    if (task.m == 0 || task.n == 0) {
        out.clear();
        return;
    }
    if (task.m < 0 || task.n < 0)
        throw std::invalid_argument("invalid Scheme II task");
    if (!indexRangeFits(task.row0, task.m, task.rows->data_->extent) ||
        !indexRangeFits(task.col0, task.n, task.cols->data_->extent))
        throw std::invalid_argument("mismatched Scheme II operands");
    const auto table = impl_->table(task.rows->data_->plan_k);
    Impl::Workspace w;
    impl_->blockResidues(*table, *task.rows->data_, task.row0,
                         *task.cols->data_, task.col0, task.m, task.n, w);
    out.assign(w.residue.begin(), w.residue.end());
}

void Context::reconstruct(const Plan& plan,
                          std::span<const std::uint32_t> residues,
                          std::span<const int> row_exponents,
                          std::span<const int> column_exponents, std::int64_t m,
                          std::int64_t n, double alpha, double beta, double* c,
                          std::int64_t ldc) const
{
    const auto table = impl_->table(plan.k);
    // The column step ldc * sizeof(double) has to fit in a pointer offset.
    // A leading dimension of 2^61 wraps that step onto column 0. With
    // ldc >= m the span check also bounds m * n, so these terms come first.
    if (m > 0 && n > 0 && !productFits(m, n))
        throw std::invalid_argument("invalid Scheme II reconstruction");
    const std::size_t cells =
        m > 0 && n > 0 ? static_cast<std::size_t>(m * n) : 0;
    if (!plan.moduli.empty() &&
        cells > std::numeric_limits<std::size_t>::max() / plan.moduli.size())
        throw std::invalid_argument("invalid Scheme II reconstruction");
    if (m < 0 || n < 0 || ldc < std::max<std::int64_t>(1, m) ||
        !columnMajorSpanFits(m, n, ldc) || table->plan.moduli != plan.moduli ||
        residues.size() != plan.moduli.size() * cells ||
        row_exponents.size() != static_cast<std::size_t>(m) ||
        column_exponents.size() != static_cast<std::size_t>(n))
        throw std::invalid_argument("invalid Scheme II reconstruction");
    // An empty span stores nothing. blockReconstruct still evaluates
    // c + j * ldc, and a zero row count with several columns overflows
    // that pointer when the span check accepts the leading dimension.
    // gemm returns before any store.
    if (m == 0 || n == 0) return;
    std::vector<double> values(residues.begin(), residues.end());
    for (std::size_t t = 0; t < plan.moduli.size(); ++t)
        for (std::size_t i = 0; i < cells; ++i)
            if (residues[t * cells + i] >= plan.moduli[t])
                throw std::invalid_argument("Scheme II residue out of range");
    Impl::Workspace w;
    impl_->blockReconstruct(*table, values.data(), row_exponents.data(),
                            column_exponents.data(), m, n, alpha, beta, c, ldc,
                            w);
}

}  // namespace gpr::linalg::schemeii
