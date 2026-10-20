// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <type_traits>

#if defined(__x86_64__) && defined(__GNUC__) &&                         \
    defined(EIGEN_VECTORIZE_FMA) && !defined(EIGEN_VECTORIZE_AVX512) && \
    !defined(EIGEN_USE_BLAS)
#include <immintrin.h>
#endif

namespace gpr::linalg::canonical {

inline bool wideTileProductAvailable() noexcept
{
#if defined(__x86_64__) && defined(__GNUC__) &&                         \
    defined(EIGEN_VECTORIZE_FMA) && !defined(EIGEN_VECTORIZE_AVX512) && \
    !defined(EIGEN_USE_BLAS)
    static const bool available =
        __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
    return available;
#else
    return false;
#endif
}

#if defined(__x86_64__) && defined(__GNUC__) &&                         \
    defined(EIGEN_VECTORIZE_FMA) && !defined(EIGEN_VECTORIZE_AVX512) && \
    !defined(EIGEN_USE_BLAS)
/// Match the four-lane Eigen GEMM order: rows 0..59 accumulate ascending
/// inner indices; rows 60..63 accumulate even and odd indices separately,
/// then add those sums. Vector lanes always hold independent output rows.
template <bool TransposeRight>
__attribute__((target("avx512f,fma"))) inline void subtractFullTileWide(
    double* out, std::ptrdiff_t out_stride, const double* left,
    const double* right)
{
    // Reuse a 16 KiB left panel across the output columns in L1 cache.
    for (int i = 0; i < 64; i += 32) {
        for (int j = 0; j < 64; j += 4) {
            __m512d c00 = _mm512_setzero_pd(), c01 = c00, c02 = c00, c03 = c00;
            __m512d c10 = c00, c11 = c00, c12 = c00, c13 = c00;
            __m512d c20 = c00, c21 = c00, c22 = c00, c23 = c00;
            __m512d c30 = c00, c31 = c00, c32 = c00, c33 = c00;
            for (int k = 0; k < 64; ++k) {
                const double* a = left + i + 64 * k;
                const __m512d a0 = _mm512_loadu_pd(a);
                const __m512d a1 = _mm512_loadu_pd(a + 8);
                const __m512d a2 = _mm512_loadu_pd(a + 16);
                const __m512d a3 = _mm512_loadu_pd(a + 24);
                const double* b =
                    right + (TransposeRight ? j + 64 * k : k + 64 * j);
                constexpr int stride = TransposeRight ? 1 : 64;
                const __m512d b0 = _mm512_set1_pd(b[0]);
                const __m512d b1 = _mm512_set1_pd(b[stride]);
                const __m512d b2 = _mm512_set1_pd(b[2 * stride]);
                const __m512d b3 = _mm512_set1_pd(b[3 * stride]);
                c00 = _mm512_fmadd_pd(a0, b0, c00);
                c01 = _mm512_fmadd_pd(a1, b0, c01);
                c02 = _mm512_fmadd_pd(a2, b0, c02);
                c03 = _mm512_fmadd_pd(a3, b0, c03);
                c10 = _mm512_fmadd_pd(a0, b1, c10);
                c11 = _mm512_fmadd_pd(a1, b1, c11);
                c12 = _mm512_fmadd_pd(a2, b1, c12);
                c13 = _mm512_fmadd_pd(a3, b1, c13);
                c20 = _mm512_fmadd_pd(a0, b2, c20);
                c21 = _mm512_fmadd_pd(a1, b2, c21);
                c22 = _mm512_fmadd_pd(a2, b2, c22);
                c23 = _mm512_fmadd_pd(a3, b2, c23);
                c30 = _mm512_fmadd_pd(a0, b3, c30);
                c31 = _mm512_fmadd_pd(a1, b3, c31);
                c32 = _mm512_fmadd_pd(a2, b3, c32);
                c33 = _mm512_fmadd_pd(a3, b3, c33);
            }
            double* c = out + i + out_stride * j;
            _mm512_storeu_pd(c, _mm512_sub_pd(_mm512_loadu_pd(c), c00));
            _mm512_storeu_pd(c + 8, _mm512_sub_pd(_mm512_loadu_pd(c + 8), c01));
            _mm512_storeu_pd(c + 16,
                             _mm512_sub_pd(_mm512_loadu_pd(c + 16), c02));
            _mm512_mask_storeu_pd(c + 24, i == 0 ? 0xff : 0x0f,
                                  _mm512_sub_pd(_mm512_loadu_pd(c + 24), c03));
            c += out_stride;
            _mm512_storeu_pd(c, _mm512_sub_pd(_mm512_loadu_pd(c), c10));
            _mm512_storeu_pd(c + 8, _mm512_sub_pd(_mm512_loadu_pd(c + 8), c11));
            _mm512_storeu_pd(c + 16,
                             _mm512_sub_pd(_mm512_loadu_pd(c + 16), c12));
            _mm512_mask_storeu_pd(c + 24, i == 0 ? 0xff : 0x0f,
                                  _mm512_sub_pd(_mm512_loadu_pd(c + 24), c13));
            c += out_stride;
            _mm512_storeu_pd(c, _mm512_sub_pd(_mm512_loadu_pd(c), c20));
            _mm512_storeu_pd(c + 8, _mm512_sub_pd(_mm512_loadu_pd(c + 8), c21));
            _mm512_storeu_pd(c + 16,
                             _mm512_sub_pd(_mm512_loadu_pd(c + 16), c22));
            _mm512_mask_storeu_pd(c + 24, i == 0 ? 0xff : 0x0f,
                                  _mm512_sub_pd(_mm512_loadu_pd(c + 24), c23));
            c += out_stride;
            _mm512_storeu_pd(c, _mm512_sub_pd(_mm512_loadu_pd(c), c30));
            _mm512_storeu_pd(c + 8, _mm512_sub_pd(_mm512_loadu_pd(c + 8), c31));
            _mm512_storeu_pd(c + 16,
                             _mm512_sub_pd(_mm512_loadu_pd(c + 16), c32));
            _mm512_mask_storeu_pd(c + 24, i == 0 ? 0xff : 0x0f,
                                  _mm512_sub_pd(_mm512_loadu_pd(c + 24), c33));
        }
    }
    for (int j = 0; j < 64; j += 4) {
        __m256d even[4], odd[4];
        for (int q = 0; q < 4; ++q)
            even[q] = odd[q] = _mm256_setzero_pd();
        for (int k = 0; k < 64; k += 2) {
            const __m256d ae = _mm256_loadu_pd(left + 60 + 64 * k);
            const __m256d ao = _mm256_loadu_pd(left + 60 + 64 * (k + 1));
            for (int q = 0; q < 4; ++q) {
                const int offset =
                    TransposeRight ? j + q + 64 * k : k + 64 * (j + q);
                constexpr int next = TransposeRight ? 64 : 1;
                even[q] =
                    _mm256_fmadd_pd(ae, _mm256_set1_pd(right[offset]), even[q]);
                odd[q] = _mm256_fmadd_pd(
                    ao, _mm256_set1_pd(right[offset + next]), odd[q]);
            }
        }
        for (int q = 0; q < 4; ++q) {
            double* c = out + 60 + out_stride * (j + q);
            _mm256_storeu_pd(c, _mm256_sub_pd(_mm256_loadu_pd(c),
                                              _mm256_add_pd(even[q], odd[q])));
        }
    }
}
#endif

/// Subtract a dense product from a column-major tile. Full packed operands
/// support a strided result; partial or strided operands use Eigen.
template <bool TransposeRight = false, class Target, class Left, class Right>
inline void subtractTileProduct(Target&& out, const Left& left,
                                const Right& right)
{
#if defined(__x86_64__) && defined(__GNUC__) &&                         \
    defined(EIGEN_VECTORIZE_FMA) && !defined(EIGEN_VECTORIZE_AVX512) && \
    !defined(EIGEN_USE_BLAS)
    if constexpr (!std::decay_t<Target>::IsRowMajor && !Left::IsRowMajor &&
                  !Right::IsRowMajor) {
        if (out.rows() == 64 && out.cols() == 64 && left.rows() == 64 &&
            left.cols() == 64 && right.rows() == 64 && right.cols() == 64 &&
            out.innerStride() == 1 && out.outerStride() >= 64 &&
            left.innerStride() == 1 && left.outerStride() == 64 &&
            right.innerStride() == 1 && right.outerStride() == 64 &&
            wideTileProductAvailable()) {
            subtractFullTileWide<TransposeRight>(
                out.data(), out.outerStride(), left.data(), right.data());
            return;
        }
    }
#endif
    if constexpr (TransposeRight)
        out.noalias() -= left * right.transpose();
    else
        out.noalias() -= left * right;
}

}  // namespace gpr::linalg::canonical
