// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <type_traits>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(EIGEN_USE_BLAS) && \
    ((defined(EIGEN_VECTORIZE_FMA) && !defined(EIGEN_VECTORIZE_AVX512)) ||  \
     (defined(EIGEN_DONT_VECTORIZE) && defined(GPR_SCALAR_GEBP_KERNEL)))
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
#elif defined(__x86_64__) && defined(__GNUC__) &&                       \
    defined(EIGEN_DONT_VECTORIZE) && defined(GPR_SCALAR_GEBP_KERNEL) && \
    !defined(EIGEN_USE_BLAS)
    static const bool available = __builtin_cpu_supports("avx512f");
    return available;
#else
    return false;
#endif
}

#if defined(__x86_64__) && defined(__GNUC__) &&                         \
    defined(EIGEN_VECTORIZE_FMA) && !defined(EIGEN_VECTORIZE_AVX512) && \
    !defined(EIGEN_USE_BLAS)
/// Reuse each left vector across eight independent output columns. The
/// inner index remains ascending for each output entry.
template <bool TransposeRight, int RowVectors>
__attribute__((target("avx512f,fma"))) inline void subtractFullTileRowsWide(
    double* out, std::ptrdiff_t out_stride, const double* left,
    const double* right, int first_row)
{
    for (int j = 0; j < 64; j += 8) {
        __m512d sums[8][RowVectors];
#pragma GCC unroll 8
        for (int column = 0; column < 8; ++column)
#pragma GCC unroll 3
            for (int row = 0; row < RowVectors; ++row)
                sums[column][row] = _mm512_setzero_pd();
        for (int k = 0; k < 64; ++k) {
            __m512d a[RowVectors];
#pragma GCC unroll 3
            for (int row = 0; row < RowVectors; ++row)
                a[row] = _mm512_loadu_pd(left + first_row + 8 * row + 64 * k);
            const double* b =
                right + (TransposeRight ? j + 64 * k : k + 64 * j);
            constexpr int stride = TransposeRight ? 1 : 64;
#pragma GCC unroll 8
            for (int column = 0; column < 8; ++column) {
                const __m512d value = _mm512_set1_pd(b[column * stride]);
#pragma GCC unroll 3
                for (int row = 0; row < RowVectors; ++row)
                    sums[column][row] =
                        _mm512_fmadd_pd(a[row], value, sums[column][row]);
            }
        }
#pragma GCC unroll 8
        for (int column = 0; column < 8; ++column) {
#pragma GCC unroll 3
            for (int row = 0; row < RowVectors; ++row) {
                const int i = first_row + 8 * row;
                double* c = out + i + out_stride * (j + column);
                const __m512d value =
                    _mm512_sub_pd(_mm512_loadu_pd(c), sums[column][row]);
                _mm512_mask_storeu_pd(c, i == 56 ? 0x0f : 0xff, value);
            }
        }
    }
}

/// Match the four-lane Eigen GEMM order: rows 0..59 accumulate ascending
/// inner indices; rows 60..63 accumulate even and odd indices separately,
/// then add those sums. Vector lanes always hold independent output rows.
template <bool TransposeRight>
__attribute__((target("avx512f,fma"))) inline void subtractFullTileWide(
    double* out, std::ptrdiff_t out_stride, const double* left,
    const double* right)
{
    subtractFullTileRowsWide<TransposeRight, 3>(out, out_stride, left, right,
                                                0);
    subtractFullTileRowsWide<TransposeRight, 3>(out, out_stride, left, right,
                                                24);
    subtractFullTileRowsWide<TransposeRight, 2>(out, out_stride, left, right,
                                                48);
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
#elif defined(__x86_64__) && defined(__GNUC__) &&                       \
    defined(EIGEN_DONT_VECTORIZE) && defined(GPR_SCALAR_GEBP_KERNEL) && \
    !defined(EIGEN_USE_BLAS)
/// Match ScalarGebpKernel bit-for-bit on 64x64 full tiles (peeled_kc = 64,
/// packet_cols4 = 64): each (i, j) accumulates even and odd k steps
/// separately with non-fused multiply and add, sums even + odd, multiplies by
/// -1.0, and adds out(i, j). Vector lanes hold independent output rows. The
/// match covers numbers, infinities and signed zeros. A NaN stays a NaN, but
/// its sign and payload depend on the vector width. The operands stay
/// unpacked, so their columns lie 512 bytes apart and share few cache sets.
/// Eight lanes make up for that, four do not: a processor without AVX-512
/// takes the packed kernel.
template <bool TransposeRight>
__attribute__((target("avx512f"))) void subtractFullTileScalarAvx512(
    double* out, std::ptrdiff_t out_stride, const double* left,
    const double* right)
{
    const __m512d neg_one = _mm512_set1_pd(-1.0);
    for (int first_row = 0; first_row < 64; first_row += 16) {
        for (int j = 0; j < 64; j += 4) {
            __m512d even[4][2];
            __m512d odd[4][2];
#pragma GCC unroll 4
            for (int col = 0; col < 4; ++col) {
                even[col][0] = _mm512_setzero_pd();
                even[col][1] = _mm512_setzero_pd();
                odd[col][0] = _mm512_setzero_pd();
                odd[col][1] = _mm512_setzero_pd();
            }
            for (int k = 0; k < 64; k += 2) {
                const __m512d ae0 = _mm512_loadu_pd(left + first_row + 64 * k);
                const __m512d ae1 =
                    _mm512_loadu_pd(left + first_row + 8 + 64 * k);
                const __m512d ao0 =
                    _mm512_loadu_pd(left + first_row + 64 * (k + 1));
                const __m512d ao1 =
                    _mm512_loadu_pd(left + first_row + 8 + 64 * (k + 1));
                const double* be_ptr =
                    right + (TransposeRight ? j + 64 * k : k + 64 * j);
                constexpr int col_stride = TransposeRight ? 1 : 64;
                constexpr int next_k = TransposeRight ? 64 : 1;
#pragma GCC unroll 4
                for (int col = 0; col < 4; ++col) {
                    const double* b = be_ptr + col * col_stride;
                    const __m512d be = _mm512_set1_pd(b[0]);
                    const __m512d bo = _mm512_set1_pd(b[next_k]);
                    even[col][0] =
                        _mm512_add_pd(even[col][0], _mm512_mul_pd(ae0, be));
                    even[col][1] =
                        _mm512_add_pd(even[col][1], _mm512_mul_pd(ae1, be));
                    odd[col][0] =
                        _mm512_add_pd(odd[col][0], _mm512_mul_pd(ao0, bo));
                    odd[col][1] =
                        _mm512_add_pd(odd[col][1], _mm512_mul_pd(ao1, bo));
                }
            }
#pragma GCC unroll 4
            for (int col = 0; col < 4; ++col) {
                double* c0 = out + first_row + out_stride * (j + col);
                double* c1 = c0 + 8;
                const __m512d s0 = _mm512_mul_pd(
                    _mm512_add_pd(even[col][0], odd[col][0]), neg_one);
                const __m512d s1 = _mm512_mul_pd(
                    _mm512_add_pd(even[col][1], odd[col][1]), neg_one);
                _mm512_storeu_pd(c0, _mm512_add_pd(s0, _mm512_loadu_pd(c0)));
                _mm512_storeu_pd(c1, _mm512_add_pd(s1, _mm512_loadu_pd(c1)));
            }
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
            subtractFullTileWide<TransposeRight>(out.data(), out.outerStride(),
                                                 left.data(), right.data());
            return;
        }
    }
#elif defined(__x86_64__) && defined(__GNUC__) &&                       \
    defined(EIGEN_DONT_VECTORIZE) && defined(GPR_SCALAR_GEBP_KERNEL) && \
    !defined(EIGEN_USE_BLAS)
    if constexpr (!std::decay_t<Target>::IsRowMajor && !Left::IsRowMajor &&
                  !Right::IsRowMajor) {
        if (out.rows() == 64 && out.cols() == 64 && left.rows() == 64 &&
            left.cols() == 64 && right.rows() == 64 && right.cols() == 64 &&
            out.innerStride() == 1 && out.outerStride() >= 64 &&
            left.innerStride() == 1 && left.outerStride() == 64 &&
            right.innerStride() == 1 && right.outerStride() == 64 &&
            wideTileProductAvailable()) {
            subtractFullTileScalarAvx512<TransposeRight>(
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
