// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_LINALG_SCALAR_GEBP_KERNEL_H_
#define GPR_LINALG_SCALAR_GEBP_KERNEL_H_

// Eigen's matrix products, its triangular solves with a matrix right-hand
// side, its blocked Cholesky factor and its rank updates all run their inner
// products in gebp_kernel. Under EIGEN_DONT_VECTORIZE the double kernel holds
// one row by four columns of the result in scalars. This specialization keeps
// that kernel's arithmetic on every entry and holds the four columns of a
// panel in one vector, or the eight columns of two panels where the processor
// has AVX-512 and the call has kWideDepth steps:
//  - within a call, the even and odd steps of the depth peeled to a multiple
//    of eight accumulate separately from +0, are added, and the remaining
//    steps follow in order;
//  - the last cols % 4 columns accumulate every step in one sum from +0;
//  - each product and each sum rounds on its own, and the entry becomes
//    acc * alpha + entry.
// Lanes never mix, so every entry takes the bits of Eigen's scalar kernel. A
// NaN entry is a NaN in both, with a sign and a payload of its own.
// An explicit specialization must precede every use, so meson.build forces
// this header ahead of each translation unit compiled with gpridge_args.
// tests/gpr/linalg/ScalarGebpKernelTest.cpp compares it with Eigen's kernel.

#if defined(__cplusplus) && __has_include(<Eigen/Core>)

#include <Eigen/Core>

#if defined(EIGEN_DONT_VECTORIZE) && EIGEN_WORLD_VERSION == 3 && \
    EIGEN_MAJOR_VERSION == 4 && (defined(__GNUC__) || defined(__clang__))

#include <cstring>
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__) && \
    !defined(__NVCC__)
#include <immintrin.h>
#endif

#define GPR_SCALAR_GEBP_KERNEL 1

#if defined(__has_builtin) && !defined(__CUDACC__) && !defined(__NVCC__)
#if __has_builtin(__builtin_shufflevector)
#define GPR_SCALAR_GEBP_SHUFFLES 1
#endif
#endif
#ifndef GPR_SCALAR_GEBP_SHUFFLES
#define GPR_SCALAR_GEBP_SHUFFLES 0
#endif

namespace Eigen {
namespace internal {
namespace gpr_scalar_gebp {

typedef double Lanes4 __attribute__((vector_size(32)));

// Steps of depth from which eight columns in one register are faster than two
// panels of four. A shorter call spends its time on writing the result, and
// the inner updates of a triangular solve have four steps.
constexpr Index kWideDepth = 32;

// Rows [i, i + Rows) of the four-column panel at blB.
template <int Rows, typename DataMapper>
EIGEN_ALWAYS_INLINE void panelRows(const DataMapper& res, const double* blockA,
                                   const double* blB, double alpha, Index i,
                                   Index j2, Index strideA, Index offsetA,
                                   Index peeled_kc, Index depth)
{
    const double* blA[Rows];
    Lanes4 C[Rows], D[Rows];
    for (int r = 0; r < Rows; ++r) {
        blA[r] = &blockA[(i + r) * strideA + offsetA];
        C[r] = Lanes4{0.0, 0.0, 0.0, 0.0};
        D[r] = Lanes4{0.0, 0.0, 0.0, 0.0};
    }
    for (Index k = 0; k < peeled_kc; k += 2) {
        Lanes4 b0, b1;
        std::memcpy(&b0, &blB[4 * k], sizeof(b0));
        std::memcpy(&b1, &blB[4 * (k + 1)], sizeof(b1));
        for (int r = 0; r < Rows; ++r) {
            const Lanes4 t0 = blA[r][k] * b0;
            C[r] = C[r] + t0;
            const Lanes4 t1 = blA[r][k + 1] * b1;
            D[r] = D[r] + t1;
        }
    }
    for (int r = 0; r < Rows; ++r)
        C[r] = C[r] + D[r];
    for (Index k = peeled_kc; k < depth; ++k) {
        Lanes4 b;
        std::memcpy(&b, &blB[4 * k], sizeof(b));
        for (int r = 0; r < Rows; ++r) {
            const Lanes4 t = blA[r][k] * b;
            C[r] = C[r] + t;
        }
    }
#if GPR_SCALAR_GEBP_SHUFFLES
    if constexpr (Rows == 4) {
        // The entries of a column are contiguous: turn the rows into columns.
        for (int r = 0; r < Rows; ++r)
            C[r] = C[r] * alpha;
        const Lanes4 even01 = __builtin_shufflevector(C[0], C[1], 0, 4, 2, 6);
        const Lanes4 odd01 = __builtin_shufflevector(C[0], C[1], 1, 5, 3, 7);
        const Lanes4 even23 = __builtin_shufflevector(C[2], C[3], 0, 4, 2, 6);
        const Lanes4 odd23 = __builtin_shufflevector(C[2], C[3], 1, 5, 3, 7);
        const Lanes4 columns[4] = {
            __builtin_shufflevector(even01, even23, 0, 1, 4, 5),
            __builtin_shufflevector(odd01, odd23, 0, 1, 4, 5),
            __builtin_shufflevector(even01, even23, 2, 3, 6, 7),
            __builtin_shufflevector(odd01, odd23, 2, 3, 6, 7)};
        for (int c = 0; c < 4; ++c) {
            double* entries = &res(i, j2 + c);
            Lanes4 sum;
            std::memcpy(&sum, entries, sizeof(sum));
            sum = columns[c] + sum;
            std::memcpy(entries, &sum, sizeof(sum));
        }
        return;
    }
#endif
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < 4; ++c) {
            double& entry = res(i + r, j2 + c);
            const double scaled = C[r][c] * alpha;
            entry = scaled + entry;
        }
    }
}

// Rows [i, i + Rows) of column j, one of the last cols % 4.
template <int Rows, typename DataMapper>
EIGEN_ALWAYS_INLINE void columnRows(const DataMapper& res, const double* blockA,
                                    const double* blB, double alpha, Index i,
                                    Index j, Index strideA, Index offsetA,
                                    Index depth)
{
    const double* blA[Rows];
    double C[Rows];
    for (int r = 0; r < Rows; ++r) {
        blA[r] = &blockA[(i + r) * strideA + offsetA];
        C[r] = 0.0;
    }
    for (Index k = 0; k < depth; ++k) {
        for (int r = 0; r < Rows; ++r) {
            const double t = blA[r][k] * blB[k];
            C[r] = C[r] + t;
        }
    }
    for (int r = 0; r < Rows; ++r) {
        double& entry = res(i + r, j);
        const double scaled = C[r] * alpha;
        entry = scaled + entry;
    }
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__) && \
    !defined(__NVCC__)
inline bool processorHasAvx512()
{
    static const bool supported = __builtin_cpu_supports("avx512f");
    return supported;
}

// Turns eight rows of eight columns into eight columns of eight rows.
__attribute__((target("avx512f"))) inline void rowsToColumns(__m512d (&m)[8])
{
    const __m512d even01 = _mm512_unpacklo_pd(m[0], m[1]);
    const __m512d odd01 = _mm512_unpackhi_pd(m[0], m[1]);
    const __m512d even23 = _mm512_unpacklo_pd(m[2], m[3]);
    const __m512d odd23 = _mm512_unpackhi_pd(m[2], m[3]);
    const __m512d even45 = _mm512_unpacklo_pd(m[4], m[5]);
    const __m512d odd45 = _mm512_unpackhi_pd(m[4], m[5]);
    const __m512d even67 = _mm512_unpacklo_pd(m[6], m[7]);
    const __m512d odd67 = _mm512_unpackhi_pd(m[6], m[7]);
    // Two columns each: rows 0 to 3 above, rows 4 to 7 below.
    const __m512d top04 = _mm512_shuffle_f64x2(even01, even23, 0x88);
    const __m512d top26 = _mm512_shuffle_f64x2(even01, even23, 0xdd);
    const __m512d top15 = _mm512_shuffle_f64x2(odd01, odd23, 0x88);
    const __m512d top37 = _mm512_shuffle_f64x2(odd01, odd23, 0xdd);
    const __m512d low04 = _mm512_shuffle_f64x2(even45, even67, 0x88);
    const __m512d low26 = _mm512_shuffle_f64x2(even45, even67, 0xdd);
    const __m512d low15 = _mm512_shuffle_f64x2(odd45, odd67, 0x88);
    const __m512d low37 = _mm512_shuffle_f64x2(odd45, odd67, 0xdd);
    m[0] = _mm512_shuffle_f64x2(top04, low04, 0x88);
    m[1] = _mm512_shuffle_f64x2(top15, low15, 0x88);
    m[2] = _mm512_shuffle_f64x2(top26, low26, 0x88);
    m[3] = _mm512_shuffle_f64x2(top37, low37, 0x88);
    m[4] = _mm512_shuffle_f64x2(top04, low04, 0xdd);
    m[5] = _mm512_shuffle_f64x2(top15, low15, 0xdd);
    m[6] = _mm512_shuffle_f64x2(top26, low26, 0xdd);
    m[7] = _mm512_shuffle_f64x2(top37, low37, 0xdd);
}

template <int Rows, typename DataMapper>
__attribute__((target("avx512f"))) inline void panelRows8Avx512(
    const DataMapper& res, const double* blockA, const double* blB0,
    const double* blB1, double alpha, Index i, Index j2, Index strideA,
    Index offsetA, Index peeled_kc, Index depth)
{
    const double* blA[Rows];
    __m512d C[Rows], D[Rows];
    for (int r = 0; r < Rows; ++r) {
        blA[r] = &blockA[(i + r) * strideA + offsetA];
        C[r] = _mm512_setzero_pd();
        D[r] = _mm512_setzero_pd();
    }
    for (Index k = 0; k < peeled_kc; k += 2) {
        const __m512d b0 = _mm512_insertf64x4(
            _mm512_castpd256_pd512(_mm256_loadu_pd(&blB0[4 * k])),
            _mm256_loadu_pd(&blB1[4 * k]), 1);
        const __m512d b1 = _mm512_insertf64x4(
            _mm512_castpd256_pd512(_mm256_loadu_pd(&blB0[4 * (k + 1)])),
            _mm256_loadu_pd(&blB1[4 * (k + 1)]), 1);
        for (int r = 0; r < Rows; ++r) {
            const __m512d a0 = _mm512_set1_pd(blA[r][k]);
            C[r] = _mm512_add_pd(C[r], _mm512_mul_pd(a0, b0));
            const __m512d a1 = _mm512_set1_pd(blA[r][k + 1]);
            D[r] = _mm512_add_pd(D[r], _mm512_mul_pd(a1, b1));
        }
    }
    for (int r = 0; r < Rows; ++r)
        C[r] = _mm512_add_pd(C[r], D[r]);
    for (Index k = peeled_kc; k < depth; ++k) {
        const __m512d b = _mm512_insertf64x4(
            _mm512_castpd256_pd512(_mm256_loadu_pd(&blB0[4 * k])),
            _mm256_loadu_pd(&blB1[4 * k]), 1);
        for (int r = 0; r < Rows; ++r) {
            const __m512d a = _mm512_set1_pd(blA[r][k]);
            C[r] = _mm512_add_pd(C[r], _mm512_mul_pd(a, b));
        }
    }
    if constexpr (Rows == 8) {
        const __m512d scale = _mm512_set1_pd(alpha);
        for (int r = 0; r < Rows; ++r)
            C[r] = _mm512_mul_pd(C[r], scale);
        rowsToColumns(C);
        for (int c = 0; c < 8; ++c) {
            double* entries = &res(i, j2 + c);
            _mm512_storeu_pd(entries,
                             _mm512_add_pd(C[c], _mm512_loadu_pd(entries)));
        }
        return;
    }
    for (int r = 0; r < Rows; ++r) {
        alignas(64) double vals[8];
        _mm512_store_pd(vals, C[r]);
        for (int c = 0; c < 8; ++c) {
            double& entry = res(i + r, j2 + c);
            const double scaled = vals[c] * alpha;
            entry = scaled + entry;
        }
    }
}

template <typename DataMapper>
EIGEN_DONT_INLINE __attribute__((target("avx512f"))) void runPanels8Avx512(
    const DataMapper& res, const double* blockA, const double* blockB,
    Index rows, Index depth, Index packet_cols8, double alpha, Index strideA,
    Index strideB, Index offsetA, Index offsetB, Index peeled_kc)
{
    constexpr int kRows = 8;
    const Index peeled_rows = (rows / kRows) * kRows;
    for (Index j2 = 0; j2 < packet_cols8; j2 += 8) {
        const double* blB0 = &blockB[j2 * strideB + offsetB * 4];
        const double* blB1 = &blockB[(j2 + 4) * strideB + offsetB * 4];
        Index i = 0;
        for (; i < peeled_rows; i += kRows)
            panelRows8Avx512<kRows>(res, blockA, blB0, blB1, alpha, i, j2,
                                    strideA, offsetA, peeled_kc, depth);
        if (i + 4 <= rows) {
            panelRows8Avx512<4>(res, blockA, blB0, blB1, alpha, i, j2, strideA,
                                offsetA, peeled_kc, depth);
            i += 4;
        }
        for (; i < rows; ++i)
            panelRows8Avx512<1>(res, blockA, blB0, blB1, alpha, i, j2, strideA,
                                offsetA, peeled_kc, depth);
    }
}
#endif

}  // namespace gpr_scalar_gebp

// Conjugation is the identity on double, so all four flags share the kernel.
template <bool ConjugateLhs, bool ConjugateRhs>
struct gebp_kernel<double, double, Index,
                   blas_data_mapper<double, Index, ColMajor, Unaligned, 1>, 1,
                   4, ConjugateLhs, ConjugateRhs> {
    typedef blas_data_mapper<double, Index, ColMajor, Unaligned, 1> DataMapper;

    EIGEN_DONT_INLINE
    void operator()(const DataMapper& res, const double* blockA,
                    const double* blockB, Index rows, Index depth, Index cols,
                    double alpha, Index strideA = -1, Index strideB = -1,
                    Index offsetA = 0, Index offsetB = 0)
    {
        using gpr_scalar_gebp::columnRows;
        using gpr_scalar_gebp::panelRows;
        if (strideA == -1) strideA = depth;
        if (strideB == -1) strideB = depth;
        const Index packet_cols4 = (cols / 4) * 4;
        const Index peeled_kc = depth & ~Index(7);
        constexpr int kRows = 4;
        const Index peeled_rows = (rows / kRows) * kRows;
        Index j2 = 0;

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__) && \
    !defined(__NVCC__)
        if (depth >= gpr_scalar_gebp::kWideDepth && cols >= 8 &&
            gpr_scalar_gebp::processorHasAvx512()) {
            const Index packet_cols8 = (cols / 8) * 8;
            gpr_scalar_gebp::runPanels8Avx512(
                res, blockA, blockB, rows, depth, packet_cols8, alpha, strideA,
                strideB, offsetA, offsetB, peeled_kc);
            j2 = packet_cols8;
        }
#endif

        for (; j2 < packet_cols4; j2 += 4) {
            const double* blB = &blockB[j2 * strideB + offsetB * 4];
            Index i = 0;
            for (; i < peeled_rows; i += kRows)
                panelRows<kRows>(res, blockA, blB, alpha, i, j2, strideA,
                                 offsetA, peeled_kc, depth);
            for (; i < rows; ++i)
                panelRows<1>(res, blockA, blB, alpha, i, j2, strideA, offsetA,
                             peeled_kc, depth);
        }

        for (; j2 < cols; ++j2) {
            const double* blB = &blockB[j2 * strideB + offsetB];
            Index i = 0;
            for (; i < peeled_rows; i += kRows)
                columnRows<kRows>(res, blockA, blB, alpha, i, j2, strideA,
                                  offsetA, depth);
            for (; i < rows; ++i)
                columnRows<1>(res, blockA, blB, alpha, i, j2, strideA, offsetA,
                              depth);
        }
    }
};

}  // namespace internal
}  // namespace Eigen

#endif
#endif

#endif  // GPR_LINALG_SCALAR_GEBP_KERNEL_H_
