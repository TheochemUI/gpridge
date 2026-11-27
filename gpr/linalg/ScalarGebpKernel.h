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
// panel in one vector:
//  - within a call, the even and odd steps of the depth peeled to a multiple
//    of eight accumulate separately from +0, are added, and the remaining
//    steps follow in order;
//  - the last cols % 4 columns accumulate every step in one sum from +0;
//  - each product and each sum rounds on its own, and the entry becomes
//    acc * alpha + entry.
// Lanes never mix, so every entry takes the bits of Eigen's scalar kernel.
// An explicit specialization must precede every use, so meson.build forces
// this header ahead of each translation unit compiled with gpr_optim_args.
// tests/gpr/linalg/ScalarGebpKernelTest.cpp compares it with Eigen's kernel.

#if defined(__cplusplus) && __has_include(<Eigen/Core>)

#include <Eigen/Core>

#if defined(EIGEN_DONT_VECTORIZE) && EIGEN_WORLD_VERSION == 3 && \
    EIGEN_MAJOR_VERSION == 4 && (defined(__GNUC__) || defined(__clang__))

#include <cstring>

#define GPR_SCALAR_GEBP_KERNEL 1

namespace Eigen {
namespace internal {
namespace gpr_scalar_gebp {

typedef double Lanes4 __attribute__((vector_size(32)));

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
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < 4; ++c) {
            double& entry = res(i + r, j2 + c);
            const double scaled = C[r][c] * alpha;
            entry = scaled + entry;
        }
    }
}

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
        using gpr_scalar_gebp::panelRows;
        if (strideA == -1) strideA = depth;
        if (strideB == -1) strideB = depth;
        const Index packet_cols4 = (cols / 4) * 4;
        const Index peeled_kc = depth & ~Index(7);
        constexpr int kRows = 4;
        const Index peeled_rows = (rows / kRows) * kRows;

        for (Index j2 = 0; j2 < packet_cols4; j2 += 4) {
            const double* blB = &blockB[j2 * strideB + offsetB * 4];
            Index i = 0;
            for (; i < peeled_rows; i += kRows)
                panelRows<kRows>(res, blockA, blB, alpha, i, j2, strideA,
                                 offsetA, peeled_kc, depth);
            for (; i < rows; ++i)
                panelRows<1>(res, blockA, blB, alpha, i, j2, strideA, offsetA,
                             peeled_kc, depth);
        }

        for (Index j2 = packet_cols4; j2 < cols; ++j2) {
            const double* blB = &blockB[j2 * strideB + offsetB];
            for (Index i = 0; i < rows; ++i) {
                const double* blA = &blockA[i * strideA + offsetA];
                double C0 = 0.0;
                for (Index k = 0; k < depth; ++k) {
                    const double t = blA[k] * blB[k];
                    C0 = C0 + t;
                }
                double& entry = res(i, j2);
                const double scaled = C0 * alpha;
                entry = scaled + entry;
            }
        }
    }
};

}  // namespace internal
}  // namespace Eigen

#endif
#endif

#endif  // GPR_LINALG_SCALAR_GEBP_KERNEL_H_
