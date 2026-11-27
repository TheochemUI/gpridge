// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <cstddef>

#if defined(_WIN32)
#ifdef GPR_CANONICAL_TILES_BUILD
#define GPR_TILE_API __declspec(dllexport)
#else
#define GPR_TILE_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define GPR_TILE_API __attribute__((visibility("default")))
#else
#define GPR_TILE_API
#endif

namespace gpr::linalg::portable_tiles {

// Only scalar buffers cross this boundary. The library's private Eigen
// instantiations use compiled kernels independently of the caller's BLAS
// configuration and cannot interpose on its decompositions.
/// Whether full packed operands can update a strided result in place
/// with the same arithmetic as a packed result.
GPR_TILE_API bool fullTileInPlaceAvailable() noexcept;

GPR_TILE_API void subtract(double* out, std::ptrdiff_t out_stride,
                           const double* left, std::ptrdiff_t left_stride,
                           const double* right, std::ptrdiff_t right_stride,
                           std::ptrdiff_t rows, std::ptrdiff_t columns,
                           std::ptrdiff_t depth, bool transpose_right);

// Gram, factor and solve operands are contiguous, column-major and 64-byte
// aligned.
GPR_TILE_API void addTransposeProduct(double* out, const double* left,
                                      const double* right, std::ptrdiff_t rows,
                                      std::ptrdiff_t columns,
                                      std::ptrdiff_t depth);

GPR_TILE_API bool factorLower(double* matrix, std::ptrdiff_t order);
GPR_TILE_API void solveLeft(const double* factor, double* rhs,
                            std::ptrdiff_t order, std::ptrdiff_t columns,
                            bool lower);
GPR_TILE_API void solveRightUpper(const double* factor, double* rhs,
                                  std::ptrdiff_t rows, std::ptrdiff_t order);

/// Runs item(item_context, 0) .. item(item_context, count - 1) and returns
/// when all have finished. Items write disjoint memory, so they may run in
/// any order and on any thread.
using ParallelItems = void (*)(void* context, std::ptrdiff_t count,
                               void (*item)(void*, std::ptrdiff_t),
                               void* item_context);

// Strided column-major kernels. The lower triangle is the only part of a
// factor that is read or written. The product order is Eigen's blocked
// product compiled into this library, which does not follow a BLAS kernel.
// With a runner, the independent blocks of that product run as items: the
// row and column partitions Eigen's kernels see are the ones of the serial
// call, so every entry is bit-identical to the run without a runner.
GPR_TILE_API bool factorLowerGeneral(double* matrix, std::ptrdiff_t stride,
                                     std::ptrdiff_t order,
                                     ParallelItems run = nullptr,
                                     void* run_context = nullptr);
GPR_TILE_API void solveLeftGeneral(const double* factor,
                                   std::ptrdiff_t factor_stride,
                                   bool lower_factor, double* rhs,
                                   std::ptrdiff_t rhs_stride,
                                   std::ptrdiff_t order, std::ptrdiff_t columns,
                                   ParallelItems run = nullptr,
                                   void* run_context = nullptr);
/// Solves for one right-hand side held as a vector. Eigen picks its
/// triangular-solve kernel from the compile-time shape of the right-hand
/// side: a vector runs the matrix-vector sweep, a one-column matrix runs the
/// blocked matrix kernel, and the two round differently.
GPR_TILE_API void solveVectorGeneral(const double* factor,
                                     std::ptrdiff_t factor_stride,
                                     bool lower_factor, double* rhs,
                                     std::ptrdiff_t order);
GPR_TILE_API void assignTransposeGram(const double* b, std::ptrdiff_t b_stride,
                                      double* c, std::ptrdiff_t c_stride,
                                      std::ptrdiff_t order,
                                      ParallelItems run = nullptr,
                                      void* run_context = nullptr);
GPR_TILE_API void addMatrixProduct(double* out, std::ptrdiff_t out_stride,
                                   const double* left,
                                   std::ptrdiff_t left_stride,
                                   const double* right,
                                   std::ptrdiff_t right_stride,
                                   std::ptrdiff_t rows, std::ptrdiff_t columns,
                                   std::ptrdiff_t depth, double scale,
                                   bool transpose_left, bool transpose_right);

template <bool TransposeRight = false, class Target, class Left, class Right>
inline void subtractProduct(Target&& out, const Left& left, const Right& right)
{
    subtract(out.data(), out.outerStride(), left.data(), left.outerStride(),
             right.data(), right.outerStride(), out.rows(), out.cols(),
             left.cols(), TransposeRight);
}

}  // namespace gpr::linalg::portable_tiles

#undef GPR_TILE_API
