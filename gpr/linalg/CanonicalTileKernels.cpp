// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "CanonicalTileKernels.h"

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <type_traits>
#include <vector>

#include "TileProduct.h"

#if defined(EIGEN_USE_BLAS) || defined(EIGEN_USE_LAPACKE) || \
    defined(EIGEN_USE_MKL_ALL)
#error "Canonical tile kernels require private, compiled Eigen arithmetic"
#endif

#if defined(_OPENMP) || !defined(EIGEN_DONT_PARALLELIZE)
#error "Canonical tile kernels must compile without Eigen OpenMP dispatch"
#endif

namespace gpr::linalg::portable_tiles {
namespace {

using Index = Eigen::Index;
using Traits = Eigen::internal::gebp_traits<double, double>;
using DenseRef = Eigen::Ref<Eigen::MatrixXd>;
using DenseBlock = Eigen::Block<DenseRef, Eigen::Dynamic, Eigen::Dynamic>;

// Upper bound on the items one call splits into. The partitions below do
// not depend on the thread count, only on the operand shapes.
constexpr Index kMaxItems = 64;
// Narrower ranges re-read the triangle more often than they save.
constexpr Index kMinRangeBlocks = 4;
// Below this order Eigen's coefficient-based product can replace the
// blocked kernels, and that choice follows the operand shapes.
constexpr Index kMinParallelOrder = 48;

class Items {
public:
    Items(ParallelItems run, void* context) : run_(run), context_(context) { }

    [[nodiscard]] bool parallel() const noexcept
    {
        return run_ != nullptr;
    }

    template <class F>
    void operator()(Index count, F& fn) const
    {
        if (count <= 0) return;
        if (run_ == nullptr || count == 1) {
            for (Index i = 0; i < count; ++i)
                fn(i);
            return;
        }
        run_(
            context_, count,
            [](void* f, std::ptrdiff_t i) { (*static_cast<F*>(f))(i); }, &fn);
    }

private:
    ParallelItems run_;
    void* context_;
};

// Starts of ranges over extent entries: multiples of unit, the remainder
// folded into the last range, and no range shorter than two units unless
// the extent is. Eigen's packed kernels assign a row (column) its register
// block by its offset modulo mr (nr) and by the extent modulo mr (nr), and
// all block boundaries the blocking heuristic draws are multiples of those,
// so a range sees each entry with the micro-kernel of the full call.
std::vector<Index> alignedStarts(Index extent, Index unit)
{
    const Index units = extent / unit + (extent % unit != 0 ? 1 : 0);
    const Index per_range = std::max<Index>(
        kMinRangeBlocks, units / kMaxItems + (units % kMaxItems != 0 ? 1 : 0));
    const Index width = per_range * unit;
    std::vector<Index> starts;
    starts.push_back(0);
    if (width > 0 && width <= extent) {
        for (Index start = width; start <= extent - width; start += width)
            starts.push_back(start);
    }
    starts.push_back(extent);
    return starts;
}

// A21 := A21 L11^-T, the panel solve of Eigen's blocked LLT, on row ranges.
void solvePanelRows(const DenseBlock& A11, DenseBlock& A21, const Items& items)
{
    const auto solve = [&](auto&& rows) {
        A11.adjoint()
            .template triangularView<Eigen::Upper>()
            .template solveInPlace<Eigen::OnTheRight>(rows);
    };
    if (!items.parallel() || A21.rows() < 2 * kMinRangeBlocks * Traits::mr) {
        solve(A21);
        return;
    }
    const std::vector<Index> starts = alignedStarts(A21.rows(), Traits::mr);
    auto item = [&](Index i) {
        auto rows = A21.middleRows(starts[i], starts[i + 1] - starts[i]);
        solve(rows);
    };
    items(static_cast<Index>(starts.size()) - 1, item);
}

// A22 -= A21 A21^T on and below the diagonal. This is Eigen's
// general_matrix_matrix_triangular_product (Lower) for that call, with the
// same blocking, packing and kernel calls; the column blocks of its
// diagonal kernel, and the rectangle left of each row block, are items.
void rankUpdateLower(DenseBlock& A22, const DenseBlock& A21, const Items& items)
{
    namespace ei = Eigen::internal;
    using LhsMapper =
        ei::const_blas_data_mapper<double, Index, Eigen::ColMajor>;
    using RhsMapper =
        ei::const_blas_data_mapper<double, Index, Eigen::RowMajor>;
    using ResMapper = ei::blas_data_mapper<double, Index, Eigen::ColMajor,
                                           Eigen::Unaligned, 1>;
    using BufferMapper =
        ei::blas_data_mapper<double, Index, Eigen::ColMajor, Eigen::Unaligned>;
    using Aligned = std::vector<double, Eigen::aligned_allocator<double>>;
    enum {
        BlockSize = ei::meta_least_common_multiple<
            EIGEN_PLAIN_ENUM_MAX(Traits::mr, Traits::nr),
            EIGEN_PLAIN_ENUM_MIN(Traits::mr, Traits::nr)>::ret
    };

    const Index size = A22.cols();
    const Index depth = A21.cols();
    ei::gemm_blocking_space<Eigen::ColMajor, double, double, Eigen::Dynamic,
                            Eigen::Dynamic, Eigen::Dynamic>
        blocking(size, size, depth, 1, false);
    const Index kc = std::max<Index>(blocking.kc(), 1);
    Index mc = std::min(size, blocking.mc());
    if (mc > Traits::nr) mc = (mc / Traits::nr) * Traits::nr;
    if (mc < 1) mc = 1;

    const LhsMapper lhs(A21.data(), A21.outerStride());
    const RhsMapper rhs(A21.data(), A21.outerStride());
    const ResMapper res(A22.data(), A22.outerStride());
    ei::gemm_pack_lhs<double, Index, LhsMapper, Traits::mr, Traits::LhsProgress,
                      typename Traits::LhsPacket4Packing, Eigen::ColMajor>
        pack_lhs;
    ei::gemm_pack_rhs<double, Index, RhsMapper, Traits::nr, Eigen::RowMajor>
        pack_rhs;
    ei::gebp_kernel<double, double, Index, ResMapper, Traits::mr, Traits::nr,
                    false, false>
        gebp;
    ei::gebp_kernel<double, double, Index, BufferMapper, Traits::mr, Traits::nr,
                    false, false>
        gebp_buffer;
    const double alpha = -1.0;

    const Index row_blocks = size / mc + (size % mc != 0 ? 1 : 0);
    Aligned blockB(static_cast<std::size_t>(kc) *
                   static_cast<std::size_t>(size));
    Aligned blockA(static_cast<std::size_t>(kc) * static_cast<std::size_t>(mc) *
                   static_cast<std::size_t>(row_blocks));
    struct Task {
        Index i2, mc, j;  // j < 0: the rectangle left of the row block
    };
    std::vector<Task> tasks;

    for (Index k2 = 0; k2 < depth;) {
        const Index actual_kc = std::min(kc, depth - k2);
        pack_rhs(blockB.data(), rhs.getSubMapper(k2, 0), actual_kc, size);
        tasks.clear();
        for (Index b = 0; b < row_blocks; ++b) {
            const Index i2 = b * mc;
            const Index actual_mc = std::min(mc, size - i2);
            pack_lhs(blockA.data() + static_cast<std::size_t>(b) *
                                         static_cast<std::size_t>(kc) *
                                         static_cast<std::size_t>(mc),
                     lhs.getSubMapper(i2, k2), actual_kc, actual_mc);
            if (i2 > 0) tasks.push_back({i2, actual_mc, -1});
            for (Index j = 0; j < actual_mc; j += BlockSize)
                tasks.push_back({i2, actual_mc, j});
        }
        auto item = [&](Index t) {
            const Task& task = tasks[static_cast<std::size_t>(t)];
            const double* packed_a =
                blockA.data() + static_cast<std::size_t>(task.i2 / mc) *
                                    static_cast<std::size_t>(kc) *
                                    static_cast<std::size_t>(mc);
            if (task.j < 0) {
                gebp(res.getSubMapper(task.i2, 0), packed_a, blockB.data(),
                     task.mc, actual_kc, std::min(size, task.i2), alpha, -1, -1,
                     0, 0);
                return;
            }
            // tribb_kernel, one column block of the diagonal block.
            const Index j = task.j;
            const Index width = std::min<Index>(BlockSize, task.mc - j);
            const double* actual_b = blockB.data() +
                                     static_cast<std::size_t>(actual_kc) *
                                         static_cast<std::size_t>(task.i2) +
                                     static_cast<std::size_t>(j) *
                                         static_cast<std::size_t>(actual_kc);
            const ResMapper diagonal = res.getSubMapper(task.i2, task.i2);
            Eigen::Matrix<double, BlockSize, BlockSize, Eigen::ColMajor> buffer;
            buffer.setZero();
            gebp_buffer(BufferMapper(buffer.data(), BlockSize),
                        packed_a + static_cast<std::size_t>(actual_kc) *
                                       static_cast<std::size_t>(j),
                        actual_b, width, actual_kc, width, alpha, -1, -1, 0, 0);
            for (Index j1 = 0; j1 < width; ++j1) {
                auto r = diagonal.getLinearMapper(j, j + j1);
                for (Index i1 = j1; i1 < width; ++i1)
                    r(i1) += buffer(i1, j1);
            }
            const Index i = j + width;
            gebp(diagonal.getSubMapper(i, j),
                 packed_a + static_cast<std::size_t>(actual_kc) *
                                static_cast<std::size_t>(i),
                 actual_b, task.mc - i, actual_kc, width, alpha, -1, -1, 0, 0);
        };
        items(static_cast<Index>(tasks.size()), item);
        k2 += actual_kc;
    }
}

// Eigen's llt_inplace<double, Lower>::blocked on the same matrix type.
Index blockedLowerLLT(DenseRef& m, const Items& items)
{
    using Llt = Eigen::internal::llt_inplace<double, Eigen::Lower>;
    const Index size = m.rows();
    if (size < 32) return Llt::unblocked(m);

    Index blockSize = size / 8;
    blockSize = (blockSize / 16) * 16;
    blockSize = std::min(std::max(blockSize, Index(8)), Index(128));

    for (Index k = 0; k < size;) {
        const Index bs = std::min(blockSize, size - k);
        const Index rs = size - k - bs;
        DenseBlock A11(m, k, k, bs, bs);
        DenseBlock A21(m, k + bs, k, rs, bs);
        DenseBlock A22(m, k + bs, k + bs, rs, rs);

        const Index ret = Llt::unblocked(A11);
        if (ret >= 0) return k + ret;
        if (rs > 0) solvePanelRows(A11, A21, items);
        if (rs > 0) rankUpdateLower(A22, A21, items);
        k += bs;
    }
    return -1;
}

template <class Triangular, class Rhs>
void solveColumns(const Triangular& triangular, Rhs& result, const Items& items)
{
    if (!items.parallel() || triangular.rows() < kMinParallelOrder ||
        result.cols() < 2 * kMinRangeBlocks * Traits::nr) {
        triangular.solveInPlace(result);
        return;
    }
    const std::vector<Index> starts = alignedStarts(result.cols(), Traits::nr);
    auto item = [&](Index i) {
        auto columns = result.middleCols(starts[i], starts[i + 1] - starts[i]);
        triangular.solveInPlace(columns);
    };
    items(static_cast<Index>(starts.size()) - 1, item);
}

}  // namespace

bool fullTileInPlaceAvailable() noexcept
{
    return canonical::wideTileProductAvailable();
}

void subtract(double* out, std::ptrdiff_t out_stride, const double* left,
              std::ptrdiff_t left_stride, const double* right,
              std::ptrdiff_t right_stride, std::ptrdiff_t rows,
              std::ptrdiff_t columns, std::ptrdiff_t depth,
              bool transpose_right)
{
    using Stride = Eigen::OuterStride<>;
    using ConstMap = Eigen::Map<const Eigen::MatrixXd, 0, Stride>;
    Eigen::Map<Eigen::MatrixXd, 0, Stride> result(out, rows, columns,
                                                  Stride(out_stride));
    const ConstMap a(left, rows, depth, Stride(left_stride));
    if (transpose_right) {
        const ConstMap b(right, columns, depth, Stride(right_stride));
        canonical::subtractTileProduct<true>(result, a, b);
    } else {
        const ConstMap b(right, depth, columns, Stride(right_stride));
        canonical::subtractTileProduct(result, a, b);
    }
}

void addTransposeProduct(double* out, const double* left, const double* right,
                         std::ptrdiff_t rows, std::ptrdiff_t columns,
                         std::ptrdiff_t depth)
{
    using ConstMap = Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64>;
    Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64> result(out, rows, columns);
    const ConstMap a(left, depth, rows), b(right, depth, columns);
    result.noalias() += a.transpose() * b;
}

bool factorLower(double* matrix, std::ptrdiff_t order)
{
    Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64> block(matrix, order, order);
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> factor(block);
    return factor.info() == Eigen::Success;
}

void solveLeft(const double* factor, double* rhs, std::ptrdiff_t order,
               std::ptrdiff_t columns, bool lower)
{
    const Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> diagonal(
        factor, order, order);
    Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64> result(rhs, order, columns);
    if (lower)
        diagonal.triangularView<Eigen::Lower>().solveInPlace(result);
    else
        diagonal.triangularView<Eigen::Upper>().solveInPlace(result);
}

bool factorLowerGeneral(double* matrix, std::ptrdiff_t stride,
                        std::ptrdiff_t order, ParallelItems run,
                        void* run_context)
{
    if (order < 0 || (order > 0 && (matrix == nullptr || stride < order)))
        return false;
    if (order == 0) return true;
    const auto factorise = [&](DenseRef lower) {
        if (run == nullptr) {
            Eigen::LLT<DenseRef, Eigen::Lower> factor(lower);
            return factor.info() == Eigen::Success;
        }
        return blockedLowerLLT(lower, Items(run, run_context)) == -1;
    };
    // A contiguous column-major buffer is factored in place. Eigen's lower
    // LLT reads and writes only that triangle, so a zero-filled copy is the
    // same factor and an extra allocation.
    if (stride == order) {
        Eigen::Map<Eigen::MatrixXd> mapped(matrix, order, order);
        return factorise(mapped);
    }
    using Stride = Eigen::OuterStride<>;
    Eigen::Map<Eigen::MatrixXd, 0, Stride> mapped(matrix, order, order,
                                                  Stride(stride));
    thread_local Eigen::MatrixXd dense;
    dense.resize(order, order);
    dense.setZero();
    dense.triangularView<Eigen::Lower>() =
        mapped.triangularView<Eigen::Lower>();
    if (!factorise(dense)) return false;
    mapped.triangularView<Eigen::Lower>() =
        dense.triangularView<Eigen::Lower>();
    return true;
}

void solveLeftGeneral(const double* factor, std::ptrdiff_t factor_stride,
                      bool lower_factor, double* rhs, std::ptrdiff_t rhs_stride,
                      std::ptrdiff_t order, std::ptrdiff_t columns,
                      ParallelItems run, void* run_context)
{
    if (order <= 0 || columns <= 0 || factor == nullptr || rhs == nullptr)
        return;
    using Stride = Eigen::OuterStride<>;
    const Eigen::Map<const Eigen::MatrixXd, 0, Stride> triangular(
        factor, order, order, Stride(factor_stride));
    Eigen::Map<Eigen::MatrixXd, 0, Stride> result(rhs, order, columns,
                                                  Stride(rhs_stride));
    const Items items(run, run_context);
    if (lower_factor)
        solveColumns(triangular.triangularView<Eigen::Lower>(), result, items);
    else
        solveColumns(triangular.transpose().triangularView<Eigen::Upper>(),
                     result, items);
}

void solveVectorGeneral(const double* factor, std::ptrdiff_t factor_stride,
                        bool lower_factor, double* rhs, std::ptrdiff_t order)
{
    if (order <= 0 || factor == nullptr || rhs == nullptr) return;
    using Stride = Eigen::OuterStride<>;
    const Eigen::Map<const Eigen::MatrixXd, 0, Stride> triangular(
        factor, order, order, Stride(factor_stride));
    Eigen::Map<Eigen::VectorXd> result(rhs, order);
    if (lower_factor)
        triangular.triangularView<Eigen::Lower>().solveInPlace(result);
    else
        triangular.transpose().triangularView<Eigen::Upper>().solveInPlace(
            result);
}

void assignTransposeGram(const double* b, std::ptrdiff_t b_stride, double* c,
                         std::ptrdiff_t c_stride, std::ptrdiff_t order,
                         ParallelItems run, void* run_context)
{
    if (order <= 0 || b == nullptr || c == nullptr) return;
    using Stride = Eigen::OuterStride<>;
    const Eigen::Map<const Eigen::MatrixXd, 0, Stride> left(b, order, order,
                                                            Stride(b_stride));
    Eigen::Map<Eigen::MatrixXd, 0, Stride> gram(c, order, order,
                                                Stride(c_stride));
    if (run == nullptr || order < kMinParallelOrder) {
        gram.noalias() = left.transpose() * left;
        return;
    }
    // Column ranges of one product: a range of two or more columns stays on
    // the blocked kernel (one column would take the matrix-vector path).
    const std::vector<Index> starts = alignedStarts(order, Traits::nr);
    auto item = [&](Index i) {
        const Index first = starts[i], width = starts[i + 1] - starts[i];
        gram.middleCols(first, width).noalias() =
            left.transpose() * left.middleCols(first, width);
    };
    Items(run, run_context)(static_cast<Index>(starts.size()) - 1, item);
}

void solveRightUpper(const double* factor, double* rhs, std::ptrdiff_t rows,
                     std::ptrdiff_t order)
{
    const Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> diagonal(
        factor, order, order);
    Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64> result(rhs, rows, order);
    diagonal.triangularView<Eigen::Upper>().solveInPlace<Eigen::OnTheRight>(
        result);
}

void addMatrixProduct(double* out, std::ptrdiff_t out_stride,
                      const double* left, std::ptrdiff_t left_stride,
                      const double* right, std::ptrdiff_t right_stride,
                      std::ptrdiff_t rows, std::ptrdiff_t columns,
                      std::ptrdiff_t depth, double scale, bool transpose_left,
                      bool transpose_right)
{
    if (rows <= 0 || columns <= 0 || depth <= 0 || scale == 0.0 ||
        out == nullptr || left == nullptr || right == nullptr)
        return;
    using Stride = Eigen::OuterStride<>;
    using ConstMap = Eigen::Map<const Eigen::MatrixXd, 0, Stride>;
    Eigen::Map<Eigen::MatrixXd, 0, Stride> result(out, rows, columns,
                                                  Stride(out_stride));
    const auto accumulate = [&](const auto& product) {
        if (scale == 1.0)
            result.noalias() += product;
        else if (scale == -1.0)
            result.noalias() -= product;
        else
            result.noalias() += scale * product;
    };
    if (transpose_left && transpose_right) {
        const ConstMap a(left, depth, rows, Stride(left_stride));
        const ConstMap b(right, columns, depth, Stride(right_stride));
        accumulate(a.transpose() * b.transpose());
    } else if (transpose_left) {
        const ConstMap a(left, depth, rows, Stride(left_stride));
        const ConstMap b(right, depth, columns, Stride(right_stride));
        accumulate(a.transpose() * b);
    } else if (transpose_right) {
        const ConstMap a(left, rows, depth, Stride(left_stride));
        const ConstMap b(right, columns, depth, Stride(right_stride));
        accumulate(a * b.transpose());
    } else {
        const ConstMap a(left, rows, depth, Stride(left_stride));
        const ConstMap b(right, depth, columns, Stride(right_stride));
        accumulate(a * b);
    }
}

}  // namespace gpr::linalg::portable_tiles
