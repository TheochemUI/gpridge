// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "KokkosBackend.h"

#include <KokkosBlas3_gemm.hpp>
#include <KokkosBlas3_trsm.hpp>
#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "CovarianceEquilibration.h"
#include "KokkosFactor.h"
#include "TeamFactor.h"

namespace gpr {
namespace linalg {

namespace detail {

using exec_space = Kokkos::DefaultExecutionSpace;
using mem_space = typename exec_space::memory_space;

using device_matrix_t = Kokkos::View<double**, Kokkos::LayoutLeft, mem_space>;
using device_vector_t = Kokkos::View<double*, mem_space>;

using host_matrix_t =
    Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using host_const_matrix_t =
    Kokkos::View<const double**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using host_vector_t = Kokkos::View<double*, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using host_const_vector_t =
    Kokkos::View<const double*, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

inline void ensure_kokkos()
{
    if (Kokkos::is_finalized())
        throw std::logic_error("cannot use a finalized Kokkos runtime");
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        if (!Kokkos::is_initialized()) {
            Kokkos::initialize();
            std::atexit([]() {
                if (Kokkos::is_initialized() && !Kokkos::is_finalized())
                    Kokkos::finalize();
            });
        }
    });
}

// Wrap Eigen data in unmanaged host views
inline host_const_matrix_t wrap(const EigenMatrix& M)
{
    return host_const_matrix_t(M.data(), M.rows(), M.cols());
}
inline host_matrix_t wrap(EigenMatrix& M)
{
    return host_matrix_t(M.data(), M.rows(), M.cols());
}
inline host_const_vector_t wrap(const Eigen::VectorXd& v)
{
    return host_const_vector_t(v.data(), v.size());
}
inline host_vector_t wrap(Eigen::VectorXd& v)
{
    return host_vector_t(v.data(), v.size());
}

// Copy input storage into an owned view in the execution memory space.
inline device_matrix_t to_device(host_const_matrix_t h, const char* label)
{
    device_matrix_t d(label, h.extent(0), h.extent(1));
    Kokkos::deep_copy(d, h);
    return d;
}
inline device_vector_t to_device(host_const_vector_t h, const char* label)
{
    device_vector_t d(label, h.extent(0));
    Kokkos::deep_copy(d, h);
    return d;
}

// Copy device view back to Eigen
inline void to_eigen(const device_matrix_t& d, EigenMatrix& M)
{
    M.resize(d.extent(0), d.extent(1));
    auto h = wrap(M);
    Kokkos::deep_copy(h, d);
}
inline void to_eigen(const device_vector_t& d, Eigen::VectorXd& v)
{
    v.resize(d.extent(0));
    auto h = wrap(v);
    Kokkos::deep_copy(h, d);
}

template <class ExecutionSpace, class MatrixView>
void solve_lower(const ExecutionSpace& space, const MatrixView& factor,
                 MatrixView& rhs, bool transpose)
{
#if defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<ExecutionSpace, Kokkos::HIP>) {
        KokkosHipDeviceScope device(space.hip_device());
        rocblas_handle raw = nullptr;
        kokkosRocblasCheck(rocblas_create_handle(&raw),
                           "rocblas_create_handle");
        const std::unique_ptr<std::remove_pointer_t<rocblas_handle>,
                              decltype(&rocblas_destroy_handle)>
            handle(raw, &rocblas_destroy_handle);
        kokkosRocblasCheck(rocblas_set_stream(handle.get(), space.hip_stream()),
                           "rocblas_set_stream");
        const double alpha = 1.0;
        kokkosRocblasCheck(
            rocblas_dtrsm(handle.get(), rocblas_side_left, rocblas_fill_lower,
                          transpose ? rocblas_operation_transpose
                                    : rocblas_operation_none,
                          rocblas_diagonal_non_unit,
                          kokkosSolverExtent(rhs.extent(0)),
                          kokkosSolverExtent(rhs.extent(1)), &alpha,
                          factor.data(), kokkosSolverExtent(factor.stride(1)),
                          rhs.data(), kokkosSolverExtent(rhs.stride(1))),
            "rocblas_dtrsm");
        space.fence("gpr HIP triangular solve");
    } else
#endif
    {
        KokkosBlas::trsm(space, "L", "L", transpose ? "T" : "N", "N", 1.0,
                         factor, rhs);
        space.fence("gpr triangular solve");
    }
}

inline void fill_identity(const device_matrix_t& identity)
{
    const std::size_t n = identity.extent(0);
    Kokkos::parallel_for(
        "eye",
        Kokkos::RangePolicy<exec_space, Kokkos::IndexType<std::size_t>>(0,
                                                                        n * n),
        KOKKOS_LAMBDA(std::size_t index) {
            const std::size_t i = index % n;
            const std::size_t j = index / n;
            identity(i, j) = (i == j) ? 1.0 : 0.0;
        });
}

// C^{-1} = L^{-T} L^{-1}; work receives L^{-1}.
inline void cholesky_inverse_on_device(const device_matrix_t& factor,
                                       device_matrix_t& work,
                                       const device_matrix_t& inverse)
{
    fill_identity(work);
    solve_lower(exec_space{}, factor, work, false);
    KokkosBlas::gemm("T", "N", 1.0, work, work, 0.0, inverse);
    Kokkos::fence();
}

inline void column_squared_norms(const device_matrix_t& matrix,
                                 const device_vector_t& norms)
{
    using policy_t = Kokkos::TeamPolicy<exec_space>;
    using member_t = typename policy_t::member_type;
    const int rows = kokkosSolverExtent(matrix.extent(0));
    const int cols = kokkosSolverExtent(matrix.extent(1));
    Kokkos::parallel_for(
        "gpr column squared norms", policy_t(cols, Kokkos::AUTO),
        KOKKOS_LAMBDA(const member_t& team) {
            const int j = team.league_rank();
            double sum = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, rows),
                [&](const int i, double& partial) {
                    const double value = matrix(i, j);
                    partial += value * value;
                },
                sum);
            Kokkos::single(Kokkos::PerTeam(team), [&]() { norms(j) = sum; });
        });
    exec_space{}.fence("gpr column squared norms");
}

// Reallocates only on a shape change; contents are always overwritten.
inline void reserve_view(device_matrix_t& view, std::size_t rows,
                         std::size_t cols, const char* label)
{
    if (view.data() != nullptr && view.extent(0) == rows &&
        view.extent(1) == cols)
        return;
    view = device_matrix_t();
    view = device_matrix_t(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
        rows, cols);
}
inline void reserve_view(device_vector_t& view, std::size_t size,
                         const char* label)
{
    if (view.data() != nullptr && view.extent(0) == size) return;
    view = device_vector_t();
    view = device_vector_t(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
        size);
}

inline std::size_t byte_count(Eigen::Index entries)
{
    return static_cast<std::size_t>(entries) * sizeof(double);
}

inline bool same_entries(const EigenMatrix& a, const EigenMatrix& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a.size() == 0 ||
            std::memcmp(a.data(), b.data(), byte_count(a.size())) == 0);
}

}  // namespace detail

bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols()) return false;
    CovarianceEquilibration scaling;
    if (!scaling.compute(C.diagonal())) return false;
    detail::ensure_kokkos();
    KernelWall wall(KernelWall::Kind::Factor);
    const int n =
        detail::kokkosSolverExtent(static_cast<std::size_t>(C.rows()));

    EigenMatrix scaled = C;
    scaling.scaleLower(scaled);
    auto d_L = detail::to_device(detail::wrap(scaled), "chol_L");

    if (!detail::kokkosFactorLower(detail::exec_space{}, d_L)) return false;
    EigenMatrix factor;
    detail::to_eigen(d_L, factor);
    scaling.restoreFactor(factor);

    // Zero upper triangle (potrf leaves original values there)
    for (int j = 1; j < n; ++j)
        for (int i = 0; i < j; ++i)
            factor(i, j) = 0.0;
    if (!factor.allFinite()) return false;
    L = std::move(factor);
    return true;
}

EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    if (L.rows() != L.cols() || B.rows() != L.rows())
        throw std::invalid_argument(
            "Kokkos triangular solve has incompatible shapes");
    if (L.rows() == 0 || B.cols() == 0) return EigenMatrix(L.rows(), B.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    detail::ensure_kokkos();
    auto d_L = detail::to_device(detail::wrap(L), "trsm_L");
    auto d_X = detail::to_device(detail::wrap(B), "trsm_X");

    // Solve L X = B  (Left, Lower, NoTrans, NonUnit)
    detail::solve_lower(detail::exec_space{}, d_L, d_X, false);

    EigenMatrix X;
    detail::to_eigen(d_X, X);
    return X;
}

EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    if (L.rows() != L.cols() || B.rows() != L.rows())
        throw std::invalid_argument(
            "Kokkos triangular solve has incompatible shapes");
    if (L.rows() == 0 || B.cols() == 0) return EigenMatrix(L.rows(), B.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    detail::ensure_kokkos();
    auto d_L = detail::to_device(detail::wrap(L), "trsm_t_L");
    auto d_X = detail::to_device(detail::wrap(B), "trsm_t_X");

    // Solve L^T X = B  (Left, Lower, Trans, NonUnit)
    detail::solve_lower(detail::exec_space{}, d_L, d_X, true);

    EigenMatrix X;
    detail::to_eigen(d_X, X);
    return X;
}

Eigen::VectorXd forward_solve(const EigenMatrix& L, const Eigen::VectorXd& b)
{
    const EigenMatrix rhs = b;
    const EigenMatrix solved = forward_solve_mat(L, rhs);
    return solved.col(0);
}

Eigen::VectorXd back_solve(const EigenMatrix& L, const Eigen::VectorXd& b)
{
    const EigenMatrix rhs = b;
    const EigenMatrix solved = back_solve_mat(L, rhs);
    return solved.col(0);
}

Eigen::VectorXd forward_solve_mat_colwise_squared_norm(const EigenMatrix& L,
                                                       const EigenMatrix& B)
{
    const EigenMatrix X = forward_solve_mat(L, B);
    return X.colwise().squaredNorm().transpose();
}

EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
    if (L.rows() != L.cols())
        throw std::invalid_argument("Kokkos inverse requires a square factor");
    if (L.rows() == 0) return EigenMatrix(0, 0);
    KernelWall wall(KernelWall::Kind::Solve);
    detail::ensure_kokkos();
    const int n =
        detail::kokkosSolverExtent(static_cast<std::size_t>(L.rows()));

    auto d_L = detail::to_device(detail::wrap(L), "chinv_L");

    detail::device_matrix_t d_I("I", n, n);
    detail::device_matrix_t d_invC("invC", n, n);
    detail::cholesky_inverse_on_device(d_L, d_I, d_invC);

    EigenMatrix invC;
    detail::to_eigen(d_invC, invC);
    return invC;
}

double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    if (A.rows() != B.rows() || A.cols() != B.cols())
        throw std::invalid_argument(
            "Kokkos trace product has incompatible shapes");
    // Both operands are host results; a linear reduction needs no device copy.
    return (A.cwiseProduct(B)).sum();
}

double log_det_cholesky(const EigenMatrix& L)
{
    // The physical host factor supplies its diagonal without a matrix transfer.
    return L.diagonal().array().log().sum();
}

// Lifetime: the Impl is shared between the workspace and a Kokkos finalize
// hook that holds only a weak reference. Kokkos runs finalize hooks before it
// tears down its execution and memory spaces, so the hook releases every
// retained View while deallocation is still valid and marks the Impl
// finalized. Kokkos offers no hook removal, so each workspace that touched the
// device leaves one small hook behind; the Impl is allocated separately from
// its control block so that the leftover weak reference does not pin it.
struct KokkosWorkspace::Impl {
    std::mutex mutex;
    std::weak_ptr<Impl> self;
    bool hook_registered = false;
    bool finalized = false;

    EigenMatrix witness;
    bool resident = false;
    detail::device_matrix_t factor;
    detail::device_matrix_t work;
    detail::device_matrix_t product;
    detail::device_vector_t norms;
    KokkosTransferStats stats;

    void release()
    {
        resident = false;
        witness.resize(0, 0);
        factor = detail::device_matrix_t();
        work = detail::device_matrix_t();
        product = detail::device_matrix_t();
        norms = detail::device_vector_t();
    }

    void rejectFinalized() const
    {
        if (finalized || Kokkos::is_finalized())
            throw std::logic_error("cannot use a finalized Kokkos runtime");
    }

    void requireRuntime()
    {
        detail::ensure_kokkos();
        if (hook_registered) return;
        // Kokkos keeps its finalize hooks in an unsynchronized container.
        static std::mutex hook_mutex;
        std::lock_guard<std::mutex> lock(hook_mutex);
        Kokkos::push_finalize_hook([weak = self]() {
            if (const std::shared_ptr<Impl> owner = weak.lock()) {
                std::lock_guard<std::mutex> guard(owner->mutex);
                owner->finalized = true;
                owner->release();
            }
        });
        hook_registered = true;
    }

    void bindFactor(const EigenMatrix& supplied)
    {
        if (resident && detail::same_entries(supplied, witness)) return;
        resident = false;
        witness = supplied;
        const auto n = static_cast<std::size_t>(witness.rows());
        detail::reserve_view(factor, n, n, "gpr workspace factor");
        Kokkos::deep_copy(factor, detail::wrap(witness));
        ++stats.factor_uploads;
        stats.factor_upload_bytes += detail::byte_count(witness.size());
        resident = true;
    }

    void uploadRhs(const EigenMatrix& rhs)
    {
        detail::reserve_view(work, static_cast<std::size_t>(rhs.rows()),
                             static_cast<std::size_t>(rhs.cols()),
                             "gpr workspace rhs");
        Kokkos::deep_copy(work, detail::wrap(rhs));
        stats.rhs_upload_bytes += detail::byte_count(rhs.size());
    }

    EigenMatrix download(const detail::device_matrix_t& source)
    {
        EigenMatrix result;
        detail::to_eigen(source, result);
        stats.result_download_bytes += detail::byte_count(result.size());
        return result;
    }

    // Returns false when the request is empty and needs no device work.
    bool checkSolve(const EigenMatrix& L, const EigenMatrix& B) const
    {
        if (L.rows() != L.cols() || B.rows() != L.rows())
            throw std::invalid_argument(
                "Kokkos triangular solve has incompatible shapes");
        detail::kokkosSolverExtent(static_cast<std::size_t>(L.rows()));
        detail::kokkosSolverExtent(static_cast<std::size_t>(B.cols()));
        rejectFinalized();
        return L.rows() != 0 && B.cols() != 0;
    }

    void beginSolve(const EigenMatrix& L, const EigenMatrix& B)
    {
        requireRuntime();
        bindFactor(L);
        uploadRhs(B);
    }

    bool checkBoundSolve(const EigenMatrix& B) const
    {
        rejectFinalized();
        if (B.rows() != static_cast<Eigen::Index>(factor.extent(0)))
            throw std::invalid_argument(
                "Kokkos factor solve has incompatible shapes");
        detail::kokkosSolverExtent(static_cast<std::size_t>(B.cols()));
        return B.rows() != 0 && B.cols() != 0;
    }
};

KokkosWorkspace::KokkosWorkspace() : impl_(new Impl)
{
    impl_->self = impl_;
}

KokkosWorkspace::~KokkosWorkspace() = default;

EigenMatrix KokkosWorkspace::forward(const EigenMatrix& L, const EigenMatrix& B)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->checkSolve(L, B)) return EigenMatrix(L.rows(), B.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    impl_->beginSolve(L, B);
    detail::solve_lower(detail::exec_space{}, impl_->factor, impl_->work,
                        false);
    return impl_->download(impl_->work);
}

EigenMatrix KokkosWorkspace::backward(const EigenMatrix& L,
                                      const EigenMatrix& B)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->checkSolve(L, B)) return EigenMatrix(L.rows(), B.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    impl_->beginSolve(L, B);
    detail::solve_lower(detail::exec_space{}, impl_->factor, impl_->work, true);
    return impl_->download(impl_->work);
}

EigenMatrix KokkosWorkspace::solve(const EigenMatrix& L, const EigenMatrix& B)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->checkSolve(L, B)) return EigenMatrix(L.rows(), B.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    impl_->beginSolve(L, B);
    detail::solve_lower(detail::exec_space{}, impl_->factor, impl_->work,
                        false);
    detail::solve_lower(detail::exec_space{}, impl_->factor, impl_->work, true);
    return impl_->download(impl_->work);
}

Eigen::VectorXd KokkosWorkspace::squaredNorms(const EigenMatrix& L,
                                              const EigenMatrix& B)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->checkSolve(L, B)) return Eigen::VectorXd::Zero(B.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    impl_->beginSolve(L, B);
    detail::solve_lower(detail::exec_space{}, impl_->factor, impl_->work,
                        false);
    detail::reserve_view(impl_->norms, static_cast<std::size_t>(B.cols()),
                         "gpr workspace norms");
    detail::column_squared_norms(impl_->work, impl_->norms);
    Eigen::VectorXd result;
    detail::to_eigen(impl_->norms, result);
    impl_->stats.result_download_bytes += detail::byte_count(result.size());
    return result;
}

EigenMatrix KokkosWorkspace::inverse(const EigenMatrix& L)
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (L.rows() != L.cols())
        throw std::invalid_argument("Kokkos inverse requires a square factor");
    const auto n = static_cast<std::size_t>(
        detail::kokkosSolverExtent(static_cast<std::size_t>(L.rows())));
    impl_->rejectFinalized();
    if (n == 0) return EigenMatrix(0, 0);
    KernelWall wall(KernelWall::Kind::Solve);
    impl_->requireRuntime();
    impl_->bindFactor(L);
    detail::reserve_view(impl_->work, n, n, "gpr workspace inverse root");
    detail::reserve_view(impl_->product, n, n, "gpr workspace inverse");
    detail::cholesky_inverse_on_device(impl_->factor, impl_->work,
                                       impl_->product);
    return impl_->download(impl_->product);
}

KokkosTransferStats KokkosWorkspace::transferStats() const
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->stats;
}

void KokkosWorkspace::resetTransferStats()
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->stats = KokkosTransferStats{};
}

void KokkosWorkspace::clear()
{
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->release();
}

KokkosFactor::KokkosFactor(const EigenMatrix& factor) : order_(factor.rows())
{
    if (factor.rows() != factor.cols())
        throw std::invalid_argument("Kokkos factor must be square");
    detail::kokkosSolverExtent(static_cast<std::size_t>(order_));
    auto& state = *workspace_.impl_;
    std::lock_guard<std::mutex> lock(state.mutex);
    state.rejectFinalized();
    if (order_ == 0) return;
    state.requireRuntime();
    state.bindFactor(factor);
    // An immutable owner does not need a host witness for later queries.
    state.witness.resize(0, 0);
}

EigenMatrix KokkosFactor::forward(const EigenMatrix& rhs) const
{
    auto& state = *workspace_.impl_;
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.checkBoundSolve(rhs)) return EigenMatrix(order_, rhs.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    state.uploadRhs(rhs);
    detail::solve_lower(detail::exec_space{}, state.factor, state.work, false);
    return state.download(state.work);
}

EigenMatrix KokkosFactor::backward(const EigenMatrix& rhs) const
{
    auto& state = *workspace_.impl_;
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.checkBoundSolve(rhs)) return EigenMatrix(order_, rhs.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    state.uploadRhs(rhs);
    detail::solve_lower(detail::exec_space{}, state.factor, state.work, true);
    return state.download(state.work);
}

EigenMatrix KokkosFactor::solve(const EigenMatrix& rhs) const
{
    auto& state = *workspace_.impl_;
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.checkBoundSolve(rhs)) return EigenMatrix(order_, rhs.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    state.uploadRhs(rhs);
    detail::solve_lower(detail::exec_space{}, state.factor, state.work, false);
    detail::solve_lower(detail::exec_space{}, state.factor, state.work, true);
    return state.download(state.work);
}

Eigen::VectorXd KokkosFactor::squaredNorms(const EigenMatrix& rhs) const
{
    auto& state = *workspace_.impl_;
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.checkBoundSolve(rhs)) return Eigen::VectorXd::Zero(rhs.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    state.uploadRhs(rhs);
    detail::solve_lower(detail::exec_space{}, state.factor, state.work, false);
    detail::reserve_view(state.norms, static_cast<std::size_t>(rhs.cols()),
                         "gpr factor norms");
    detail::column_squared_norms(state.work, state.norms);
    Eigen::VectorXd result;
    detail::to_eigen(state.norms, result);
    state.stats.result_download_bytes += detail::byte_count(result.size());
    return result;
}

EigenMatrix KokkosFactor::inverse() const
{
    auto& state = *workspace_.impl_;
    std::lock_guard<std::mutex> lock(state.mutex);
    state.rejectFinalized();
    if (order_ == 0) return EigenMatrix(0, 0);
    KernelWall wall(KernelWall::Kind::Solve);
    const auto n = static_cast<std::size_t>(order_);
    detail::reserve_view(state.work, n, n, "gpr factor inverse root");
    detail::reserve_view(state.product, n, n, "gpr factor inverse");
    detail::cholesky_inverse_on_device(state.factor, state.work, state.product);
    return state.download(state.product);
}

KokkosTransferStats KokkosFactor::transferStats() const
{
    return workspace_.transferStats();
}

void KokkosFactor::resetTransferStats()
{
    workspace_.resetTransferStats();
}

}  // namespace linalg
}  // namespace gpr
