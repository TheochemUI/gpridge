// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "KokkosBackend.h"

#include <Eigen/Cholesky>
#include <KokkosBlas3_gemm.hpp>
#include <KokkosBlas3_trsm.hpp>
#include <Kokkos_Core.hpp>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "CovarianceEquilibration.h"
#include "ExactSchur.h"
#include "KokkosAuditedCopy.h"
#include "KokkosDeviceOps.h"
#include "KokkosFactor.h"
#include "LinalgThreads.h"
#include "TeamFactor.h"
#include "TrainingCholesky.h"

namespace gpr {
namespace linalg {
namespace {
struct GlobalKokkosTransferAudit {
    std::atomic<std::size_t> h2d_calls{0}, h2d_bytes{0}, d2h_calls{0},
        d2h_bytes{0}, d2d_calls{0}, d2d_bytes{0}, h2h_calls{0}, h2h_bytes{0},
        to_exec_calls{0}, to_exec_bytes{0}, to_host_calls{0}, to_host_bytes{0},
        mirror_calls{0}, mirror_bytes{0}, max_to_exec{0}, max_to_host{0};
};
GlobalKokkosTransferAudit& transfer_audit()
{
    static GlobalKokkosTransferAudit counters;
    return counters;
}
void add_pair(std::atomic<std::size_t>& calls, std::atomic<std::size_t>& bytes,
              std::size_t amount) noexcept
{
    calls.fetch_add(1, std::memory_order_relaxed);
    bytes.fetch_add(amount, std::memory_order_relaxed);
}
void raise_max(std::atomic<std::size_t>& slot, std::size_t bytes) noexcept
{
    std::size_t seen = slot.load(std::memory_order_relaxed);
    while (bytes > seen &&
           !slot.compare_exchange_weak(seen, bytes, std::memory_order_relaxed))
        ;
}
}  // namespace

void resetKokkosTransferAuditStats() noexcept
{
    auto& audit = transfer_audit();
    audit.h2d_calls.store(0, std::memory_order_relaxed);
    audit.h2d_bytes.store(0, std::memory_order_relaxed);
    audit.d2h_calls.store(0, std::memory_order_relaxed);
    audit.d2h_bytes.store(0, std::memory_order_relaxed);
    audit.d2d_calls.store(0, std::memory_order_relaxed);
    audit.d2d_bytes.store(0, std::memory_order_relaxed);
    audit.h2h_calls.store(0, std::memory_order_relaxed);
    audit.h2h_bytes.store(0, std::memory_order_relaxed);
    audit.to_exec_calls.store(0, std::memory_order_relaxed);
    audit.to_exec_bytes.store(0, std::memory_order_relaxed);
    audit.to_host_calls.store(0, std::memory_order_relaxed);
    audit.to_host_bytes.store(0, std::memory_order_relaxed);
    audit.mirror_calls.store(0, std::memory_order_relaxed);
    audit.mirror_bytes.store(0, std::memory_order_relaxed);
    audit.max_to_exec.store(0, std::memory_order_relaxed);
    audit.max_to_host.store(0, std::memory_order_relaxed);
}

KokkosTransferAuditStats kokkosTransferAuditStats() noexcept
{
    auto& audit = transfer_audit();
    KokkosTransferAuditStats result;
    result.host_to_device.calls =
        audit.h2d_calls.load(std::memory_order_relaxed);
    result.host_to_device.bytes =
        audit.h2d_bytes.load(std::memory_order_relaxed);
    result.device_to_host.calls =
        audit.d2h_calls.load(std::memory_order_relaxed);
    result.device_to_host.bytes =
        audit.d2h_bytes.load(std::memory_order_relaxed);
    result.device_to_device.calls =
        audit.d2d_calls.load(std::memory_order_relaxed);
    result.device_to_device.bytes =
        audit.d2d_bytes.load(std::memory_order_relaxed);
    result.host_to_host.calls = audit.h2h_calls.load(std::memory_order_relaxed);
    result.host_to_host.bytes = audit.h2h_bytes.load(std::memory_order_relaxed);
    result.boundary_to_execution.calls =
        audit.to_exec_calls.load(std::memory_order_relaxed);
    result.boundary_to_execution.bytes =
        audit.to_exec_bytes.load(std::memory_order_relaxed);
    result.boundary_to_host.calls =
        audit.to_host_calls.load(std::memory_order_relaxed);
    result.boundary_to_host.bytes =
        audit.to_host_bytes.load(std::memory_order_relaxed);
    result.mirror_create_calls =
        audit.mirror_calls.load(std::memory_order_relaxed);
    result.mirror_create_bytes =
        audit.mirror_bytes.load(std::memory_order_relaxed);
    result.max_boundary_to_execution =
        audit.max_to_exec.load(std::memory_order_relaxed);
    result.max_boundary_to_host =
        audit.max_to_host.load(std::memory_order_relaxed);
    return result;
}

void detail::recordKokkosDeepCopy(bool source_host, bool destination_host,
                                  std::size_t bytes) noexcept
{
    auto& audit = transfer_audit();
    if (source_host && !destination_host)
        add_pair(audit.h2d_calls, audit.h2d_bytes, bytes);
    else if (!source_host && destination_host)
        add_pair(audit.d2h_calls, audit.d2h_bytes, bytes);
    else if (!source_host && !destination_host)
        add_pair(audit.d2d_calls, audit.d2d_bytes, bytes);
    else
        add_pair(audit.h2h_calls, audit.h2h_bytes, bytes);
}

void detail::recordKokkosMirrorCreate(std::size_t bytes) noexcept
{
    add_pair(transfer_audit().mirror_calls, transfer_audit().mirror_bytes,
             bytes);
}

void detail::recordKokkosBoundaryToExecution(std::size_t bytes) noexcept
{
    auto& audit = transfer_audit();
    add_pair(audit.to_exec_calls, audit.to_exec_bytes, bytes);
    raise_max(audit.max_to_exec, bytes);
}

void detail::recordKokkosBoundaryToHost(std::size_t bytes) noexcept
{
    auto& audit = transfer_audit();
    add_pair(audit.to_host_calls, audit.to_host_bytes, bytes);
    raise_max(audit.max_to_host, bytes);
}

namespace {
thread_local detail::KokkosCopyContext copy_context =
    detail::KokkosCopyContext::Unaudited;
}  // namespace

detail::KokkosCopyContext detail::kokkosCopyContext() noexcept
{
    return copy_context;
}

detail::KokkosCopyScope::KokkosCopyScope(KokkosCopyContext context) noexcept
    : previous_(copy_context)
{
    copy_context = context;
}

detail::KokkosCopyScope::~KokkosCopyScope()
{
    copy_context = previous_;
}

bool kokkosHostExecutionMemory() noexcept
{
    return std::is_same_v<Kokkos::DefaultExecutionSpace::memory_space,
                          Kokkos::HostSpace>;
}

namespace {

void requireKokkosRuntime()
{
    // A host Eigen factor does not touch a Kokkos view, so a process that
    // never started the runtime, and one that already finalized it, would
    // otherwise keep factoring. ensure_kokkos() starts the runtime on first
    // use and throws std::logic_error once it has been finalized, the same
    // contract as a view allocation.
    // Two threads can hit the first start together. Serialize that
    // start, then keep calling ensure_kokkos() so a later finalize
    // still throws.
    static std::atomic<bool> ready{false};
    if (!ready.load(std::memory_order_acquire)) {
        static std::mutex init_mutex;
        std::lock_guard<std::mutex> lock(init_mutex);
        detail::ensure_kokkos();
        if (!Kokkos::is_finalized())
            ready.store(true, std::memory_order_release);
        return;
    }
    detail::ensure_kokkos();
}

// Device memory: the factor and the solves run in execution memory, and the
// Eigen result is downloaded once at the end.
bool deviceCholesky(const EigenMatrix& C,
                    const CovarianceEquilibration& scaling, EigenMatrix& L)
{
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

EigenMatrix deviceTriangularSolve(const EigenMatrix& L, const EigenMatrix& B,
                                  bool transpose)
{
    KernelWall wall(KernelWall::Kind::Solve);
    auto d_L = detail::to_device(detail::wrap(L), "trsm_L");
    auto d_X = detail::to_device(detail::wrap(B), "trsm_X");
    detail::solve_lower(detail::exec_space{}, d_L, d_X, transpose);
    EigenMatrix X;
    detail::to_eigen(d_X, X);
    return X;
}

EigenMatrix deviceCholeskyInverse(const EigenMatrix& L)
{
    KernelWall wall(KernelWall::Kind::Solve);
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

}  // namespace

bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols()) return false;
    requireKokkosRuntime();
    detail::kokkosSolverExtent(static_cast<std::size_t>(C.rows()));
    CovarianceEquilibration scaling;
    if (!scaling.compute(C.diagonal())) return false;
    if (!kokkosHostExecutionMemory()) return deviceCholesky(C, scaling, L);
    // Host execution memory: the matrix is already where the factor runs,
    // so the Eigen backend's equilibrated factor runs in place.
    KernelWall wall(KernelWall::Kind::Factor);
    if (trainingCholeskySelected(C.rows())) {
        EigenMatrix lower = EigenMatrix::NullaryExpr(
            C.rows(), C.cols(), [&](Eigen::Index i, Eigen::Index j) {
                return i >= j ? scaling.covariance(C(i, j), i, j) : 0.0;
            });
        if (!trainingCholeskyLower(lower)) return false;
        scaling.restoreFactor(lower);
        if (!lower.allFinite()) return false;
        L = std::move(lower);
        return true;
    }
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
        EigenMatrix lower = EigenMatrix::NullaryExpr(
            C.rows(), C.cols(), [&](Eigen::Index i, Eigen::Index j) {
                return i >= j ? scaling.covariance(C(i, j), i, j) : 0.0;
            });
        if (!teamCholeskyLower(lower)) return false;
        scaling.restoreFactor(lower);
        if (!lower.allFinite()) return false;
        L = std::move(lower);
        return true;
    }
#endif
    Eigen::LLT<EigenMatrix> llt;
    llt.compute(EigenMatrix::NullaryExpr(
        C.rows(), C.cols(), [&](Eigen::Index i, Eigen::Index j) {
            return i >= j ? scaling.covariance(C(i, j), i, j) : 0.0;
        }));
    if (llt.info() != Eigen::Success) return false;
    L = llt.matrixL();
    scaling.restoreFactor(L);
    return L.allFinite();
}

EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    if (L.rows() != L.cols() || B.rows() != L.rows())
        throw std::invalid_argument(
            "Kokkos triangular solve has incompatible shapes");
    if (L.rows() == 0 || B.cols() == 0) return EigenMatrix(L.rows(), B.cols());
    requireKokkosRuntime();
    if (!kokkosHostExecutionMemory()) return deviceTriangularSolve(L, B, false);
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
        EigenMatrix X = B;
        teamSolveLower(L, true, X);
        return X;
    }
#endif
    KernelWall wall(KernelWall::Kind::Solve);
    return L.template triangularView<Eigen::Lower>().solve(B);
}

EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    if (L.rows() != L.cols() || B.rows() != L.rows())
        throw std::invalid_argument(
            "Kokkos triangular solve has incompatible shapes");
    if (L.rows() == 0 || B.cols() == 0) return EigenMatrix(L.rows(), B.cols());
    requireKokkosRuntime();
    if (!kokkosHostExecutionMemory()) return deviceTriangularSolve(L, B, true);
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
        EigenMatrix X = B;
        teamSolveLower(L, false, X);
        return X;
    }
#endif
    KernelWall wall(KernelWall::Kind::Solve);
    return L.transpose().template triangularView<Eigen::Upper>().solve(B);
}

// On host execution memory a vector takes the matrix-vector sweep, as the
// Eigen backend does, so a vector solve has the Eigen backend's bits.
Eigen::VectorXd forward_solve(const EigenMatrix& L, const Eigen::VectorXd& b)
{
    if (L.rows() != L.cols() || b.size() != L.rows())
        throw std::invalid_argument(
            "Kokkos triangular solve has incompatible shapes");
    requireKokkosRuntime();
    if (!kokkosHostExecutionMemory() || L.rows() == 0) {
        const EigenMatrix rhs = b;
        return forward_solve_mat(L, rhs).col(0);
    }
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
        Eigen::VectorXd x = b;
        teamSolveLowerVector(L, true, x);
        return x;
    }
#endif
    KernelWall wall(KernelWall::Kind::Solve);
    return L.template triangularView<Eigen::Lower>().solve(b);
}

Eigen::VectorXd back_solve(const EigenMatrix& L, const Eigen::VectorXd& b)
{
    if (L.rows() != L.cols() || b.size() != L.rows())
        throw std::invalid_argument(
            "Kokkos triangular solve has incompatible shapes");
    requireKokkosRuntime();
    if (!kokkosHostExecutionMemory() || L.rows() == 0) {
        const EigenMatrix rhs = b;
        return back_solve_mat(L, rhs).col(0);
    }
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
        Eigen::VectorXd x = b;
        teamSolveLowerVector(L, false, x);
        return x;
    }
#endif
    KernelWall wall(KernelWall::Kind::Solve);
    return L.transpose().template triangularView<Eigen::Upper>().solve(b);
}

Eigen::VectorXd forward_solve_mat_colwise_squared_norm(const EigenMatrix& L,
                                                       const EigenMatrix& B)
{
    const EigenMatrix X = forward_solve_mat(L, B);
    return X.colwise().squaredNorm().transpose();
}

Eigen::VectorXd bordered_cholesky_diagonal(const EigenMatrix& L,
                                           const EigenMatrix& B,
                                           const Eigen::VectorXd& prior)
{
    return borderedCholeskyDiagonal(prior, forward_solve_mat(L, B), L);
}

EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
    if (L.rows() != L.cols())
        throw std::invalid_argument("Kokkos inverse requires a square factor");
    if (L.rows() == 0) return EigenMatrix(0, 0);
    requireKokkosRuntime();
    if (!kokkosHostExecutionMemory()) return deviceCholeskyInverse(L);
    detail::kokkosSolverExtent(static_cast<std::size_t>(L.rows()));
    EigenMatrix L_inv;
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
        L_inv = EigenMatrix::Identity(L.rows(), L.cols());
        teamSolveLower(L, true, L_inv);
        EigenMatrix invC(L.rows(), L.cols());
        teamSymmetricGram(L_inv.data(), L_inv.outerStride(), invC.data(),
                          invC.outerStride(), L_inv.rows());
        return invC;
    }
#endif
    KernelWall wall(KernelWall::Kind::Solve);
    L_inv = L.template triangularView<Eigen::Lower>().solve(
        EigenMatrix::Identity(L.rows(), L.cols()));
    return L_inv.transpose() * L_inv;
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
    // Negative or non-finite pivots make log() NaN. A zero pivot stays -inf.
    const Eigen::Index n = L.rows() < L.cols() ? L.rows() : L.cols();
    for (Eigen::Index i = 0; i < n; ++i) {
        const double piv = L(i, i);
        if (piv < 0.0 || !std::isfinite(piv))
            throw std::domain_error("Cholesky diagonal must be non-negative");
    }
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
        requireKokkosRuntime();
        if (hook_registered) return;
        // Kokkos keeps its finalize hooks in an unsynchronized container.
        static std::mutex hook_mutex;
        std::lock_guard<std::mutex> lock(hook_mutex);
        if (hook_registered) return;
        if (Kokkos::is_finalized())
            throw std::logic_error("cannot use a finalized Kokkos runtime");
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
        detail::audited_deep_copy(factor, detail::wrap(witness),
                                  detail::byte_count(witness.size()),
                                  detail::CopyRole::ToExecution);
        ++stats.factor_uploads;
        stats.factor_upload_bytes += detail::byte_count(witness.size());
        resident = true;
    }

    void uploadRhs(const EigenMatrix& rhs)
    {
        detail::reserve_view(work, static_cast<std::size_t>(rhs.rows()),
                             static_cast<std::size_t>(rhs.cols()),
                             "gpr workspace rhs");
        detail::audited_deep_copy(work, detail::wrap(rhs),
                                  detail::byte_count(rhs.size()),
                                  detail::CopyRole::ToExecution);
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

KokkosWorkspace::Impl& KokkosWorkspace::ensureState() const
{
    // Two threads may make the first call on one workspace together.
    std::call_once(impl_once_, [this] {
        // Separate control block: a leftover finalize-hook weak_ptr must not
        // keep the Impl alive (see the lifetime note above).
        impl_.reset(new Impl);
        impl_->self = impl_;
    });
    return *impl_;
}

EigenMatrix KokkosWorkspace::forward(const EigenMatrix& L, const EigenMatrix& B)
{
    ensureState();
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
    ensureState();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->checkSolve(L, B)) return EigenMatrix(L.rows(), B.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    impl_->beginSolve(L, B);
    detail::solve_lower(detail::exec_space{}, impl_->factor, impl_->work, true);
    return impl_->download(impl_->work);
}

EigenMatrix KokkosWorkspace::solve(const EigenMatrix& L, const EigenMatrix& B)
{
    ensureState();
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
    ensureState();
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
    ensureState();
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
    ensureState();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->stats;
}

void KokkosWorkspace::resetTransferStats()
{
    ensureState();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->stats = KokkosTransferStats{};
}

void KokkosWorkspace::clear()
{
    ensureState();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    // Assigning views after Kokkos::finalize() is illegal. The finalize
    // hook already released them while deallocation was still valid.
    if (impl_->finalized || Kokkos::is_finalized()) {
        impl_->finalized = true;
        impl_->resident = false;
        impl_->witness.resize(0, 0);
        return;
    }
    impl_->release();
}

KokkosFactor::KokkosFactor(const EigenMatrix& factor) : order_(factor.rows())
{
    if (factor.rows() != factor.cols())
        throw std::invalid_argument("Kokkos factor must be square");
    detail::kokkosSolverExtent(static_cast<std::size_t>(order_));
    auto& state = workspace_.ensureState();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.rejectFinalized();
    if (order_ == 0) return;
    state.requireRuntime();
    state.bindFactor(factor);
    // An immutable owner does not need a host witness for later queries.
    state.witness.resize(0, 0);
}

KokkosFactor::KokkosFactor(const detail::KokkosDeviceFactor& supplied)
    : order_(supplied.view.extent(0))
{
    if (supplied.view.extent(1) != supplied.view.extent(0))
        throw std::invalid_argument("Kokkos factor must be square");
    detail::kokkosSolverExtent(static_cast<std::size_t>(order_));
    auto& state = workspace_.ensureState();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.rejectFinalized();
    state.requireRuntime();
    state.factor = supplied.view;
    state.resident = true;
}

double KokkosFactor::halfLogDeterminant() const
{
    auto& state = workspace_.ensureState();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.rejectFinalized();
    if (order_ <= 0) return 0.0;
    if (kokkosHostExecutionMemory()) {
        // Same reduction as log_det_cholesky. The tiled device sum is a
        // different association and does not have the Eigen factor's bits.
        const auto factor = state.factor;
        const Eigen::Index n = order_;
        const Eigen::Index leading =
            static_cast<Eigen::Index>(factor.stride(1));
        Eigen::Map<const EigenMatrix, Eigen::Unaligned,
                   Eigen::OuterStride<Eigen::Dynamic>>
            host(factor.data(), n, n,
                 Eigen::OuterStride<Eigen::Dynamic>(leading));
        for (Eigen::Index i = 0; i < n; ++i) {
            const double piv = host(i, i);
            if (piv < 0.0 || !std::isfinite(piv))
                throw std::domain_error(
                    "Cholesky diagonal must be non-negative");
        }
        return host.diagonal().array().log().sum();
    }
    const auto factor = state.factor;
    const int n = order_;
    constexpr int kTile = 256;
    const int n_tiles = (n + kTile - 1) / kTile;
    detail::device_vector_t tiles(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
                           "gpr resident logdet tiles"),
        static_cast<std::size_t>(n_tiles));
    detail::device_vector_t total_view(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
                           "gpr resident logdet scalar"),
        1);
    Kokkos::parallel_for(
        "gpr resident log determinant tiles",
        Kokkos::RangePolicy<detail::exec_space>(0, n_tiles),
        KOKKOS_LAMBDA(const int t) {
            const int begin = t * kTile;
            const int end = (begin + kTile < n) ? (begin + kTile) : n;
            double sum = 0.0, corr = 0.0;
            for (int row = begin; row < end; ++row) {
                const double term = Kokkos::log(factor(row, row));
                const double next = sum + term;
                corr += Kokkos::abs(sum) >= Kokkos::abs(term)
                            ? (sum - next) + term
                            : (term - next) + sum;
                sum = next;
            }
            tiles(t) = sum + corr;
        });
    Kokkos::parallel_for(
        "gpr resident log determinant fold",
        Kokkos::RangePolicy<detail::exec_space>(0, 1),
        KOKKOS_LAMBDA(const int) {
            double sum = 0.0, corr = 0.0;
            for (int t = 0; t < n_tiles; ++t) {
                const double term = tiles(t);
                const double next = sum + term;
                corr += Kokkos::abs(sum) >= Kokkos::abs(term)
                            ? (sum - next) + term
                            : (term - next) + sum;
                sum = next;
            }
            total_view(0) = sum + corr;
        });
    double result = 0.0;
    Kokkos::View<double, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        host(&result);
    detail::audited_deep_copy(host, Kokkos::subview(total_view, 0),
                              sizeof(double), detail::CopyRole::ToHost);
    state.stats.result_download_bytes += sizeof(double);
    if (std::isnan(result))
        throw std::domain_error("Cholesky log determinant is not a number");
    return result;
}

double KokkosFactor::lowerFrobeniusNorm() const
{
    auto& state = *workspace_.impl_;
    std::lock_guard<std::mutex> lock(state.mutex);
    state.rejectFinalized();
    if (order_ <= 0) return 0.0;
    const auto factor = state.factor;
    const int n = order_;
    double squares = 0.0;
    Kokkos::parallel_reduce(
        "gpr resident factor frobenius norm",
        Kokkos::RangePolicy<detail::exec_space>(0, n),
        KOKKOS_LAMBDA(const int row, double& sum) {
            double partial = 0.0;
            for (int column = 0; column <= row; ++column)
                partial += factor(row, column) * factor(row, column);
            sum += partial;
        },
        squares);
    state.stats.result_download_bytes += sizeof(double);
    return std::sqrt(squares);
}

double KokkosFactor::schurRelativeError() const
{
    if (order_ <= 0) return std::numeric_limits<double>::epsilon();
    const double frobenius = lowerFrobeniusNorm();
    // Same residual bound as upperInverseNorm1. The column-sum lift alone
    // leaves out the triangular-solve error.
    const EigenMatrix identity = EigenMatrix::Identity(order_, order_);
    const EigenMatrix inverse_columns = forward(identity);
    const double infinity = std::numeric_limits<double>::infinity();
    double inverse_norm = infinity;
    if (inverse_columns.rows() == order_ && inverse_columns.cols() == order_ &&
        inverse_columns.allFinite()) {
        EigenMatrix factor(order_, order_);
        {
            auto& state = *workspace_.impl_;
            std::lock_guard<std::mutex> lock(state.mutex);
            state.rejectFinalized();
            detail::to_eigen(state.factor, factor);
            state.stats.result_download_bytes +=
                detail::byte_count(factor.size());
        }
        factor.triangularView<Eigen::StrictlyUpper>().setZero();
        if (factor.allFinite()) {
            const double computed =
                inverse_columns.cwiseAbs().colwise().sum().maxCoeff();
            const EigenMatrix residual = identity - factor * inverse_columns;
            const double residual_norm =
                residual.allFinite()
                    ? residual.cwiseAbs().colwise().sum().maxCoeff()
                    : infinity;
            const double factor_norm =
                factor.cwiseAbs().colwise().sum().maxCoeff();
            inverse_norm = upperInverseNorm1FromResidual(
                computed, residual_norm, factor_norm, order_);
        }
    }
    return choleskySchurRelativeError(order_, frobenius, inverse_norm);
}

EigenMatrix KokkosFactor::forward(const EigenMatrix& rhs) const
{
    auto& state = workspace_.ensureState();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.checkBoundSolve(rhs)) return EigenMatrix(order_, rhs.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    state.uploadRhs(rhs);
    detail::solve_lower(detail::exec_space{}, state.factor, state.work, false);
    return state.download(state.work);
}

EigenMatrix KokkosFactor::backward(const EigenMatrix& rhs) const
{
    auto& state = workspace_.ensureState();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.checkBoundSolve(rhs)) return EigenMatrix(order_, rhs.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    state.uploadRhs(rhs);
    detail::solve_lower(detail::exec_space{}, state.factor, state.work, true);
    return state.download(state.work);
}

EigenMatrix KokkosFactor::solve(const EigenMatrix& rhs) const
{
    auto& state = workspace_.ensureState();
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
    auto& state = workspace_.ensureState();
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
    auto& state = workspace_.ensureState();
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
