// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>

#include "../../backend/Macros.h"
#include "BackendInterface.h"

#if !defined(GPR_KOKKOS_EXECUTION_KIND) || !defined(GPR_KOKKOS_MEMORY_KIND)
#include "KokkosBuildConfig.h"
#endif
#if !defined(GPR_KOKKOS_EXECUTION_KIND) || !defined(GPR_KOKKOS_MEMORY_KIND)
#error \
    "KokkosBackend.h needs GPR_KOKKOS_EXECUTION_KIND and GPR_KOKKOS_MEMORY_KIND from the build"
#endif

namespace gpr::linalg {

template <>
struct BackendTraits<backend::KokkosTag> {
    using matrix_type = EigenMatrix;
    using vector_type = Eigen::VectorXd;
    static constexpr const char* name = "kokkos";
    // Fixed by the Kokkos installation. The build reads its device list and
    // passes the result in, because only the device translation units may
    // include Kokkos headers (meson.build, linalg_backend == 'kokkos').
    static constexpr ExecutionKind execution =
        ExecutionKind::GPR_KOKKOS_EXECUTION_KIND;
    static constexpr MemoryKind memory = MemoryKind::GPR_KOKKOS_MEMORY_KIND;
    static constexpr ArithmeticClass arithmetic =
        ArithmeticClass::Unconstrained;
    // The Backend.h operation set takes host Eigen operands, so each call
    // stages them; KokkosWorkspace and KokkosFactor keep the physical factor
    // in execution memory across solves.
    static constexpr bool resident = false;
    static constexpr bool retains_factor = true;
    static constexpr bool distributed = false;
};

/// Dense operations execute in the installed Kokkos execution space.
/// GPU inputs and results cross the host interface as Eigen matrices.
bool cholesky(const EigenMatrix& C, EigenMatrix& L);
Eigen::VectorXd forward_solve(const EigenMatrix& factor,
                              const Eigen::VectorXd& rhs);
Eigen::VectorXd back_solve(const EigenMatrix& factor,
                           const Eigen::VectorXd& rhs);
EigenMatrix forward_solve_mat(const EigenMatrix& factor,
                              const EigenMatrix& rhs);
EigenMatrix back_solve_mat(const EigenMatrix& factor, const EigenMatrix& rhs);
Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
    const EigenMatrix& factor, const EigenMatrix& rhs);
EigenMatrix cholesky_inverse(const EigenMatrix& factor);
double trace_product(const EigenMatrix& first, const EigenMatrix& second);
double log_det_cholesky(const EigenMatrix& factor);

namespace detail {
struct KokkosDeviceFactor;
inline int kokkosSolverExtent(std::size_t extent)
{
    if (extent > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error(
            "Kokkos factor exceeds the solver integer range");
    return static_cast<int>(extent);
}
}  // namespace detail

/// Copies between host matrices and one workspace's execution memory space.
/// Byte counts include explicit copies for CPU execution spaces.
struct KokkosTransferStats {
    std::size_t factor_uploads = 0, factor_upload_bytes = 0,
                rhs_upload_bytes = 0, result_download_bytes = 0;
};

struct KokkosTransferDirectionStats {
    std::size_t calls = 0;
    std::size_t bytes = 0;
};

/// Every wrapped deep_copy and create_mirror. `boundary_to_execution` and
/// `boundary_to_host` are the logical host/execution crossings. On a
/// host-memory backend those crossings are also recorded as mirror copies,
/// with the same call and byte totals the device backend records as H2D/D2H.
struct KokkosTransferAuditStats {
    KokkosTransferDirectionStats host_to_device;
    KokkosTransferDirectionStats device_to_host;
    KokkosTransferDirectionStats device_to_device;
    KokkosTransferDirectionStats host_to_host;
    KokkosTransferDirectionStats boundary_to_execution;
    KokkosTransferDirectionStats boundary_to_host;
    std::size_t mirror_create_calls = 0;
    std::size_t mirror_create_bytes = 0;
    /// Largest single logical crossing. A resident operation's largest
    /// crossing is a packed input or a requested output, never a factor.
    std::size_t max_boundary_to_execution = 0;
    std::size_t max_boundary_to_host = 0;
};

void resetKokkosTransferAuditStats() noexcept;
[[nodiscard]] KokkosTransferAuditStats kokkosTransferAuditStats() noexcept;

namespace detail {
void recordKokkosDeepCopy(bool source_host, bool destination_host,
                          std::size_t bytes) noexcept;
void recordKokkosMirrorCreate(std::size_t bytes) noexcept;
void recordKokkosBoundaryToExecution(std::size_t bytes) noexcept;
void recordKokkosBoundaryToHost(std::size_t bytes) noexcept;
}  // namespace detail

/// Device copy of one physical host factor plus reusable device buffers.
/// Every call takes the factor explicitly. The resident copy is reused only
/// when the supplied factor has the same shape and identical stored entries as
/// the host witness of the last upload; any other factor, including the same
/// storage after in-place mutation, is uploaded again. Inputs and results
/// remain host matrices. Calls on one workspace are serialized. Device storage
/// is released at the start of Kokkos::finalize, after which device
/// operations throw std::logic_error.
class KokkosWorkspace {
public:
    KokkosWorkspace();
    ~KokkosWorkspace();
    KokkosWorkspace(const KokkosWorkspace&) = delete;
    KokkosWorkspace& operator=(const KokkosWorkspace&) = delete;

    /// L X = B.
    EigenMatrix forward(const EigenMatrix& factor, const EigenMatrix& rhs);
    /// L^T X = B.
    EigenMatrix backward(const EigenMatrix& factor, const EigenMatrix& rhs);
    /// L L^T X = B with one right-hand-side upload and one result download.
    EigenMatrix solve(const EigenMatrix& factor, const EigenMatrix& rhs);
    /// Squared column norms of L^{-1} B; only the norms are downloaded.
    Eigen::VectorXd squaredNorms(const EigenMatrix& factor,
                                 const EigenMatrix& rhs);
    /// (L L^T)^{-1}, formed on the device from the resident factor.
    EigenMatrix inverse(const EigenMatrix& factor);

    KokkosTransferStats transferStats() const;
    /// Zeroes the counters; the resident factor is kept.
    void resetTransferStats();
    /// Releases the resident factor and all device buffers; counters are kept.
    void clear();

private:
    friend class KokkosFactor;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

/// Immutable physical factor, copied once into owned execution-space storage.
/// The source matrix may change or be destroyed without changing this factor.
/// Queries upload their right-hand sides and return only their results; they
/// do not inspect the host factor. Each factor owns its solve workspace.
class KokkosMolecularPosterior;

class KokkosFactor {
public:
    explicit KokkosFactor(const EigenMatrix& factor);
    KokkosFactor(const KokkosFactor&) = delete;
    KokkosFactor& operator=(const KokkosFactor&) = delete;

    [[nodiscard]] Eigen::Index order() const noexcept
    {
        return order_;
    }
    EigenMatrix forward(const EigenMatrix& rhs) const;
    EigenMatrix backward(const EigenMatrix& rhs) const;
    EigenMatrix solve(const EigenMatrix& rhs) const;
    Eigen::VectorXd squaredNorms(const EigenMatrix& rhs) const;
    EigenMatrix inverse() const;
    [[nodiscard]] KokkosTransferStats transferStats() const;
    void resetTransferStats();
    double halfLogDeterminant() const;

private:
    friend class KokkosMolecularPosterior;
    explicit KokkosFactor(const detail::KokkosDeviceFactor& factor);
    Eigen::Index order_;
    mutable KokkosWorkspace workspace_;
};
}  // namespace gpr::linalg
