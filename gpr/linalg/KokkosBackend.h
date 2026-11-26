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
Eigen::VectorXd bordered_cholesky_diagonal(const EigenMatrix& factor,
                                           const EigenMatrix& rhs,
                                           const Eigen::VectorXd& prior);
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
    /// ||L||_F over the lower triangle, reduced on the device.
    double lowerFrobeniusNorm() const;
    /// choleskySchurRelativeError of this factor. ||L||_F is reduced on the
    /// device. ||L^-1||_1 is upperInverseNorm1FromResidual around the
    /// computed inverse, the same residual bound as the dense path. A
    /// nonpositive order returns machine epsilon, matching
    /// choleskySchurRelativeError.
    double schurRelativeError() const;

private:
    friend class KokkosMolecularPosterior;
    explicit KokkosFactor(const detail::KokkosDeviceFactor& factor);
    Eigen::Index order_;
    mutable KokkosWorkspace workspace_;
};
}  // namespace gpr::linalg
