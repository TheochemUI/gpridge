// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

// The workspace is one shared_ptr. It is a member of BackendContext, which
// every public model includes, so this header stays free of Kokkos headers
// and of the GPR_LINALG_KOKKOS / GPR_KOKKOS_* macros. A consumer that omits
// those macros has the same BackendContext layout as the library.

#include <Eigen/Core>
#include <memory>
#include <mutex>

#include "../../backend/Macros.h"

namespace gpr::linalg {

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
///
/// The execution-space state is created on the first call. A
/// default-constructed workspace is empty, so a non-Kokkos build can embed one
/// without linking the Kokkos runtime.
class KokkosWorkspace {
public:
    KokkosWorkspace() = default;
    ~KokkosWorkspace() = default;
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
    Impl& ensureState() const;
    mutable std::shared_ptr<Impl> impl_;
    mutable std::once_flag impl_once_;
};

/// True when the Kokkos execution memory is the host. A non-Kokkos build
/// does not call this. Host memory is already the execution space, so a
/// factor that lives in an Eigen matrix does not cross a boundary.
[[nodiscard]] bool kokkosHostExecutionMemory() noexcept;

}  // namespace gpr::linalg
