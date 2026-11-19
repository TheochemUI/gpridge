// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

/**
 * @file EnvironmentKokkosAssembly.h
 * @brief Species-environment covariance blocks assembled as Kokkos kernels.
 *
 * The same flat work items the stdpar GPU executor runs (EnvironmentPairJets,
 * EnvironmentWeightedJacobians, EnvironmentBlockEntries) run here on the
 * Kokkos execution space, over environment data that lives in that space's
 * memory. Every work item has one writer per output entry and a fixed
 * summation order, so the blocks do not depend on how the tasks are
 * scheduled. The Gram step contracts each left Jacobian with its weighted
 * right Jacobian, one task per entry, with the feature sum in ascending
 * order.
 *
 * The blocks are downloaded once, as a host vector, because the Kokkos
 * backend takes host Eigen operands (KokkosWorkspace retains only the
 * physical factor in execution memory). The Kokkos types stay out of this
 * header; EnvironmentKokkosAssembly.cpp holds the kernels
 * (EnvironmentKokkosAssembly.cu with CUDA).
 */

#ifndef GPR_LINALG_KOKKOS
#error "EnvironmentKokkosAssembly.h needs -Dlinalg_backend=kokkos"
#endif

#include <Eigen/Core>
#include <memory>

#include "EnvironmentKernelWork.h"

namespace gpr::kokkos_environment {

namespace detail {
struct EnvironmentStorage;
}

/// Environment data of one configuration set, in execution memory.
class DeviceEnvironments {
public:
    DeviceEnvironments() = default;
    explicit DeviceEnvironments(
        std::shared_ptr<const detail::EnvironmentStorage> storage)
        : storage_(std::move(storage))
    {
    }

    [[nodiscard]] bool empty() const noexcept
    {
        return !storage_;
    }
    [[nodiscard]] const detail::EnvironmentStorage* storage() const noexcept
    {
        return storage_.get();
    }

private:
    std::shared_ptr<const detail::EnvironmentStorage> storage_;
};

/// Copy the environments of @p source to execution memory.
[[nodiscard]] DeviceEnvironments upload(
    const gpr::detail::EnvironmentBatchView& source);

/// Covariance blocks of the pairs in @p batch, one (1 + dl) x (1 + dr)
/// column-major block per pair and channel, in the order of the stdpar
/// executor. @p batch names host index arrays; its environment views are
/// replaced by @p left and @p right, which live in execution memory. The
/// blocks are copied to the host once, after the last kernel.
[[nodiscard]] Eigen::VectorXd assemble(
    const DeviceEnvironments& left, const DeviceEnvironments& right,
    const gpr::detail::EnvironmentPairBatch& batch);

}  // namespace gpr::kokkos_environment
