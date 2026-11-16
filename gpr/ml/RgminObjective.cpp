// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "RgminObjective.h"

#ifdef USE_RGMIN

#include <cstdio>

void funcmin::RgminTensorDeleter::operator()(
    DLManagedTensorVersioned* tensor) const noexcept
{
    rgmin_tensor_free(tensor);
}

rgmin_status_t funcmin::RgminCallbackFailure::capture(
    const char* callback) noexcept
{
    if (!error_) {
        error_ = std::current_exception();
        callback_ = callback;
    }
    return RGMIN_INTERNAL_ERROR;
}

void funcmin::RgminCallbackFailure::report() const noexcept
{
    if (!error_) return;
    try {
        std::rethrow_exception(error_);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "rgmin %s callback failed: %s\n", callback_,
                     error.what());
    } catch (...) {
        std::fprintf(stderr,
                     "rgmin %s callback failed: non-standard exception\n",
                     callback_);
    }
}

Eigen::Map<const Eigen::VectorXd> funcmin::tensorToVec(
    const DLManagedTensorVersioned* tensor)
{
    const auto& view = tensor->dl_tensor;
    const auto* data = reinterpret_cast<const double*>(
        static_cast<const uint8_t*>(view.data) +
        static_cast<std::size_t>(view.byte_offset));
    return Eigen::Map<const Eigen::VectorXd>(data, view.shape[0]);
}

Eigen::Map<Eigen::VectorXd> funcmin::tensorToVec(
    DLManagedTensorVersioned* tensor)
{
    auto& view = tensor->dl_tensor;
    auto* data =
        reinterpret_cast<double*>(static_cast<uint8_t*>(view.data) +
                                  static_cast<std::size_t>(view.byte_offset));
    return Eigen::Map<Eigen::VectorXd>(data, view.shape[0]);
}

#endif  // USE_RGMIN
