// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <memory>
#include <span>
#include <string>

namespace gpr::detail {
struct EnvironmentPairBatch;
}

namespace gpr::linalg {

/// Owns a device context; numerical inputs and outputs belong to each call.
/// The implementation joins device work before returning to MPI callers.
class EnvironmentGpuExecutor {
public:
    explicit EnvironmentGpuExecutor(const std::string& library);
    ~EnvironmentGpuExecutor();
    EnvironmentGpuExecutor(const EnvironmentGpuExecutor&) = delete;
    EnvironmentGpuExecutor& operator=(const EnvironmentGpuExecutor&) = delete;

    void assemble(const ::gpr::detail::EnvironmentPairBatch& batch,
                  std::span<double> output) const;

private:
    struct Impl;
    std::unique_ptr<Impl> implementation_;
};

/// Native entry points select the device before constructing model contexts.
/// Existing models retain their execution context when this default changes.
void configureEnvironmentGpu(const std::string& library);
[[nodiscard]] std::shared_ptr<const EnvironmentGpuExecutor>
configuredEnvironmentGpu();

}  // namespace gpr::linalg
