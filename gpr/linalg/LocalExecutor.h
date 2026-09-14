// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <cstddef>
#include <functional>

namespace gpr::linalg {

/// Process default captured by subsequently constructed local executors.
/// Configure before constructing models; CPU allocation and BLAS thread
/// limits belong to the application that owns the process.
void configureKernelThreads(int threads);

/// Bounded execution of independent outputs, without MPI calls or numerical
/// reductions. Each callback owns its output storage. Exceptions reach the
/// calling thread after workers join, in increasing work-index order.
class LocalExecutor {
public:
    LocalExecutor();
    explicit LocalExecutor(int concurrency);
    [[nodiscard]] int concurrency() const noexcept
    {
        return concurrency_;
    }
    [[nodiscard]] static bool parallelAvailable() noexcept;
    void forEach(std::size_t count,
                 const std::function<void(std::size_t)>& operation) const;

private:
    int concurrency_;
};

}  // namespace gpr::linalg
