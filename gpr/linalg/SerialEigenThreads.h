// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_LINALG_SERIAL_EIGEN_THREADS_H_
#define GPR_LINALG_SERIAL_EIGEN_THREADS_H_

#include "LinalgThreads.h"

namespace gpr {
namespace linalg {

/// Serialize callers that temporarily force Eigen's global thread budget to 1,
/// restoring the previous budget when the outermost scope exits. Reentrant on
/// the owning thread so nested scopes (e.g. AtomicInducingPosterior calling
/// DenseLLTInverse) neither deadlock nor restore early.
///
/// Internal to libgpridge, not public API: only DenseLLTInverse.cpp and
/// AtomicInducingPosterior.cpp use it, and no installed header declares or
/// includes it, so this header is not installed. The class is hidden so the
/// shared library's exported symbol set does not grow, and so no other module
/// can depend on its layout.
#if defined(__GNUC__)
class __attribute__((visibility("hidden"))) ScopedSerialEigenThreads {
#else
class ScopedSerialEigenThreads {
#endif
public:
    ScopedSerialEigenThreads();
    ~ScopedSerialEigenThreads();
    ScopedSerialEigenThreads(const ScopedSerialEigenThreads&) = delete;
    ScopedSerialEigenThreads& operator=(const ScopedSerialEigenThreads&) =
        delete;

private:
    ScopedSerialProducts products_;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SERIAL_EIGEN_THREADS_H_
