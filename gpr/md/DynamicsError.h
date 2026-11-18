// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <stdexcept>

namespace gpr::md {

/// Failure of the long-stride flow map or a constraint it is required to keep.
class DynamicsError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// The shared latent posterior variance is not a finite non-negative number.
class PosteriorVarianceError : public DynamicsError {
public:
    using DynamicsError::DynamicsError;
};

/// A FlashMD constraint cannot be met, so the predicted stride must be rejected.
class FlowConstraintError : public DynamicsError {
public:
    using DynamicsError::DynamicsError;
};

}  // namespace gpr::md
