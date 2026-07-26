// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "Ceres.h"

namespace funcmin {

Ceres::Ceres()
{
    // CeresOptimizationSettings defaults its common block in its own
    // constructor; the outer setDefault() this used to call no longer exists.
    failedOptim = false;
}

Ceres::~Ceres() = default;
}  // namespace funcmin
