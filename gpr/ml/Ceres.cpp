// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Ceres.h"

namespace funcmin {

Ceres::Ceres()
{
    settings.setDefault();
    failedOptim = false;
}

Ceres::~Ceres()
{
    settings.setDefault();
}
}  // namespace funcmin
