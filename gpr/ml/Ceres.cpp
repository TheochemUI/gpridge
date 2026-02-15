// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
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
