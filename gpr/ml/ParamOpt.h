// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_PARAMOPT_H_
#define GPR_ML_PARAMOPT_H_

#include <variant>

#include "MapLBFGS.h"
#include "SCG.h"
#ifdef USE_CERES
#include "Ceres.h"

namespace funcmin {
using ParamOptimizer = std::variant<SCG, MapLBFGS, Ceres>;
}

#else

namespace funcmin {
using ParamOptimizer = std::variant<SCG, MapLBFGS>;
}

#endif  // USE_CERES

#endif  // GPR_ML_PARAMOPT_H_
