// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_PARAMOPT_H_
#define GPR_ML_PARAMOPT_H_

#include <variant>

// rgmin owns the SCG and L-BFGS loops on the shared GP objective.
#include "RgminOpt.h"
#include "RgminScg.h"
#if defined(USE_CERES)
#include "Ceres.h"
#endif

#if defined(USE_CERES)

namespace funcmin {
using ParamOptimizer = std::variant<RgminScg, RgminOpt, Ceres>;
}

#else

namespace funcmin {
using ParamOptimizer = std::variant<RgminScg, RgminOpt>;
}

#endif

#endif  // GPR_ML_PARAMOPT_H_
