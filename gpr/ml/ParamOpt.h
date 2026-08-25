// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_PARAMOPT_H_
#define GPR_ML_PARAMOPT_H_

#include <variant>

#include "MapLBFGS.h"
#include "SCG.h"
#ifdef USE_RGMIN
// Same MAP penalty as SCG.inl with the loop in rgmin. Carried in the
// variant so the mode can select it; the in-tree SCG stays the default.
#include "RgminOpt.h"
#include "RgminScg.h"
#endif

// The variant spells out every combination rather than composing, because
// std::variant has no way to append an alternative conditionally.
#if defined(USE_CERES) && defined(USE_RGMIN)

namespace funcmin {
using ParamOptimizer = std::variant<SCG, MapLBFGS, Ceres, RgminScg, RgminOpt>;
}

#elif defined(USE_CERES)

namespace funcmin {
using ParamOptimizer = std::variant<SCG, MapLBFGS, Ceres>;
}

#elif defined(USE_RGMIN)

namespace funcmin {
using ParamOptimizer = std::variant<SCG, MapLBFGS, RgminScg, RgminOpt>;
}

#else

namespace funcmin {
using ParamOptimizer = std::variant<SCG, MapLBFGS>;
}

#endif

#endif  // GPR_ML_PARAMOPT_H_
