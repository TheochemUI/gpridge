#pragma once

#include <variant>

#include "ADAM.h"
#include "SCG.h"
#ifdef USE_CERES
#include "Ceres.h"

namespace funcmin {
using ParamOptimizer = std::variant<ADAM, SCG, Ceres>;
}

#else

namespace funcmin {
using ParamOptimizer = std::variant<ADAM, SCG>;
}

#endif
