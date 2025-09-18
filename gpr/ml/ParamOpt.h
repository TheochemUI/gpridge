#pragma once

#include <variant>

#include "ADAM.h"
#include "SCG.h"
#include "HiGHS_IPM.hpp"

namespace funcmin {
using ParamOptimizer = std::variant<ADAM, SCG, HiGHS_IPM>;
}
