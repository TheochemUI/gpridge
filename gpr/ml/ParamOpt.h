#pragma once

#include <variant>

#include "ADAM.h"
#include "SCG.h"

namespace funcmin {
using ParamOptimizer = std::variant<ADAM, SCG>;
}
