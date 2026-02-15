// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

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
