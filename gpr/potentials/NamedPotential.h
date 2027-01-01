// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <map>
#include <string>
#include <string_view>

#include "PotentialWrapper.h"

namespace pot {

/// A potential by name, with the parameters that replace its defaults.
struct PotentialSelection {
    std::string name;
    std::map<std::string, std::string> parameters;
};

/// Reads key=value pairs separated by white space, commas or semicolons, for
/// example "u0=0.5 psi=2.4". A value in double quotes may contain separators:
/// model_path="/data/my model.pt". No space stands around the equals sign. A
/// pair without a key or a value, a repeated key and an open quote throw
/// std::invalid_argument.
std::map<std::string, std::string> parsePotentialParameters(
    std::string_view text);

/// Builds the selected potential, by the compiled rgpot backend
/// (makeRgpotPotential) or by an engine library (openEngine). The parameter
/// oracle takes engine or direct; without it a library or a params_path
/// selects the engine, and any other selection takes the route
/// selectOraclePath gives the name. All other parameters belong to that route.
/// A name, key or value the route does not accept throws
/// std::invalid_argument; a library or an engine that does not open throws
/// PotentialUnavailable.
PotentialWrapper makeNamedPotential(const PotentialSelection& selection);

}  // namespace pot
