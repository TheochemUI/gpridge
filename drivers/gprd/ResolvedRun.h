// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <string>
#include <vector>

namespace gprd::driver {

struct CliArgs;

std::vector<std::string> cliArgLines(const CliArgs& cli);

/// Replace argc/argv with the command stored by --params.
bool adoptResolvedParams(int& argc, char**& argv,
                         std::vector<std::string>& storage,
                         std::vector<char*>& pointers);

/// Write the resolved record beside --pos.
void writeResolvedRun(const CliArgs& cli, int argc, char** argv,
                      bool from_params, const std::string& oracle_calls);

}  // namespace gprd::driver
