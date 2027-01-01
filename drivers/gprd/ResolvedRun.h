// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <string>
#include <vector>

#include "gpr/cli/ResolvedParams.h"

namespace gprd::driver {

struct CliArgs;

std::vector<std::string> cliArgLines(const CliArgs& cli);

/// @brief Capture resolved dimer settings before the first evaluation.
void prepareRecord(gpr::cli::DriverRecord& record, const CliArgs& cli,
                   bool writer);

}  // namespace gprd::driver
