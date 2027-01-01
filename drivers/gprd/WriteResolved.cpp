// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "drivers/gprd/Gprd.h"
#include "drivers/gprd/ResolvedRun.h"

namespace gprd::driver {

void prepareRecord(gpr::cli::DriverRecord& record, const CliArgs& cli,
                   bool writer)
{
    record.prepare(
        cli.pos_file.empty() ? "gprd.con" : cli.pos_file,
        gpr::cli::resolveFields(cliArgLines(cli), cliArgLines(CliArgs{}),
                                cli.supplied_fields, record.replaying(),
                                !cli.preset.empty()),
        {cli.pos_file, cli.orient_file, cli.config_file,
         cli.gp_population_prior, cli.model_path, cli.gp_init,
         cli.potential_params},
        writer);
}

}  // namespace gprd::driver
