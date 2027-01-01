// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "drivers/gprn/Gprn.h"

namespace gprn::driver {

void prepareRecord(gpr::cli::DriverRecord& record, const CliArgs& cli,
                   bool writer)
{
    const auto path = [](const char* name) { return name ? name : ""; };
    record.prepare(
        cli.output && *cli.output ? cli.output : "gpr_neb_out.h5",
        resolvedCliFields(cli, record.replaying()),
        {path(cli.reactant_file), path(cli.product_file), path(cli.config_file),
         path(cli.gp_population_prior), path(cli.model_path), cli.gp_init,
         cli.potential_params, cli.lammps_params},
        writer);
}

}  // namespace gprn::driver
