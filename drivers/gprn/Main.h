// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPRIDGE_DRIVERS_GPRN_MAIN_H
#define GPRIDGE_DRIVERS_GPRN_MAIN_H

namespace gprn::driver {

/// Runs the gprn driver. An exception that escapes it ends the run with its
/// message and exit status 1.
int driverMain(int argc, char** argv);

}  // namespace gprn::driver

#endif  // GPRIDGE_DRIVERS_GPRN_MAIN_H
