// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPRIDGE_DRIVERS_GPRD_MAIN_H
#define GPRIDGE_DRIVERS_GPRD_MAIN_H

namespace gprd::driver {

/// Runs the gprd driver. An exception that escapes it ends the run with its
/// message and exit status 1.
int driverMain(int argc, char** argv);

}  // namespace gprd::driver

#endif  // GPRIDGE_DRIVERS_GPRD_MAIN_H
