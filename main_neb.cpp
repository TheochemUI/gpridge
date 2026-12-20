// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// gprn entry point. The driver itself is in drivers/gprn, declared in
// drivers/gprn/Gprn.h.

#include "drivers/gprn/Main.h"

int main(int argc, char** argv)
{
    return gprn::driver::driverMain(argc, argv);
}
