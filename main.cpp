// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// gprd entry point. The driver itself is in drivers/gprd, declared in
// drivers/gprd/Gprd.h.

#include "drivers/gprd/Main.h"

int main(int argc, char** argv)
{
    return gprd::driver::driverMain(argc, argv);
}
