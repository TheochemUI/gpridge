// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "ADAM.h"

namespace funcmin {

ADAM::ADAM()
{
    settings.setDefault();
    failedOptim = false;
}

ADAM::~ADAM()
{
    // settings.setDefault(); // Optional cleanup
}

} /* namespace funcmin */
