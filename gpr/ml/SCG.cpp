// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * SCG.cpp
 *
 *  Created on: 20 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "SCG.h"

namespace funcmin {

SCG::SCG()
{
    settings.setDefault();
    failedOptim = false;
    exhaustedIterationBudget = false;
}

SCG::~SCG()
{
    settings.setDefault();
}

} /* namespace funcmin */
