// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "PotentialWrapper.h"

#include "rgpot/Potential.hpp"

namespace pot {

PotentialWrapper PotentialWrapper::from_rgpot(
    std::shared_ptr<rgpot::PotentialBase> pot)
{
    if (!pot) {
        throw std::invalid_argument(
            "PotentialWrapper: rgpot shared pointer must not be null");
    }
    return from_rgpot_caller(
        [pot = std::move(pot)](
            const rgpot::types::AtomMatrix& positions,
            const std::vector<int>& atmtypes,
            const std::array<std::array<double, 3>, 3>& cell) {
            return (*pot)(positions, atmtypes, cell);
        });
}

} /* End namespace pot */
