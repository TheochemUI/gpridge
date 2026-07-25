// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ATOMICDIMEREXITSTATUS_H_
#define GPR_ATOMICDIMEREXITSTATUS_H_

#include <cstdlib>

#include "AtomicDimer.h"

namespace atmd {

inline int convergenceExitCode(const AtomicDimer& dimer) noexcept
{
    return dimer.getConverged() ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace atmd

#endif  // GPR_ATOMICDIMEREXITSTATUS_H_
