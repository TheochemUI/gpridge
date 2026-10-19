// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#include <math.h>

// GP callers consume log|Gamma(x)| alone. Keep the ancillary gamma sign
// private to the calling thread, including when a calculator uses signgam.
#undef signgam
static _Thread_local int gpr_gamma_sign;
#define signgam gpr_gamma_sign
#include "src/binary64/lgamma/lgamma.c"
