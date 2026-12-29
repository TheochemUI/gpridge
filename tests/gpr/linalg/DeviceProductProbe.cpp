// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Scheme I fails before writing a value. Scheme II has no entry point.
extern "C" int scheme_i_product_launch_v1(const double*, const double*, int,
                                          double*)
{
    return -19;
}
