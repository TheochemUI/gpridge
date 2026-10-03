// SPDX-License-Identifier: MIT
#include "gpr/neb/rgsaddle_c_abi.h"

extern "C" rgsaddle_status_t rgsaddle_abi_stamp(rgsaddle_version_t* output)
{
    if (output == nullptr) return RGSADDLE_SHAPE;
    *output = {RGSADDLE_ABI_MAJOR, GPR_TEST_RGSADDLE_ABI_MINOR};
    return RGSADDLE_OK;
}
