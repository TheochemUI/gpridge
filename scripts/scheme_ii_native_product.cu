#include "OzakiSchemeII.h"

// Scheme II product on the device, without kernel_float vectors.
extern "C" __global__ void scheme_ii_native_product(const double* left,
                                                    const double* right, int n,
                                                    double* out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    out[0] = gpr::linalg::schemeIIProductRaw(left, right, n);
}
