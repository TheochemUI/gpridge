extern "C" __device__ double trunc(double);
extern "C" __device__ void* malloc(unsigned long);
extern "C" __device__ void free(void*);

#include "OzakiSchemeII.h"

namespace gpr::linalg {
#define SCHEME_I_HD __device__
#include "SchemeIProduct.inl"
#undef SCHEME_I_HD
}  // namespace gpr::linalg

extern "C" __global__ void scheme_i_product(const double* left,
                                            const double* right, int n,
                                            double* out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    out[0] = gpr::linalg::schemeIProductRaw(left, right, n);
}
