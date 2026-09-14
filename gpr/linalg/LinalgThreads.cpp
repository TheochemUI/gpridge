// SPDX-License-Identifier: MIT
#include "LinalgThreads.h"

#ifdef EIGEN_USE_BLAS
extern "C" int openblas_get_num_threads();
#endif

namespace gpr::linalg {

int blasThreadCount() noexcept
{
#ifdef EIGEN_USE_BLAS
    return openblas_get_num_threads();
#else
    return 0;
#endif
}

}  // namespace gpr::linalg
