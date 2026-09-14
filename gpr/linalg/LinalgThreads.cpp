// SPDX-License-Identifier: MIT
#include "LinalgThreads.h"

#include <Eigen/Core>

#ifdef EIGEN_USE_BLAS
extern "C" int openblas_get_num_threads();
extern "C" void openblas_set_num_threads(int);
#endif

namespace gpr::linalg {

void configureLinalgThreads(int threads)
{
    if (threads < 1) threads = 1;
    Eigen::setNbThreads(threads);
#ifdef EIGEN_USE_BLAS
    openblas_set_num_threads(threads);
#endif
}

int blasThreadCount() noexcept
{
#ifdef EIGEN_USE_BLAS
    return openblas_get_num_threads();
#else
    return 0;
#endif
}

}  // namespace gpr::linalg
