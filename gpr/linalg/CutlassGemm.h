// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file CutlassGemm.h
 * @brief Optional CUTLASS GEMM facade for rank-local dense products.
 *
 * The header is always includable.  Non-CUDA builds expose the same API
 * but report compiled() == false and throw on GEMM entry points.  CUDA
 * translation units provide the implementation when GPR_HAVE_CUTLASS is
 * defined by the build system.
 */

#ifndef GPR_LINALG_CUTLASS_GEMM_H_
#define GPR_LINALG_CUTLASS_GEMM_H_

#include <stdexcept>
#include <string>

#include "../../backend/Macros.h"

namespace gpr {
namespace linalg {
namespace cutlass {

#ifdef GPR_HAVE_CUTLASS

[[nodiscard]] bool compiled() noexcept;
[[nodiscard]] bool available() noexcept;
[[nodiscard]] bool availableForLocalRank(int local_rank,
                                         int local_nprocs) noexcept;
[[nodiscard]] EigenMatrix gemm_nn(const EigenMatrix& A, const EigenMatrix& B);
void setPluginPath(std::string path);

#else

[[nodiscard]] inline bool compiled() noexcept
{
    return false;
}

[[nodiscard]] inline bool available() noexcept
{
    return false;
}

inline void setPluginPath(std::string path)
{
    (void)path;
}

[[nodiscard]] inline bool availableForLocalRank(int local_rank,
                                                int local_nprocs) noexcept
{
    (void)local_rank;
    (void)local_nprocs;
    return false;
}

[[nodiscard]] inline EigenMatrix gemm_nn(const EigenMatrix& A,
                                         const EigenMatrix& B)
{
    (void)A;
    (void)B;
    throw std::logic_error(
        "CUTLASS GEMM requested in a build without GPR_HAVE_CUTLASS");
}

#endif

}  // namespace cutlass
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_CUTLASS_GEMM_H_
