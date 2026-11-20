// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

// Byte sizes and member offsets of the public C++ classes, as compiled into
// libgpr_optim. A translation unit that includes the same headers without the
// build's -D flags must report the same numbers: the layout does not depend
// on GPR_LINALG_KOKKOS, USE_RGMIN, or the other configuration macros.

#include <cstddef>

namespace gpr {

struct PublicLayoutBytes {
    std::size_t gaussian_process = 0;
    std::size_t gaussian_process_inverse_diagonal = 0;
    std::size_t backend_context = 0;
    std::size_t backend_context_kokkos_workspace = 0;
    std::size_t gpneb_config = 0;
    std::size_t gpneb_config_rgmin_method = 0;
    std::size_t dimer = 0;
    std::size_t dimer_rgmin_translation = 0;
    std::size_t atomic_dimer = 0;
    std::size_t atomic_dimer_rgmin_translation = 0;
};

// Compiled into libgpr_optim, so the numbers are the library's layout.
PublicLayoutBytes libraryPublicLayout();

// Defined by the layout consumer test, which includes these headers without
// the build's -D flags. Not part of libgpr_optim.
PublicLayoutBytes consumerPublicLayout();

}  // namespace gpr
