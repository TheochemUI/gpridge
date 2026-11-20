// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "gpr/PublicLayout.h"

#include <cstddef>

#include "gpr/AtomicDimer.h"
#include "gpr/dimer/Dimer.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/neb/GPNEB.h"

namespace gpr {

PublicLayoutBytes libraryPublicLayout()
{
    PublicLayoutBytes out;
    out.gaussian_process = sizeof(GaussianProcessRegression);
    out.gaussian_process_inverse_diagonal =
        offsetof(GaussianProcessRegression, training_inverse_diagonal_);
    out.backend_context = sizeof(linalg::BackendContext);
    out.backend_context_kokkos_workspace =
        offsetof(linalg::BackendContext, kokkos_);
    out.gpneb_config = sizeof(neb::GPNEBConfig);
    out.gpneb_config_rgmin_method = offsetof(neb::GPNEBConfig, rgmin_method);
    out.dimer = sizeof(::dimer::Dimer);
    out.dimer_rgmin_translation = offsetof(::dimer::Dimer, rgmin_trans_);
    out.atomic_dimer = sizeof(atmd::AtomicDimer);
    out.atomic_dimer_rgmin_translation =
        offsetof(atmd::AtomicDimer, rgmin_trans_);
    return out;
}

}  // namespace gpr
