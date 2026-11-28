// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

// Compiled without the library's configuration macros (no -DGPR_LINALG_KOKKOS,
// no -DUSE_RGMIN, no other -D from the build). The sizes and offsets must
// match the copies compiled into libgpr_optim.

#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "gpr/AtomicDimer.h"
#include "gpr/PublicLayout.h"
#include "gpr/dimer/Dimer.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/neb/GPNEB.h"

namespace gpr {

PublicLayoutBytes consumerPublicLayout()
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

namespace {

bool same(const char* name, std::size_t library, std::size_t consumer)
{
    if (library == consumer) return true;
    std::fprintf(stderr, "%s: library %zu consumer %zu\n", name, library,
                 consumer);
    return false;
}

}  // namespace

int main()
{
    const gpr::PublicLayoutBytes library = gpr::libraryPublicLayout();
    const gpr::PublicLayoutBytes consumer = gpr::consumerPublicLayout();
    bool ok = true;
    ok &= same("gaussian_process", library.gaussian_process,
               consumer.gaussian_process);
    ok &= same("gaussian_process_inverse_diagonal",
               library.gaussian_process_inverse_diagonal,
               consumer.gaussian_process_inverse_diagonal);
    ok &= same("backend_context", library.backend_context,
               consumer.backend_context);
    ok &= same("backend_context_kokkos_workspace",
               library.backend_context_kokkos_workspace,
               consumer.backend_context_kokkos_workspace);
    ok &= same("gpneb_config", library.gpneb_config, consumer.gpneb_config);
    ok &= same("gpneb_config_rgmin_method", library.gpneb_config_rgmin_method,
               consumer.gpneb_config_rgmin_method);
    ok &= same("dimer", library.dimer, consumer.dimer);
    ok &= same("dimer_rgmin_translation", library.dimer_rgmin_translation,
               consumer.dimer_rgmin_translation);
    ok &= same("atomic_dimer", library.atomic_dimer, consumer.atomic_dimer);
    ok &= same("atomic_dimer_rgmin_translation",
               library.atomic_dimer_rgmin_translation,
               consumer.atomic_dimer_rgmin_translation);
    if (!ok) return EXIT_FAILURE;
    std::printf("public layout matches (%zu byte GaussianProcessRegression)\n",
                library.gaussian_process);
    return EXIT_SUCCESS;
}
