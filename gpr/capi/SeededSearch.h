// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include "gpr_optim_c.h"

namespace gpr {
namespace io {
struct TrainedGpState;
}

namespace capi {

gpr_neb_t searchLocalWithState(gpr_oracle_fn oracle, void* user_data,
                               gpr_atoms_t atoms, const double* box,
                               const double* R_initial, const double* R_final,
                               int n_coords, int n_images,
                               const gpr_neb_config_t* config,
                               const gpr_local_band_config_t* local,
                               const io::TrainedGpState* seed);

gpr_neb_t searchPeriodicWithState(
    gpr_oracle_fn oracle, void* user_data, gpr_atoms_t atoms, const double* box,
    const double* R_initial, const double* R_final, int n_coords, int n_images,
    const gpr_periodic_band_config_t* periodic,
    const gpr_local_band_config_t* local, const io::TrainedGpState* seed);

}  // namespace capi
}  // namespace gpr
