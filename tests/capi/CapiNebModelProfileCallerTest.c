/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * A caller built against ABI 1.14, run against this library. Such a caller
 * stores the members of gpr_neb_config_t one by one, so the padding of the
 * struct, its last four bytes among them on LP64 platforms, keeps whatever
 * the memory held. Each NEB entry point that takes the struct must make the
 * run it makes when the padding is zero: the same oracle calls and the same
 * barrier.
 */

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "adatom_band.h"
#include "gpr/capi/gpr_optim_c.h"

static int failures = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "%s:%d: check failed: %s (last error: %s)\n", \
                    __FILE__, __LINE__, #cond, gpr_last_error());         \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

#define MEMBER(name)                                                           \
    {                                                                          \
        offsetof(gpr_neb_config_t, name), sizeof(((gpr_neb_config_t*)0)->name) \
    }

/* The members of gpr_neb_config_t under ABI 1.14, in order. */
static const struct {
    size_t offset;
    size_t size;
} kMembers114[] = {
    MEMBER(mode),
    MEMBER(conv_tol),
    MEMBER(max_outer_iter),
    MEMBER(max_inner_iter),
    MEMBER(inner_step_size),
    MEMBER(spring_constant),
    MEMBER(climbing_image),
    MEMBER(ci_activation_tol),
    MEMBER(n_atoms),
    MEMBER(use_idpp),
    MEMBER(acquisition),
    MEMBER(ucb_kappa),
    MEMBER(evals_per_iter),
    MEMBER(use_triplet),
    MEMBER(seed),
    MEMBER(verbose),
    MEMBER(uncertainty_mode),
    MEMBER(use_psis_laplace),
    MEMBER(use_psis_deterministic),
    MEMBER(use_delta_method),
    MEMBER(use_zbl_prior_mean),
    MEMBER(rff_features),
    MEMBER(hyperparameter_mode),
    MEMBER(hyperparameter_objective),
    MEMBER(max_inner_iter_gp),
    MEMBER(inner_conv_tol),
    MEMBER(trust_metric),
    MEMBER(use_adaptive_trust),
    MEMBER(trust_radius),
    MEMBER(trust_adaptive_A),
    MEMBER(trust_adaptive_floor),
    MEMBER(trust_t_min),
    MEMBER(trust_delta_explore),
    MEMBER(trust_half_life),
    MEMBER(trust_ratio_at_limit),
    MEMBER(scalapack_block_size),
    MEMBER(scalapack_nprow),
    MEMBER(lbfgs_max_move),
    MEMBER(lbfgs_memory),
    MEMBER(lbfgs_inverse_curvature),
    MEMBER(lbfgs_finite_difference),
    MEMBER(lbfgs_auto_scale),
    MEMBER(lbfgs_angle_reset),
    MEMBER(lbfgs_distance_reset),
    MEMBER(reparam_period),
    MEMBER(reparam_tol),
    MEMBER(use_ff_prior_mean),
};

#define N_MEMBERS_114 (sizeof kMembers114 / sizeof kMembers114[0])

/* config as the 1.14 caller leaves it: the member bytes of values over
 * memory that holds fill. */
static void fill_as_114_caller(gpr_neb_config_t* config,
                               const gpr_neb_config_t* values,
                               unsigned char fill)
{
    size_t k;
    memset(config, fill, sizeof *config);
    for (k = 0; k < N_MEMBERS_114; ++k)
        memcpy((unsigned char*)config + kMembers114[k].offset,
               (const unsigned char*)values + kMembers114[k].offset,
               kMembers114[k].size);
}

/* The bytes of gpr_neb_config_t that no 1.14 member covers, each checked
 * to hold fill. */
static size_t padding_bytes(const gpr_neb_config_t* config, unsigned char fill)
{
    unsigned char covered[sizeof(gpr_neb_config_t)];
    size_t k, n = 0;
    memset(covered, 0, sizeof covered);
    for (k = 0; k < N_MEMBERS_114; ++k)
        memset(covered + kMembers114[k].offset, 1, kMembers114[k].size);
    for (k = 0; k < sizeof covered; ++k)
        if (!covered[k]) {
            CHECK(((const unsigned char*)config)[k] == fill);
            ++n;
        }
    return n;
}

typedef enum {
    ENTRY_SEARCH,
    ENTRY_SEARCH_GP,
    ENTRY_SEARCH_LOCAL,
    ENTRY_OCINEB
} entry_t;

/* One band through entry: the oracle calls, or -1, and the barrier. */
static int run_band(adatom_band_t* band, gpr_atoms_t atoms, entry_t entry,
                    const gpr_neb_config_t* config, double* barrier)
{
    gpr_ocineb_config_t oci = gpr_ocineb_config_defaults();
    gpr_neb_t path = NULL;
    int calls;
    *barrier = 0.0;
    band->calls = 0;
    switch (entry) {
        case ENTRY_SEARCH:
            path = gpr_neb_search(adatom_only_oracle, band, band->hollow_a,
                                  band->hollow_b, 3, ADATOM_N_IMAGES, config);
            break;
        case ENTRY_SEARCH_GP:
            path = gpr_neb_search_gp(adatom_full_oracle, band, atoms, NULL,
                                     band->initial, band->final_state,
                                     ADATOM_N_COORDS, ADATOM_N_IMAGES, config);
            break;
        case ENTRY_SEARCH_LOCAL:
            path = gpr_neb_search_local(adatom_full_oracle, band, atoms, NULL,
                                        band->initial, band->final_state,
                                        ADATOM_N_COORDS, ADATOM_N_IMAGES,
                                        config, NULL);
            break;
        case ENTRY_OCINEB:
            path = gpr_ocineb_search(adatom_full_oracle, band, atoms, NULL,
                                     band->initial, band->final_state,
                                     ADATOM_N_COORDS, ADATOM_N_IMAGES, config,
                                     &oci);
            break;
    }
    CHECK(path != NULL);
    if (!path) return -1;
    calls = band->calls;
    *barrier = gpr_neb_result_barrier(path);
    gpr_neb_result_destroy(path);
    return calls;
}

int main(void)
{
    static const struct {
        const char* label;
        entry_t entry;
        gpr_neb_mode_t mode;
    } kRuns[] = {
        {"gpr_neb_search, STANDARD", ENTRY_SEARCH, GPR_NEB_STANDARD},
        {"gpr_neb_search, OIE", ENTRY_SEARCH, GPR_NEB_OIE},
        {"gpr_neb_search_gp, GP_OIE", ENTRY_SEARCH_GP, GPR_NEB_GP_OIE},
        {"gpr_neb_search_local", ENTRY_SEARCH_LOCAL, GPR_NEB_GP_LOCAL},
        {"gpr_ocineb_search", ENTRY_OCINEB, GPR_NEB_GP_OIE},
    };
    adatom_band_t band;
    gpr_atoms_t atoms;
    size_t k;

    CHECK(GPR_ABI_CHECK() == GPR_SUCCESS);
    CHECK(kMembers114[N_MEMBERS_114 - 1].offset +
              kMembers114[N_MEMBERS_114 - 1].size <=
          sizeof(gpr_neb_config_t));
    if (sizeof(void*) == 8) {
        gpr_neb_config_t probe;
        const gpr_neb_config_t values = gpr_neb_config_defaults();
        CHECK(sizeof(gpr_neb_config_t) == 280);
        CHECK(offsetof(gpr_neb_config_t, use_ff_prior_mean) == 272);
        fill_as_114_caller(&probe, &values, 0xA5);
        CHECK(padding_bytes(&probe, 0xA5) == 28);
    }

    adatom_band_init(&band);
    atoms = adatom_atoms();
    CHECK(atoms != NULL);
    if (!atoms) return 1;

    for (k = 0; k < sizeof kRuns / sizeof kRuns[0]; ++k) {
        const gpr_neb_config_t values = adatom_band_config(kRuns[k].mode);
        gpr_neb_config_t zeroed, dirty;
        double zeroed_barrier = 0.0, dirty_barrier = 0.0;
        int zeroed_calls, dirty_calls;
        fill_as_114_caller(&zeroed, &values, 0x00);
        fill_as_114_caller(&dirty, &values, 0xA5);
        (void)padding_bytes(&dirty, 0xA5);
        zeroed_calls =
            run_band(&band, atoms, kRuns[k].entry, &zeroed, &zeroed_barrier);
        dirty_calls =
            run_band(&band, atoms, kRuns[k].entry, &dirty, &dirty_barrier);
        printf(
            "%s: %d oracle calls and barrier %.12f with zero padding, "
            "%d and %.12f with 0xA5 padding\n",
            kRuns[k].label, zeroed_calls, zeroed_barrier, dirty_calls,
            dirty_barrier);
        CHECK(zeroed_calls > 0);
        CHECK(dirty_calls == zeroed_calls);
        CHECK(dirty_barrier == zeroed_barrier);
    }

    gpr_atoms_destroy(atoms);
    if (failures) fprintf(stderr, "%d checks failed\n", failures);
    return failures ? 1 : 0;
}
