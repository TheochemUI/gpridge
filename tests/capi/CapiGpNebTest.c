/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * GP-accelerated NEB through the C API: a Lennard-Jones adatom hops between
 * neighbouring hollows of a frozen 5 x 4 square layer, across the bridge
 * between them. gpr_neb_search_gp, gpr_neb_search_gp_potential and
 * gpr_ocineb_search each converge on the bridge saddle with fewer oracle
 * evaluations than a plain climbing-image NEB of the same band, the frozen
 * atoms stay where they are, and the report says a GP ran. Under the
 * reproducible linalg mode the GP-OIE bands take the oracle calls that
 * tests/meson.build pins for the backend, at every thread and rank count.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef GPR_TEST_MPI
#include <mpi.h>
#endif

#include "gpr/capi/gpr_optim_c.h"

static int failures = 0;

/* Oracle calls of the GP-OIE bands, pinned for each linalg backend by
 * gp_neb_pins in tests/meson.build. */
#ifndef GPR_TEST_GP_OIE_CALLS
#error "GPR_TEST_GP_OIE_CALLS comes from the build"
#endif

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "%s:%d: check failed: %s (last error: %s)\n", \
                    __FILE__, __LINE__, #cond, gpr_last_error());         \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

#define NX 5
#define NY 4
#define N_FROZEN (NX * NY)
#define N_ATOMS (N_FROZEN + 1)
#define N_COORDS (3 * N_ATOMS)
#define N_IMAGES 5

/* Nearest-neighbour spacing of the layer: the LJ pair minimum. */
static const double kSpacing = 1.122462048309373;

/* Energy of the layer alone, subtracted so the oracle reports the
 * adatom's interaction energy. */
static double g_layer_energy = 0.0;

typedef struct {
    double layer[3 * N_FROZEN];
    int calls;
    int nonfinite; /* evaluations that returned a non-finite energy */
    unsigned long long trace; /* digest of every GP oracle call */
} adatom_state_t;

/* FNV-1a, 64 bit. The trajectory digest covers every point the GP oracle saw
 * and every energy and gradient it returned, so two runs that print one
 * digest took the same steps bit for bit. The path digest covers the band a
 * search returned. scripts/check_gp_neb_invariance.py compares both across
 * builds. */
#define DIGEST_SEED 14695981039346656037ULL

static void digest_doubles(unsigned long long* digest, const double* values,
                           long count)
{
    const unsigned char* bytes = (const unsigned char*)values;
    size_t i;
    for (i = 0; i < (size_t)count * sizeof(double); ++i) {
        *digest ^= bytes[i];
        *digest *= 1099511628211ULL;
    }
}

static void layer_positions(double* x)
{
    int i, j;
    for (j = 0; j < NY; ++j)
        for (i = 0; i < NX; ++i) {
            double* p = x + 3 * (j * NX + i);
            p[0] = i * kSpacing;
            p[1] = j * kSpacing;
            p[2] = 0.0;
        }
}

/* LJ energy and gradient of the whole system (layer, then adatom). */
static void system_energy(const double* x, double* e, double* g)
{
    gpr_potential_lj(x, N_ATOMS, 1.0, 1.0, e, g);
    *e -= g_layer_energy;
}

/* Oracle over every atom, for the GP entry points. */
static void full_oracle(int n_coords, const double* x, double* e, double* g,
                        void* user_data)
{
    adatom_state_t* state = (adatom_state_t*)user_data;
    ++state->calls;
    system_energy(x, e, g);
    if (!isfinite(*e)) ++state->nonfinite;
    digest_doubles(&state->trace, x, n_coords);
    digest_doubles(&state->trace, e, 1);
    digest_doubles(&state->trace, g, n_coords);
}

/* Force callback over every atom, for gpr_neb_search_gp_potential. */
static void full_force(long n_atoms, const double* x, const int* atomic_nrs,
                       double* f, double* e, double* variance,
                       const double* box, void* user_data)
{
    adatom_state_t* state = (adatom_state_t*)user_data;
    long k;
    (void)atomic_nrs;
    (void)box;
    ++state->calls;
    system_energy(x, e, f);
    if (!isfinite(*e)) ++state->nonfinite;
    for (k = 0; k < 3 * n_atoms; ++k) f[k] = -f[k];
    if (variance) *variance = 0.0;
    digest_doubles(&state->trace, x, 3 * n_atoms);
    digest_doubles(&state->trace, e, 1);
    digest_doubles(&state->trace, f, 3 * n_atoms);
}

/* Oracle over the adatom alone, for the plain NEB: the layer is fixed. */
static void adatom_oracle(int n_coords, const double* x, double* e, double* g,
                          void* user_data)
{
    adatom_state_t* state = (adatom_state_t*)user_data;
    double full[N_COORDS], grad[N_COORDS];
    (void)n_coords;
    ++state->calls;
    memcpy(full, state->layer, sizeof state->layer);
    memcpy(full + 3 * N_FROZEN, x, 3 * sizeof(double));
    system_energy(full, e, grad);
    memcpy(g, grad + 3 * N_FROZEN, 3 * sizeof(double));
}

/* Steepest descent of the adatom in the fixed layer. */
static void relax_adatom(const double* layer, double* adatom)
{
    double full[N_COORDS], grad[N_COORDS], e;
    int it, k;
    memcpy(full, layer, 3 * N_FROZEN * sizeof(double));
    for (it = 0; it < 40000; ++it) {
        double norm = 0.0;
        memcpy(full + 3 * N_FROZEN, adatom, 3 * sizeof(double));
        system_energy(full, &e, grad);
        for (k = 0; k < 3; ++k) {
            norm += grad[3 * N_FROZEN + k] * grad[3 * N_FROZEN + k];
            adatom[k] -= 0.004 * grad[3 * N_FROZEN + k];
        }
        if (norm < 1e-20) break;
    }
}

static gpr_atoms_t make_atoms(void)
{
    int is_frozen[N_ATOMS];
    gpr_atoms_config_t config = gpr_atoms_config_defaults();
    int i;
    for (i = 0; i < N_ATOMS; ++i) is_frozen[i] = i < N_FROZEN ? 1 : 0;
    config.n_atoms_total = N_ATOMS;
    config.is_frozen = is_frozen;
    return gpr_atoms_create(&config);
}

static gpr_neb_config_t band_config(gpr_neb_mode_t mode)
{
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = mode;
    config.verbose = 0;
    config.use_idpp = 0;
    config.climbing_image = 1;
    config.conv_tol = 0.05;
    config.max_outer_iter = mode == GPR_NEB_STANDARD ? 2000 : 150;
    return config;
}

/* The highest image sits on the bridge between the hollows, and the
 * layer has not moved. */
static void check_saddle(gpr_neb_t result, const double* initial,
                         double bridge_height)
{
    double x[N_COORDS];
    const double* adatom = x + 3 * N_FROZEN;
    int imax = gpr_neb_result_max_energy_image(result);
    CHECK(gpr_neb_result_n_images(result) == N_IMAGES + 2);
    CHECK(imax > 0 && imax < N_IMAGES + 1);
    CHECK(gpr_neb_result_image_positions(result, imax, x, N_COORDS) ==
          GPR_SUCCESS);
    CHECK(memcmp(x, initial, 3 * N_FROZEN * sizeof(double)) == 0);
    printf("  saddle adatom (%.4f, %.4f, %.4f), bridge (%.4f, %.4f, %.4f)\n",
           adatom[0], adatom[1], adatom[2], 2.0 * kSpacing, 1.5 * kSpacing,
           bridge_height);
    CHECK(fabs(adatom[0] - 2.0 * kSpacing) < 0.05);
    CHECK(fabs(adatom[1] - 1.5 * kSpacing) < 0.05);
    CHECK(fabs(adatom[2] - bridge_height) < 0.05);
}

static void report_of(gpr_neb_t result, gpr_neb_report_t* report)
{
    memset(report, 0, sizeof *report);
    report->struct_size = sizeof *report;
    CHECK(gpr_neb_result_report(result, report) == GPR_SUCCESS);
}

/* Oracle evaluations of a band over every MPI rank, the band and the dimer
 * bursts together. The callbacks of one rank are that rank's share. */
static long band_calls(const gpr_neb_report_t* report)
{
    return report->oracle_calls + report->dimer_oracle_calls;
}

/* At one rank the callbacks are every evaluation of the band. */
static void check_callbacks(const adatom_state_t* state,
                            const gpr_neb_report_t* report)
{
    CHECK(report->callback_calls == state->calls);
    if (gpr_mpi_world_size() == 1) CHECK(state->calls == band_calls(report));
}

/* The callbacks of every rank. A rank counts the evaluations it ran, so the
 * band's evaluations are covered by their sum. Every rank takes part. */
static long callbacks_over_ranks(const gpr_neb_report_t* report)
{
    long total = report->callback_calls;
#ifdef GPR_TEST_MPI
    int initialized = 0;
    CHECK(MPI_Initialized(&initialized) == MPI_SUCCESS);
    if (initialized)
        CHECK(MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_LONG, MPI_SUM,
                            MPI_COMM_WORLD) == MPI_SUCCESS);
#endif
    return total;
}

/* The trajectory digest of a finished search, then the digest of the
 * positions and energy of every image of the band it returned. Under MPI
 * the oracle calls of a rank are its own share, so only the band digest
 * is printed: every rank holds the whole band. */
static void print_digests(const char* label, gpr_neb_t result,
                          unsigned long long trace)
{
    unsigned long long path = DIGEST_SEED;
    double x[N_COORDS], e;
    int i;
    for (i = 0; i < gpr_neb_result_n_images(result); ++i) {
        CHECK(gpr_neb_result_image_positions(result, i, x, N_COORDS) ==
              GPR_SUCCESS);
        CHECK(gpr_neb_result_image_energy(result, i, &e) == GPR_SUCCESS);
        digest_doubles(&path, x, N_COORDS);
        digest_doubles(&path, &e, 1);
    }
    if (gpr_mpi_world_size() == 1)
        printf("%s trajectory %016llx\n", label, trace);
    printf("%s path %016llx\n", label, path);
}

int main(void)
{
    adatom_state_t state;
    double initial[N_COORDS], final_state[N_COORDS];
    double hollow_a[3], hollow_b[3], plain_saddle[3];
    double plain_barrier;
    gpr_atoms_t atoms;
    gpr_neb_config_t plain_config = band_config(GPR_NEB_STANDARD);
    gpr_neb_config_t gp_config = band_config(GPR_NEB_GP_OIE);
    gpr_neb_report_t report;
    gpr_neb_t plain, gp;
    int plain_calls, gp_oie_calls, imax;
    long calls;
    const char* omp_threads = getenv("OMP_NUM_THREADS");

    CHECK(GPR_ABI_CHECK() == GPR_SUCCESS);

    /* Under mpiexec the ranks write to one pipe. Whole lines keep a rank's
     * report out of another's. */
    setvbuf(stdout, NULL, _IOLBF, 0);

    /* The pins hold for the reproducible mode. Select it instead of relying
     * on the default. Selecting a mode reapplies the configured thread
     * count, so the count of OMP_NUM_THREADS is configured after it. */
    CHECK(gpr_set_linalg_mode("reproducible") == GPR_SUCCESS);
    CHECK(strcmp(gpr_linalg_mode(), "reproducible") == 0);
    CHECK(gpr_set_linalg_threads(omp_threads && atoi(omp_threads) > 0
                                     ? atoi(omp_threads)
                                     : 1) == GPR_SUCCESS);

    layer_positions(state.layer);
    g_layer_energy = 0.0;
    {
        double grad[3 * N_FROZEN];
        gpr_potential_lj(state.layer, N_FROZEN, 1.0, 1.0, &g_layer_energy,
                         grad);
    }

    /* Hollow A and its mirror image across the bridge plane x = 2a. */
    hollow_a[0] = 1.5 * kSpacing;
    hollow_a[1] = 1.5 * kSpacing;
    hollow_a[2] = 0.8;
    relax_adatom(state.layer, hollow_a);
    hollow_b[0] = 4.0 * kSpacing - hollow_a[0];
    hollow_b[1] = hollow_a[1];
    hollow_b[2] = hollow_a[2];
    memcpy(initial, state.layer, sizeof state.layer);
    memcpy(final_state, state.layer, sizeof state.layer);
    memcpy(initial + 3 * N_FROZEN, hollow_a, sizeof hollow_a);
    memcpy(final_state + 3 * N_FROZEN, hollow_b, sizeof hollow_b);
    printf("hollow A (%.4f, %.4f, %.4f)\n", hollow_a[0], hollow_a[1],
           hollow_a[2]);

    /* Plain climbing-image NEB of the adatom: the reference. */
    state.calls = 0;
    plain = gpr_neb_search(adatom_oracle, &state, hollow_a, hollow_b, 3,
                           N_IMAGES, &plain_config);
    CHECK(plain != NULL);
    if (!plain) return 1;
    plain_calls = state.calls;
    CHECK(gpr_neb_result_converged(plain) == 1);
    plain_barrier = gpr_neb_result_barrier(plain);
    imax = gpr_neb_result_max_energy_image(plain);
    CHECK(gpr_neb_result_image_positions(plain, imax, plain_saddle, 3) ==
          GPR_SUCCESS);
    report_of(plain, &report);
    CHECK(report.gp_used == 0);
    CHECK(report.callback_calls == plain_calls);
    gpr_neb_result_destroy(plain);
    printf("plain CI-NEB: barrier %.4f after %d oracle calls\n",
           plain_barrier, plain_calls);
    CHECK(fabs(plain_saddle[0] - 2.0 * kSpacing) < 0.05);

    atoms = make_atoms();
    CHECK(atoms != NULL);
    CHECK(gpr_atoms_n_moving(atoms) == 1);

    /* GP-OIE NEB over every atom with the layer frozen. */
    state.calls = 0;
    state.nonfinite = 0;
    state.trace = DIGEST_SEED;
    gp = gpr_neb_search_gp(full_oracle, &state, atoms, NULL, initial,
                           final_state, N_COORDS, N_IMAGES, &gp_config);
    CHECK(gp != NULL);
    if (gp) {
        report_of(gp, &report);
        calls = band_calls(&report);
        printf(
            "GP-OIE NEB: barrier %.4f after %ld oracle calls (%d on this "
            "rank, %ld refits, %ld outer)\n",
            report.barrier, calls, state.calls, report.hyperparameter_refits,
            report.outer_iterations);
        print_digests("GP-OIE NEB", gp, state.trace);
        CHECK(report.converged == 1);
        CHECK(report.convergence_status != GPR_NEB_NOT_CONVERGED);
        CHECK(report.gp_used == 1);
        CHECK(report.hyperparameter_refits > 0);
        check_callbacks(&state, &report);
        CHECK(state.nonfinite == 0);
        CHECK(state.calls < plain_calls);
        CHECK(calls == GPR_TEST_GP_OIE_CALLS);
        gp_oie_calls = (int)calls;
        CHECK(fabs(report.barrier - plain_barrier) < 0.02);
        check_saddle(gp, initial, plain_saddle[2]);
        gpr_neb_result_destroy(gp);
    } else {
        gp_oie_calls = 0;
    }

    /* The same band through a potential handle. */
    {
        gpr_potential_t pot = gpr_potential_from_force(full_force, &state);
        CHECK(pot != NULL);
        state.calls = 0;
        state.trace = DIGEST_SEED;
        gp = gpr_neb_search_gp_potential(pot, atoms, NULL, NULL, initial,
                                         final_state, N_COORDS, N_IMAGES,
                                         &gp_config);
        CHECK(gp != NULL);
        if (gp) {
            report_of(gp, &report);
            calls = band_calls(&report);
            printf("GP-OIE NEB (potential): barrier %.4f after %ld calls\n",
                   report.barrier, calls);
            print_digests("GP-OIE NEB (potential)", gp, state.trace);
            CHECK(report.converged == 1);
            CHECK(report.gp_used == 1);
            check_callbacks(&state, &report);
            CHECK(state.nonfinite == 0);
            CHECK(state.calls < plain_calls);
            CHECK(calls == GPR_TEST_GP_OIE_CALLS);
            CHECK(fabs(report.barrier - plain_barrier) < 0.02);
            check_saddle(gp, initial, plain_saddle[2]);
            gpr_neb_result_destroy(gp);
        }
        gpr_potential_destroy(pot);
    }

    /* OCINEB: the band with dimer bursts on the climbing image. */
    {
        gpr_ocineb_config_t oci = gpr_ocineb_config_defaults();
        CHECK(oci.use_mmf == 1);
        CHECK(oci.dimer_max_rot_iter == 10);
        state.calls = 0;
        state.trace = DIGEST_SEED;
        gp = gpr_ocineb_search(full_oracle, &state, atoms, NULL, initial,
                               final_state, N_COORDS, N_IMAGES, &gp_config,
                               &oci);
        CHECK(gp != NULL);
        if (gp) {
            report_of(gp, &report);
            calls = band_calls(&report);
            printf(
                "OCINEB: barrier %.4f after %ld calls (%ld bursts, %ld "
                "dimer calls)\n",
                report.barrier, calls, report.mmf_bursts,
                report.dimer_oracle_calls);
            print_digests("OCINEB", gp, state.trace);
            CHECK(report.converged == 1);
            CHECK(report.gp_used == 1);
            check_callbacks(&state, &report);
            CHECK(state.nonfinite == 0);
            CHECK(callbacks_over_ranks(&report) >= report.oracle_calls);
            CHECK(state.calls < plain_calls);
            /* GCC 13.3.0 takes 53 calls on this band and 32 on the GP-OIE
             * band above, at every simd_baseline and from every BLAS and
             * LAPACK build. The floor is the measured count. Three calls
             * is the slack. */
            {
                const int kMeasuredOciCalls = 53;
                const int kCallSlack = 3;
                /* A third BLAS converges this band in fewer calls; fewer
                 * is not a defect, so the measured count bounds the cost
                 * from above only. */
                CHECK(state.calls <= kMeasuredOciCalls + kCallSlack);
                CHECK(gp_oie_calls == GPR_TEST_GP_OIE_CALLS);
            }
            CHECK(fabs(report.barrier - plain_barrier) < 0.02);
            check_saddle(gp, initial, plain_saddle[2]);
            gpr_neb_result_destroy(gp);
        }
    }

    /* Arguments the GP entry points refuse. */
    state.calls = 0;
    CHECK(gpr_neb_search_gp(full_oracle, &state, atoms, NULL, initial,
                            final_state, N_COORDS, N_IMAGES,
                            &plain_config) == NULL);
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
    CHECK(gpr_neb_search_gp(full_oracle, &state, atoms, NULL, initial,
                            final_state, N_COORDS - 3, N_IMAGES,
                            &gp_config) == NULL);
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
    CHECK(gpr_neb_search_gp(full_oracle, &state, NULL, NULL, initial,
                            final_state, N_COORDS, N_IMAGES,
                            &gp_config) == NULL);
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
    {
        gpr_model_config_t model = gpr_model_config_defaults();
        model.optim_alg = GPR_OPT_FACTORIZED;
        CHECK(gpr_neb_search_gp(full_oracle, &state, atoms, &model, initial,
                                final_state, N_COORDS, N_IMAGES,
                                &gp_config) == NULL);
        CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
    }
    CHECK(state.calls == 0);

    gpr_atoms_destroy(atoms);
    if (failures) fprintf(stderr, "%d checks failed\n", failures);
    return failures ? 1 : 0;
}
