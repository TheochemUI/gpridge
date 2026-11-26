/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * C API tests for gpr_neb_request_sidpp:
 *  - the library default reproduces SIDPP bit-for-bit;
 *  - a false request selects classic per-image IDPP and produces a different
 *    initial path from SIDPP and from linear (use_idpp = 0);
 *  - both gpr_neb_search and gpr_neb_search_gp consume the request;
 *  - invalid values (neither 0 nor 1) are rejected by the setter.
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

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

#define N_ATOMS 3
#define N_COORDS (3 * N_ATOMS)
#define N_INTERIOR 5
#define N_TOTAL (N_INTERIOR + 2)

static const double kReactant[N_COORDS] = {-0.5612310241546865,
                                           0.0,
                                           0.0,
                                           0.5612310241546865,
                                           0.0,
                                           0.0,
                                           -0.75,
                                           0.95,
                                           0.15};

static const double kProduct[N_COORDS] = {-0.5612310241546865,
                                          0.0,
                                          0.0,
                                          0.5612310241546865,
                                          0.0,
                                          0.0,
                                          0.75,
                                          -0.95,
                                          0.35};

/* Pinned atom-2 coordinates for interior images 1..5 of the trimer above. */
static const double kIdppAtom2[N_INTERIOR][3] = {
    {-0.549425849352, 0.871796539834, 0.252362156268},
    {-0.276747231380, 0.735240789065, 0.503059487255},
    {-0.005276116288, 0.000000000000, 0.874271888949},
    {0.271201572763, -0.682443989795, 0.610607780343},
    {0.543413045257, -0.847656360236, 0.423828180118},
};

static const double kIdppEnergies[N_INTERIOR] = {
    -2.307739917090, -2.326913156400, -2.246670310989, -2.267492929418,
    -2.308091365361};

static const double kSidppAtom2[N_INTERIOR][3] = {
    {-0.464952547752, 0.797255807189, 0.439981072727},
    {-0.187315733319, 0.509432492205, 0.710275479271},
    {0.091166939153, 0.121016409512, 0.865368899772},
    {0.352959293011, -0.305998493898, 0.855910845991},
    {0.578115648024, -0.691217067436, 0.671661445087},
};

static const double kSidppEnergies[N_INTERIOR] = {
    -2.252352126975, -2.292865219533, -2.219091476015, -2.240829625281,
    -2.270918467960};

static const double kLinearMidEnergy = 2615.453971743676;
static const double kSidppVsIdppLinf = 0.376445495897;
static const double kSidppVsIdppL2 = 0.890717601899;
static const double kSidppVsLinearLinf = 0.615368899772;
static const double kSidppVsLinearL2 = 1.407978599556;
static const double kIdppVsLinearLinf = 0.624271888949;
static const double kIdppVsLinearL2 = 1.240962135742;

static int close_to(double a, double b, double tol)
{
    return fabs(a - b) <= tol;
}

static void lj_oracle(int n_coords, const double* x, double* e, double* g,
                      void* user_data)
{
    int* calls = (int*)user_data;
    ++(*calls);
    gpr_potential_lj(x, n_coords / 3, 1.0, 1.0, e, g);
}

static void collect_band(gpr_neb_t result, double positions[N_TOTAL][N_COORDS],
                         double energies[N_TOTAL])
{
    int i;
    CHECK(gpr_neb_result_n_images(result) == N_TOTAL);
    CHECK(gpr_neb_result_all_energies(result, energies, N_TOTAL) ==
          GPR_SUCCESS);
    for (i = 0; i < N_TOTAL; ++i) {
        CHECK(gpr_neb_result_image_positions(result, i, positions[i],
                                             N_COORDS) == GPR_SUCCESS);
    }
}

static void band_diff(const double* a, const double* b, double* linf_out,
                      double* l2_out)
{
    double linf = 0.0;
    double l2 = 0.0;
    int i, k;
    for (i = 1; i <= N_INTERIOR; ++i) {
        for (k = 0; k < N_COORDS; ++k) {
            double d = a[i * N_COORDS + k] - b[i * N_COORDS + k];
            if (fabs(d) > linf) linf = fabs(d);
            l2 += d * d;
        }
    }
    *linf_out = linf;
    *l2_out = sqrt(l2);
}

static void test_initial_paths_standard(void)
{
    double lin_pos[N_TOTAL][N_COORDS], lin_e[N_TOTAL];
    double idpp_pos[N_TOTAL][N_COORDS], idpp_e[N_TOTAL];
    double sidpp_pos[N_TOTAL][N_COORDS], sidpp_e[N_TOTAL];
    double def_pos[N_TOTAL][N_COORDS], def_e[N_TOTAL];
    double gp_idpp_pos[N_TOTAL][N_COORDS], gp_idpp_e[N_TOTAL];
    double gp_sidpp_pos[N_TOTAL][N_COORDS], gp_sidpp_e[N_TOTAL];
    double linf, l2;
    gpr_neb_config_t cfg;
    gpr_neb_t res;
    gpr_atoms_t atoms;
    int calls, i, k;

    /* The C config layout is unchanged; SIDPP is a library default. */
    cfg = gpr_neb_config_defaults();
    CHECK(cfg.use_idpp == 0);

    /* 1. Linear interpolation (use_idpp = 0). */
    calls = 0;
    cfg = gpr_neb_config_defaults();
    cfg.mode = GPR_NEB_STANDARD;
    cfg.max_outer_iter = 0;
    cfg.n_atoms = N_ATOMS;
    cfg.use_idpp = 0;
    cfg.verbose = 0;
    res = gpr_neb_search(lj_oracle, &calls, kReactant, kProduct, N_COORDS,
                         N_INTERIOR, &cfg);
    CHECK(res != NULL);
    if (!res) return;
    CHECK(calls == N_TOTAL);
    CHECK(gpr_neb_result_oracle_calls(res) == N_TOTAL);
    CHECK(gpr_neb_result_outer_iterations(res) == 0);
    collect_band(res, lin_pos, lin_e);
    gpr_neb_result_destroy(res);
    CHECK(close_to(lin_pos[3][6], 0.0, 1e-12));
    CHECK(close_to(lin_pos[3][7], 0.0, 1e-12));
    CHECK(close_to(lin_pos[3][8], 0.25, 1e-12));
    CHECK(close_to(lin_e[3], kLinearMidEnergy, 1e-6));

    /* 2. Classic per-image IDPP (use_idpp = 1, SIDPP request false). */
    calls = 0;
    cfg = gpr_neb_config_defaults();
    cfg.mode = GPR_NEB_STANDARD;
    cfg.max_outer_iter = 0;
    cfg.n_atoms = N_ATOMS;
    cfg.use_idpp = 1;
    cfg.verbose = 0;
    CHECK(gpr_neb_request_sidpp(0) == GPR_SUCCESS);
    res = gpr_neb_search(lj_oracle, &calls, kReactant, kProduct, N_COORDS,
                         N_INTERIOR, &cfg);
    CHECK(res != NULL);
    if (!res) return;
    CHECK(calls == N_TOTAL);
    CHECK(gpr_neb_result_oracle_calls(res) == N_TOTAL);
    CHECK(gpr_neb_result_outer_iterations(res) == 0);
    collect_band(res, idpp_pos, idpp_e);
    gpr_neb_result_destroy(res);
    for (i = 0; i < N_INTERIOR; ++i) {
        for (k = 0; k < 3; ++k) {
            CHECK(close_to(idpp_pos[i + 1][6 + k], kIdppAtom2[i][k], 1e-9));
        }
        CHECK(close_to(idpp_e[i + 1], kIdppEnergies[i], 1e-9));
    }

    /* 3. Sequential IDPP (use_idpp = 1, SIDPP request true). */
    calls = 0;
    cfg = gpr_neb_config_defaults();
    cfg.mode = GPR_NEB_STANDARD;
    cfg.max_outer_iter = 0;
    cfg.n_atoms = N_ATOMS;
    cfg.use_idpp = 1;
    cfg.verbose = 0;
    CHECK(gpr_neb_request_sidpp(1) == GPR_SUCCESS);
    res = gpr_neb_search(lj_oracle, &calls, kReactant, kProduct, N_COORDS,
                         N_INTERIOR, &cfg);
    CHECK(res != NULL);
    if (!res) return;
    CHECK(calls == N_TOTAL);
    CHECK(gpr_neb_result_oracle_calls(res) == N_TOTAL);
    CHECK(gpr_neb_result_outer_iterations(res) == 0);
    collect_band(res, sidpp_pos, sidpp_e);
    gpr_neb_result_destroy(res);
    for (i = 0; i < N_INTERIOR; ++i) {
        for (k = 0; k < 3; ++k) {
            CHECK(close_to(sidpp_pos[i + 1][6 + k], kSidppAtom2[i][k], 1e-9));
        }
        CHECK(close_to(sidpp_e[i + 1], kSidppEnergies[i], 1e-9));
    }

    /* 4. Leaving the request unset reproduces explicit SIDPP
     *    bit-for-bit. */
    calls = 0;
    cfg = gpr_neb_config_defaults();
    cfg.mode = GPR_NEB_STANDARD;
    cfg.max_outer_iter = 0;
    cfg.n_atoms = N_ATOMS;
    cfg.use_idpp = 1;
    cfg.verbose = 0;
    res = gpr_neb_search(lj_oracle, &calls, kReactant, kProduct, N_COORDS,
                         N_INTERIOR, &cfg);
    CHECK(res != NULL);
    if (!res) return;
    CHECK(calls == N_TOTAL);
    collect_band(res, def_pos, def_e);
    gpr_neb_result_destroy(res);
    CHECK(memcmp(def_pos, sidpp_pos, sizeof def_pos) == 0);
    CHECK(memcmp(def_e, sidpp_e, sizeof def_e) == 0);

    /* Exact pinned pairwise differences between linear, IDPP and SIDPP. */
    band_diff(&sidpp_pos[0][0], &idpp_pos[0][0], &linf, &l2);
    CHECK(close_to(linf, kSidppVsIdppLinf, 1e-9));
    CHECK(close_to(l2, kSidppVsIdppL2, 1e-9));

    band_diff(&sidpp_pos[0][0], &lin_pos[0][0], &linf, &l2);
    CHECK(close_to(linf, kSidppVsLinearLinf, 1e-9));
    CHECK(close_to(l2, kSidppVsLinearL2, 1e-9));

    band_diff(&idpp_pos[0][0], &lin_pos[0][0], &linf, &l2);
    CHECK(close_to(linf, kIdppVsLinearLinf, 1e-9));
    CHECK(close_to(l2, kIdppVsLinearL2, 1e-9));

    /* 5. GP-accelerated NEB entry point (gpr_neb_search_gp, max_outer=0). */
    atoms = gpr_atoms_create_simple(N_ATOMS);
    CHECK(atoms != NULL);
    if (!atoms) return;

    calls = 0;
    cfg = gpr_neb_config_defaults();
    cfg.mode = GPR_NEB_GP_OIE;
    cfg.max_outer_iter = 0;
    cfg.use_idpp = 1;
    cfg.verbose = 0;
    CHECK(gpr_neb_request_sidpp(0) == GPR_SUCCESS);
    res = gpr_neb_search_gp(lj_oracle, &calls, atoms, NULL, kReactant, kProduct,
                            N_COORDS, N_INTERIOR, &cfg);
    CHECK(res != NULL);
    if (res) {
        CHECK(calls == 2);
        CHECK(gpr_neb_result_oracle_calls(res) == 2);
        CHECK(gpr_neb_result_outer_iterations(res) == 0);
        collect_band(res, gp_idpp_pos, gp_idpp_e);
        gpr_neb_result_destroy(res);
        CHECK(memcmp(gp_idpp_pos, idpp_pos, sizeof gp_idpp_pos) == 0);
    }

    calls = 0;
    cfg = gpr_neb_config_defaults();
    cfg.mode = GPR_NEB_GP_OIE;
    cfg.max_outer_iter = 0;
    cfg.use_idpp = 1;
    cfg.verbose = 0;
    CHECK(gpr_neb_request_sidpp(1) == GPR_SUCCESS);
    res = gpr_neb_search_gp(lj_oracle, &calls, atoms, NULL, kReactant, kProduct,
                            N_COORDS, N_INTERIOR, &cfg);
    CHECK(res != NULL);
    if (res) {
        CHECK(calls == 2);
        CHECK(gpr_neb_result_oracle_calls(res) == 2);
        CHECK(gpr_neb_result_outer_iterations(res) == 0);
        collect_band(res, gp_sidpp_pos, gp_sidpp_e);
        gpr_neb_result_destroy(res);
        CHECK(memcmp(gp_sidpp_pos, sidpp_pos, sizeof gp_sidpp_pos) == 0);
        band_diff(&gp_sidpp_pos[0][0], &gp_idpp_pos[0][0], &linf, &l2);
        CHECK(close_to(linf, kSidppVsIdppLinf, 1e-9));
        CHECK(close_to(l2, kSidppVsIdppL2, 1e-9));
    }

    gpr_atoms_destroy(atoms);
}

static void test_invalid_sidpp_request_rejected(void)
{
    const int bad_values[3] = {-1, 2, 99};
    size_t i;

    for (i = 0; i < 3; ++i) {
        CHECK(gpr_neb_request_sidpp(bad_values[i]) == GPR_ERR_INVALID_ARG);
        CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
        CHECK(strstr(gpr_last_error(), "use_sidpp") != NULL);
    }
}

static void check_next_search_uses_default_sidpp(void)
{
    double positions[N_TOTAL][N_COORDS], energies[N_TOTAL];
    gpr_neb_config_t cfg = gpr_neb_config_defaults();
    gpr_neb_t res;
    int calls = 0;
    int i, k;

    cfg.mode = GPR_NEB_STANDARD;
    cfg.max_outer_iter = 0;
    cfg.n_atoms = N_ATOMS;
    cfg.use_idpp = 1;
    cfg.verbose = 0;
    res = gpr_neb_search(lj_oracle, &calls, kReactant, kProduct, N_COORDS,
                         N_INTERIOR, &cfg);
    CHECK(res != NULL);
    if (!res) return;
    collect_band(res, positions, energies);
    gpr_neb_result_destroy(res);
    for (i = 0; i < N_INTERIOR; ++i) {
        for (k = 0; k < 3; ++k) {
            CHECK(close_to(positions[i + 1][6 + k], kSidppAtom2[i][k], 1e-9));
        }
        CHECK(close_to(energies[i + 1], kSidppEnergies[i], 1e-9));
    }
}

static void test_rejected_searches_consume_request(void)
{
    gpr_neb_config_t cfg = gpr_neb_config_defaults();
    gpr_atoms_t atoms;
    gpr_neb_t res;
    int calls = 0;

    cfg.mode = GPR_NEB_STANDARD;
    cfg.max_outer_iter = 0;
    cfg.n_atoms = N_ATOMS;
    cfg.use_idpp = 1;
    cfg.verbose = 0;

    CHECK(gpr_neb_request_sidpp(0) == GPR_SUCCESS);
    res = gpr_neb_search(NULL, &calls, kReactant, kProduct, N_COORDS,
                         N_INTERIOR, &cfg);
    CHECK(res == NULL);
    check_next_search_uses_default_sidpp();

    CHECK(gpr_neb_request_sidpp(0) == GPR_SUCCESS);
    cfg.rff_features = -2;
    res = gpr_neb_search(lj_oracle, &calls, kReactant, kProduct, N_COORDS,
                         N_INTERIOR, &cfg);
    CHECK(res == NULL);
    cfg.rff_features = -1;
    check_next_search_uses_default_sidpp();

    atoms = gpr_atoms_create_simple(N_ATOMS);
    CHECK(atoms != NULL);
    if (!atoms) return;
    CHECK(gpr_neb_request_sidpp(0) == GPR_SUCCESS);
    res = gpr_neb_search_gp(lj_oracle, &calls, atoms, NULL, kReactant, kProduct,
                            N_COORDS, N_INTERIOR, &cfg);
    CHECK(res == NULL);
    check_next_search_uses_default_sidpp();
    gpr_atoms_destroy(atoms);
}

static void test_periodic_band_initial_precedes_request(void)
{
    double expected_positions[N_TOTAL][N_COORDS],
        actual_positions[N_TOTAL][N_COORDS];
    double expected_energies[N_TOTAL], actual_energies[N_TOTAL];
    gpr_periodic_band_config_t band = gpr_periodic_band_config_defaults();
    gpr_local_band_config_t local = gpr_local_band_config_defaults();
    gpr_atoms_t atoms = gpr_atoms_create_simple(N_ATOMS);
    gpr_neb_t expected, actual;
    int calls = 0;

    CHECK(atoms != NULL);
    if (!atoms) return;
    band.initial = GPR_PERIODIC_BAND_IDPP;
    band.fmax = 1e12;
    band.steps = 1;
    band.verbose = 0;

    expected =
        gpr_neb_search_periodic(lj_oracle, &calls, atoms, NULL, kReactant,
                                kProduct, N_COORDS, N_INTERIOR, &band, &local);
    CHECK(expected != NULL);
    if (!expected) {
        gpr_atoms_destroy(atoms);
        return;
    }
    collect_band(expected, expected_positions, expected_energies);
    gpr_neb_result_destroy(expected);

    calls = 0;
    CHECK(gpr_neb_request_sidpp(1) == GPR_SUCCESS);
    actual =
        gpr_neb_search_periodic(lj_oracle, &calls, atoms, NULL, kReactant,
                                kProduct, N_COORDS, N_INTERIOR, &band, &local);
    CHECK(actual != NULL);
    if (actual) {
        collect_band(actual, actual_positions, actual_energies);
        gpr_neb_result_destroy(actual);
        CHECK(memcmp(actual_positions, expected_positions,
                     sizeof actual_positions) == 0);
        CHECK(memcmp(actual_energies, expected_energies,
                     sizeof actual_energies) == 0);
    }
    gpr_atoms_destroy(atoms);
}

static void test_periodic_band_sidpp_initial(void)
{
    double positions[N_TOTAL][N_COORDS], energies[N_TOTAL];
    gpr_periodic_band_config_t band = gpr_periodic_band_config_defaults();
    gpr_local_band_config_t local = gpr_local_band_config_defaults();
    gpr_atoms_t atoms = gpr_atoms_create_simple(N_ATOMS);
    gpr_neb_t res;
    int calls = 0;
    int i, k;

    CHECK(atoms != NULL);
    if (!atoms) return;
    band.initial = GPR_PERIODIC_BAND_SIDPP;
    band.fmax = 1e12;
    band.steps = 1;
    band.verbose = 0;
    res =
        gpr_neb_search_periodic(lj_oracle, &calls, atoms, NULL, kReactant,
                                kProduct, N_COORDS, N_INTERIOR, &band, &local);
    CHECK(res != NULL);
    if (!res) {
        gpr_atoms_destroy(atoms);
        return;
    }
    collect_band(res, positions, energies);
    gpr_neb_result_destroy(res);
    for (i = 0; i < N_INTERIOR; ++i) {
        for (k = 0; k < 3; ++k) {
            CHECK(close_to(positions[i + 1][6 + k], kSidppAtom2[i][k], 1e-9));
        }
        CHECK(close_to(energies[i + 1], kSidppEnergies[i], 1e-9));
    }
    gpr_atoms_destroy(atoms);
}

int main(void)
{
    test_initial_paths_standard();
    test_invalid_sidpp_request_rejected();
    test_rejected_searches_consume_request();
    test_periodic_band_initial_precedes_request();
    test_periodic_band_sidpp_initial();

    if (failures > 0) {
        fprintf(stderr, "CapiNebSidppTest: %d failure(s)\n", failures);
        return 1;
    }
    printf("CapiNebSidppTest: all checks passed\n");
    return 0;
}
