/* SPDX-License-Identifier: MIT
 * ASE's MorsePotential on the periodic heptamer, shared by the C and
 * Fortran tests. The pair energy is
 *   epsilon * exp(rho0 * (1 - r/r0)) * (exp(rho0 * (1 - r/r0)) - 2)
 * with the quintic cutoff ASE uses between rcut1 and rcut2. Distances
 * are minimum images of the cell.
 */
#include "periodic_case.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The Python test's Morse parameters: depth (eV), range (1/A), minimum (A).
 * ASE takes the range as rho0 = range * minimum. */
#define MORSE_DEPTH 0.7102
#define MORSE_RANGE 1.6047
#define MORSE_MINIMUM 2.897
#define MORSE_CUTOFF 9.5
/* ASE switches the potential off over the last half angstrom. */
#define MORSE_SWITCH 0.5
#define MORSE_RHO0 (MORSE_RANGE * MORSE_MINIMUM)
#define PLATINUM 78

static double fcut(double r, double inner, double outer)
{
    double s;
    if (r <= inner) return 1.0;
    if (r >= outer) return 0.0;
    s = 1.0 - (r - inner) / (outer - inner);
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s));
}

static double fcut_d(double r, double inner, double outer)
{
    double s, width;
    if (r <= inner || r >= outer) return 0.0;
    width = outer - inner;
    s = 1.0 - (r - inner) / width;
    return -(30.0 * s * s * s * s - 60.0 * s * s * s + 30.0 * s * s) / width;
}

static int invert_cell(const double cell[9], double inv[9])
{
    const double a = cell[0], b = cell[1], c = cell[2];
    const double d = cell[3], e = cell[4], f = cell[5];
    const double g = cell[6], h = cell[7], i = cell[8];
    const double det =
        a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (!(fabs(det) > 0.0)) return -1;
    inv[0] = (e * i - f * h) / det;
    inv[1] = (c * h - b * i) / det;
    inv[2] = (b * f - c * e) / det;
    inv[3] = (f * g - d * i) / det;
    inv[4] = (a * i - c * g) / det;
    inv[5] = (c * d - a * f) / det;
    inv[6] = (d * h - e * g) / det;
    inv[7] = (b * g - a * h) / det;
    inv[8] = (a * e - b * d) / det;
    return 0;
}

/* cartesian = fractional * cell (rows of cell are the lattice vectors). */
static void minimum_image(const double cell[9], const double inv[9],
                          const double* a, const double* b, double out[3])
{
    double delta[3], frac[3];
    int k, row;
    for (k = 0; k < 3; ++k)
        delta[k] = b[k] - a[k];
    /* r = s * cell, cell rows are the lattice vectors, so s = r * inv(cell). */
    for (row = 0; row < 3; ++row) {
        frac[row] = inv[row] * delta[0] + inv[3 + row] * delta[1] +
                    inv[6 + row] * delta[2];
        frac[row] -= round(frac[row]);
    }
    for (k = 0; k < 3; ++k)
        out[k] =
            frac[0] * cell[k] + frac[1] * cell[3 + k] + frac[2] * cell[6 + k];
}

void periodic_morse(int n_coords, const double* positions, double* energy,
                    double* gradient, void* user_data)
{
    const double* cell = (const double*)user_data;
    const double r0 = MORSE_MINIMUM;
    const double inner = MORSE_CUTOFF - MORSE_SWITCH;
    const double outer = MORSE_CUTOFF;
    const int n_atoms = n_coords / 3;
    double inv[9];
    double total = 0.0;
    int i, j, k;

    for (k = 0; k < n_coords; ++k)
        gradient[k] = 0.0;
    if (n_atoms < 1 || invert_cell(cell, inv) != 0) {
        *energy = nan("");
        return;
    }
    for (i = 0; i < n_atoms; ++i) {
        const double* ri = positions + 3 * i;
        for (j = i + 1; j < n_atoms; ++j) {
            double vec[3], r, expf, cutoff, dc, pair, de, inv_r;
            minimum_image(cell, inv, ri, positions + 3 * j, vec);
            r = sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]);
            if (!(r > 0.0) || r > outer) continue;
            expf = exp(MORSE_RHO0 * (1.0 - r / r0));
            cutoff = fcut(r, inner, outer);
            dc = fcut_d(r, inner, outer);
            pair = MORSE_DEPTH * expf * (expf - 2.0);
            de = (-2.0 * MORSE_DEPTH * MORSE_RHO0 / r0) * expf * (expf - 1.0);
            de = de * cutoff + pair * dc;
            total += pair * cutoff;
            inv_r = 1.0 / r;
            for (k = 0; k < 3; ++k) {
                const double force = de * vec[k] * inv_r;
                gradient[3 * i + k] -= force;
                gradient[3 * j + k] += force;
            }
        }
    }
    *energy = total;
}

static int read_con(const char* path, double** positions, int** fixed, int* n,
                    double cell[9])
{
    FILE* file = fopen(path, "r");
    char line[512];
    double* xyz = NULL;
    int* flags = NULL;
    int count = 0, cap = 0, saw_coordinates = 0, have_cell = 0;
    if (!file) return -1;
    while (fgets(line, sizeof line, file)) {
        double a, b, c;
        int flag, id, nread;
        if (!saw_coordinates) {
            if (strncmp(line, "Coordinates", 11) == 0) saw_coordinates = 1;
            nread = sscanf(line, "%lf %lf %lf", &a, &b, &c);
            if (!have_cell && nread == 3 && a > 1.0 && b > 1.0 && c > 1.0) {
                cell[0] = a;
                cell[4] = b;
                cell[8] = c;
                have_cell = 1;
            }
            continue;
        }
        nread = sscanf(line, "%lf %lf %lf %d %d", &a, &b, &c, &flag, &id);
        if (nread < 4) break;
        if (count == cap) {
            cap = cap == 0 ? 64 : cap * 2;
            xyz = (double*)realloc(xyz, (size_t)cap * 3 * sizeof(double));
            flags = (int*)realloc(flags, (size_t)cap * sizeof(int));
            if (!xyz || !flags) {
                fclose(file);
                free(xyz);
                free(flags);
                return -1;
            }
        }
        xyz[3 * count] = a;
        xyz[3 * count + 1] = b;
        xyz[3 * count + 2] = c;
        flags[count] = flag;
        ++count;
    }
    fclose(file);
    if (!have_cell || count == 0) {
        free(xyz);
        free(flags);
        return -1;
    }
    *positions = xyz;
    *fixed = flags;
    *n = count;
    return 0;
}

int periodic_system_load(const char* dir, periodic_system_t* system)
{
    char reactant_path[4096], product_path[4096];
    double* reactant = NULL;
    double* product = NULL;
    int *fixed_r = NULL, *fixed_p = NULL;
    int n_r = 0, n_p = 0, i, n_fixed = 0;
    double cell_r[9] = {0}, cell_p[9] = {0};
    memset(system, 0, sizeof *system);
    snprintf(reactant_path, sizeof reactant_path, "%s/reactant.con", dir);
    snprintf(product_path, sizeof product_path, "%s/product.con", dir);
    if (read_con(reactant_path, &reactant, &fixed_r, &n_r, cell_r) != 0 ||
        read_con(product_path, &product, &fixed_p, &n_p, cell_p) != 0 ||
        n_r != n_p) {
        free(reactant);
        free(product);
        free(fixed_r);
        free(fixed_p);
        return -1;
    }
    system->atomic_numbers = (int*)malloc((size_t)n_r * sizeof(int));
    system->is_fixed = (int*)malloc((size_t)n_r * sizeof(int));
    if (!system->atomic_numbers || !system->is_fixed) {
        free(reactant);
        free(product);
        free(fixed_r);
        free(fixed_p);
        periodic_system_free(system);
        return -1;
    }
    for (i = 0; i < n_r; ++i) {
        system->atomic_numbers[i] = PLATINUM;
        system->is_fixed[i] = (fixed_r[i] != 0 && fixed_p[i] != 0) ? 1 : 0;
        if (system->is_fixed[i]) ++n_fixed;
    }
    system->n_atoms = n_r;
    system->n_fixed = n_fixed;
    system->reactant = reactant;
    system->product = product;
    memcpy(system->cell, cell_r, sizeof system->cell);
    free(fixed_r);
    free(fixed_p);
    return 0;
}

int periodic_pair_is_at_minimum(void)
{
    /* Isolated pair at the well bottom, inside the cutoff: energy is minus
     * the depth and the force vanishes. */
    const double cell[9] = {40.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 40.0};
    double x[6] = {0.0, 0.0, 0.0, MORSE_MINIMUM, 0.0, 0.0};
    double energy = 0.0, gradient[6];
    int k;
    periodic_morse(6, x, &energy, gradient, (void*)cell);
    if (fabs(energy - (-MORSE_DEPTH)) > 1e-9) return 0;
    for (k = 0; k < 6; ++k)
        if (fabs(gradient[k]) > 1e-8) return 0;
    return 1;
}

void periodic_system_free(periodic_system_t* system)
{
    free(system->reactant);
    free(system->product);
    free(system->atomic_numbers);
    free(system->is_fixed);
    memset(system, 0, sizeof *system);
}

/* The Python GPLocalBand path on this heptamer (fmax 0.01, 8 images,
 * L2, 400 steps): 20 oracle calls, barrier 0.58973477689960419.
 * The pair spline keeps the minimum-image shift and the near/tail
 * partition on the geometry being evaluated, and the radial cubic is
 * multiplied by the C2 quintic envelope. These energies are that path. */
static const int kReferenceReady = 1;
static const int kOracleCalls = 20;
static const int kMaxImage = 4;
static const double kBarrier = 0.58973477689960419;
static const double kEnergies[10] = {-1776.7866445808922, -1776.6986082782923,
                                     -1776.4905320231919, -1776.282913687992,
                                     -1776.1969098039926, -1776.253098970355,
                                     -1776.4028304739095, -1776.5888154447275,
                                     -1776.7393262626226, -1776.798688029653};
static const double kEnergyTol = 1e-8;

int periodic_matches_python(const double* energies, int n_total, double barrier,
                            int oracle_calls, int max_image, char* why,
                            int why_cap)
{
    int i;
    if (!kReferenceReady) {
        snprintf(why, (size_t)why_cap,
                 "python reference is not recorded (calls %d barrier %.12g "
                 "image %d n %d)",
                 oracle_calls, barrier, max_image, n_total);
        return 1;
    }
    if (n_total != (int)(sizeof kEnergies / sizeof kEnergies[0])) {
        snprintf(why, (size_t)why_cap, "image count %d", n_total);
        return 1;
    }
    if (oracle_calls != kOracleCalls) {
        snprintf(why, (size_t)why_cap, "oracle calls %d, python %d",
                 oracle_calls, kOracleCalls);
        return 1;
    }
    if (max_image != kMaxImage) {
        snprintf(why, (size_t)why_cap, "max image %d, python %d", max_image,
                 kMaxImage);
        return 1;
    }
    if (fabs(barrier - kBarrier) > kEnergyTol) {
        snprintf(why, (size_t)why_cap, "barrier %.12g, python %.12g", barrier,
                 kBarrier);
        return 1;
    }
    for (i = 0; i < n_total; ++i) {
        if (fabs(energies[i] - kEnergies[i]) > kEnergyTol) {
            snprintf(why, (size_t)why_cap, "energy %d %.12g, python %.12g", i,
                     energies[i], kEnergies[i]);
            return 1;
        }
    }
    snprintf(why, (size_t)why_cap, "ok");
    return 0;
}
