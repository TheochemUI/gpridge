/* SPDX-License-Identifier: MIT
 * The Pt(111) heptamer pair the Python periodic-band test runs, and the
 * ASE Morse calculator that test uses. C and Fortran both call these.
 */
#ifndef PERIODIC_CASE_H
#define PERIODIC_CASE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n_atoms;
    int n_fixed;
    double* reactant;
    double* product;
    int* atomic_numbers;
    int* is_fixed;
    double cell[9];
} periodic_system_t;

/* dir holds reactant.con and product.con. 0 on success. */
int periodic_system_load(const char* dir, periodic_system_t* system);
void periodic_system_free(periodic_system_t* system);

/* ASE MorsePotential of the periodic benchmark. Gradient is -force. */
void periodic_morse(int n_coords, const double* positions, double* energy,
                    double* gradient, void* user_data);

/* 1 when a pair at the Morse minimum has energy -depth and no force. */
int periodic_pair_is_at_minimum(void);

/* 0 when the band matches the Python GPLocalBand path. why is always
 * written when why_cap > 0. */
int periodic_matches_python(const double* energies, int n_total, double barrier,
                            int oracle_calls, int max_image, char* why,
                            int why_cap);

#ifdef __cplusplus
}
#endif

#endif
