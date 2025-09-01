/*
 * Distance.cpp
 *
 *  Created on: 30 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Distance.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <tuple>
#include <vector>

namespace aux {

Distance::Distance() { }

Distance::~Distance() { }

// Define a structure to hold the canonical representation
struct CanonicalRepresentation {
    gpr::Coord coords;
    gpr::Field<gpr::Index_t> types;
};

// Helper function now returns the full canonical representation (coords and
// types)
CanonicalRepresentation getCanonicalRepr(
    const gpr::Coord& x, const gpr::AtomsConfiguration& conf_info)
{
    gpr::Index_t N_mov = conf_info.atoms_mov.type.getSize();
    CanonicalRepresentation repr;
    repr.coords = x;  // Make a mutable copy of coordinates
    repr.types.resize(1, N_mov);

    // Create a vector of tuples to store atom info for sorting
    std::vector<std::tuple<int, double, double, double, int>> atom_sorter;
    for (gpr::Index_t i = 0; i < N_mov; ++i) {
        atom_sorter.emplace_back(conf_info.atoms_mov.type(0, i), x.at(0, i).x,
                                 x.at(0, i).y, x.at(0, i).z, i);
    }

    // Sort the atoms: primarily by type, then by x, y, z coordinates
    std::sort(atom_sorter.begin(), atom_sorter.end());

    // Reorder the coordinate and type fields based on the sorted order
    for (gpr::Index_t i = 0; i < N_mov; ++i) {
        int original_index = std::get<4>(atom_sorter[i]);
        repr.coords.set(0, i, x.at(0, original_index));
        repr.types(0, i) = conf_info.atoms_mov.type(0, original_index);
    }

    return repr;
}

void Distance::dist_max1Dlog(const gpr::Coord& x1, const gpr::Coord& x2,
                             const gpr::AtomsConfiguration& conf_info,
                             gpr::Field<double>& dist)
{
    gpr::Index_t n1 = x1.getNumRows();
    gpr::Index_t n2 = x2.getNumRows();
    gpr::Index_t N_mov = x1.getNumCols() / 3;
    gpr::Index_t N_fro = conf_info.atoms_froz_active.positions.getNumCols() / 3;

    dist.resize(n1, n2);
    dist.set(0.0);  // Initialize to zero before finding max

    // Distances between moving atoms
    if (N_mov > 1) {
        for (gpr::Index_t i = 0; i < N_mov - 1; ++i) {
            for (gpr::Index_t j = i + 1; j < N_mov; ++j) {
                for (gpr::Index_t n = 0; n < n1; ++n) {
                    double r_ij_1 = (x1.at(n, j) - x1.at(n, i)).length();
                    for (gpr::Index_t m = 0; m < n2; ++m) {
                        double r_ij_2 = (x2.at(m, j) - x2.at(m, i)).length();
                        if (r_ij_1 > 1e-9 && r_ij_2 > 1e-9) {  // Avoid log(0)
                            double tmp = fabs(log(r_ij_2 / r_ij_1));
                            if (tmp > dist(n, m)) dist(n, m) = tmp;
                        }
                    }
                }
            }
        }
    }

    // Distances from moving atoms to active frozen atoms
    if (N_fro > 0) {
        for (gpr::Index_t j = 0; j < N_mov; ++j) {
            for (gpr::Index_t i = 0; i < N_fro; ++i) {
                for (gpr::Index_t n = 0; n < n1; ++n) {
                    double r_ij_1 =
                        (x1.at(n, j) -
                         conf_info.atoms_froz_active.positions.at(0, i))
                            .length();
                    for (gpr::Index_t m = 0; m < n2; ++m) {
                        double r_ij_2 =
                            (x2.at(m, j) -
                             conf_info.atoms_froz_active.positions.at(0, i))
                                .length();
                        if (r_ij_1 > 1e-9 && r_ij_2 > 1e-9) {  // Avoid log(0)
                            double tmp = fabs(log(r_ij_2 / r_ij_1));
                            if (tmp > dist(n, m)) dist(n, m) = tmp;
                        }
                    }
                }
            }
        }
    }
}

void Distance::dist_at(const gpr::Coord& x1, const gpr::Coord& x2,
                       const gpr::AtomsConfiguration& conf_info,
                       const gpr::Field<double>& lengthscale,
                       gpr::Field<double>& dist)
{
    gpr::Index_t n1 = x1.getNumRows();
    gpr::Index_t n2 = x2.getNumRows();
    gpr::Index_t N_mov = conf_info.atoms_mov.type.getSize();
    gpr::Index_t N_fro = conf_info.atoms_froz_active.type.getSize();
    gpr::Field<double> s2;
    gpr::Index_t size_s2 = lengthscale.getSize();

    dist.resize(n1, n2);
    dist.set(0.0);

    s2.resize(1, size_s2);
    for (gpr::Index_t n = 0; n < s2.getSize(); ++n)
        s2[n] = 1. / (lengthscale[n] * lengthscale[n]);

    if (size_s2 == 1) {
        double ref_s2 = s2(0, 0);
        size_s2 = conf_info.n_pt;
        s2.resize(1, size_s2);
        for (gpr::Index_t n = 0; n < size_s2; ++n) {
            s2(0, n) = ref_s2;
        }
    }

    for (gpr::Index_t n = 0; n < n1; ++n) {
        gpr::Coord x1_row;
        x1_row.resize(1, x1.getNumCols());
        for (int i = 0; i < x1.getNumCols(); ++i)
            x1_row[i] = x1(n, i);
        CanonicalRepresentation r1 = getCanonicalRepr(x1_row, conf_info);

        for (gpr::Index_t m = 0; m < n2; ++m) {
            gpr::Coord x2_row;
            x2_row.resize(1, x2.getNumCols());
            for (int i = 0; i < x2.getNumCols(); ++i)
                x2_row[i] = x2(m, i);
            CanonicalRepresentation r2 = getCanonicalRepr(x2_row, conf_info);

            double current_dist = 0.0;

            if (N_mov > 1) {
                for (gpr::Index_t j = 0; j < N_mov - 1; ++j) {
                    for (gpr::Index_t i = j + 1; i < N_mov; ++i) {
                        int pt =
                            conf_info.pairtype(r1.types(0, i), r1.types(0, j));
                        if (pt != EMPTY) {
                            double s2_val = s2(0, pt);
                            double invr1 =
                                (r1.coords.at(0, j) - r1.coords.at(0, i))
                                    .rlength();
                            double invr2 =
                                (r2.coords.at(0, j) - r2.coords.at(0, i))
                                    .rlength();
                            double diff = invr1 - invr2;
                            current_dist += 2. * s2_val * diff * diff;
                        }
                    }
                }
            }

            if (N_fro > 0) {
                for (gpr::Index_t j = 0; j < N_mov; ++j) {
                    for (gpr::Index_t i = 0; i < N_fro; ++i) {
                        int pt = conf_info.pairtype(
                            conf_info.atoms_froz_active.type(0, i),
                            r1.types(0, j));
                        if (pt != EMPTY) {
                            double s2_val = s2(0, pt);
                            double invr1 =
                                (r1.coords.at(0, j) -
                                 conf_info.atoms_froz_active.positions.at(0, i))
                                    .rlength();
                            double invr2 =
                                (r2.coords.at(0, j) -
                                 conf_info.atoms_froz_active.positions.at(0, i))
                                    .rlength();
                            double diff = invr1 - invr2;
                            current_dist += 2. * s2_val * diff * diff;
                        }
                    }
                }
            }
            dist(n, m) = sqrt(current_dist);
        }
    }
}

void Distance::dist_at_vec(const gpr::Coord& x1, const gpr::Coord& x2,
                           const gpr::AtomsConfiguration& conf_info,
                           const gpr::Field<double>& lengthscale,
                           std::vector<gpr::Field<double>>& dist)
{
    gpr::Index_t n1 = x1.getNumRows();
    gpr::Index_t n2 = x2.getNumRows();
    gpr::Index_t N_mov = conf_info.atoms_mov.type.getSize();
    gpr::Index_t N_fro = conf_info.atoms_froz_active.type.getSize();
    gpr::Field<double> s2;
    gpr::Index_t size_s2 = lengthscale.getSize();

    dist.resize(conf_info.n_pt);
    for (gpr::Index_t i = 0; i < dist.size(); ++i) {
        dist[i].resize(n1, n2);
        dist[i].set(0.0);
    }

    s2.resize(1, size_s2);
    for (gpr::Index_t n = 0; n < size_s2; ++n)
        s2(0, n) = 1. / (lengthscale(0, n) * lengthscale(0, n));

    if (size_s2 == 1) {
        double ref_s2 = s2(0, 0);
        size_s2 = conf_info.n_pt;
        s2.resize(1, size_s2);
        for (gpr::Index_t n = 0; n < size_s2; ++n) {
            s2(0, n) = ref_s2;
        }
    }

    for (gpr::Index_t n = 0; n < n1; ++n) {
        gpr::Coord x1_row;
        x1_row.resize(1, x1.getNumCols());
        for (int i = 0; i < x1.getNumCols(); ++i)
            x1_row[i] = x1(n, i);
        CanonicalRepresentation r1 = getCanonicalRepr(x1_row, conf_info);

        for (gpr::Index_t m = 0; m < n2; ++m) {
            gpr::Coord x2_row;
            x2_row.resize(1, x2.getNumCols());
            for (int i = 0; i < x2.getNumCols(); ++i)
                x2_row[i] = x2(m, i);
            CanonicalRepresentation r2 = getCanonicalRepr(x2_row, conf_info);

            if (N_mov > 1) {
                for (gpr::Index_t j = 0; j < N_mov - 1; ++j) {
                    for (gpr::Index_t i = j + 1; i < N_mov; ++i) {
                        gpr::Index_t pt =
                            conf_info.pairtype(r1.types(0, i), r1.types(0, j));
                        if (pt != EMPTY) {
                            double s2_val = s2(0, pt);
                            double invr1 =
                                (r1.coords.at(0, j) - r1.coords.at(0, i))
                                    .rlength();
                            double invr2 =
                                (r2.coords.at(0, j) - r2.coords.at(0, i))
                                    .rlength();
                            double diff = invr1 - invr2;
                            dist[pt](n, m) -= 2. * s2_val * diff * diff;
                        }
                    }
                }
            }

            if (N_fro > 0) {
                for (gpr::Index_t j = 0; j < N_mov; ++j) {
                    for (gpr::Index_t i = 0; i < N_fro; ++i) {
                        gpr::Index_t pt = conf_info.pairtype(
                            conf_info.atoms_froz_active.type(0, i),
                            r1.types(0, j));
                        if (pt != EMPTY) {
                            double s2_val = s2(0, pt);
                            double invr1 =
                                (r1.coords.at(0, j) -
                                 conf_info.atoms_froz_active.positions.at(0, i))
                                    .rlength();
                            double invr2 =
                                (r2.coords.at(0, j) -
                                 conf_info.atoms_froz_active.positions.at(0, i))
                                    .rlength();
                            double diff = invr1 - invr2;
                            dist[pt](n, m) -= 2. * s2_val * diff * diff;
                        }
                    }
                }
            }
        }
    }
}

void Distance::mindist_interatomic(const gpr::Coord& x,
                                   const gpr::AtomsConfiguration& conf_info,
                                   gpr::Field<double>& dist)
{
    gpr::Index_t n1 = x.getNumRows();
    gpr::Index_t N_mov = conf_info.atoms_mov.type.getSize();
    gpr::Index_t N_fro = conf_info.atoms_froz_active.type.getSize();

    dist.resize(n1, N_mov);
    dist.set(DBL_MAX);

    for (gpr::Index_t n = 0; n < n1; ++n) {
        if (N_mov > 1) {
            for (gpr::Index_t i = 0; i < N_mov; ++i) {
                for (gpr::Index_t j = i + 1; j < N_mov; ++j) {
                    double r_ij = (x.at(n, j) - x.at(n, i)).length();
                    if (r_ij < dist(n, i)) dist(n, i) = r_ij;
                    if (r_ij < dist(n, j)) dist(n, j) = r_ij;
                }
            }
        }

        if (N_fro > 0) {
            for (gpr::Index_t j = 0; j < N_mov; ++j) {
                for (gpr::Index_t i = 0; i < N_fro; ++i) {
                    double r_ij =
                        (x.at(n, j) -
                         conf_info.atoms_froz_active.positions.at(0, i))
                            .length();
                    if (r_ij < dist(n, j)) dist(n, j) = r_ij;
                }
            }
        }
    }
}

} /* namespace aux */
