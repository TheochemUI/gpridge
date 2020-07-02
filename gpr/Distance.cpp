/*
 * Distance.cpp
 *
 *  Created on: 30 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include <cfloat>
#include "Distance.h"

namespace gpr {

Distance::Distance() {
    // TODO Auto-generated constructor stub

}

Distance::~Distance() {
    // TODO Auto-generated destructor stub
}

void Distance::dist_max1Dlog(const Field<vector3_reg>& x1, const Field<vector3_reg>& x2,
                             const ConfInfo& conf_info, Field<double>& dist) {

    Index_t n1 = x1.getDimensions();
    Index_t n2 = x2.getDimensions();
    Index_t N_mov = x1.getSize(0);
    Index_t N_fro = conf_info.conf_fro.getSize(0);

    dist.resize(n1, n2);
    dist.setZero();

    // Distances between moving atoms
    if (N_mov > 1) {
        for(Index_t i = 0; i < N_mov - 1; ++i) {
            for(Index_t j = i + 1; j < N_mov; ++j) {
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij_1 = (x1(n, j) - x1(n, i)).length();
                    for(Index_t m = 0; m < n2; ++m) {
                        double r_ij_2 = (x2(m, j) - x2(m, i)).length();
                        double tmp = fabs(log(r_ij_1 / r_ij_2));
                        if (tmp > dist(n, m))
                            dist(n, m) = tmp;
                    }
                }
            }
        }
    }

    // Distances from moving atoms to active frozen atoms
    if (N_fro > 0) {
        for(Index_t j = 0; j < N_mov; ++j) {
            for(Index_t i = 0; i < N_fro; ++i) {
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij_1 =
                            (x1(n, j) - conf_info.conf_fro(0, i)).length();
                    for(Index_t m = 0; m < n2; ++m) {
                        double r_ij_2 =
                                (x2(m, j) - conf_info.conf_fro(0, i)).length();
                        double tmp = fabs(log(r_ij_1 / r_ij_2));
                        if (tmp > dist(n, m))
                            dist(n, m) = tmp;
                    }
                }

            }
        }
    }
}

void Distance::dist_at(const Field<vector3_reg>& x1, const Field<vector3_reg>& x2,
                      const ConfInfo &conf_info, const Field<double>& lengthscale,
                      Field<double>& dist) {

    Index_t n1 = x1.getDimensions();
    Index_t n2 = x2.getDimensions();
    Index_t N_mov = conf_info.atomtype_mov.getSize(0);
    Index_t N_fro = conf_info.atomtype_fro.getSize(0);
    Field<double> s2;
    Index_t size_s2 = lengthscale.getSize(0);

    dist.resize(n1, n2);
    dist.setZero();

    s2.resize(size_s2);
    for(Index_t n = 0; n < size_s2; ++n)
        s2(0, n) = 1. / (lengthscale(0, n) * lengthscale(0, n));

    if (size_s2 == 1) {
        double ref_s2 = s2(0, 0);
        size_s2 = conf_info.n_pt;
        s2.resize(size_s2);
        for(Index_t n = 0; n < size_s2; ++n) {
            s2(0, n) = ref_s2;
        }
    }

    std::cout.precision(15);
    std::cout.setf(std::ios_base::fixed);

    // Distances between moving atoms
    if (N_mov > 1) {
        for(Index_t j = 0; j < N_mov - 1; ++j) {
            for(Index_t i = j + 1; i < N_mov; ++i) {
                double s2_val =
                            s2(0, conf_info.pairtype(
                                        conf_info.atomtype_mov(0, i),
                                        conf_info.atomtype_mov(0, j)));
                for(Index_t n = 0; n < n1; ++n) {
                    double invr_ij_1 = (x1(n, j) - x1(n, i)).rlength();
                    for(Index_t m = 0; m < n2; ++m) {
                        double invr_ij_2 = (x2(m, j) - x2(m, i)).rlength();
                        double invr_diff = invr_ij_1 - invr_ij_2;
                        dist(n, m) += 2. * s2_val * invr_diff * invr_diff;
                    }
                }
            }
        }
    }

    // Distances from moving atoms to active frozen atoms
    if (N_fro > 0) {
        for(Index_t j = 0; j < N_mov; ++j) {
            for(Index_t i = 0; i < N_fro; ++i) {
                double s2_val =
                            s2(0, conf_info.pairtype(
                                        conf_info.atomtype_fro(0, i),
                                        conf_info.atomtype_mov(0, j)));
                for(Index_t n = 0; n < n1; ++n) {
                    double invr_ij_1 =
                            (x1(n, j) - conf_info.conf_fro(0, i)).rlength();
                    for(Index_t m = 0; m < n2; ++m) {
                        double invr_ij_2 =
                                (x2(m, j) - conf_info.conf_fro(0, i)).rlength();
                        double invr_diff = invr_ij_1 - invr_ij_2;
                        dist(n, m) += 2. * s2_val * invr_diff * invr_diff;
                    }
                }
            }
        }
    }

    for(Index_t n = 0; n < n1; ++n) {
        for(Index_t m = 0; m < n2; ++m) {
            dist(n, m) = sqrt(dist(n, m));
        }
    }
}

void Distance::mindist_interatomic(const Field<vector3_reg>& x,
                                   const ConfInfo& conf_info,
                                   Field<double>& dist) {

    Index_t n1 = x.getDimensions();
    Index_t N_mov = x.getSize(0);
    Index_t N_fro = conf_info.conf_fro.getSize(0);

    dist.resize(n1, N_mov);
    dist.set(DBL_MAX);

    // Distances between moving atoms
    if (N_mov > 1) {
        for(Index_t i = 0; i < N_mov - 1; ++i) {
            for(Index_t j = i + 1; j < N_mov; ++j) {
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij = (x(n, j) - x(n, i)).length();
                    for(Index_t m = 0; m < N_mov; ++m) {
                        if (r_ij < dist(n, i))
                            dist(n, i) = r_ij;
                        if (r_ij < dist(n, j))
                            dist(n, j) = r_ij;
                    }
                }
            }
        }
    }

    // Distances from moving atoms to active frozen atoms
    if (N_fro > 0) {
        for(Index_t j = 0; j < N_mov; ++j) {
            for(Index_t i = 0; i < N_fro; ++i) {
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij =
                            (x(n, j) - conf_info.conf_fro(0, i)).length();
                    for(Index_t m = 0; m < N_mov; ++m) {
                        if (r_ij < dist(n, m))
                            dist(n, m) = r_ij;
                    }
                }

            }
        }
    }
}

} /* namespace gpr */
