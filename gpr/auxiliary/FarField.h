// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
// See LICENSE for details.

#ifndef GPR_AUXILIARY_FARFIELD_H_
#define GPR_AUXILIARY_FARFIELD_H_

#include "MinImage.h"

namespace aux {

// Dipole tensor of one frozen source. r is the minimum-image vector from the
// frozen atom to the expansion centre. weight is 2/l^2 for that pair type.
inline void addFarSource(double tensor[3][3], const double r[3], double weight)
{
    const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    if (!(r2 > 0.0)) return;
    const double scale = weight / (r2 * r2 * r2);
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) tensor[a][b] += scale * r[a] * r[b];
    }
}

inline double farQuadratic(const double tensor[3][3], const double delta[3])
{
    double contracted[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < 3; ++a) {
        contracted[a] = tensor[a][0] * delta[0] + tensor[a][1] * delta[1] +
                        tensor[a][2] * delta[2];
    }
    return delta[0] * contracted[0] + delta[1] * contracted[1] +
           delta[2] * contracted[2];
}

inline void farContract(const double tensor[3][3], const double delta[3],
                        double out[3])
{
    for (int a = 0; a < 3; ++a) {
        out[a] = tensor[a][0] * delta[0] + tensor[a][1] * delta[1] +
                 tensor[a][2] * delta[2];
    }
}

// True when the frozen atom lies at or beyond radius from centre.
inline bool farFromCentre(const gpr::geometry::PairBox& box,
                          const double centre[3],
                          const double frozen[3], double radius)
{
    double r[3];
    box.displacement(frozen, centre, r);
    const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    return r2 >= radius * radius;
}

}  // namespace aux

#endif
