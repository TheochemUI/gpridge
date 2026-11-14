// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_AUXILIARY_FARFIELD_H_
#define GPR_AUXILIARY_FARFIELD_H_

#include "../../structures/Structures.h"
#include "MinImage.h"

namespace aux {

// The expansion is part of the model, shared by every covariance block.
// Query rows must never select the centre or the near/far partition.
inline const double* farFieldCentre(const gpr::AtomsConfiguration& conf,
                                    Eigen::Index atom)
{
    const auto& reference = conf.atoms_mov.positions;
    if (reference.rows() != 1 ||
        reference.cols() != 3 * conf.atoms_mov.type.size() || atom < 0 ||
        atom >= conf.atoms_mov.type.size())
        throw std::invalid_argument(
            "far-field kernel requires fixed reference positions for every "
            "moving atom");
    const double* centre = reference.data() + 3 * atom;
    for (int d = 0; d < 3; ++d)
        if (!std::isfinite(centre[d]))
            throw std::invalid_argument("far-field reference must be finite");
    return centre;
}

// Each query has one feature coordinate in the reference atom's MIC chart.
// Subtracting those coordinates defines a common feature map, including when
// queries occupy different periodic images. Pairwise wrapping of left-right
// instead would not in general give a squared Euclidean feature distance.
inline void farFieldDifference(const gpr::geometry::PairBox& box,
                               const double centre[3], const double left[3],
                               const double right[3], double delta[3])
{
    double a[3], b[3];
    box.displacement(centre, left, a);
    box.displacement(centre, right, b);
    for (int d = 0; d < 3; ++d)
        delta[d] = a[d] - b[d];
}

// Dipole tensor of one frozen source. r is the minimum-image vector from the
// frozen atom to the expansion centre. weight is 2/l^2 for that pair type.
inline void addFarSource(double tensor[3][3], const double r[3], double weight)
{
    const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    if (!(r2 > 0.0)) return;
    const double scale = weight / (r2 * r2 * r2);
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b)
            tensor[a][b] += scale * r[a] * r[b];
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
                          const double centre[3], const double frozen[3],
                          double radius)
{
    double r[3];
    box.displacement(frozen, centre, r);
    const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    return r2 >= radius * radius;
}

}  // namespace aux

#endif
