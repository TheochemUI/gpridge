// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_BAND_CHORD_DISPLACEMENT_H_
#define GPR_NEB_BAND_CHORD_DISPLACEMENT_H_

#include <Eigen/Dense>

#include "../auxiliary/MinImage.h"
#include "NEBPath.h"

// Inter-image chord in the measure setPeriodicCell already names. A lattice
// other than the 25 A vacuum box takes the minimum image on the periodic
// axes. A vacuum box or a zero cell keeps the Cartesian difference, including
// when molecular rigid motion is removed. A fixed atom is not part of the
// arc length.
namespace {

inline Eigen::VectorXd bandChordDisplacement(const gpr::neb::NEBPath& path,
                                             const Eigen::VectorXd& from,
                                             const Eigen::VectorXd& to)
{
    Eigen::VectorXd delta = path.usesPeriodicCell()
                                ? gpr::geometry::flatMinimumImageDisplacement(
                                      path.minimumImageBox(), from, to)
                                : (to - from);
    path.maskFixedForce(delta);
    return delta;
}

}  // namespace

#endif
