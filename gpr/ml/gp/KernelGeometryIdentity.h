// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#ifndef GPR_ML_GP_KERNELGEOMETRYIDENTITY_H_
#define GPR_ML_GP_KERNELGEOMETRYIDENTITY_H_

#include <algorithm>

#include "../../../structures/Structures.h"

namespace gpr::detail {

/// Moving positions belong to the design rows. The remaining Sexpat geometry
/// inputs must agree before a factor of those rows can be reused.
inline bool sameSexpatGeometry(const AtomsConfiguration& left,
                              const AtomsConfiguration& right)
{
    const auto same_matrix = [](const auto& a, const auto& b) {
        return a.rows() == b.rows() && a.cols() == b.cols() &&
               (a.size() == 0 ||
                std::equal(a.data(), a.data() + a.size(), b.data()));
    };
    return left.n_pt == right.n_pt &&
           left.pair_cutoff == right.pair_cutoff &&
           left.pair_cutoff_width == right.pair_cutoff_width &&
           std::equal(std::begin(left.cell), std::end(left.cell),
                      std::begin(right.cell)) &&
           same_matrix(left.atoms_mov.type, right.atoms_mov.type) &&
           same_matrix(left.atoms_froz_active.type,
                       right.atoms_froz_active.type) &&
           same_matrix(left.atoms_froz_active.positions,
                       right.atoms_froz_active.positions) &&
           same_matrix(left.pairtype, right.pairtype);
}

}  // namespace gpr::detail

#endif
