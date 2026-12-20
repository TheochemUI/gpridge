// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Covalent-bond-distance prior on the SexpAt kernel length scale.
//
// Maps each pairtype k in [0, n_pt) to a length-scale value derived from
// the sum of Cordero 2008 covalent radii of the two atomic species the
// pairtype represents. Used to seed the GP length scale at cold start
// when the inverse-distance descriptor sample variance is degenerate
// (n_obs <= 3 typically).
//
// Cordero, Gomez, Platero-Prats, Reves, Echeverria, Cremades, Barragan,
// Alvarez (2008) "Covalent radii revisited", Dalton Trans. 2832-2838,
// DOI 10.1039/b801115j. Pyykko & Atsumi 2009 is the standard fallback
// for Z > 96, which the gpridge target systems (CuH2, PET-MAD AlAuYbZn4
// d016) do not exceed.
//
// Header-only, no dependencies beyond Eigen + the AtomsConfiguration
// pairtype table.

#ifndef GPR_PRIOR_COVALENT_BOND_PRIOR_H_
#define GPR_PRIOR_COVALENT_BOND_PRIOR_H_

#include <Eigen/Core>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "../../structures/Structures.h"
#include "../auxiliary/CorderoRadii.h"

namespace gpr {
namespace priors {

using geometry::kCorderoRadiusPm;

/// Convert one Cordero entry to Angstrom (kernel length-scale unit).
[[nodiscard]] inline double cordero_radius_angstrom(int Z) noexcept
{
    if (Z < 1 || Z >= static_cast<int>(kCorderoRadiusPm.size())) return 0.0;
    return kCorderoRadiusPm[static_cast<std::size_t>(Z)] * 0.01;
}

/// Sum of Cordero radii for atoms of species (Za, Zb), scaled by alpha,
/// in Angstrom. The product is the natural physical length scale of an
/// SE kernel applied to atomic systems (Bartok 2010, Bertinetto 2018):
/// the kernel decorrelates atom-pair distances on the order of the
/// equilibrium bond length.
[[nodiscard]] inline double bond_length_angstrom(int Za, int Zb,
                                                 double alpha = 1.0) noexcept
{
    return alpha * (cordero_radius_angstrom(Za) + cordero_radius_angstrom(Zb));
}

/// Length-scale prior on SexpAt keyed off the AtomsConfiguration's
/// pairtype table. Returns one length scale per pairtype in the same
/// indexing the SexpAt kernel uses (matches `Distance.cpp:395-525`).
class CovalentBondPrior {
public:
    /// @param atoms_config AtomsConfiguration with `n_pt` active pairtypes
    ///        and `pairtype(i, j)` indexed by `atoms_mov.type` etc.
    /// @param alpha optional scaling factor applied to the bond-length
    ///        sum (default 1.0). Tighter `alpha` (~0.5) makes the GP
    ///        more local; looser (~2.0) makes it more global.
    explicit CovalentBondPrior(const AtomsConfiguration& atoms_config,
                               double alpha = 1.0)
        : conf_(atoms_config), alpha_(alpha)
    {
    }

    /// Per-pairtype length scale in Angstrom. Length = `conf.n_pt`;
    /// element [k] is the prior length scale for pairtype k.
    [[nodiscard]] Eigen::VectorXd lengthScalePerPairtype() const
    {
        const Index_t n_pt = conf_.n_pt;
        Eigen::VectorXd ls =
            Eigen::VectorXd::Constant(n_pt, default_fallback_angstrom_());

        // Full atom types and atomic numbers share the input atom order.
        // Moving-only types cannot index that sequence when frozen atoms are
        // interleaved. Minimal molecular callers may supply only moving types.
        const Eigen::Index n_rows = conf_.pairtype.rows();
        const Eigen::Index n_cols = conf_.pairtype.cols();
        const Eigen::Index n_types = n_rows > n_cols ? n_rows : n_cols;
        std::vector<int> type_to_Z(static_cast<std::size_t>(n_types), -1);
        const auto& types = conf_.type.size() == conf_.atomicNrs.size()
                                ? conf_.type
                                : conf_.atoms_mov.type;
        if (types.size() == conf_.atomicNrs.size()) {
            for (Eigen::Index atom = 0; atom < types.size(); ++atom) {
                const auto type = static_cast<Eigen::Index>(types.data()[atom]);
                if (type < 0 || type >= n_types) continue;
                if (type_to_Z[static_cast<std::size_t>(type)] == -1)
                    type_to_Z[static_cast<std::size_t>(type)] =
                        conf_.atomicNrs.data()[atom];
            }
        }

        // For each pairtype k, find a representative (i, j) with
        // conf_.pairtype(type(i), type(j)) == k. With small n_pt this
        // is O(n_pt * n_types^2); n_types is small (typically <= 4).
        for (Index_t k = 0; k < n_pt; ++k) {
            for (Eigen::Index ti = 0;
                 ti < n_rows && ls(k) == default_fallback_angstrom_(); ++ti) {
                for (Eigen::Index tj = 0; tj < n_cols; ++tj) {
                    if (conf_.pairtype(ti, tj) != static_cast<int>(k)) continue;
                    const int Za = type_to_Z[static_cast<std::size_t>(ti)];
                    const int Zb = type_to_Z[static_cast<std::size_t>(tj)];
                    if (Za <= 0 || Zb <= 0) continue;
                    const double bond = bond_length_angstrom(Za, Zb, alpha_);
                    if (!(bond > 0.0)) continue;
                    ls(k) = bond;
                    break;
                }
            }
        }
        return ls;
    }

    /// Static convenience: bond length in Angstrom for arbitrary (Za, Zb).
    [[nodiscard]] static double bondLength(int Za, int Zb,
                                           double alpha = 1.0) noexcept
    {
        return bond_length_angstrom(Za, Zb, alpha);
    }

private:
    const AtomsConfiguration& conf_;
    double alpha_;

    /// Fallback length scale used when the pairtype's representative
    /// (Za, Zb) cannot be resolved (e.g. an inactive pairtype slipped
    /// through, or the type tables are inconsistent). Picked at the
    /// scale of a generic covalent bond so the SCG initialiser still
    /// has a non-degenerate starting point.
    [[nodiscard]] static constexpr double default_fallback_angstrom_() noexcept
    {
        return 1.5;
    }
};

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_COVALENT_BOND_PRIOR_H_
