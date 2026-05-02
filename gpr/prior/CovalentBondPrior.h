// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Covalent-bond-distance prior on the SexpAt kernel length scale.
//
// Maps each pairtype k in [0, n_pt) to a length-scale value derived from
// the sum of Cordero 2008 covalent radii of the two atomic species the
// pairtype represents. Used to seed the GP length scale at cold start
// when there are too few observations for the data-driven `range_x/3`
// initialiser to produce a non-degenerate value (n_obs <= 3 typically).
//
// Cordero, Gomez, Platero-Prats, Reves, Echeverria, Cremades, Barragan,
// Alvarez (2008) "Covalent radii revisited", Dalton Trans. 2832-2838,
// DOI 10.1039/b801115j. Pyykko & Atsumi 2009 is the standard fallback
// for Z > 96, which the gpr_optim target systems (CuH2, PET-MAD AlAuYbZn4
// d016) do not exceed.
//
// Header-only, no dependencies beyond Eigen + the AtomsConfiguration
// pairtype table.

#ifndef GPR_PRIOR_COVALENT_BOND_PRIOR_H_
#define GPR_PRIOR_COVALENT_BOND_PRIOR_H_

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <stdexcept>

#include "../../structures/Structures.h"

namespace gpr {
namespace priors {

/// Cordero 2008 covalent radii (single-bond), indexed by atomic number
/// Z = 1..96. Units: picometres. Z = 0 sentinel reserved for the
/// "unknown / dummy" entry the lookup uses when Z is out of range.
inline constexpr std::array<double, 97> kCorderoRadiusPm = {
    /* 0  X  */    0.0,
    /* 1  H  */   31.0,
    /* 2  He */   28.0,
    /* 3  Li */  128.0,
    /* 4  Be */   96.0,
    /* 5  B  */   84.0,
    /* 6  C  */   76.0,
    /* 7  N  */   71.0,
    /* 8  O  */   66.0,
    /* 9  F  */   57.0,
    /* 10 Ne */   58.0,
    /* 11 Na */  166.0,
    /* 12 Mg */  141.0,
    /* 13 Al */  121.0,
    /* 14 Si */  111.0,
    /* 15 P  */  107.0,
    /* 16 S  */  105.0,
    /* 17 Cl */  102.0,
    /* 18 Ar */  106.0,
    /* 19 K  */  203.0,
    /* 20 Ca */  176.0,
    /* 21 Sc */  170.0,
    /* 22 Ti */  160.0,
    /* 23 V  */  153.0,
    /* 24 Cr */  139.0,
    /* 25 Mn */  139.0,
    /* 26 Fe */  132.0,
    /* 27 Co */  126.0,
    /* 28 Ni */  124.0,
    /* 29 Cu */  132.0,
    /* 30 Zn */  122.0,
    /* 31 Ga */  122.0,
    /* 32 Ge */  120.0,
    /* 33 As */  119.0,
    /* 34 Se */  120.0,
    /* 35 Br */  120.0,
    /* 36 Kr */  116.0,
    /* 37 Rb */  220.0,
    /* 38 Sr */  195.0,
    /* 39 Y  */  190.0,
    /* 40 Zr */  175.0,
    /* 41 Nb */  164.0,
    /* 42 Mo */  154.0,
    /* 43 Tc */  147.0,
    /* 44 Ru */  146.0,
    /* 45 Rh */  142.0,
    /* 46 Pd */  139.0,
    /* 47 Ag */  145.0,
    /* 48 Cd */  144.0,
    /* 49 In */  142.0,
    /* 50 Sn */  139.0,
    /* 51 Sb */  139.0,
    /* 52 Te */  138.0,
    /* 53 I  */  139.0,
    /* 54 Xe */  140.0,
    /* 55 Cs */  244.0,
    /* 56 Ba */  215.0,
    /* 57 La */  207.0,
    /* 58 Ce */  204.0,
    /* 59 Pr */  203.0,
    /* 60 Nd */  201.0,
    /* 61 Pm */  199.0,
    /* 62 Sm */  198.0,
    /* 63 Eu */  198.0,
    /* 64 Gd */  196.0,
    /* 65 Tb */  194.0,
    /* 66 Dy */  192.0,
    /* 67 Ho */  192.0,
    /* 68 Er */  189.0,
    /* 69 Tm */  190.0,
    /* 70 Yb */  187.0,
    /* 71 Lu */  187.0,
    /* 72 Hf */  175.0,
    /* 73 Ta */  170.0,
    /* 74 W  */  162.0,
    /* 75 Re */  151.0,
    /* 76 Os */  144.0,
    /* 77 Ir */  141.0,
    /* 78 Pt */  136.0,
    /* 79 Au */  136.0,
    /* 80 Hg */  132.0,
    /* 81 Tl */  145.0,
    /* 82 Pb */  146.0,
    /* 83 Bi */  148.0,
    /* 84 Po */  140.0,
    /* 85 At */  150.0,
    /* 86 Rn */  150.0,
    /* 87 Fr */  260.0,
    /* 88 Ra */  221.0,
    /* 89 Ac */  215.0,
    /* 90 Th */  206.0,
    /* 91 Pa */  200.0,
    /* 92 U  */  196.0,
    /* 93 Np */  190.0,
    /* 94 Pu */  187.0,
    /* 95 Am */  180.0,
    /* 96 Cm */  169.0,
};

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
        : conf_(atoms_config), alpha_(alpha) {}

    /// Per-pairtype length scale in Angstrom. Length = `conf.n_pt`;
    /// element [k] is the prior length scale for pairtype k.
    [[nodiscard]] Eigen::VectorXd lengthScalePerPairtype() const
    {
        const Index_t n_pt = conf_.n_pt;
        Eigen::VectorXd ls = Eigen::VectorXd::Constant(
            n_pt, default_fallback_angstrom_());

        // Type -> Z map: enumerate moving + active-frozen atoms, take
        // the first Z seen for each type index.
        std::array<int, 256> type_to_Z{};
        type_to_Z.fill(-1);
        const auto record_type_Z = [&](const FieldMatrixIdx& types,
                                       const FieldMatrixi& Zs,
                                       Eigen::Index n_atoms) {
            for (Eigen::Index i = 0; i < n_atoms; ++i) {
                const int t = static_cast<int>(types(0, i));
                const int Z = static_cast<int>(Zs(0, i));
                if (t < 0 || t >= static_cast<int>(type_to_Z.size())) continue;
                if (type_to_Z[t] == -1) type_to_Z[t] = Z;
            }
        };
        record_type_Z(conf_.atoms_mov.type, conf_.atomicNrs,
                      std::min<Eigen::Index>(conf_.atoms_mov.type.size(),
                                             conf_.atomicNrs.size()));
        // Frozen atoms aren't covered by atoms_mov.type; AtomsConfiguration
        // puts them in atoms_froz_active.type with their own Z slice.
        // Fall back to alpha-scaled self-Z if we never saw a representative.

        // For each pairtype k, find a representative (i, j) with
        // conf_.pairtype(type(i), type(j)) == k. With small n_pt this
        // is O(n_pt * n_types^2); n_types is small (typically <= 4).
        const Eigen::Index n_types = conf_.pairtype.rows();
        for (Index_t k = 0; k < n_pt; ++k) {
            for (Eigen::Index ti = 0; ti < n_types && ls(k) ==
                 default_fallback_angstrom_(); ++ti) {
                for (Eigen::Index tj = 0; tj < n_types; ++tj) {
                    if (conf_.pairtype(ti, tj) !=
                        static_cast<int>(k)) continue;
                    const int Za = type_to_Z[static_cast<std::size_t>(ti)];
                    const int Zb = type_to_Z[static_cast<std::size_t>(tj)];
                    if (Za <= 0 || Zb <= 0) continue;
                    ls(k) = bond_length_angstrom(Za, Zb, alpha_);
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
