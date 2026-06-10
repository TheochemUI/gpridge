// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Mid-run chain re-alignment for gprn (--midrun-realign). Each interior
// image is IRA-matched onto its (already realigned) predecessor so the
// whole band sits in chain-consistent Cartesian frames after large
// moves or MMF bursts. This reconditions the band's tangents and
// spring forces, which are computed componentwise on raw Cartesian
// differences between neighbouring images.
//
// Why this is GP-transparent: the GP fingerprint is the inverse
// interatomic distance descriptor accumulated per pairtype
// (gpr/auxiliary/Distance.cpp), which is invariant under rigid
// rotations, rigid translations, and same-element permutations. IRA
// assignments are composed of exactly those three operations (libira
// matches like atom types onto like). A realigned image therefore
// presents an identical descriptor to the GP: the training set, the
// posterior mean/variance, and every acquisition score are unchanged.
// Only the Cartesian embedding of the band differs.

#ifndef GPR_AUXILIARY_CHAINREALIGN_H_
#define GPR_AUXILIARY_CHAINREALIGN_H_

#include <cstdint>
#include <vector>

namespace gpr {
namespace neb {
class NEBPath;
}  // namespace neb

namespace aux {

struct ChainRealignStats {
    int images_realigned = 0;  //!< non-identity assignments applied
    int images_failed = 0;     //!< libira errors (image left untouched)
};

//! IRA-align every interior image of `path` onto its predecessor.
//!
//! Sequential sweep i = 1 .. numImages()-2: image i is matched onto the
//! already-processed image i-1, so frames compose along the chain.
//! Endpoints stay untouched (they are fixed by the NEB and the product
//! endpoint already went through the startup endpoint assignment).
//! Identity assignments are skipped entirely (bit-equal no-op), so a
//! drift-free chain passes through unchanged.
//!
//! For a non-identity assignment the image positions become
//! R * x[perm] + t, the stored gradient (if evaluated) co-rotates as
//! R * g[perm] (gradients are covariant under rigid motion and follow
//! their atoms under permutation; the energy is invariant), and the
//! per-image id row in `image_ids` (when non-null and sized to the
//! path) is permuted alongside so write-out restores the original atom
//! identities.
ChainRealignStats realignChainToPredecessors(
    gpr::neb::NEBPath& path, const std::vector<int>& atomic_numbers,
    std::vector<std::vector<uint64_t>>* image_ids, double kmax_factor = 1.8);

}  // namespace aux
}  // namespace gpr

#endif  // GPR_AUXILIARY_CHAINREALIGN_H_
