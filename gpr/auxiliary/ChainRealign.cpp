// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ChainRealign.h"

#include "../neb/NEBPath.h"
#include "IRAAlign.h"

namespace gpr {
namespace aux {

ChainRealignStats realignChainToPredecessors(
    gpr::neb::NEBPath& path, const std::vector<int>& atomic_numbers,
    std::vector<std::vector<uint64_t>>* image_ids, double kmax_factor)
{
    ChainRealignStats stats;
    const int n = path.numImages();
    const int nat = static_cast<int>(atomic_numbers.size());
    const bool track_ids =
        image_ids != nullptr &&
        static_cast<int>(image_ids->size()) == n;

    for (int i = 1; i <= n - 2; ++i) {
        const auto& ref = path.image(i - 1).positions;
        auto& im = path.image(i);
        const auto match = alignProductToReactant(
            ref, im.positions, atomic_numbers, atomic_numbers, kmax_factor);
        if (!match.available) return stats;  // built without IRA
        if (!match.applied) {
            ++stats.images_failed;
            continue;  // leave the image untouched
        }
        if (match.identity) continue;  // bit-equal pass-through

        im.positions = match.aligned;

        // Gradients are covariant under the rigid motion and follow
        // their atoms under the permutation: g'_slot = R * g[perm].
        // The energy is invariant.
        if (im.evaluated && im.gradient.size() == 3 * nat) {
            Eigen::VectorXd g_new(3 * nat);
            const auto& R = match.rotation;  // row-major
            for (int a = 0; a < nat; ++a) {
                const int p = match.permutation[static_cast<size_t>(a)];
                for (int d = 0; d < 3; ++d) {
                    g_new[3 * a + d] = R[static_cast<size_t>(3 * d + 0)] *
                                           im.gradient[3 * p + 0] +
                                       R[static_cast<size_t>(3 * d + 1)] *
                                           im.gradient[3 * p + 1] +
                                       R[static_cast<size_t>(3 * d + 2)] *
                                           im.gradient[3 * p + 2];
                }
            }
            im.gradient = g_new;
        }

        if (track_ids) {
            auto& ids = (*image_ids)[static_cast<size_t>(i)];
            if (static_cast<int>(ids.size()) == nat) {
                std::vector<uint64_t> permuted(static_cast<size_t>(nat));
                for (int a = 0; a < nat; ++a)
                    permuted[static_cast<size_t>(a)] =
                        ids[static_cast<size_t>(
                            match.permutation[static_cast<size_t>(a)])];
                ids = std::move(permuted);
            }
        }
        ++stats.images_realigned;
    }
    return stats;
}

}  // namespace aux
}  // namespace gpr
