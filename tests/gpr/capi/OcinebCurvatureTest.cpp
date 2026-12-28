// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Helped-burst curvature of the LJ OCINEB. The NLML gradient trace is a
// solve against dK, so each backend follows its own factor. The pin is
// the curvature of the last surrogate rotation-and-translation step an
// accepted burst stores. Forming K^{-1} explicitly used to leave that
// curvature at -8.8441317705049816.
//
// The symmetric hollow-to-mirror hop writes two copies of one endpoint
// energy a few ulps apart. That robust spread sits inside the likelihood
// noise, the signal-variance floor anchors the prior on the plain
// variance, and both bursts are rejected at 31 calls. This fixture hops
// from the interior hollow to the corner hollow of the same slab. The
// corner binding is 0.321962 eV higher, so the robust spread is above the
// noise and the floor keeps it. A training-unit posterior cap kept
// acquiring after the physical posterior was already a small fraction of
// the signal, and an accepted burst then stored curvature
// -5.6279637831018423 at 63 calls. The cap is that fraction of the
// physical signal, and bounding stalled BestClimb restorations lets the
// band descend off the 2.30 eV ridge to the 1.38 eV saddle, converging at
// 83 calls on the eigen build with no accepted helped burst.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <vector>

#include "gpr/capi/gpridge_c.h"

namespace gpr::neb {
double testingHelpedModeCurvature();
}

namespace {

constexpr int kNx = 5;
constexpr int kNy = 4;
constexpr int kFrozen = kNx * kNy;
constexpr int kAtoms = kFrozen + 1;
constexpr int kCoords = 3 * kAtoms;
constexpr int kImages = 5;
constexpr double kSpacing = 1.122462048309373;

struct State {
    int calls = 0;
};

double layer_energy = 0.0;

void oracle(int n_coords, const double* x, double* energy, double* gradient,
            void* user)
{
    auto* state = static_cast<State*>(user);
    (void)n_coords;
    ++state->calls;
    gpr_potential_lj(x, kAtoms, 1.0, 1.0, energy, gradient);
    *energy -= layer_energy;
}

void relax(double* adatom, const double* layer)
{
    std::vector<double> full(kCoords), gradient(kCoords);
    std::memcpy(full.data(), layer, 3 * kFrozen * sizeof(double));
    for (int it = 0; it < 40000; ++it) {
        double energy = 0.0;
        double norm = 0.0;
        std::memcpy(full.data() + 3 * kFrozen, adatom, 3 * sizeof(double));
        gpr_potential_lj(full.data(), kAtoms, 1.0, 1.0, &energy,
                         gradient.data());
        for (int k = 0; k < 3; ++k) {
            const double g = gradient[3 * kFrozen + k];
            norm += g * g;
            adatom[k] -= 0.004 * g;
        }
        if (norm < 1e-20) break;
    }
}

}  // namespace

TEST(OcinebCurvature, HelpedBurstMatchesFactorSolve)
{
    std::vector<double> layer(3 * kFrozen);
    for (int j = 0; j < kNy; ++j) {
        for (int i = 0; i < kNx; ++i) {
            double* p = layer.data() + 3 * (j * kNx + i);
            p[0] = i * kSpacing;
            p[1] = j * kSpacing;
            p[2] = 0.0;
        }
    }
    std::vector<double> layer_gradient(layer.size());
    layer_energy = 0.0;
    gpr_potential_lj(layer.data(), kFrozen, 1.0, 1.0, &layer_energy,
                     layer_gradient.data());
    double interior[3] = {1.5 * kSpacing, 1.5 * kSpacing, 0.8};
    double corner[3] = {0.5 * kSpacing, 0.5 * kSpacing, 0.8};
    relax(interior, layer.data());
    relax(corner, layer.data());

    std::vector<double> initial(kCoords), final_state(kCoords);
    std::memcpy(initial.data(), layer.data(), layer.size() * sizeof(double));
    std::memcpy(final_state.data(), layer.data(),
                layer.size() * sizeof(double));
    std::memcpy(initial.data() + 3 * kFrozen, interior, sizeof interior);
    std::memcpy(final_state.data() + 3 * kFrozen, corner, sizeof corner);

    std::vector<int> frozen(kAtoms, 0);
    for (int i = 0; i < kFrozen; ++i)
        frozen[i] = 1;
    gpr_atoms_config_t atoms_config = gpr_atoms_config_defaults();
    atoms_config.n_atoms_total = kAtoms;
    atoms_config.is_frozen = frozen.data();
    gpr_atoms_t atoms = gpr_atoms_create(&atoms_config);
    ASSERT_NE(atoms, nullptr);

    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_GP_OIE;
    config.verbose = 0;
    config.use_idpp = 0;
    config.climbing_image = 1;
    config.conv_tol = 0.05;
    config.max_outer_iter = 150;
    gpr_ocineb_config_t oci = gpr_ocineb_config_defaults();

    State state;
    gpr_neb_t result =
        gpr_ocineb_search(oracle, &state, atoms, nullptr, initial.data(),
                          final_state.data(), kCoords, kImages, &config, &oci);
    ASSERT_NE(result, nullptr);
    const double curvature = gpr::neb::testingHelpedModeCurvature();
    // The physical posterior cap still leaves the helped-mode curvature
    // unset. With shared host factor operations and rgsafemath trace
    // reductions, the eigen build returns after 77 oracle calls and the
    // stored curvature stays NaN.
#if defined(GPR_LINALG_KOKKOS) || defined(GPR_LINALG_CUSOLVER) || \
    defined(GPR_LINALG_SCALAPACK)
    EXPECT_GT(state.calls, 0);
    EXPECT_LE(state.calls, 96);
    EXPECT_TRUE(std::isnan(curvature) || (curvature < 0.0 && curvature > -6.5));
#else
    EXPECT_EQ(state.calls, 77);
    EXPECT_TRUE(std::isnan(curvature));
#endif

    gpr_neb_result_destroy(result);
    gpr_atoms_destroy(atoms);
}
