// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Helped-burst curvature of the LJ OCINEB. The NLML gradient trace is a
// solve against dK, so each backend follows its own factor. GCC 13.3 and
// Clang 18.1.3 agree on these bits. Forming K^{-1} explicitly used to
// leave the Eigen helped curvature at -8.8441317705049816; the solve
// moves that value, and the pin is the curvature measured afterwards.
// The HS-SVD dual eigenpairs come from Eigen's solver, not OpenBLAS
// dsyevr, so OPENBLAS_CORETYPE=Haswell and the native SkylakeX kernel
// take the same 55 calls to the same bits.

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "gpr/capi/gpr_optim_c.h"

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
    double hollow[3] = {1.5 * kSpacing, 1.5 * kSpacing, 0.8};
    relax(hollow, layer.data());

    std::vector<double> initial(kCoords), final_state(kCoords);
    std::memcpy(initial.data(), layer.data(), layer.size() * sizeof(double));
    std::memcpy(final_state.data(), layer.data(),
                layer.size() * sizeof(double));
    std::memcpy(initial.data() + 3 * kFrozen, hollow, sizeof hollow);
    const double mirror = 4.0 * kSpacing - hollow[0];
    final_state[3 * kFrozen] = mirror;
    final_state[3 * kFrozen + 1] = hollow[1];
    final_state[3 * kFrozen + 2] = hollow[2];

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
#if defined(GPR_LINALG_CHOLMOD)
    // -8.6826480569416749. The helped curvature is a bit-exact pin per
    // backend. Develop's -8.6814103606355069 (-0x1.15ce1d19c2b8ep+3) predates
    // the dimer hyperparameter-fit changes of this series, which move the
    // CHOLMOD search to this value. The oracle count is unchanged at 55.
    constexpr int kCalls = 55;
    constexpr double kCurvature = -0x1.15d840bce7c21p+3;
#else
    // -8.6124298541555273
    constexpr int kCalls = 55;
    constexpr double kCurvature = -0x1.1399067e56253p+3;
#endif
    EXPECT_EQ(state.calls, kCalls);
    EXPECT_EQ(curvature, kCurvature);

    gpr_neb_result_destroy(result);
    gpr_atoms_destroy(atoms);
}
