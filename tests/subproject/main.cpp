// Copyright (c) gpridge developers
#include <cmath>
#include <cstdio>
#include <vector>

#include "gpr/AtomicDimer.h"
#include "gpr/capi/gpridge_c.h"

// Two atoms on a harmonic bond. The process learns three lengths of it and is
// asked for a fourth.
int main()
{
    if (GPR_ABI_CHECK() != GPR_SUCCESS) {
        std::puts(gpr_last_error());
        return 1;
    }
    const atmd::AtomicDimer dimer;
    (void)dimer;

    const auto energy = [](double length) {
        return 0.5 * (length - 1.0) * (length - 1.0);
    };
    std::vector<double> positions, energies, gradients;
    for (const double length: {0.9, 1.0, 1.1}) {
        positions.insert(positions.end(), {0.0, 0.0, 0.0, length, 0.0, 0.0});
        energies.push_back(energy(length));
        const double slope = length - 1.0;
        gradients.insert(gradients.end(), {-slope, 0.0, 0.0, slope, 0.0, 0.0});
    }
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.sigma2 = 1e-10;
    config.jitter_sigma2 = 1e-10;
    const double query[] = {0.0, 0.0, 0.0, 1.05, 0.0, 0.0};
    double predicted = 0.0;
    double slope[6] = {};
    const bool answered =
        gpr_model_init(model, &config, atoms) == GPR_SUCCESS &&
        gpr_model_train(model, positions.data(), energies.data(),
                        gradients.data(), 3, 6) == GPR_SUCCESS &&
        gpr_model_predict(model, query, &predicted, slope, 6) == GPR_SUCCESS;
    if (!answered) std::puts(gpr_last_error());
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
    if (!answered) return 1;
    std::printf("energy at 1.05: predicted %.6f, exact %.6f\n", predicted,
                energy(1.05));
    return std::abs(predicted - energy(1.05)) < 1e-3 ? 0 : 1;
}
