// Copyright (c) gpridge developers
// One-thread train on the base commit. No panel API.
#include "gpr/capi/gpridge_c.h"

extern "C" void openblas_set_num_threads(int);
extern "C" int openblas_get_num_threads();

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace {
int argInt(int argc, char** argv, const char* key, int fallback)
{
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], key) == 0) return std::atoi(argv[i + 1]);
    return fallback;
}
}  // namespace

int main(int argc, char** argv)
{
    const int n = argInt(argc, argv, "--n", 32);
    const int seed = argInt(argc, argv, "--seed", 2183);
    const int steps = argInt(argc, argv, "--steps", -1);
    openblas_set_num_threads(1);
    const int blas_now = openblas_get_num_threads();
    std::fprintf(stderr, "blas_set requested 1 measured %d\n", blas_now);
    if (blas_now != 1) {
        std::printf("status 1 fail blas\n");
        return 1;
    }
    const int coords = 6;
    const auto op0 = std::chrono::steady_clock::now();
    int affinity = 0;
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
        affinity = CPU_COUNT(&set);
#endif
    std::mt19937 rng(static_cast<unsigned>(seed));
    std::uniform_real_distribution<double> noise(-0.02, 0.02);
    const double sigma = 2.5;
    const double epsilon = 0.05;
    const double r_min = sigma * std::pow(2.0, 1.0 / 6.0);
    std::vector<double> R(static_cast<std::size_t>(n) * coords, 0);
    std::vector<double> E(static_cast<std::size_t>(n), 0);
    std::vector<double> G(static_cast<std::size_t>(n) * coords, 0);
    for (int i = 0; i < n; ++i) {
        double* x = R.data() + static_cast<std::size_t>(i) * coords;
        const double stretch = 0.82 + 0.45 * (static_cast<double>(i) + 0.5) / n;
        x[3] = r_min * stretch + noise(rng);
        x[4] = 0.04 * noise(rng);
        x[5] = 0.04 * noise(rng);
        gpr_potential_lj(x, 2, epsilon, sigma, &E[static_cast<std::size_t>(i)],
                         G.data() + static_cast<std::size_t>(i) * coords);
    }
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    gpr_model_config_t config = gpr_model_config_defaults();
    if (steps >= 0) {
        config.max_iter = steps;
        config.tol_func = 0;
        config.tol_sol = 0;
    }
    config.report_level = 0;
    if (atoms == nullptr || model == nullptr ||
        gpr_model_init(model, &config, atoms) != 0) {
        std::printf("status 1 n %d base 1\n", n);
        return 1;
    }
    const double init =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - op0)
            .count();
    const auto t0 = std::chrono::steady_clock::now();
    const int trained =
        gpr_model_train(model, R.data(), E.data(), G.data(), n, coords);
    const double train =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    std::vector<double> mean(coords, 0);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < coords; ++c)
            mean[static_cast<std::size_t>(c)] +=
                R[static_cast<std::size_t>(i) * coords + c];
    for (double& v: mean)
        v /= n;
    double pred_e = 0;
    double pred_g[6] = {};
    const int predict_ok =
        trained == 0
            ? gpr_model_predict(model, mean.data(), &pred_e, pred_g, coords)
            : 1;
    const double predict =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count() -
        train;
    const double operation =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - op0)
            .count();
    const int status =
        (trained == 0 && predict_ok == 0 && std::isfinite(pred_e)) ? 0 : 1;
    std::printf(
        "status %d n %d threads 1 base 1 operation %.9f init %.9f "
        "train %.9f predict %.9f blas %d affinity %d pred_e %.17g g",
        status, n, operation, init, train, predict, openblas_get_num_threads(),
        affinity, pred_e);
    for (double v: pred_g)
        std::printf(" %.17g", v);
    std::printf("\n");
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
    return status;
}
