// One training cell. A fresh process runs one (N, T, library) measurement.
#include "gpr/capi/gpr_optim_c.h"
#include "gpr/linalg/TeamFactor.h"

extern "C" int openblas_get_num_threads();

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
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

int affinityCpus()
{
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return 0;
    return CPU_COUNT(&set);
#else
    return 0;
#endif
}

double meanCpuMhz()
{
    FILE* in = std::fopen("/proc/cpuinfo", "r");
    if (in == nullptr) return 0;
    char line[256];
    double sum = 0;
    int n = 0;
    while (std::fgets(line, sizeof(line), in) != nullptr) {
        if (std::strncmp(line, "cpu MHz", 7) == 0) {
            const char* colon = std::strchr(line, ':');
            if (colon != nullptr) {
                sum += std::atof(colon + 1);
                ++n;
            }
        }
    }
    std::fclose(in);
    return n ? sum / n : 0;
}

void makeData(int n, unsigned seed, std::vector<double>& R,
              std::vector<double>& E, std::vector<double>& G)
{
    const int coords = 6;
    R.assign(static_cast<std::size_t>(n) * coords, 0);
    E.assign(static_cast<std::size_t>(n), 0);
    G.assign(static_cast<std::size_t>(n) * coords, 0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> noise(-0.02, 0.02);
    const double sigma = 2.5;
    const double epsilon = 0.05;
    const double r_min = sigma * std::pow(2.0, 1.0 / 6.0);
    for (int i = 0; i < n; ++i) {
        double* x = R.data() + static_cast<std::size_t>(i) * coords;
        const double stretch = 0.82 + 0.45 * (static_cast<double>(i) + 0.5) / n;
        x[3] = r_min * stretch + noise(rng);
        x[4] = 0.04 * noise(rng);
        x[5] = 0.04 * noise(rng);
        gpr_potential_lj(x, 2, epsilon, sigma, &E[static_cast<std::size_t>(i)],
                         G.data() + static_cast<std::size_t>(i) * coords);
    }
}

double forceError(const double* query, const double* gradient)
{
    double ox = 0, oy = 0, oz = 0;
    const double epsilon = 0.05;
    const double sigma = 2.5;
    double energy = 0;
    double oracle[6];
    gpr_potential_lj(query, 2, epsilon, sigma, &energy, oracle);
    double worst = 0;
    for (int atom = 0; atom < 2; ++atom) {
        const double dx = gradient[atom * 3] - oracle[atom * 3];
        const double dy = gradient[atom * 3 + 1] - oracle[atom * 3 + 1];
        const double dz = gradient[atom * 3 + 2] - oracle[atom * 3 + 2];
        worst = std::max(worst, std::sqrt(dx * dx + dy * dy + dz * dz));
        (void)ox;
        (void)oy;
        (void)oz;
    }
    return worst;
}

}  // namespace

int main(int argc, char** argv)
{
    const int n = argInt(argc, argv, "--n", 32);
    const int threads = argInt(argc, argv, "--threads", 1);
    const int library = argInt(argc, argv, "--library", 0);
    const int seed = argInt(argc, argv, "--seed", 2183);
    const int steps = argInt(argc, argv, "--steps", -1);
    const bool converged =
        steps < 0 || argInt(argc, argv, "--converged", 0) != 0;
    const int coords = 6;
    const auto op0 = std::chrono::steady_clock::now();

    if (gpr_set_linalg_mode("reproducible") != 0 ||
        gpr_set_library_serial(library) != 0 ||
        gpr_set_linalg_threads(threads) != 0) {
        std::printf("status 1 fail setup\n");
        return 1;
    }
    const int blas_now = openblas_get_num_threads();
    std::fprintf(stderr, "blas_set requested %d measured %d\n", threads,
                 blas_now);
    if (blas_now != threads) {
        std::printf("status 1 fail blas\n");
        return 1;
    }
    std::vector<double> R, E, G;
    makeData(n, static_cast<unsigned>(seed), R, E, G);
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    gpr_model_config_t config = gpr_model_config_defaults();
    if (!converged) {
        config.max_iter = steps;
        config.tol_func = 0;
        config.tol_sol = 0;
    }
    config.report_level = 0;
    if (atoms == nullptr || model == nullptr ||
        gpr_model_init(model, &config, atoms) != 0) {
        std::printf("status 1 fail init\n");
        return 1;
    }
    const double init =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - op0)
            .count();
    gpr_train_phase_reset();
    const auto t0 = std::chrono::steady_clock::now();
    const int trained =
        gpr_model_train(model, R.data(), E.data(), G.data(), n, coords);
    const double train =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    double factor = 0, solve = 0, eigen = 0, kernel = 0, gradient = 0;
    double setup = 0, descriptor = 0, posterior = 0, subset = 0;
    double objective = 0, condition = 0, cache = 0, curvature = 0, energy_s = 0,
           schedule = 0;
    gpr_train_phase_read(&factor, &solve, &eigen, &kernel, &gradient);
    gpr_train_phase_read_leaves(&setup, &descriptor, &posterior, &subset,
                                &objective, &condition, &cache, &curvature,
                                &energy_s, &schedule);
    // Disjoint leaves. Solve is the vendor triangular-solve wall, kept
    // outside the phase scopes. Gradient, curvature, energy, and schedule
    // are partition members. Their sum does not exceed the train wall.
    const double named = factor + eigen + kernel + setup + cache + descriptor +
                         posterior + subset + solve + gradient + curvature +
                         energy_s + schedule;
    const double coverage = train > 0 ? named / train : 0;
    double pred_e = 0;
    double pred_g[6] = {};
    int predict_ok = 1;
    if (trained == 0) {
        std::vector<double> mean(coords, 0);
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < coords; ++c)
                mean[static_cast<std::size_t>(c)] +=
                    R[static_cast<std::size_t>(i) * coords + c];
        for (double& v: mean)
            v /= n;
        predict_ok =
            gpr_model_predict(model, mean.data(), &pred_e, pred_g, coords);
        const double ferr = forceError(mean.data(), pred_g);
        const int finite = std::isfinite(pred_e);
        const int status = (trained == 0 && predict_ok == 0 && finite) ? 0 : 1;
        const int iters = gpr_model_fit_iterations(model);
        const char* reason = gpr_model_fit_stop_reason(model);
        const double predict =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count() -
            train;
        const double operation = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - op0)
                                     .count();
        std::printf(
            "status %d n %d threads %d library %d converged %d "
            "operation %.9f init %.9f train %.9f predict %.9f "
            "solve %.9f factor %.9f eigen %.9f kernel %.9f gradient %.9f "
            "curvature %.9f energy_s %.9f schedule %.9f "
            "setup %.9f cache %.9f descriptor %.9f posterior %.9f subset %.9f "
            "coverage %.9f "
            "iters %d reason %s blas %d affinity %d pred_e %.17g g",
            status, n, threads, library, converged ? 1 : 0, operation, init,
            train, predict, solve, factor, eigen, kernel, gradient, curvature,
            energy_s, schedule, setup, cache, descriptor, posterior, subset,
            coverage, iters, reason != nullptr ? reason : "unset",
            openblas_get_num_threads(), affinityCpus(), pred_e);
        for (double v: pred_g)
            std::printf(" %.17g", v);
        std::printf(" q");
        for (double v: mean)
            std::printf(" %.17g", v);
        std::printf(" force_err %.9e mhz %.3f\n", ferr, meanCpuMhz());
    } else {
        std::printf(
            "status 1 n %d threads %d library %d converged %d train %.9f "
            "fail train\n",
            n, threads, library, converged ? 1 : 0, train);
    }
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
    if (library == 0 && threads == 1)
        std::fprintf(stderr, "panel_bits %d\n",
                     gpr::linalg::teamPanelBitsIndependent() ? 1 : 0);
    return trained == 0 && predict_ok == 0 ? 0 : 1;
}
