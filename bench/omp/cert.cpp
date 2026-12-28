// Copyright (c) gpridge developers
// OpenBLAS factor, the covariance eigensolver, and one library train plus
// predict.
#include <sys/wait.h>
#include <unistd.h>

#include <Eigen/Core>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "gpr/capi/gpridge_c.h"
#include "gpr/linalg/ExactSum.h"
#include "gpr/linalg/OzakiSchemeII.h"
#include "gpr/linalg/TeamEigen.h"

extern "C" void openblas_set_num_threads(int);
extern "C" int openblas_get_num_threads();
extern "C" void dpotrf_(char*, int*, double*, int*, int*);

namespace {

void fillSpd(std::vector<double>& s, int n);

struct FactorCheck {
    double factor_res;
    double solve_res;
    double gram_res;
    int info;
};

FactorCheck checkFactor(int n)
{
    std::vector<double> s(static_cast<std::size_t>(n) * n);
    fillSpd(s, n);
    std::vector<double> factor = s;
    int info = 0;
    char up = 'L';
    int nn = n;
    dpotrf_(&up, &nn, factor.data(), &nn, &info);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i)
            factor[static_cast<std::size_t>(i + j * n)] = 0.0;
    double factor_res = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            double acc = 0;
            for (int k = 0; k <= j; ++k)
                acc += factor[static_cast<std::size_t>(i + k * n)] *
                       factor[static_cast<std::size_t>(j + k * n)];
            factor_res = std::max(
                factor_res,
                std::abs(acc - s[static_cast<std::size_t>(i + j * n)]));
        }
    }
    std::vector<double> rhs = s;
    const char side = 'L';
    const char lo = 'L';
    const char nt = 'N';
    const char diag = 'N';
    double one = 1;
    double zero = 0;
    dtrsm_(&side, &lo, &nt, &diag, &nn, &nn, &one, factor.data(), &nn,
           rhs.data(), &nn);
    double solve_res = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            double acc = 0;
            for (int k = 0; k <= i; ++k)
                acc += factor[static_cast<std::size_t>(i + k * n)] *
                       rhs[static_cast<std::size_t>(k + j * n)];
            solve_res = std::max(
                solve_res,
                std::abs(acc - s[static_cast<std::size_t>(i + j * n)]));
        }
    }
    std::vector<double> gram(static_cast<std::size_t>(n) * n);
    char no = 'N';
    char tr = 'T';
    dgemm_(&no, &tr, &nn, &nn, &nn, &one, factor.data(), &nn, factor.data(),
           &nn, &zero, gram.data(), &nn);
    double gram_res = 0;
    for (std::size_t i = 0; i < s.size(); ++i)
        gram_res = std::max(gram_res, std::abs(gram[i] - s[i]));
    return {factor_res, solve_res, gram_res, info};
}

void fillSpd(std::vector<double>& s, int n)
{
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            const double v = 0.02 * ((i + j) % 5);
            s[static_cast<std::size_t>(i + j * n)] = v;
            s[static_cast<std::size_t>(j + i * n)] = v;
        }
        s[static_cast<std::size_t>(j + j * n)] += 2.0;
    }
}

void printVector(const char* name, const double* data, int n)
{
    std::printf("%s", name);
    for (int i = 0; i < n; ++i)
        std::printf(" %.17g", data[i]);
    std::printf("\n");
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

}  // namespace

int main()
{
    openblas_set_num_threads(1);
    gpr_set_linalg_threads(1);
    const int n = 8;
    std::vector<double> s(static_cast<std::size_t>(n) * n);
    fillSpd(s, n);
    std::vector<double> factor = s;
    int info = 0;
    char up = 'L';
    int nn = n;
    dpotrf_(&up, &nn, factor.data(), &nn, &info);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i)
            factor[static_cast<std::size_t>(i + j * n)] = 0.0;
    double factor_res = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            double acc = 0;
            for (int k = 0; k <= j; ++k)
                acc += factor[static_cast<std::size_t>(i + k * n)] *
                       factor[static_cast<std::size_t>(j + k * n)];
            factor_res = std::max(
                factor_res,
                std::abs(acc - s[static_cast<std::size_t>(i + j * n)]));
        }
    }
    std::vector<double> rhs = s;
    const char side = 'L';
    const char lo = 'L';
    const char nt = 'N';
    const char diag = 'N';
    double one = 1;
    double zero = 0;
    dtrsm_(&side, &lo, &nt, &diag, &nn, &nn, &one, factor.data(), &nn,
           rhs.data(), &nn);
    double solve_res = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            double acc = 0;
            for (int k = 0; k <= i; ++k)
                acc += factor[static_cast<std::size_t>(i + k * n)] *
                       rhs[static_cast<std::size_t>(k + j * n)];
            solve_res = std::max(
                solve_res,
                std::abs(acc - s[static_cast<std::size_t>(i + j * n)]));
        }
    }
    std::vector<double> gram(static_cast<std::size_t>(n) * n);
    char no = 'N';
    char tr = 'T';
    dgemm_(&no, &tr, &nn, &nn, &nn, &one, factor.data(), &nn, factor.data(),
           &nn, &zero, gram.data(), &nn);
    double gram_res = 0;
    for (std::size_t i = 0; i < s.size(); ++i)
        gram_res = std::max(gram_res, std::abs(gram[i] - s[i]));
    const FactorCheck wide = checkFactor(32);

    const double x[4] = {0.0, 0.4, 0.9, 1.3};
    const double y[4] = {0.2, 0.5, 0.1, 0.8};
    const double query_x = 0.7;
    const int m = 4;
    std::vector<double> k(static_cast<std::size_t>(m) * m);
    for (int j = 0; j < m; ++j)
        for (int i = 0; i < m; ++i) {
            const double d = x[i] - x[j];
            k[static_cast<std::size_t>(i + j * m)] = std::exp(-0.5 * d * d);
        }
    for (int i = 0; i < m; ++i)
        k[static_cast<std::size_t>(i + i * m)] += 1e-8;
    int kinfo = 0;
    int mm = m;
    char upk = 'L';
    dpotrf_(&upk, &mm, k.data(), &mm, &kinfo);
    std::vector<double> alpha(y, y + m);
    const char sidek = 'L';
    const char lok = 'L';
    const char transk = 'N';
    const char di = 'N';
    const int one_col = 1;
    dtrsm_(&sidek, &lok, &transk, &di, &mm, &one_col, &one, k.data(), &mm,
           alpha.data(), &mm);
    const char transt = 'T';
    dtrsm_(&sidek, &lok, &transt, &di, &mm, &one_col, &one, k.data(), &mm,
           alpha.data(), &mm);
    double kstar[4];
    for (int i = 0; i < m; ++i) {
        const double d = x[i] - query_x;
        kstar[i] = std::exp(-0.5 * d * d);
    }
    int inc = 1;
    const double pred = ddot_(&mm, kstar, &inc, alpha.data(), &inc);

    int dot_n = 32;
    std::vector<double> left(dot_n), right(dot_n);
    for (int i = 0; i < dot_n; ++i) {
        left[static_cast<std::size_t>(i)] = 0.1 * ((i * 3) % 7);
        right[static_cast<std::size_t>(i)] = 0.01 * ((i * 5) % 9 + 1);
    }
    const double dot = ddot_(&dot_n, left.data(), &inc, right.data(), &inc);

    const int team = 4;
    if (gpr_set_linalg_threads(team) != 0) {
        std::printf("lib_train_ok 0\n");
        return 1;
    }
    const int workers = gpr_omp_max_threads();
    const int eigen_blas_threads = openblas_get_num_threads();
    int eigen_pipe[2];
    if (pipe(eigen_pipe) != 0) return 1;
    const pid_t eigen_child = fork();
    if (eigen_child < 0) return 1;
    if (eigen_child == 0) {
        close(eigen_pipe[0]);
        Eigen::MatrixXd sym(n, n);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i <= j; ++i) {
                const double v = 0.02 * ((i + j) % 5);
                sym(i, j) = v;
                sym(j, i) = v;
            }
            sym(j, j) += 2.0;
        }
        Eigen::VectorXd child_evals;
        Eigen::MatrixXd child_evecs;
        const bool child_ok =
            gpr::linalg::covarianceEigenpairs(sym, child_evals, child_evecs);
        double child_res = 0;
        int child_n = 0;
        if (child_ok && child_evals.size() == n && child_evecs.rows() == n &&
            child_evecs.cols() == n) {
            const Eigen::MatrixXd recon = child_evecs *
                                          child_evals.asDiagonal() *
                                          child_evecs.transpose();
            child_res = (recon - sym).cwiseAbs().maxCoeff();
            child_n = n;
        }
        const int child_flag = child_ok ? 1 : 0;
        auto write_all = [&](const void* data, std::size_t bytes) {
            const char* p = static_cast<const char*>(data);
            std::size_t left = bytes;
            while (left > 0) {
                const ssize_t wrote = write(eigen_pipe[1], p, left);
                if (wrote <= 0) _exit(2);
                p += wrote;
                left -= static_cast<std::size_t>(wrote);
            }
        };
        write_all(&child_flag, sizeof(child_flag));
        write_all(&child_res, sizeof(child_res));
        write_all(&child_n, sizeof(child_n));
        if (child_n == n)
            write_all(child_evals.data(),
                      sizeof(double) * static_cast<std::size_t>(n));
        _exit(0);
    }
    close(eigen_pipe[1]);
    int library_flag = 0;
    double eigen_res = 0;
    int eigen_n = 0;
    std::vector<double> evals(static_cast<std::size_t>(n), 0);
    auto read_all = [&](void* data, std::size_t bytes) {
        char* p = static_cast<char*>(data);
        std::size_t left = bytes;
        while (left > 0) {
            const ssize_t got = read(eigen_pipe[0], p, left);
            if (got <= 0) return false;
            p += got;
            left -= static_cast<std::size_t>(got);
        }
        return true;
    };
    const bool eigen_read =
        read_all(&library_flag, sizeof(library_flag)) &&
        read_all(&eigen_res, sizeof(eigen_res)) &&
        read_all(&eigen_n, sizeof(eigen_n)) &&
        (eigen_n != n ||
         read_all(evals.data(), sizeof(double) * static_cast<std::size_t>(n)));
    close(eigen_pipe[0]);
    int eigen_status = 0;
    waitpid(eigen_child, &eigen_status, 0);
    const bool library_ok = eigen_read && library_flag == 1 &&
                            WIFEXITED(eigen_status) &&
                            WEXITSTATUS(eigen_status) == 0;
    const int eigen_ok = library_ok && eigen_n == n && eigen_res < 1e-8;

    const int lib_n = 64;
    const int coords = 6;
    std::vector<double> R, E, G;
    makeData(lib_n, 2183, R, E, G);
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;
    config.report_level = 0;
    int lib_ok = atoms != nullptr && model != nullptr &&
                 gpr_model_init(model, &config, atoms) == 0 &&
                 gpr_model_train(model, R.data(), E.data(), G.data(), lib_n,
                                 coords) == 0;
    std::vector<double> mean(coords, 0);
    for (int i = 0; i < lib_n; ++i)
        for (int c = 0; c < coords; ++c)
            mean[static_cast<std::size_t>(c)] +=
                R[static_cast<std::size_t>(i) * coords + c];
    for (double& v: mean)
        v /= lib_n;
    double lib_pred = 0;
    double lib_g[6] = {};
    if (lib_ok)
        lib_ok = gpr_model_predict(model, mean.data(), &lib_pred, lib_g,
                                   coords) == 0 &&
                 std::isfinite(lib_pred);
    const int lib_blas = openblas_get_num_threads();

    double contract = 0;
    double factor_api = 0;
    double lib_scale = 1;
    double lib_mean = 0;
    int contract_n = 0;
    std::vector<double> k_col;
    std::vector<double> alpha_out;
    if (lib_ok) {
        k_col.resize(65536);
        alpha_out.resize(k_col.size());
        double factor_energy = 0;
        lib_ok = gpr_model_prediction_factors(
                     model, mean.data(), coords, &factor_energy, &lib_scale,
                     &lib_mean, k_col.data(), alpha_out.data(),
                     static_cast<int>(k_col.size()), &contract_n) == 0 &&
                 contract_n > 0;
        if (lib_ok) factor_api = factor_energy;
        if (lib_ok) {
            k_col.resize(static_cast<std::size_t>(contract_n));
            alpha_out.resize(static_cast<std::size_t>(contract_n));
            double acc = 0;
            for (int i = 0; i < contract_n; ++i)
                acc += k_col[static_cast<std::size_t>(i)] *
                       alpha_out[static_cast<std::size_t>(i)];
            contract = lib_scale * acc + lib_mean;
        }
    }
    if (model != nullptr) gpr_model_destroy(model);
    if (atoms != nullptr) gpr_atoms_destroy(atoms);

    std::printf("blas %d\n", openblas_get_num_threads());
    std::printf("factor_info %d factor_res %.3e solve_res %.3e gram_res %.3e\n",
                info, factor_res, solve_res, gram_res);
    std::printf(
        "wide_n 32 wide_info %d wide_factor_res %.3e wide_solve_res %.3e "
        "wide_gram_res %.3e\n",
        wide.info, wide.factor_res, wide.solve_res, wide.gram_res);
    std::printf(
        "eigen_ok %d library_eigen %d eigen_blas_threads %d eigen_res %.3e "
        "evals",
        eigen_ok ? 1 : 0, library_ok ? 1 : 0, eigen_blas_threads, eigen_res);
    if (eigen_ok)
        for (int i = 0; i < n; ++i)
            std::printf(" %.17g", evals[static_cast<std::size_t>(i)]);
    std::printf("\n");
    std::printf("gp_pred %.17g\n", pred);
    std::printf("gp_kinfo %d\n", kinfo);
    std::printf("ddot %.17g\n", dot);
    std::printf("dots %d\n", n * n + 1);
    const double ozaki_dot =
        contract_n > 0 ? gpr::linalg::schemeIIProductRaw(
                             k_col.data(), alpha_out.data(), contract_n)
                       : 0.0;
    const double ozaki_pred = lib_scale * ozaki_dot + lib_mean;
    gpr::linalg::ExactSum exact;
    for (int i = 0; i < contract_n; ++i)
        exact.addProduct(k_col[static_cast<std::size_t>(i)],
                         alpha_out[static_cast<std::size_t>(i)]);
    const double exact_pred = lib_scale * exact.value() + lib_mean;
    std::printf(
        "lib_train_ok %d lib_threads %d lib_blas %d lib_n %d "
        "predict_api %.17g factor_api %.17g ozaki_pred %.17g exact_pred %.17g "
        "lib_pred %.17g\n",
        lib_ok ? 1 : 0, workers, lib_blas, lib_n, lib_pred, factor_api, ozaki_pred,
        exact_pred, lib_pred);
    std::printf(
        "lib_scale %.17g lib_mean %.17g lib_contract %.17g lib_order %d\n",
        lib_scale, lib_mean, contract, contract_n);
    if (contract_n > 0) {
        printVector("lib_kstar", k_col.data(), contract_n);
        printVector("lib_alpha", alpha_out.data(), contract_n);
    }
    const bool contract_ok = contract_n > 0 && std::isfinite(contract) &&
                             std::abs(contract - lib_pred) < 1e-8;
    const bool ok = info == 0 && kinfo == 0 && eigen_ok != 0 &&
                    factor_res < 1e-8 && solve_res < 1e-8 && gram_res < 1e-8 &&
                    eigen_res < 1e-8 && std::isfinite(pred) && lib_ok &&
                    workers == team && lib_blas == 1 &&
                    eigen_blas_threads == 1 && contract_ok;
    return ok ? 0 : 1;
}
