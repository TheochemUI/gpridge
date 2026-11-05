// OpenBLAS factor, solve, Gram, the covariance dsyevr, and a small GP.
#include "gpr/capi/gpr_optim_c.h"
#include "gpr/linalg/TeamEigen.h"

#include <Eigen/Core>

#include <cmath>
#include <cstdio>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

extern "C" void openblas_set_num_threads(int);
extern "C" int openblas_get_num_threads();
extern "C" double ddot_(const int*, const double*, const int*, const double*,
                        const int*);
extern "C" void dpotrf_(char*, int*, double*, int*, int*);
extern "C" void dtrsm_(const char*, const char*, const char*, const char*,
                       const int*, const int*, const double*, const double*,
                       const int*, double*, const int*);
extern "C" void dgemm_(const char*, const char*, const int*, const int*,
                       const int*, const double*, const double*, const int*,
                       const double*, const int*, const double*, double*,
                       const int*);
extern "C" void dsyevr_(char*, char*, char*, int*, double*, int*, double*,
                        double*, int*, int*, double*, int*, double*, double*,
                        int*, int*, double*, int*, int*, int*, int*);

namespace {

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

}  // namespace

int main()
{
    openblas_set_num_threads(1);
    gpr_set_linalg_threads(1);
    const int n = 8;
    const pid_t child = fork();
    if (child == 0) {
        Eigen::MatrixXd sym0(n, n);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i <= j; ++i) {
                const double v = 0.02 * ((i + j) % 5);
                sym0(i, j) = v;
                sym0(j, i) = v;
            }
            sym0(j, j) += 2.0;
        }
        Eigen::VectorXd evals0;
        Eigen::MatrixXd evecs0;
        const bool ok0 = gpr::linalg::covarianceDsyevr(sym0, evals0, evecs0);
        _exit(ok0 && evals0.size() == n ? 0 : 2);
    }
    int child_status = 0;
    waitpid(child, &child_status, 0);
    const int library_dsyevr =
        (WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0) ? 1 : 0;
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
    dtrsm_(&side, &lo, &nt, &diag, &nn, &nn, &one, factor.data(), &nn, rhs.data(),
           &nn);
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
    dgemm_(&no, &tr, &nn, &nn, &nn, &one, factor.data(), &nn, factor.data(), &nn,
           &zero, gram.data(), &nn);
    double gram_res = 0;
    for (std::size_t i = 0; i < s.size(); ++i)
        gram_res = std::max(gram_res, std::abs(gram[i] - s[i]));

    std::vector<double> a = s;
    std::vector<double> evals(n), z(static_cast<std::size_t>(n) * n);
    std::vector<int> isuppz(static_cast<std::size_t>(2 * n));
    char job = 'V';
    char range = 'A';
    int il = 1;
    int iu = n;
    int eig_m = 0;
    int lwork = -1;
    int liwork = -1;
    int einfo = 0;
    double vl = 0;
    double vu = 0;
    double abstol = 0;
    double work_query = 0;
    int iwork_query = 0;
    dsyevr_(&job, &range, &up, &nn, a.data(), &nn, &vl, &vu, &il, &iu, &abstol,
            &eig_m, evals.data(), z.data(), &nn, isuppz.data(), &work_query, &lwork,
            &iwork_query, &liwork, &einfo);
    lwork = std::max(1, static_cast<int>(std::ceil(work_query)));
    liwork = std::max(1, iwork_query);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    einfo = 0;
    eig_m = 0;
    dsyevr_(&job, &range, &up, &nn, a.data(), &nn, &vl, &vu, &il, &iu, &abstol,
            &eig_m, evals.data(), z.data(), &nn, isuppz.data(), work.data(), &lwork,
            iwork.data(), &liwork, &einfo);
    double eigen_res = 0;
    if (einfo == 0 && eig_m == n) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                double acc = 0;
                for (int k = 0; k < n; ++k)
                    acc += z[static_cast<std::size_t>(i + k * n)] * evals[static_cast<std::size_t>(k)] *
                           z[static_cast<std::size_t>(j + k * n)];
                eigen_res = std::max(
                    eigen_res, std::abs(acc - s[static_cast<std::size_t>(i + j * n)]));
            }
        }
    }

    const double x[4] = {0.0, 0.4, 0.9, 1.3};
    const double y[4] = {0.2, 0.5, 0.1, 0.8};
    const double query = 0.7;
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
        const double d = x[i] - query;
        kstar[i] = std::exp(-0.5 * d * d);
    }
    const int inc = 1;
    const double pred = ddot_(&mm, kstar, &inc, alpha.data(), &inc);

    const int dot_n = 32;
    std::vector<double> left(dot_n), right(dot_n);
    for (int i = 0; i < dot_n; ++i) {
        left[static_cast<std::size_t>(i)] = 0.1 * ((i * 3) % 7);
        right[static_cast<std::size_t>(i)] = 0.01 * ((i * 5) % 9 + 1);
    }
    const double dot = ddot_(&dot_n, left.data(), &inc, right.data(), &inc);

    std::printf("blas %d\n", openblas_get_num_threads());
    std::printf("factor_info %d factor_res %.3e solve_res %.3e gram_res %.3e\n",
                info, factor_res, solve_res, gram_res);
    const int eigen_ok = library_dsyevr && einfo == 0 && eig_m == n;
    std::printf("dsyevr_ok %d library_dsyevr %d eigen_res %.3e evals", eigen_ok,
                library_dsyevr, eigen_res);
    if (eigen_ok)
        for (int i = 0; i < n; ++i) std::printf(" %.17g", evals[static_cast<std::size_t>(i)]);
    std::printf("\n");
    std::printf("gp_pred %.17g\n", pred);
    std::printf("gp_kinfo %d\n", kinfo);
    std::printf("ddot %.17g\n", dot);
    std::printf("dots %d\n", n * n + 1);
    const bool ok = info == 0 && kinfo == 0 && eigen_ok != 0 && factor_res < 1e-8 &&
                    solve_res < 1e-8 && gram_res < 1e-8 && eigen_res < 1e-8 &&
                    std::isfinite(pred);
    return ok ? 0 : 1;
}
