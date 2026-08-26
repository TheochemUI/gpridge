// SPDX-License-Identifier: MIT
// Compare in-tree Fourier rotation vs dest RGMIN_EIGEN_DIMER.
// Prints evals, wall, and error vs the analytic lowest eigenpair.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../../../gpr/dimer/Dimer.h"
#include "../../../gpr/optimization/LBFGS.h"
#include "../../../structures/Structures.h"

namespace {

constexpr double kSep = 0.01;

struct Row {
    const char* name;
    const char* path;
    int n = 0;
    int evals = 0;
    double ns = 0.0;
    double curv = 0.0;
    double curv_err = 0.0;
    double mode_err = 0.0;
};

gpr::LBFGSInfo emptyRot()
{
    gpr::LBFGSInfo info;
    info.num_lbfgs_iter = 5;
    info.deltaOrient.resize(0, 0);
    info.deltaF.resize(0, 0);
    return info;
}

Eigen::VectorXd lambdasFor(int n)
{
    Eigen::VectorXd l(n);
    l[0] = -2.5;
    for (int i = 1; i < n; ++i) l[i] = 0.25 + 0.15 * static_cast<double>(i);
    return l;
}

Eigen::VectorXd seedFor(int n)
{
    Eigen::VectorXd s(n);
    for (int i = 0; i < n; ++i) s[i] = 0.3 + 0.07 * static_cast<double>(i);
    return s.normalized();
}

void applyH(const Eigen::VectorXd& lam, const gpr::Coord& R, gpr::Observation& o)
{
    const int n = static_cast<int>(lam.size());
    o.G.resize(1, n);
    o.E.resize(1, 1);
    o.E(0, 0) = 0.0;
    for (int i = 0; i < n; ++i) {
        const double x = R(0, i);
        o.G(0, i) = lam[i] * x;
        o.E(0, 0) += 0.5 * lam[i] * x * x;
    }
}

Row runOnce(const char* name, bool dest, int n, int evals_out[])
{
    const Eigen::VectorXd lam = lambdasFor(n);
    const Eigen::VectorXd seed = seedFor(n);
    dimer::Dimer dimer(kSep, true);
#ifdef USE_RGMIN
    dimer.setUseRgminRotation(dest);
#else
    (void)dest;
#endif
    gpr::Coord R(1, n);
    R.setZero();
    gpr::Coord orient(1, n);
    orient.row(0) = seed.transpose();
    gpr::Coord G01(2, n);
    G01.row(0).setZero();
    for (int i = 0; i < n; ++i) G01(1, i) = lam[i] * kSep * seed[i];

    int evals = 0;
    auto eval = [&](gpr::Observation& cand) {
        ++evals;
        if (cand.R.rows() != 1 || cand.R.cols() != n) return false;
        applyH(lam, cand.R, cand);
        return true;
    };

    gpr::Coord orient_new;
    gpr::Coord f_rot;
    double curv = 0.0;
    gpr::Observation image1;
    gpr::LBFGSInfo rot = emptyRot();
    const auto t0 = std::chrono::steady_clock::now();
#ifdef USE_RGMIN
    if (!dest) {
        dimer.setUseRgminRotation(false);
        dimer.rotateForce(G01, orient, f_rot);
        gpr::optim::LBFGS lbfgs;
        Eigen::VectorXd r;
        lbfgs.execute(f_rot, rot, r);
        (void)dimer.optimizeRotationAngle(R, orient, G01, 1e-8, true, r, f_rot,
                                          eval, orient_new, curv, image1);
    } else {
        (void)dimer.rotateWithImage1Evaluator(R, orient, G01, 1e-8, true, eval,
                                              rot, orient_new, curv, image1);
    }
#else
    dimer.rotateForce(G01, orient, f_rot);
    gpr::optim::LBFGS lbfgs;
    Eigen::VectorXd r;
    lbfgs.execute(f_rot, rot, r);
    (void)dimer.optimizeRotationAngle(R, orient, G01, 1e-8, true, r, f_rot,
                                      eval, orient_new, curv, image1);
#endif
    const auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    Eigen::VectorXd nvec = orient_new.row(0).transpose();
    const double nrm = nvec.norm();
    if (nrm > 0.0) nvec /= nrm;
    Row row;
    row.name = name;
    row.path = dest ? "dest" : "fourier";
    row.n = n;
    row.evals = evals;
    row.ns = ns;
    row.curv = curv;
    row.curv_err = std::abs(curv - lam[0]);
    row.mode_err = 1.0 - std::abs(nvec[0]);
    if (evals_out != nullptr) *evals_out = evals;
    return row;
}

double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void benchCase(const char* name, int n)
{
    constexpr int kWarm = 8;
    constexpr int kRep = 41;
#ifdef USE_RGMIN
    const bool paths[] = {false, true};
#else
    const bool paths[] = {false};
#endif
    for (bool dest : paths) {
        for (int i = 0; i < kWarm; ++i) (void)runOnce(name, dest, n, nullptr);
        std::vector<double> ns;
        ns.reserve(kRep);
        int evals = 0;
        Row last{};
        for (int i = 0; i < kRep; ++i) {
            last = runOnce(name, dest, n, &evals);
            ns.push_back(last.ns);
        }
        last.ns = median(ns);
        last.evals = evals;
        std::printf("%-8s %6s %3d %6d %10.1f %12.6f %10.3e %10.3e\n", last.name,
                    last.path, last.n, last.evals, last.ns, last.curv,
                    last.curv_err, last.mode_err);
    }
}

}  // namespace

int main()
{
    std::printf("# dest dimer vs in-tree Fourier. median of %d timed calls\n",
                41);
    std::printf("# name     path    n  evals     ns_med         C    |C-C*|  1-|n0|\n");
    benchCase("quad2", 2);
    benchCase("gap6", 6);
    benchCase("gap12", 12);
    benchCase("gap30", 30);
    return 0;
}
