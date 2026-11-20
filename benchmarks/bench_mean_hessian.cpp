// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Posterior-mean Hessian and Hessian-vector product at one query geometry,
// for energy and gradient training data. Own main, no google-benchmark, so a
// single run is deterministic under callgrind. The timed region of each run
// is timedRegion(); collect only it with
//   valgrind --tool=callgrind --toggle-collect='*timedRegion*' ...
//
//   bench_mean_hessian run KERNEL METHOD N D [REPS]
//   bench_mean_hessian sweep [MAX_SECONDS_PER_CALL]
//
// KERNEL  sexpat | sexpat_long_double | pullback_se | matern52
// METHOD  dense      closed-form dense Hessian (KernelOperator dense hook)
//         columns    prepared Hessian action applied to the D unit vectors
//         hvp        prepare at the query, then one Hessian action
//         hvp_reuse  one Hessian action of an operator prepared beforehand
//         jet_hvp    the kernel's unprepared meanHessianVector
//         ad_dense   forward-over-forward Eigen AutoDiff of the mean
//         ad_hvp     AutoDiff vector jet over a directional dual
//         fd_hvp     fourth-order stencil of the analytic mean gradient
//         fd_dense   the same stencil along each unit vector
// D is the Cartesian dimension (a multiple of 3). Each line reports the
// seconds per call, the relative error against the closed form and a
// checksum (Frobenius or Euclidean norm of the output). These timings are local
// to the machine that ran them.

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../backend/Macros.h"
#include "../gpr/auxiliary/InternalCoordinates.h"
#include "../gpr/covariance_functions/KernelOperator.h"
#include "../gpr/covariance_functions/Matern52.h"
#include "../gpr/covariance_functions/SexpatCF.h"
#include "../structures/Structures.h"
#include "../tests/gpr/covariance_functions/inverse_distance_mean_reference.h"
#include "../tests/gpr/covariance_functions/radial_mean_reference.h"

namespace {

struct Problem {
    std::string kernel_name;
    std::shared_ptr<const gpr::KernelOperator> kernel;
    std::shared_ptr<const gpr::geometry::AffineCoordinateChart> chart;
    Eigen::MatrixXd training;
    Eigen::VectorXd weights;
    Eigen::VectorXd query;
    Eigen::VectorXd direction;
    double variance = 1.0;
    double length = 1.0;
};

gpr::AtomsConfiguration configuration(Eigen::Index atoms,
                                      const Eigen::VectorXd& positions)
{
    gpr::AtomsConfiguration c;
    c.positions.resize(1, 3 * atoms);
    for (Eigen::Index i = 0; i < 3 * atoms; ++i)
        c.positions(0, i) = positions(i);
    c.is_frozen.resize(1, atoms);
    c.is_frozen.setConstant(MOVING_ATOM);
    c.id.resize(1, atoms);
    c.type.resize(1, atoms);
    c.type.setZero();
    c.atomicNrs.resize(1, atoms);
    c.atoms_mov.resize(atoms);
    c.atoms_mov.type.resize(1, atoms);
    c.atoms_mov.type.setZero();
    for (Eigen::Index a = 0; a < atoms; ++a) {
        c.id(0, a) = static_cast<int>(a);
        c.atomicNrs(0, a) = 6;
        gpr::coord::set(c.atoms_mov.positions, 0, a,
                        gpr::coord::at(c.positions, a));
    }
    c.pairtype.resize(1, 1);
    c.pairtype(0, 0) = 0;
    c.n_pt = 1;
    return c;
}

Problem makeProblem(const std::string& kernel, Eigen::Index n, Eigen::Index dof)
{
    if (dof < 6 || dof % 3 != 0 || n < 1) {
        std::fprintf(stderr, "D must be a multiple of 3 (>= 6), N >= 1\n");
        std::exit(2);
    }
    const Eigen::Index atoms = dof / 3;
    std::mt19937_64 rng(20261120u + static_cast<unsigned>(n * 1000 + dof));
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    const auto side = static_cast<Eigen::Index>(
        std::ceil(std::cbrt(static_cast<double>(atoms))));
    Eigen::VectorXd base(dof);
    for (Eigen::Index a = 0; a < atoms; ++a) {
        base(3 * a) = 1.5 * static_cast<double>(a % side);
        base(3 * a + 1) = 1.5 * static_cast<double>((a / side) % side);
        base(3 * a + 2) = 1.5 * static_cast<double>(a / (side * side));
    }
    const auto jitter = [&](double scale) {
        return Eigen::VectorXd(base +
                               scale * Eigen::VectorXd::NullaryExpr(
                                           dof, [&] { return uniform(rng); }));
    };
    Problem p;
    p.kernel_name = kernel;
    p.training.resize(n, dof);
    for (Eigen::Index j = 0; j < n; ++j)
        p.training.row(j) = jitter(0.1).transpose();
    p.query = jitter(0.1);
    p.weights = Eigen::VectorXd::NullaryExpr(n * (dof + 1),
                                             [&] { return uniform(rng); });
    p.direction =
        Eigen::VectorXd::NullaryExpr(dof, [&] { return uniform(rng); });
    p.variance = 1.3;
    if (kernel == "sexpat" || kernel == "sexpat_long_double") {
        p.length = 0.5;
        auto primitive = std::make_shared<gpr::SexpatCF>();
        primitive->setConfInfo(configuration(atoms, base));
        primitive->setMagnSigma2(p.variance);
        primitive->setLengthScale(p.length);
        const auto precision = kernel == "sexpat_long_double"
                                   ? gpr::Sexpat::HessianPrecision::LongDouble
                                   : gpr::Sexpat::HessianPrecision::Double;
        primitive->setHessianPrecision(precision);
        p.kernel = std::make_shared<gpr::Sexpat>(
            std::shared_ptr<const gpr::SexpatCF>(std::move(primitive)),
            precision);
        return p;
    }
    // Rigid translations are the chart's constraints, so the chart has
    // rank D - 3, as for a molecule in a translation-reduced frame.
    Eigen::MatrixXd constraints = Eigen::MatrixXd::Zero(3, dof);
    for (Eigen::Index a = 0; a < atoms; ++a)
        constraints.block(0, 3 * a, 3, 3).setIdentity();
    p.chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        base, constraints);
    double spread = 0.0;
    for (Eigen::Index j = 0; j < n; ++j)
        spread += (p.training.row(j).transpose() - p.query).norm();
    p.length = 0.7 * spread / static_cast<double>(n);
    if (kernel == "pullback_se")
        p.kernel =
            std::make_shared<gpr::Pullback>(p.chart, p.variance, p.length);
    else if (kernel == "matern52")
        p.kernel =
            std::make_shared<gpr::Matern52>(p.chart, p.variance, p.length);
    else {
        std::fprintf(stderr, "unknown kernel %s\n", kernel.c_str());
        std::exit(2);
    }
    return p;
}

radial_mean_reference::Shape shape(const Problem& p)
{
    return p.kernel_name == "matern52"
               ? radial_mean_reference::Shape::Matern52
               : radial_mean_reference::Shape::SquaredExponential;
}

Eigen::VectorXd meanGradient(const Problem& p, const Eigen::VectorXd& x)
{
    const Eigen::MatrixXd row = x.transpose();
    return p.kernel->applyJointCrossCovariance(row, p.training, p.weights)
        .tail(x.size());
}

Eigen::VectorXd stencil(const Problem& p, const Eigen::VectorXd& x,
                        const Eigen::VectorXd& v)
{
    // The GP's own directional stencil: step eps^(1/5) along the unit vector.
    const double norm = v.norm();
    const Eigen::VectorXd unit = v / norm;
    const double h = std::pow(std::numeric_limits<double>::epsilon(), 0.2) *
                     std::min(1.0, p.length);
    return (norm / (12.0 * h)) * (8.0 * (meanGradient(p, x + h * unit) -
                                         meanGradient(p, x - h * unit)) -
                                  (meanGradient(p, x + 2.0 * h * unit) -
                                   meanGradient(p, x - 2.0 * h * unit)));
}

struct Output {
    Eigen::MatrixXd matrix;
    Eigen::VectorXd vector;
};

struct Prepared {
    gpr::KernelOperator::MeanHessianMatrixFunction dense;
    gpr::KernelOperator::MeanHessianPreparation prepare;
    gpr::KernelOperator::HessianAction action;
};

bool isMatrixMethod(const std::string& m)
{
    return m == "dense" || m == "columns" || m == "ad_dense" || m == "fd_dense";
}

bool evaluate(const Problem& p, const Prepared& prepared,
              const std::string& method, Output& out)
{
    const Eigen::Index dof = p.query.size();
    if (method == "dense") return prepared.dense(p.query, out.matrix);
    if (method == "columns") {
        const auto action = prepared.prepare(p.query);
        if (!action) return false;
        out.matrix.resize(dof, dof);
        Eigen::VectorXd column;
        for (Eigen::Index j = 0; j < dof; ++j) {
            if (!action(Eigen::VectorXd::Unit(dof, j), column)) return false;
            out.matrix.col(j) = column;
        }
        return true;
    }
    if (method == "hvp") {
        const auto action = prepared.prepare(p.query);
        return action && action(p.direction, out.vector);
    }
    if (method == "hvp_reuse") return prepared.action(p.direction, out.vector);
    if (method == "jet_hvp")
        return p.kernel->meanHessianVector(p.training, p.weights, p.query,
                                           p.direction, out.vector);
    if (method == "ad_dense") {
        out.matrix =
            p.chart
                ? radial_mean_reference::autodiffHessian(
                      shape(p), p.variance, p.length, p.chart->tangentBasis(),
                      p.chart->anchor(), p.training, p.weights, p.query)
                : inverse_distance_mean_reference::autodiffHessian(
                      p.training, p.weights, p.variance, p.length, p.query);
        return true;
    }
    if (method == "ad_hvp") {
        out.vector =
            p.chart ? radial_mean_reference::autodiffHessianVector(
                          shape(p), p.variance, p.length,
                          p.chart->tangentBasis(), p.chart->anchor(),
                          p.training, p.weights, p.query, p.direction)
                    : inverse_distance_mean_reference::autodiffHessianVector(
                          p.training, p.weights, p.variance, p.length, p.query,
                          p.direction);
        return true;
    }
    if (method == "fd_hvp") {
        out.vector = stencil(p, p.query, p.direction);
        return true;
    }
    if (method == "fd_dense") {
        out.matrix.resize(dof, dof);
        for (Eigen::Index j = 0; j < dof; ++j)
            out.matrix.col(j) =
                stencil(p, p.query, Eigen::VectorXd::Unit(dof, j));
        return true;
    }
    std::fprintf(stderr, "unknown method %s\n", method.c_str());
    std::exit(2);
}

__attribute__((noinline)) bool timedRegion(const Problem& p,
                                           const Prepared& prepared,
                                           const std::string& method, int reps,
                                           Output& out)
{
    bool ok = true;
    for (int r = 0; r < reps; ++r)
        ok = evaluate(p, prepared, method, out) && ok;
    return ok;
}

struct Result {
    double seconds = 0.0;
    double error = 0.0;
    double checksum = 0.0;
    bool ok = false;
};

Result run(const Problem& p, const std::string& method, int reps)
{
    Prepared prepared;
    prepared.dense =
        gpr::makeKernelMeanHessianMatrix(p.kernel, p.training, p.weights);
    prepared.prepare =
        gpr::makeKernelMeanHessian(p.kernel, p.training, p.weights);
    prepared.action = prepared.prepare(p.query);
    Eigen::MatrixXd reference;
    Result result;
    if (!prepared.action || !prepared.dense(p.query, reference)) return result;
    Output out;
    const auto start = std::chrono::steady_clock::now();
    result.ok = timedRegion(p, prepared, method, reps, out);
    const auto stop = std::chrono::steady_clock::now();
    result.seconds = std::chrono::duration<double>(stop - start).count() / reps;
    if (isMatrixMethod(method)) {
        result.error = (out.matrix - reference).norm() / reference.norm();
        result.checksum = out.matrix.norm();
    } else {
        const Eigen::VectorXd expected = reference * p.direction;
        result.error = (out.vector - expected).norm() / expected.norm();
        result.checksum = out.vector.norm();
    }
    return result;
}

void print(const std::string& kernel, const std::string& method, Eigen::Index n,
           Eigen::Index dof, int reps, const Result& r)
{
    std::printf("%s,%s,%ld,%ld,%d,%.6e,%.3e,%.17g,%s\n", kernel.c_str(),
                method.c_str(), static_cast<long>(n), static_cast<long>(dof),
                reps, r.seconds, r.error, r.checksum, r.ok ? "ok" : "failed");
    std::fflush(stdout);
}

const char* kHeader =
    "kernel,method,N,D,reps,seconds_per_call_agent_local,rel_error_vs_"
    "closed_form,checksum,status\n";

}  // namespace

int main(int argc, char** argv)
{
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "run" && argc >= 6) {
        const std::string kernel = argv[2], method = argv[3];
        const Eigen::Index n = std::atol(argv[4]), dof = std::atol(argv[5]);
        const int reps = argc > 6 ? std::atoi(argv[6]) : 1;
        const Problem p = makeProblem(kernel, n, dof);
        std::printf("%s", kHeader);
        const Result r = run(p, method, reps);
        print(kernel, method, n, dof, reps, r);
        return r.ok ? 0 : 1;
    }
    if (mode == "sweep") {
        const double budget = argc > 2 ? std::atof(argv[2]) : 5.0;
        const char* methods[] = {"dense",     "columns",  "hvp",
                                 "hvp_reuse", "jet_hvp",  "ad_hvp",
                                 "fd_hvp",    "fd_dense", "ad_dense"};
        std::printf("%s", kHeader);
        // Seconds of each method at the last (N, D) per kernel, to skip a
        // cell whose predicted cost (linear in N, cubic in D) is over budget.
        std::map<std::string, std::pair<double, double>> last;
        for (const char* kernel:
             {"sexpat", "sexpat_long_double", "pullback_se", "matern52"}) {
            for (const Eigen::Index dof: {9, 30, 90}) {
                for (const Eigen::Index n: {50, 200, 800}) {
                    const Problem p = makeProblem(kernel, n, dof);
                    for (const char* method: methods) {
                        const std::string key =
                            std::string(kernel) + "/" + method;
                        if (const auto seen = last.find(key);
                            seen != last.end()) {
                            const double size =
                                static_cast<double>(n) * std::pow(dof, 3.0);
                            if (seen->second.first * size /
                                    seen->second.second >
                                budget) {
                                std::printf("%s,%s,%ld,%ld,0,,,,skipped\n",
                                            kernel, method,
                                            static_cast<long>(n),
                                            static_cast<long>(dof));
                                continue;
                            }
                        }
                        // One call sizes the repetition count.
                        Result r = run(p, method, 1);
                        int reps = 1;
                        if (r.ok && r.seconds < 0.05) {
                            reps = static_cast<int>(
                                std::min(1000.0, 0.2 / (r.seconds + 1e-9)));
                            reps = std::max(reps, 3);
                            r = run(p, method, reps);
                        }
                        print(kernel, method, n, dof, reps, r);
                        last[key] = {r.seconds, static_cast<double>(n) *
                                                    std::pow(dof, 3.0)};
                    }
                }
            }
        }
        return 0;
    }
    std::fprintf(stderr,
                 "usage: %s run KERNEL METHOD N D [REPS]\n"
                 "       %s sweep [MAX_SECONDS_PER_CALL]\n",
                 argv[0], argv[0]);
    return 2;
}
