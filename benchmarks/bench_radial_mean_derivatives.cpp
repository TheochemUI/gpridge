// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Posterior-mean HVP and Hessian: hand-derived, SymPy-generated, hyper-dual
// and jet evaluation of the same radial expansion.
//
//   bench_radial_mean_derivatives --counts
//       Deterministic CountedReal operation counts of the closed forms, TSV.
//   bench_radial_mean_derivatives --evaluate PROFILE METHOD KIND N M REPS SEED
//       REPS evaluations and nothing else, for instruction counting:
//       Ir(REPS) - Ir(0) under callgrind is REPS evaluations.
//   bench_radial_mean_derivatives [google-benchmark flags]
//       Wall-clock timing (BenchBot only, per the rule in
//       bench/linalg-backend-spec.md). The seed comes from GPRIDGE_BENCH_SEED,
//       default 1.

#include <benchmark/benchmark.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>

#include "../gpr/derivatives/CountedReal.h"
#include "../gpr/derivatives/RadialMeanDerivatives.h"

namespace {

namespace gd = gpr::derivatives;
using gd::MeanDerivativeMethod;
using gd::RadialProfile;

enum class Kind { HessianVector, Hessian };

constexpr RadialProfile kProfiles[] = {RadialProfile::SquaredExponential,
                                       RadialProfile::Matern32,
                                       RadialProfile::Matern52};
constexpr MeanDerivativeMethod kMethods[] = {
    MeanDerivativeMethod::Analytic, MeanDerivativeMethod::Generated,
    MeanDerivativeMethod::HyperDual, MeanDerivativeMethod::Jet};
constexpr const char* kProfileNames[] = {"se", "m32", "m52"};
constexpr const char* kMethodNames[] = {"analytic", "generated", "hyperdual",
                                        "jet"};
constexpr const char* kKindNames[] = {"hvp", "hessian"};

struct Problem {
    gd::RadialMeanExpansion expansion;
    Eigen::VectorXd q;
    Eigen::VectorXd u;
};

Problem makeProblem(RadialProfile profile, Eigen::Index n, Eigen::Index m,
                    std::uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    Problem p;
    p.expansion.profile = profile;
    p.expansion.magnitude = 1.7;
    p.expansion.centers =
        Eigen::MatrixXd::NullaryExpr(n, m, [&] { return unit(rng); });
    p.expansion.energy_weights =
        Eigen::VectorXd::NullaryExpr(n, [&] { return unit(rng); });
    p.expansion.gradient_weights =
        Eigen::MatrixXd::NullaryExpr(n, m, [&] { return 0.6 * unit(rng); });
    p.q = Eigen::VectorXd::NullaryExpr(m, [&] { return 0.3 * unit(rng); });
    p.u = Eigen::VectorXd::NullaryExpr(m, [&] { return unit(rng); });
    return p;
}

bool evaluate(const Problem& p, MeanDerivativeMethod method, Kind kind,
              Eigen::MatrixXd& out)
{
    if (kind == Kind::HessianVector) {
        Eigen::VectorXd action;
        const bool ok =
            gd::radialMeanHessianVector(p.expansion, method, p.q, p.u, action);
        out = action;
        return ok;
    }
    return gd::radialMeanHessian(p.expansion, method, p.q, out);
}

int printCounts()
{
    std::cout << "profile\tmethod\tkind\tn\tm\tadd\tmul\tdiv\texp\tsqrt\tpow"
                 "\ttotal\n";
    for (int pi = 0; pi < 3; ++pi)
        for (int mi = 0; mi < 2; ++mi)
            for (int ki = 0; ki < 2; ++ki)
                for (const Eigen::Index n: {8, 32, 128, 512})
                    for (const Eigen::Index m: {3, 9, 27, 81}) {
                        const Problem p = makeProblem(kProfiles[pi], n, m, 1);
                        const gd::detail::RealVector<gd::CountedReal> q =
                            p.q.cast<gd::CountedReal>();
                        const gd::detail::RealVector<gd::CountedReal> u =
                            p.u.cast<gd::CountedReal>();
                        gd::operationCounts() = {};
                        bool ok;
                        if (ki == 0) {
                            gd::detail::RealVector<gd::CountedReal> action;
                            ok = gd::radialMeanHessianVector(
                                p.expansion, kMethods[mi], q, u, action);
                        } else {
                            gd::detail::RealMatrix<gd::CountedReal> hessian;
                            ok = gd::radialMeanHessian(
                                p.expansion, kMethods[mi], q, hessian);
                        }
                        if (!ok) {
                            std::cerr << "evaluation refused\n";
                            return 1;
                        }
                        const gd::OperationCounts c = gd::operationCounts();
                        std::cout << kProfileNames[pi] << '\t'
                                  << kMethodNames[mi] << '\t' << kKindNames[ki]
                                  << '\t' << n << '\t' << m << '\t' << c.add
                                  << '\t' << c.mul << '\t' << c.div << '\t'
                                  << c.exp << '\t' << c.sqrt << '\t' << c.pow
                                  << '\t' << c.total() << '\n';
                    }
    return 0;
}

int runEvaluate(int argc, char** argv)
{
    if (argc != 9) {
        std::cerr << "--evaluate PROFILE METHOD KIND N M REPS SEED\n";
        return 2;
    }
    int pi = -1, mi = -1, ki = -1;
    for (int i = 0; i < 3; ++i)
        if (std::strcmp(kProfileNames[i], argv[2]) == 0) pi = i;
    for (int i = 0; i < 4; ++i)
        if (std::strcmp(kMethodNames[i], argv[3]) == 0) mi = i;
    for (int i = 0; i < 2; ++i)
        if (std::strcmp(kKindNames[i], argv[4]) == 0) ki = i;
    if (pi < 0 || mi < 0 || ki < 0) {
        std::cerr << "unknown profile, method or kind\n";
        return 2;
    }
    const Problem p =
        makeProblem(kProfiles[pi], std::atol(argv[5]), std::atol(argv[6]),
                    std::strtoull(argv[8], nullptr, 10));
    const long reps = std::atol(argv[7]);
    double checksum = 0.0;
    Eigen::MatrixXd out;
    for (long r = 0; r < reps; ++r) {
        if (!evaluate(p, kMethods[mi], static_cast<Kind>(ki), out)) {
            std::cerr << "evaluation refused\n";
            return 1;
        }
        checksum += out(0, 0);
    }
    std::cout << checksum << '\n';
    return 0;
}

void registerTimings()
{
    const char* env = std::getenv("GPRIDGE_BENCH_SEED");
    const std::uint64_t seed = env ? std::strtoull(env, nullptr, 10) : 1;
    for (int pi = 0; pi < 3; ++pi)
        for (int mi = 0; mi < 4; ++mi)
            for (int ki = 0; ki < 2; ++ki) {
                const std::string name = std::string(kProfileNames[pi]) + '/' +
                                         kMethodNames[mi] + '/' +
                                         kKindNames[ki];
                auto* b = benchmark::RegisterBenchmark(
                    name.c_str(), [=](benchmark::State& state) {
                        const Problem p =
                            makeProblem(kProfiles[pi], state.range(0),
                                        state.range(1), seed);
                        Eigen::MatrixXd out;
                        for (auto _: state) {
                            if (!evaluate(p, kMethods[mi],
                                          static_cast<Kind>(ki), out)) {
                                state.SkipWithError("evaluation refused");
                                break;
                            }
                            benchmark::DoNotOptimize(out.data());
                        }
                    });
                for (const int n: {8, 32, 128, 512})
                    for (const int m: {3, 9, 27, 81})
                        b->Args({n, m});
            }
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc >= 2 && std::strcmp(argv[1], "--counts") == 0)
        return printCounts();
    if (argc >= 2 && std::strcmp(argv[1], "--evaluate") == 0)
        return runEvaluate(argc, argv);
    registerTimings();
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
