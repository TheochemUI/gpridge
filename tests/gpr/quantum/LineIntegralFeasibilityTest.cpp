// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool yes) {
            ++checks;
            if (!yes)
                throw std::runtime_error("Native feasibility check " +
                                         std::to_string(checks));
        };
        auto reject = [&](const auto& call) {
            bool refused = false;
            try {
                call();
            } catch (const std::exception&) {
                refused = true;
            }
            check(refused);
        };
        auto point = [](double x, double y) {
            V q(2);
            q << x, y;
            return q;
        };
        auto energy = [](const V& q) {
            return PotentialEvaluation{.5 * q.squaredNorm(), q};
        };
        const std::vector<V> source{point(1, 0), point(1.3, 0), point(0, 1.3),
                                    point(0, 1)};
        const std::vector<V> failed{source.front(), point(.9, .1),
                                    point(.1, .9), source.back()};
        auto evaluate = [&](const std::vector<V>& q) {
            std::vector<PotentialEvaluation> out;
            for (const auto& x: q)
                out.push_back(energy(x));
            return out;
        };
        const auto known = evaluate(source);
        LineIntegralNEBOptions options;
        options.energy = .5;
        options.energyTolerance = 1e-9;
        options.maximumStep = .2;
        std::size_t calls = 0, points = 0;
        std::vector<std::vector<V>> returned;
        auto native = [&](const std::vector<V>& q) {
            ++calls;
            points += q.size();
            returned.push_back(q);
            return evaluate(q);
        };
        auto q = failed;
        auto values = evaluate(q);
        const auto fixed =
            restoreLineIntegralInterior(q, values, known, options, native);
        check(fixed.feasible);
        check(calls == 1 && points == 2);
        check(fixed.batchEvaluations == calls &&
              fixed.pointEvaluations == points);
        check(q.front() == source.front() && q.back() == source.back());
        for (std::size_t j = 0; j < q.size(); ++j) {
            check(values[j].energy == energy(q[j]).energy);
            check(values[j].gradient == q[j]);
            check((q[j] - failed[j]).norm() <= options.maximumStep);
            if (j && j + 1 < q.size()) check(values[j].energy > options.energy);
        }
        const auto before = q;
        const auto skipped =
            restoreLineIntegralInterior(q, values, known, options, native);
        check(skipped.feasible && skipped.batchEvaluations == 0 &&
              skipped.pointEvaluations == 0 && calls == 1);
        check(q == before);
        q = failed;
        values = evaluate(q);
        values[1].gradient.setZero();
        const auto stationary =
            restoreLineIntegralInterior(q, values, known, options, native);
        check(!stationary.feasible && stationary.batchEvaluations == 0);
        q = failed;
        values = evaluate(q);
        options.maximumStep = .01;
        calls = points = 0;
        returned.clear();
        const auto bounded =
            restoreLineIntegralInterior(q, values, known, options, native, 4);
        check(!bounded.feasible && bounded.batchEvaluations == 4 &&
              bounded.pointEvaluations == 8);
        std::vector<V> previous{failed[1], failed[2]};
        for (const auto& batch: returned)
            for (std::size_t j = 0; j < batch.size(); ++j) {
                check((batch[j] - previous[j]).norm() <=
                      options.maximumStep + 1e-14);
                previous[j] = batch[j];
            }
        for (std::size_t j = 0; j < q.size(); ++j)
            check(values[j].energy == energy(q[j]).energy &&
                  values[j].gradient == q[j]);
        q = failed;
        values = evaluate(q);
        calls = points = 0;
        const auto resolved =
            restoreLineIntegralInterior(q, values, known, options, native, 32);
        check(resolved.feasible && resolved.batchEvaluations > 4 &&
              resolved.batchEvaluations <= 32);
        q = failed;
        values = evaluate(q);
        reject([&] {
            restoreLineIntegralInterior(
                q, values, known, options,
                [](const auto&) -> std::vector<PotentialEvaluation> {
                    throw std::runtime_error("No closed force return");
                });
        });
        check(q == failed);
        reject([&] {
            restoreLineIntegralInterior(
                q, values, known, options,
                [](const auto&) { return std::vector<PotentialEvaluation>{}; });
        });
        check(q == failed);
        auto invalid = known;
        invalid[1].energy = options.energy;
        reject([&] {
            restoreLineIntegralInterior(q, values, invalid, options, native);
        });
        struct BiasedModel {
            std::vector<V> points;
            std::vector<PotentialEvaluation> values;
            void refit(const std::vector<V>& q,
                       const std::vector<PotentialEvaluation>& v)
            {
                points = q;
                values = v;
            }
            std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
            {
                std::vector<PotentialEvaluation> out;
                for (const auto& p: q) {
                    const double x = p[0], u = x * x - 1;
                    out.push_back({.5 + .001 * u + .2 * u * u,
                                   V::Constant(1, .002 * x + .8 * x * u)});
                }
                return out;
            }
        } biased;
        std::size_t nativePoints = 0;
        auto actual = [&](const std::vector<V>& q) {
            std::vector<PotentialEvaluation> out;
            for (const auto& p: q) {
                out.push_back({.5 * p.squaredNorm(), p});
                ++nativePoints;
            }
            return out;
        };
        GPLineIntegralNEBOptions controls;
        controls.path.energy = .5;
        controls.path.maximumStep = .4;
        controls.path.timeStep = 1;
        controls.path.maximumTimeStep = 1;
        controls.maximumProposalDisplacement = .4;
        controls.maximumOuterIterations = 2;
        controls.innerIterations = 1;
        controls.proposalAcceptance =
            LineIntegralProposalAcceptance::AdmissibleBand;
        const std::vector<V> initial{V::Constant(1, 1), V::Constant(1, 1.3),
                                     V::Constant(1, -1)};
        const auto loop =
            optimizeGPLineIntegralNEB(initial, actual, biased, controls);
        check(!loop.native.converged);
        check(loop.interiorCorrectionBatches > 0 &&
              loop.interiorCorrectionPoints > 0);
        check(loop.native.evaluations == nativePoints);
        check(loop.native.path.front() == initial.front() &&
              loop.native.path.back() == initial.back());
        for (std::size_t j = 0; j < loop.native.path.size(); ++j) {
            check(loop.native.native[j].energy ==
                  .5 * loop.native.path[j].squaredNorm());
            check(loop.native.native[j].gradient == loop.native.path[j]);
        }
        check(loop.native.native[1].energy > controls.path.energy);
        bool badRetained = false, correctionRetained = false;
        for (std::size_t j = 0; j < biased.points.size(); ++j) {
            const double x = biased.points[j][0];
            check(biased.values[j].energy ==
                      .5 * biased.points[j].squaredNorm() &&
                  biased.values[j].gradient == biased.points[j]);
            badRetained = badRetained || std::abs(x - .9) < 1e-12;
            correctionRetained = correctionRetained || (x > 1 && x < 1.3);
        }
        check(badRetained && correctionRetained);
        std::cout << checks
                  << " native interior restoration, owned gradients, endpoint "
                     "identity, bounded probes and failed-return checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
