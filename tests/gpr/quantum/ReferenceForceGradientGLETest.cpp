#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <nlohmann/json.hpp>

#include "gpr/quantum/GaussianTwistedTrace.h"
#include "gpr/quantum/ReferenceForceGradient.h"
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
using nlohmann::json;
namespace g = gpr::quantum::gaussian;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Reference force-gradient GLE check " +
                                         std::to_string(checks));
        };
        M reference(3, 3);
        reference << 1.1, .2, -.15, .2, 2.5, .1, -.15, .1, 5.;
        M physical = reference;
        physical(0, 0) += .7;
        const double period = 3.5;
        Eigen::SelfAdjointEigenSolver<M> eigen(physical);
        check(eigen.info() == Eigen::Success &&
              eigen.eigenvalues().minCoeff() > 0);
        double exact = 0;
        for (double value: eigen.eigenvalues())
            exact -= std::log(2 * std::sinh(period * std::sqrt(value) / 2));
        json rows = json::array();
        double previous = 0;
        for (std::size_t n: {8, 16, 32, 64}) {
            const double step = period / n;
            const auto base = gpr::quantum::referenceForceGradientQuadratic(
                physical, reference, step, false);
            const auto corrected =
                gpr::quantum::referenceForceGradientQuadratic(physical,
                                                              reference, step);
            const M change = corrected.A - base.A;
            check((corrected.L - base.L).norm() == 0 &&
                  corrected.logDetL == base.logDetL);
            check(change.bottomRows(2).norm() == 0 &&
                  change.rightCols(2).norm() == 0);
            double schurTrace = .5 * n * corrected.logDetL;
            for (std::size_t j = 0; j < n; ++j) {
                const double cosine = std::cos(2 * std::acos(-1.) * j / n);
                const M precision = 2 * corrected.A - 2 * cosine * corrected.L;
                const M original = 2 * base.A - 2 * cosine * base.L;
                const M bath = precision.bottomRightCorner(2, 2);
                Eigen::LDLT<M> factor(bath);
                check(factor.info() == Eigen::Success &&
                      factor.vectorD().minCoeff() > 0);
                const V coupling = precision.block(1, 0, 2, 1),
                        response = factor.solve(coupling);
                const double schur = precision(0, 0) - coupling.dot(response);
                const double uncorrected =
                    original(0, 0) - coupling.dot(response);
                check(schur > 0 && uncorrected > 0);
                check((precision.bottomRightCorner(2, 2) -
                       original.bottomRightCorner(2, 2))
                          .norm() == 0);
                check(std::abs((schur - uncorrected) - 2 * change(0, 0)) <
                      1e-12);
                schurTrace -= .5 * (factor.vectorD().array().log().sum() +
                                    std::log(schur));
            }
            const double full =
                g::traceDeterminant(std::vector<g::Segment>(n, corrected),
                                    M::Identity(3, 3))
                    .logPositiveTrace();
            const double uncorrected =
                g::traceDeterminant(std::vector<g::Segment>(n, base),
                                    M::Identity(3, 3))
                    .logPositiveTrace();
            const double error = std::abs(full - exact);
            check(std::abs(full - schurTrace) < 1e-9);
            check(error < std::abs(uncorrected - exact));
            if (previous > 0) check(error < previous);
            rows.push_back(
                {{"nodes", n},
                 {"full_corrected_log_trace", full},
                 {"reduced_GLE_log_trace", schurTrace},
                 {"base_error", std::abs(uncorrected - exact)},
                 {"corrected_error", error},
                 {"corrected_error_ratio",
                  previous > 0 ? json(previous / error) : json(nullptr)}});
            previous = error;
        }
        std::cout << json{{"checks", checks},
                          {"controls", rows},
                          {"residual_depends_only_on_reaction_coordinate",
                           true},
                          {"bath_operator_and_normalization_unchanged", true},
                          {"physical_rate_validated", false}}
                         .dump(2)
                  << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
