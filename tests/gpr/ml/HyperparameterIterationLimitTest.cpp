// SPDX-License-Identifier: MIT
#include "gpr/ml/GaussianProcessRegression.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
class CaptureLog {
public:
    CaptureLog() : previous_(std::clog.rdbuf(output_.rdbuf())) {}
    ~CaptureLog() { std::clog.rdbuf(previous_); }
    std::string text() const { return output_.str(); }

private:
    std::ostringstream output_;
    std::streambuf* previous_;
};

struct FitTrace {
    std::string log;
    std::size_t iterations{};
    std::size_t highestIteration{};
    std::size_t objectiveEvaluations{};
};

FitTrace fit(const std::string& algorithm, int limit)
{
    gpr::AtomsConfiguration configuration;
    configuration.atoms_mov.type.resize(1, 2);
    configuration.atoms_mov.type.setZero();
    configuration.atoms_froz_active.type.resize(1, 0);
    configuration.atoms_froz_active.positions.resize(1, 0);
    configuration.pairtype.resize(1, 1);
    configuration.pairtype.setZero();
    configuration.n_pt = 1;
    configuration.cell[0] = configuration.cell[4] = configuration.cell[8] = 100.;

    gpr::Observation observations;
    observations.R = gpr::Coord::Zero(6, 6);
    observations.G = gpr::Coord::Zero(6, 6);
    observations.E.resize(6, 1);
    for (Eigen::Index row = 0; row < 6; ++row) {
        const double distance = 0.75 + 0.22 * row;
        const double displacement = distance - 1.15;
        const double derivative = 4. * std::pow(displacement, 3) +
                                  0.4 * displacement;
        observations.R(row, 3) = distance;
        observations.E(row, 0) = std::pow(displacement, 4) +
                                 0.2 * displacement * displacement;
        observations.G(row, 0) = -derivative;
        observations.G(row, 3) = derivative;
    }

    gpr::InputParameters parameters;
    parameters.optimization_alg.value = algorithm;
    parameters.max_iter.value = limit;
    parameters.report_level.value = 1;
    parameters.tolerance_func.value = 1e-7;
    parameters.tolerance_sol.value = 1e-7;
    parameters.fps_history.value = 6;
    parameters.sigma2.value = 1e-5;
    parameters.jitter_sigma2.value = 1e-10;
    parameters.magnSigma2.value = 1.;

    CaptureLog capture;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, configuration);
    model.setHssvdBackend(false);
    model.setHyperparameters(observations, configuration);
    model.optimize(observations);
    if (!model.isDecomposedSuccessfully())
        throw std::runtime_error("Iteration-limited fit has no conditioned posterior\n" +
                                 capture.text());
    FitTrace result;
    result.log = capture.text();
    result.objectiveEvaluations = model.lastFitEvaluationsForTesting();
    const std::string marker = algorithm == "MAP_LBFGS_opt"
                                   ? "MAP-LBFGS iteration: "
                                   : "SCG iteration: ";
    std::size_t offset = 0;
    while ((offset = result.log.find(marker, offset)) != std::string::npos) {
        offset += marker.size();
        std::istringstream line(result.log.substr(offset));
        std::size_t index = 0;
        if (!(line >> index)) throw std::runtime_error("Invalid optimizer iteration trace");
        result.highestIteration = std::max(result.highestIteration, index);
        ++result.iterations;
    }
    return result;
}

void require(bool condition, const std::string& message, const FitTrace& trace)
{
    if (!condition) throw std::runtime_error(message + "\n" + trace.log);
}
}

int main()
{
    try {
        for (const std::string algorithm : {"MAP_LBFGS_opt", "SCG_opt"}) {
            const auto one = fit(algorithm, 1);
            const auto two = fit(algorithm, 2);
            const auto unlimited = fit(algorithm, 0);
            require(one.iterations == 1 && one.highestIteration == 0,
                    algorithm + " must honor a one-iteration model fit", one);
            require(two.iterations == 2 && two.highestIteration == 1,
                    algorithm + " must honor a two-iteration model fit", two);
            require(unlimited.iterations > 2 && unlimited.highestIteration > 1,
                    algorithm + " explicit zero must allow the fit to continue", unlimited);
            std::cout << algorithm << " iterations=" << one.iterations << ','
                      << two.iterations << ',' << unlimited.iterations
                      << " objective_evaluations=" << one.objectiveEvaluations << ','
                      << two.objectiveEvaluations << ',' << unlimited.objectiveEvaluations
                      << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
