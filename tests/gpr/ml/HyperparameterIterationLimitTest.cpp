// SPDX-License-Identifier: MIT
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "gpr/ml/GaussianProcessRegression.h"

namespace {
class CaptureLog {
public:
    CaptureLog()
    {
        errors_ = std::tmpfile();
        if (!errors_)
            throw std::runtime_error("Cannot capture optimizer stderr");
        previousError_ = dup(STDERR_FILENO);
        if (previousError_ < 0) {
            std::fclose(errors_);
            throw std::runtime_error("Cannot preserve optimizer stderr");
        }
        std::clog.flush();
        std::fflush(stderr);
        if (dup2(fileno(errors_), STDERR_FILENO) < 0) {
            close(previousError_);
            std::fclose(errors_);
            throw std::runtime_error("Cannot redirect optimizer stderr");
        }
        previous_ = std::clog.rdbuf(output_.rdbuf());
    }
    ~CaptureLog()
    {
        std::clog.flush();
        std::fflush(stderr);
        std::clog.rdbuf(previous_);
        dup2(previousError_, STDERR_FILENO);
        close(previousError_);
        std::fclose(errors_);
    }
    std::string text()
    {
        std::fflush(stderr);
        const long end = std::ftell(errors_);
        std::rewind(errors_);
        std::string result = output_.str();
        char buffer[4096];
        while (const auto count =
                   std::fread(buffer, 1, sizeof(buffer), errors_))
            result.append(buffer, count);
        if (std::ferror(errors_) || std::fseek(errors_, end, SEEK_SET))
            throw std::runtime_error("Cannot read optimizer stderr");
        return result;
    }

private:
    std::ostringstream output_;
    std::streambuf* previous_{};
    std::FILE* errors_{};
    int previousError_ = -1;
};

struct FitTrace {
    std::string log;
    std::string backend;
    bool iterationBudgetExhausted{};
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
    configuration.cell[0] = configuration.cell[4] = configuration.cell[8] =
        100.;

    gpr::Observation observations;
    observations.R = gpr::Coord::Zero(6, 6);
    observations.G = gpr::Coord::Zero(6, 6);
    observations.E.resize(6, 1);
    for (Eigen::Index row = 0; row < 6; ++row) {
        const double distance = 0.75 + 0.22 * row;
        const double displacement = distance - 1.15;
        const double derivative =
            4. * std::pow(displacement, 3) + 0.4 * displacement;
        observations.R(row, 3) = distance;
        observations.E(row, 0) =
            std::pow(displacement, 4) + 0.2 * displacement * displacement;
        observations.G(row, 0) = -derivative;
        observations.G(row, 3) = derivative;
    }

    gpr::InputParameters parameters;
    parameters.optimization_alg.value = algorithm;
    parameters.max_iter.value = limit;
    parameters.report_level.value = 2;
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
        throw std::runtime_error(
            "Iteration-limited fit has no conditioned posterior\n" +
            capture.text());
    FitTrace result;
    result.log = capture.text();
    result.backend = model.getHyperparameterOptimizerBackend();
    result.iterationBudgetExhausted =
        model.lastScgHitIterationBudgetForTesting();
    result.objectiveEvaluations = model.lastFitEvaluationsForTesting();
    const bool rgminMap =
        result.backend == "rgmin" && algorithm == "MAP_LBFGS_opt";
    const std::string marker = rgminMap ? "[map-rgmin] step="
                               : algorithm == "MAP_LBFGS_opt"
                                   ? "MAP-LBFGS iteration: "
                                   : "SCG iteration: ";
    std::size_t offset = 0;
    while ((offset = result.log.find(marker, offset)) != std::string::npos) {
        offset += marker.size();
        std::istringstream line(result.log.substr(offset));
        std::size_t index = 0;
        if (!(line >> index))
            throw std::runtime_error("Invalid optimizer iteration trace");
        if (rgminMap) {
            if (!index)
                throw std::runtime_error("Invalid zero rgmin step count");
            --index;
        }
        result.highestIteration = std::max(result.highestIteration, index);
        ++result.iterations;
    }
    return result;
}

void require(bool condition, const std::string& message, const FitTrace& trace)
{
    if (!condition) throw std::runtime_error(message + "\n" + trace.log);
}
}  // namespace

int main()
{
    try {
        for (const std::string algorithm: {"MAP_LBFGS_opt", "SCG_opt"}) {
            const auto one = fit(algorithm, 1);
            const auto two = fit(algorithm, 2);
            const auto unlimited = fit(algorithm, 0);
            if (algorithm == "SCG_opt" && one.backend == "rgmin") {
                require(one.iterationBudgetExhausted,
                        algorithm + " must stop at its one-iteration budget",
                        one);
                require(two.iterationBudgetExhausted,
                        algorithm + " must stop at its two-iteration budget",
                        two);
                require(!unlimited.iterationBudgetExhausted,
                        algorithm +
                            " explicit zero must impose no iteration budget",
                        unlimited);
            } else {
                require(one.iterations == 1 && one.highestIteration == 0,
                        algorithm + " must honor a one-iteration model fit",
                        one);
                require(two.iterations == 2 && two.highestIteration == 1,
                        algorithm + " must honor a two-iteration model fit",
                        two);
                require(
                    unlimited.iterations > 2 && unlimited.highestIteration > 1,
                    algorithm + " explicit zero must allow the fit to continue",
                    unlimited);
            }
            std::cout << algorithm << " backend=" << one.backend
                      << " budget_exhausted=" << one.iterationBudgetExhausted
                      << ',' << two.iterationBudgetExhausted << ','
                      << unlimited.iterationBudgetExhausted
                      << " iterations=" << one.iterations << ','
                      << two.iterations << ',' << unlimited.iterations
                      << " objective_evaluations=" << one.objectiveEvaluations
                      << ',' << two.objectiveEvaluations << ','
                      << unlimited.objectiveEvaluations << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
