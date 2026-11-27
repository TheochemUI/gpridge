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
    std::size_t iterations = 0;
    std::size_t highestIteration = 0;
    std::size_t objectiveEvaluations = 0;
};
void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}
gpr::AtomsConfiguration configuration()
{
    gpr::AtomsConfiguration result;
    result.atoms_mov.type.resize(1, 2);
    result.atoms_mov.type.setZero();
    result.atoms_froz_active.type.resize(1, 0);
    result.atoms_froz_active.positions.resize(1, 0);
    result.pairtype.resize(1, 1);
    result.pairtype.setZero();
    result.n_pt = 1;
    for (int i = 0; i < 9; ++i)
        result.cell[i] = i % 4 == 0 ? 100. : 0.;
    return result;
}
gpr::Observation observations()
{
    gpr::Observation result;
    result.R = gpr::Coord::Zero(6, 6);
    result.G = gpr::Coord::Zero(6, 6);
    result.E.resize(6, 1);
    for (Eigen::Index row = 0; row < 6; ++row) {
        const double distance = .75 + .22 * row;
        const double displacement = distance - 1.15;
        const double derivative =
            4 * std::pow(displacement, 3) + .4 * displacement;
        result.R(row, 3) = distance;
        result.E(row, 0) =
            std::pow(displacement, 4) + .2 * displacement * displacement;
        result.G(row, 0) = -derivative;
        result.G(row, 3) = derivative;
    }
    return result;
}
FitTrace parseTrace(const std::string& log, const std::string& backend)
{
    FitTrace result;
    result.log = log;
    result.backend = backend;
    const std::string marker =
        backend == "rgmin" ? "[map-rgmin] step=" : "SCG iteration: ";
    std::size_t offset = 0;
    while ((offset = log.find(marker, offset)) != std::string::npos) {
        offset += marker.size();
        std::istringstream line(log.substr(offset));
        std::size_t index = 0;
        require(bool(line >> index), "Invalid active optimizer trace\n" + log);
        if (backend == "rgmin") {
            require(index > 0, "Invalid active rgmin step count\n" + log);
            --index;
        }
        result.highestIteration = std::max(result.highestIteration, index);
        ++result.iterations;
    }
    return result;
}
FitTrace fit(int limit)
{
    const auto atoms = configuration();
    const auto full = observations();
    gpr::Observation background;
    background.R = full.R.topRows(3);
    background.G = full.G.topRows(3);
    background.E = full.E.topRows(3);
    gpr::InputParameters parameters;
    parameters.optimization_alg.value = "SCG_opt";
    parameters.max_iter.value = limit;
    parameters.report_level.value = 2;
    parameters.tolerance_func.value = 1e-7;
    parameters.tolerance_sol.value = 1e-7;
    parameters.fps_history.value = 6;
    parameters.sigma2.value = 1e-5;
    parameters.jitter_sigma2.value = 1e-10;
    parameters.magnSigma2.value = 1.;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, atoms);
    model.setHssvdBackend(false);
    model.setEnvironmentResiduals(false);
    model.setAdditivePairResiduals(false);
    model.setHyperparameters(background, atoms);
    model.optimize(background);
    require(model.isDecomposedSuccessfully(),
            "Background GP factorization failed");
    CaptureLog capture;
    const bool fitted =
        model.fitActivePosterior(full, std::vector<bool>(1, true), false);
    require(fitted && model.hasActivePosterior(),
            "Active correction was not conditioned\n" + capture.text());
    require(model.activePosteriorObservationCount() == 3,
            "Appended active observations were not retained");
    FitTrace result =
        parseTrace(capture.text(), model.getHyperparameterOptimizerBackend());
    const auto& evidence = model.activeKernelEvidence();
    require(evidence.size() == 1,
            "The pair-only fixture executed an unexpected component fit");
    result.objectiveEvaluations = evidence.front().objective_evaluations;
    require(result.objectiveEvaluations > 0,
            "Active fitting performed no objective evaluation");
    return result;
}
void checkBudgets(const FitTrace& one, const FitTrace& two,
                  const FitTrace& unlimited)
{
    require(one.iterations == 1 && one.highestIteration == 0,
            "Active fit ignored its one-iteration budget\n" + one.log);
    require(two.iterations == 2 && two.highestIteration == 1,
            "Active fit ignored its two-iteration budget\n" + two.log);
    require(unlimited.iterations > 2 && unlimited.highestIteration > 1,
            "Explicit zero did not permit an unlimited active fit\n" +
                unlimited.log);
    require(one.backend == two.backend && two.backend == unlimited.backend,
            "Active fit backend changed across budgets");
}
void printTrace(const FitTrace& one, const FitTrace& two,
                const FitTrace& unlimited)
{
    std::printf(
        "active backend=%s limits=1,2,0 iterations=%zu,%zu,%zu "
        "objective_evaluations=%zu,%zu,%zu\n",
        one.backend.c_str(), one.iterations, two.iterations,
        unlimited.iterations, one.objectiveEvaluations,
        two.objectiveEvaluations, unlimited.objectiveEvaluations);
}
}  // namespace
int main()
{
    try {
        const auto one = fit(1);
        const auto two = fit(2);
        const auto unlimited = fit(0);
        checkBudgets(one, two, unlimited);
        printTrace(one, two, unlimited);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
