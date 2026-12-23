// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// Which uncertainty should decide that the learning potential may answer, and
// should a geometry the model knows nothing about be left out of its rows?
//
// pot::ActiveGP answers from the model when the posterior is resolved and asks
// the oracle when it is not. The candidates for the first question are the
// standard deviation of the energy, the largest standard deviation of a force
// component, and both. A driver consumes forces, so the number that decides is
// the force error of the answers the model gave, at the oracle calls the rule
// spent. The candidates for the second are an upper bound of twenty times the
// noise on either uncertainty, the same bound on the energy alone, and none.
// What decides there is the force error of the model over all geometries after
// the same number of oracle calls.
//
// Relaxations of the true surface are recorded first. Every rule then replays
// the same geometries in the same order, with an incorporation boundary after
// each oracle call, and every answer is compared with the oracle. The starts of
// the "far" paths are displaced twice as much, so that their first geometries
// carry the steep forces an upper bound is meant to keep out.
//
//   bench_active_gp_gate [cuh2|cuh2-far|al7|al7-far] [gate|bound] [lo]
//
// Run it from the source root: the copper slab is read from tests/reference.
// The gates are compared at five thresholds, or at the given one alone, so that
// several processes can share the longer paths.

#include <rgmin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/ml/RgminAbi.h"
#include "gpr/neb/Session.h"
#include "gpr/potentials/ActiveGP.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "managers/io/FileManager.h"
#include "rgpot/fortran/FortranPots.hpp"
#include "tests/gpr/support/CuH2TwoPoint.h"

namespace {

struct Surface {
    std::string name;
    std::vector<int> atomic_nrs;
    gpr::AtomsConfiguration config;
    std::array<double, 9> box{};
    /// Energy and forces of the moving atoms.
    std::function<void(const Eigen::VectorXd&, double&, Eigen::VectorXd&)>
        truth;
    std::vector<Eigen::VectorXd> starts;

    [[nodiscard]] long atoms() const
    {
        return static_cast<long>(atomic_nrs.size());
    }
};

/// Displacements in [-amplitude, amplitude] from the raw generator words, so
/// the starts are the same with every standard library.
Eigen::VectorXd displaced(const Eigen::VectorXd& x, double amplitude,
                          std::mt19937& rng)
{
    Eigen::VectorXd out = x;
    for (Eigen::Index i = 0; i < out.size(); ++i) {
        const double unit = static_cast<double>(rng()) / 4294967295.0;
        out(i) += amplitude * (2.0 * unit - 1.0);
    }
    return out;
}

/// H2 over the frozen Cu(110) slab of the test suite: the two hydrogens move
/// in the field of 216 copper atoms.
Surface hydrogenOnCopper(const std::string& name, int n_starts,
                         double amplitude)
{
    constexpr gpr::Index_t kAtoms = 218;
    constexpr gpr::Index_t kFrozen = 216;
    Surface surface;
    surface.name = name;
    surface.atomic_nrs = {1, 1};
    surface.box = {15.3456, 0.0, 0.0, 0.0, 21.702, 0.0, 0.0, 0.0, 100.0};
    surface.config = gpr::tests::cuH2Config(gpr::tests::twoPointCuH2());

    gpr::Coord slab;
    slab.resize(1, 3 * kAtoms);
    gpr::io::FileManager files;
    if (!files.readFromPlainFile(
            "tests/reference/gpr/potentials/InputRCuH2.dat", slab))
        throw std::runtime_error(
            "cannot read the copper slab; run from the source root");
    auto potential = std::make_shared<rgpot::fortranpots::CuH2Pot>();
    auto wrapped = std::make_shared<pot::PotentialWrapper>(
        pot::PotentialWrapper::from_rgpot(potential));
    std::vector<int> nrs(kAtoms, 29);
    nrs[kFrozen] = nrs[kFrozen + 1] = 1;
    const std::array<double, 9> box = surface.box;
    surface.truth = [wrapped, slab, nrs, box](const Eigen::VectorXd& x,
                                              double& energy,
                                              Eigen::VectorXd& force) {
        Eigen::RowVectorXd all = slab.row(0);
        all.tail(6) = x.transpose();
        Eigen::RowVectorXd out(all.size());
        wrapped->force(static_cast<long>(nrs.size()), all.data(), nrs.data(),
                       out.data(), &energy, nullptr, box.data());
        force = out.tail(6).transpose();
    };

    std::mt19937 rng(20261223);
    const Eigen::VectorXd saddle = slab.row(0).tail(6).transpose();
    for (int s = 0; s < n_starts; ++s)
        surface.starts.push_back(displaced(saddle, amplitude, rng));
    return surface;
}

/// A free cluster of seven aluminium atoms in the embedded-atom model. Every
/// atom moves, as in a host that passes a whole molecule.
Surface aluminiumCluster(const std::string& name, int n_starts,
                         double amplitude)
{
    constexpr int kAtoms = 7;
    constexpr double kBond = 2.7;
    constexpr double kCentre = 30.0;
    Surface surface;
    surface.name = name;
    surface.atomic_nrs.assign(kAtoms, 13);
    surface.box = {60.0, 0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 60.0};

    // Pentagonal bipyramid with bonds of the given length.
    Eigen::VectorXd ideal(3 * kAtoms);
    const double pi = std::acos(-1.0);
    const double ring = kBond / (2.0 * std::sin(pi / 5.0));
    const double apex = std::sqrt(kBond * kBond - ring * ring);
    for (int i = 0; i < 5; ++i) {
        const double phi = 2.0 * pi * i / 5.0;
        ideal.segment<3>(3 * i) << ring * std::cos(phi), ring * std::sin(phi),
            0.0;
    }
    ideal.segment<3>(15) << 0.0, 0.0, apex;
    ideal.segment<3>(18) << 0.0, 0.0, -apex;
    ideal.array() += kCentre;

    gpr::AtomsConfiguration& cfg = surface.config;
    cfg.positions = ideal.transpose();
    cfg.is_frozen.resize(1, kAtoms);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, kAtoms);
    cfg.atomicNrs.resize(1, kAtoms);
    cfg.atomicNrs.setConstant(13);
    cfg.type.resize(1, kAtoms);
    cfg.type.setZero();
    for (int i = 0; i < kAtoms; ++i)
        cfg.id(0, i) = i;
    cfg.atoms_mov.resize(kAtoms);
    cfg.atoms_mov.type = cfg.type;
    cfg.atoms_mov.positions = cfg.positions;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype.setConstant(EMPTY);
    cfg.n_pt = 0;
    aux::ProblemSetUp{}.setPairtypeForMovingAtoms(cfg.atoms_mov.type, cfg.n_pt,
                                                  cfg.pairtype);

    auto potential = std::make_shared<rgpot::fortranpots::EAMAlPot>();
    auto wrapped = std::make_shared<pot::PotentialWrapper>(
        pot::PotentialWrapper::from_rgpot(potential));
    const std::vector<int> nrs = surface.atomic_nrs;
    const std::array<double, 9> box = surface.box;
    surface.truth = [wrapped, nrs, box](const Eigen::VectorXd& x,
                                        double& energy,
                                        Eigen::VectorXd& force) {
        force.resize(x.size());
        wrapped->force(static_cast<long>(nrs.size()), x.data(), nrs.data(),
                       force.data(), &energy, nullptr, box.data());
    };

    std::mt19937 rng(20261223);
    for (int s = 0; s < n_starts; ++s)
        surface.starts.push_back(displaced(ideal, amplitude, rng));
    return surface;
}

/// Every geometry an L-BFGS relaxation of the true surface evaluates, start by
/// start, until the largest force component is below 0.01 eV/A.
std::vector<Eigen::VectorXd> relaxationPath(const Surface& surface)
{
    struct Recorder {
        const Surface& surface;
        std::vector<Eigen::VectorXd> seen;
        double largest_force = std::numeric_limits<double>::infinity();
    } recorder{surface, {}, std::numeric_limits<double>::infinity()};
    const auto evaluate = [](void* user, const DLManagedTensorVersioned* x,
                             double* value,
                             DLManagedTensorVersioned* gradient) noexcept {
        auto& rec = *static_cast<Recorder*>(user);
        const auto* xp = reinterpret_cast<const double*>(
            static_cast<const std::uint8_t*>(x->dl_tensor.data) +
            x->dl_tensor.byte_offset);
        auto* gp = reinterpret_cast<double*>(
            static_cast<std::uint8_t*>(gradient->dl_tensor.data) +
            gradient->dl_tensor.byte_offset);
        const Eigen::Index dof = 3 * rec.surface.atoms();
        const Eigen::VectorXd at = Eigen::Map<const Eigen::VectorXd>(xp, dof);
        Eigen::VectorXd force;
        rec.surface.truth(at, *value, force);
        Eigen::Map<Eigen::VectorXd>(gp, dof) = -force;
        rec.largest_force = force.cwiseAbs().maxCoeff();
        rec.seen.push_back(at);
        return RGMIN_SUCCESS;
    };

    gpr::rgmin_abi::requireCompatibleLibrary();
    for (const Eigen::VectorXd& start: surface.starts) {
        rgmin_control_t control{};
        control.maxiter = 1;
        control.gtol = 0.0;
        control.istep = 1.0;
        std::unique_ptr<rgmin_solver_t, decltype(&rgmin_solver_free)> solver(
            rgmin_solver_create(RGMIN_LBFGS, &control,
                                static_cast<std::size_t>(start.size())),
            rgmin_solver_free);
        if (!solver) throw std::runtime_error("cannot open the minimizer");
        Eigen::VectorXd x = start;
        for (int step = 0; step < 60; ++step) {
            std::unique_ptr<DLManagedTensorVersioned,
                            decltype(&rgmin_tensor_free)>
                tensor(rgmin_tensor_borrow_cpu_f64(
                           x.data(), static_cast<std::size_t>(x.size())),
                       rgmin_tensor_free);
            rgmin_report_t report{};
            if (rgmin_solver_step_fg(solver.get(), evaluate, &recorder,
                                     tensor.get(), &report) != RGMIN_SUCCESS)
                break;
            if (recorder.largest_force < 0.01) break;
        }
    }
    return recorder.seen;
}

/// Decides between the model and the oracle, and between learning the answer
/// of the oracle and only passing it on. The thresholds are multiples of the
/// noise: the root of likelihood variance plus jitter in the units of the
/// energy.
struct Rule {
    bool energy = true;
    bool force = true;
    double lo = 1.0;
    enum class Bound { None, Energy, Either } bound = Bound::None;
    double hi = 20.0;
    /// Geometries learned before the rule acts. A model without a row has no
    /// posterior, so there is at least one.
    long seeded = 1;
};

struct Errors {
    double largest_force = 0.0;
    double median_force = 0.0;
    double largest_energy = 0.0;
};

Errors summary(std::vector<double> force_errors,
               const std::vector<double>& energy_errors)
{
    Errors out;
    if (force_errors.empty()) return out;
    const auto half = force_errors.begin() +
                      static_cast<std::ptrdiff_t>(force_errors.size() / 2);
    std::nth_element(force_errors.begin(), half, force_errors.end());
    out.median_force = *half;
    out.largest_force =
        *std::max_element(force_errors.begin(), force_errors.end());
    out.largest_energy =
        *std::max_element(energy_errors.begin(), energy_errors.end());
    return out;
}

struct Outcome {
    long oracle_calls = 0;
    /// Calls the energy alone asked for. The force components of these
    /// geometries need no solve when the energy is compared first.
    long energy_calls = 0;
    long rows = 0;
    std::size_t answers = 0;
    Errors answered;
    /// Mean time of an answer of the model, and of its part that needs no
    /// deviation of a force component.
    double answer_ms = 0.0;
    double energy_ms = 0.0;
    /// The model over every geometry of the path after a number of calls.
    struct Sample {
        long calls = 0;
        long rows = 0;
        Errors errors;
    };
    std::vector<Sample> curve;
};

std::shared_ptr<gpr::neb::ActiveLearningSession> openSession(
    const Surface& surface)
{
    auto session = std::make_shared<gpr::neb::ActiveLearningSession>();
    session->gp_setup = [&surface](gpr::InputParameters& params,
                                   gpr::AtomsConfiguration& atoms) {
        atoms = surface.config;
        gpr::applyGprdDimerDefaults(params);
        params.report_level.value = 0;
    };
    session->initialise();
    session->gp.setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    session->setRefitTrainingRevisions(
        pot::ActiveGPConfig{}.refit_training_revisions);
    return session;
}

/// Largest force component error and energy error of the model at \p x.
std::pair<double, double> miss(gpr::neb::ActiveLearningSession& session,
                               const Surface& surface, const Eigen::VectorXd& x)
{
    gpr::Observation query;
    query.R = x.transpose();
    session.predictAtImage(-1, query);
    double energy = 0.0;
    Eigen::VectorXd force;
    surface.truth(x, energy, force);
    return {(query.G.row(0).transpose() + force).cwiseAbs().maxCoeff(),
            std::abs(query.E(0, 0) - energy)};
}

Errors overPath(gpr::neb::ActiveLearningSession& session,
                const Surface& surface,
                const std::vector<Eigen::VectorXd>& path)
{
    std::vector<double> force_errors;
    std::vector<double> energy_errors;
    session.gp.activateMaterializedPosterior();
    for (const Eigen::VectorXd& x: path) {
        const auto [df, de] = miss(session, surface, x);
        force_errors.push_back(df);
        energy_errors.push_back(de);
    }
    return summary(std::move(force_errors), energy_errors);
}

Outcome replay(const Surface& surface, const std::vector<Eigen::VectorXd>& path,
               const Rule& rule, const std::vector<long>& budgets)
{
    const auto session = openSession(surface);
    Outcome outcome;
    std::vector<double> force_errors;
    std::vector<double> energy_errors;
    for (std::size_t i = 0; i < path.size(); ++i) {
        const bool seeding = static_cast<long>(i) < rule.seeded;
        double energy_sd = std::numeric_limits<double>::infinity();
        double force_sd = energy_sd;
        if (!seeding) {
            session->gp.activateMaterializedPosterior();
            gpr::Observation probe;
            probe.R = path[i].transpose();
            session->observationVarianceAtImage(-1, probe);
            energy_sd = std::sqrt(std::max(probe.E(0, 0), 0.0));
            force_sd = std::sqrt(std::max(probe.G.maxCoeff(), 0.0));
        }
        const double noise =
            std::sqrt(session->gp.getPhysicalTotalDiagonalRegularization());
        const bool by_energy = rule.energy && energy_sd > rule.lo * noise;
        const bool by_force = rule.force && force_sd > rule.lo * noise;
        const bool ask = seeding || by_energy || by_force;
        double compared = 0.0;
        if (rule.bound == Rule::Bound::Energy) compared = energy_sd;
        if (rule.bound == Rule::Bound::Either)
            compared = std::max(rule.energy ? energy_sd : 0.0,
                                rule.force ? force_sd : 0.0);
        const bool learn = seeding || compared <= rule.hi * noise;
        if (!ask) {
            const auto [df, de] = miss(*session, surface, path[i]);
            force_errors.push_back(df);
            energy_errors.push_back(de);
            continue;
        }
        ++outcome.oracle_calls;
        if (!seeding && by_energy) ++outcome.energy_calls;
        if (learn) {
            double energy = 0.0;
            Eigen::VectorXd force;
            surface.truth(path[i], energy, force);
            session->appendObservation(path[i], energy, -force);
            // The seeds arrive together, as rows a host hands over.
            if (static_cast<long>(i) + 1 >= rule.seeded)
                session->refreshCovarianceCache();
        }
        if (static_cast<long>(i) + 1 >= rule.seeded &&
            std::find(budgets.begin(), budgets.end(), outcome.oracle_calls) !=
                budgets.end())
            outcome.curve.push_back(
                {outcome.oracle_calls,
                 static_cast<long>(session->training_obs.R.rows()),
                 overPath(*session, surface, path)});
    }
    outcome.rows = static_cast<long>(session->training_obs.R.rows());
    outcome.answers = force_errors.size();
    outcome.answered = summary(std::move(force_errors), energy_errors);
    return outcome;
}

double millisecondsOf(const std::function<void()>& work)
{
    const auto start = std::chrono::steady_clock::now();
    work();
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
        .count();
}

/// The gate as the library ships it, on the same path.
Outcome shipped(const Surface& surface,
                const std::vector<Eigen::VectorXd>& path)
{
    const long dof = 3 * surface.atoms();
    auto session = openSession(surface);
    pot::ActiveGP learned(
        session,
        [&surface, dof](long, const double* x, const int*, const double*,
                        double* energy, double* forces) {
            Eigen::VectorXd force;
            surface.truth(Eigen::Map<const Eigen::VectorXd>(x, dof), *energy,
                          force);
            Eigen::Map<Eigen::VectorXd>(forces, dof) = force;
            return 0;
        });
    Outcome outcome;
    std::vector<double> force_errors;
    std::vector<double> energy_errors;
    for (const Eigen::VectorXd& x: path) {
        const long before = learned.oracleCalls();
        double energy = 0.0;
        double variance = 0.0;
        Eigen::VectorXd forces(dof);
        const double answer_ms = millisecondsOf([&]() {
            if (learned.force(surface.atoms(), x.data(),
                              surface.atomic_nrs.data(), forces.data(), &energy,
                              &variance, surface.box.data()) != 0)
                throw std::runtime_error("the learning potential failed");
        });
        if (learned.oracleCalls() != before) {
            learned.incorporate();
            continue;
        }
        outcome.answer_ms += answer_ms;
        outcome.energy_ms += millisecondsOf([&]() {
            gpr::Observation query;
            query.R = x.transpose();
            session->gp.calculatePotentialDispatched(query);
            Eigen::RowVectorXd deviation;
            if (session->gp.tryGateEnergyVariance(query, deviation)) return;
            gpr::Observation probe;
            probe.R = query.R;
            session->gp.calculateVarianceDispatched(probe);
        });
        double true_energy = 0.0;
        Eigen::VectorXd true_force;
        surface.truth(x, true_energy, true_force);
        force_errors.push_back((forces - true_force).cwiseAbs().maxCoeff());
        energy_errors.push_back(std::abs(energy - true_energy));
    }
    outcome.oracle_calls = learned.oracleCalls();
    outcome.rows = learned.trainingSize();
    outcome.answers = force_errors.size();
    if (outcome.answers > 0) {
        outcome.answer_ms /= static_cast<double>(outcome.answers);
        outcome.energy_ms /= static_cast<double>(outcome.answers);
    }
    outcome.answered = summary(std::move(force_errors), energy_errors);
    return outcome;
}

void printOutcome(const char* name, const Rule& rule, const Outcome& out)
{
    std::printf("%-14s %5g %7ld %7ld %6ld %8zu %12.3e %12.3e %12.3e\n", name,
                rule.lo, out.oracle_calls, out.energy_calls, out.rows,
                out.answers, out.answered.largest_force,
                out.answered.median_force, out.answered.largest_energy);
    std::fflush(stdout);
}

void compareGates(const Surface& surface,
                  const std::vector<Eigen::VectorXd>& path,
                  const std::vector<double>& thresholds)
{
    std::printf("%-14s %5s %7s %7s %6s %8s %12s %12s %12s\n", "gate", "lo",
                "oracle", "energy", "rows", "answers", "largest dF",
                "median dF", "largest dE");
    struct Gate {
        const char* name;
        bool energy;
        bool force;
    };
    for (const Gate& gate:
         {Gate{"energy", true, false}, Gate{"force", false, true},
          Gate{"energy, force", true, true}}) {
        for (const double lo: thresholds) {
            Rule rule;
            rule.energy = gate.energy;
            rule.force = gate.force;
            rule.lo = lo;
            printOutcome(gate.name, rule, replay(surface, path, rule, {}));
        }
    }
    const Outcome out = shipped(surface, path);
    printOutcome("as shipped", Rule{}, out);
    std::printf(
        "An answer took %.2f ms, %.2f ms of it without the deviations "
        "of the forces\n\n",
        out.answer_ms, out.energy_ms);
}

void compareBounds(const Surface& surface,
                   const std::vector<Eigen::VectorXd>& path)
{
    const std::vector<long> budgets = {1, 2, 5, 10, 20, 40, 80, 160};
    std::printf("Model over all geometries after a number of oracle calls\n");
    std::printf("%-22s %6s %7s %6s %12s %12s %12s\n", "not learned", "seeds",
                "oracle", "rows", "largest dF", "median dF", "largest dE");
    struct Upper {
        const char* name;
        Rule::Bound bound;
    };
    for (const long seeded: {1L, 10L}) {
        for (const Upper& upper:
             {Upper{"energy or force > 20", Rule::Bound::Either},
              Upper{"energy > 20", Rule::Bound::Energy},
              Upper{"nothing", Rule::Bound::None}}) {
            Rule rule;
            rule.bound = upper.bound;
            rule.seeded = seeded;
            const Outcome out = replay(surface, path, rule, budgets);
            for (const Outcome::Sample& at: out.curve)
                std::printf("%-22s %6ld %7ld %6ld %12.3e %12.3e %12.3e\n",
                            upper.name, seeded, at.calls, at.rows,
                            at.errors.largest_force, at.errors.median_force,
                            at.errors.largest_energy);
            std::printf(
                "%-22s %6ld %7ld %6ld  end, %zu answers, largest dF "
                "%.3e, median dF %.3e\n",
                upper.name, seeded, out.oracle_calls, out.rows, out.answers,
                out.answered.largest_force, out.answered.median_force);
            std::fflush(stdout);
        }
    }
    std::printf("\n");
}

void report(const Surface& surface, const std::string& what,
            const std::vector<double>& thresholds)
{
    const std::vector<Eigen::VectorXd> path = relaxationPath(surface);
    double steepest = 0.0;
    for (const Eigen::VectorXd& x: path) {
        double energy = 0.0;
        Eigen::VectorXd force;
        surface.truth(x, energy, force);
        steepest = std::max(steepest, force.cwiseAbs().maxCoeff());
    }
    std::printf("%s: %zu relaxations, %zu geometries, forces up to %.1f eV/A\n",
                surface.name.c_str(), surface.starts.size(), path.size(),
                steepest);
    if (what != "bound") compareGates(surface, path, thresholds);
    if (what != "gate") compareBounds(surface, path);
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string which = argc > 1 ? argv[1] : "all";
    const std::string what = argc > 2 ? argv[2] : "all";
    std::vector<double> thresholds = {1.0, 2.0, 5.0, 10.0, 20.0};
    if (argc > 3) thresholds = {std::stod(argv[3])};
    std::printf(
        "Forces in eV/A, energies in eV, thresholds in multiples of the "
        "noise\n\n");
    for (const auto& [name, amplitude]:
         {std::pair<std::string, double>{"", 0.3}, {"-far", 0.6}}) {
        if (which == "all" || which == "cuh2" + name)
            report(hydrogenOnCopper("cuh2" + name, 10, amplitude), what,
                   thresholds);
        if (which == "all" || which == "al7" + name)
            report(aluminiumCluster("al7" + name, 20, amplitude), what,
                   thresholds);
    }
    return EXIT_SUCCESS;
}
