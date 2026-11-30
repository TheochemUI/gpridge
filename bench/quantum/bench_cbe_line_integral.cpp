// SPDX-License-Identifier: MIT
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>

#include "JctcMAPRatePath.h"
#include "LineIntegralBenchmark.h"
#include "MolecularStationarity.h"
#include "ReadconMolecules.h"
#include "gpr/auxiliary/Sha256.h"
#include "gpr/potentials/CbeMethaneOracle.h"
#include "gpr/quantum/GPLineIntegralNEB.h"
#include "gpr/quantum/ReflectedPotentialPath.h"
#include "gpr/quantum/ThermalJacobiPeriod.h"

namespace {
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
using Json = nlohmann::json;
using Path = std::filesystem::path;
using Clock = std::chrono::steady_clock;
constexpr double amu = 1822.8885, kb = 3.1668152e-6;
constexpr double angstromPerBohr = .529177210903;
constexpr double atomicTimeFs = .024188843265857;
constexpr double startTemperature = 180., targetTemperature = 150.;
constexpr double physicalRingTolerance = 5e-6, contourTolerance = 1e-9;
constexpr std::size_t fullBeads = 40, independentBeads = fullBeads / 2;

Json vectorJson(const V& x)
{
    return std::vector<double>(x.data(), x.data() + x.size());
}
void save(const Path& file, const Json& record)
{
    std::ofstream output(file);
    output << record.dump(2) << '\n';
    output.close();
    if (!output)
        throw std::runtime_error("Cannot retain spatial benchmark record");
}
double elapsed(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}
std::vector<V> physicalPath(const std::vector<V>& q, const MassMetric& metric)
{
    std::vector<V> x;
    for (const auto& point: q)
        x.push_back(metric.physical(point));
    return x;
}
Json coordinatesJson(const std::vector<V>& points)
{
    Json out = Json::array();
    for (const auto& point: points)
        out.push_back(vectorJson(point));
    return out;
}
void saveConPath(const char* readcon, const Path& directory,
                 const bench::Molecule& prototype, const std::vector<V>& points,
                 const V& masses)
{
    std::filesystem::create_directory(directory);
    auto molecule = prototype;
    molecule.masses = masses / amu;
    std::ofstream list(directory / "frames.txt");
    for (std::size_t j = 0; j < points.size(); ++j) {
        molecule.positions = points[j];
        std::ostringstream name;
        name << "image-" << std::setfill('0') << std::setw(4) << j << ".con";
        bench::writeIsolatedMoleculeCon(readcon, directory / name.str(),
                                        molecule, angstromPerBohr);
        list << name.str() << '\n';
    }
    if (!list) throw std::runtime_error("Cannot retain CON path frame list");
}

struct Reference {
    bench::Molecule prototype;
    std::vector<V> physical;
    std::vector<PotentialEvaluation> values;
    double reflectionError{};
};
Reference loadRing(const char* readcon, const Path& file)
{
    if (file.extension() != ".con")
        throw std::invalid_argument(
            "The initial and target full rings must use CON geometry");
    const auto frames =
        bench::readMolecules(readcon, file.c_str(), 1 / angstromPerBohr);
    if (frames.size() != fullBeads)
        throw std::invalid_argument(
            "The matched protocol requires forty full-ring frames");
    Reference result;
    result.prototype = frames.front();
    const std::vector<int> order{1, 6, 1, 1, 1, 1};
    for (const auto& frame: frames) {
        if (frame.numbers != order || frame.ids != frames.front().ids ||
            frame.positions.size() != 18 || !frame.positions.allFinite() ||
            frame.masses.size() != 18 || !frame.masses.allFinite() ||
            !(frame.masses.array() > 0).all())
            throw std::invalid_argument(
                "CBE requires finite H,C,H,H,H,H molecular frames");
        result.physical.push_back(frame.positions);
    }
    for (std::size_t j = 0; j < independentBeads; ++j) {
        const auto opposite = fullBeads - 1 - j;
        result.reflectionError =
            std::max(result.reflectionError,
                     (result.physical[j] - result.physical[opposite]).norm());
    }
    if (result.reflectionError > 1e-10)
        throw std::invalid_argument(
            "The CON ring must use the bond-centred reflected phase");
    return result;
}
Json verifyReference(Reference& reference, const V& masses, double temperature,
                     gpr::potentials::CbeMethaneOracle& oracle)
{
    const auto calls = oracle.gradientCalls(), energies = oracle.energyCalls();
    reference.values.clear();
    // Every full-ring coordinate is independently checked; no imported forces
    // or discrete-to-continuum energy identity enters reference qualification.
    for (const auto& x: reference.physical)
        reference.values.push_back(oracle.evaluate(x));
    const auto residual = bench::nativeRingGradientResidual(
        reference.physical, reference.values, masses, 1 / (kb * temperature));
    double spread = 0;
    for (const auto& x: reference.physical)
        spread = std::max(spread, (x - reference.physical.front()).norm());
    const bool qualified =
        residual.cartesianNorm < physicalRingTolerance && spread > 1e-3;
    return {
        {"temperature_K", temperature},
        {"full_beads", fullBeads},
        {"independent_reflected_beads", independentBeads},
        {"cartesian_full_ring_gradient_norm_Ha_Bohr", residual.cartesianNorm},
        {"maximum_mass_coordinate_bead_residual", residual.maximumMassNorm},
        {"cartesian_gradient_tolerance_Ha_Bohr", physicalRingTolerance},
        {"action_over_hbar", residual.action},
        {"spread_bohr", spread},
        {"reflection_error_bohr", reference.reflectionError},
        {"qualified", qualified},
        {"native_gradient_calls", oracle.gradientCalls() - calls},
        {"native_energy_calls", oracle.energyCalls() - energies}};
}
gpr::AtomsConfiguration cbeConfiguration()
{
    gpr::AtomsConfiguration c;
    c.atoms_mov.type.resize(1, 6);
    c.atoms_mov.type << 0, 1, 0, 0, 0, 0;
    c.atoms_froz_active.type.resize(1, 0);
    c.atoms_froz_active.positions.resize(1, 0);
    c.pairtype.resize(2, 2);
    c.pairtype << 0, 1, 1, -1;
    c.n_pt = 2;
    for (auto& x: c.cell)
        x = 0.;
    return c;
}

// Ownership retains every measured return. Fitting preserves the current
// native band and selects nearby archived observations within a declared cap.
struct LocalSpatialModel {
    LineIntegralGPModel model;
    std::size_t maximumSites;
    std::vector<V> current;
    std::vector<PotentialEvaluation> values;
    double fitSeconds{};
    LocalSpatialModel(const gpr::InputParameters& parameters,
                      const MassMetric& metric, std::size_t sites)
        : model(parameters, cbeConfiguration(), metric), maximumSites(sites)
    {
    }
    void refit(const std::vector<V>& measured,
               const std::vector<PotentialEvaluation>& returned)
    {
        const auto start = Clock::now();
        model.addObservations(measured, returned);
        model.refitLocal(current, values, maximumSites);
        fitSeconds += elapsed(start);
    }
    void addNativeObservations(const std::vector<V>& measured,
                               const std::vector<PotentialEvaluation>& returned)
    {
        model.addObservations(measured, returned);
    }
    void fitArchivedBand(const std::vector<V>& targets,
                         const std::vector<V>& required,
                         std::size_t maximumSites)
    {
        const auto start = Clock::now();
        model.refitArchivedLocal(targets, required, maximumSites);
        fitSeconds += elapsed(start);
    }
    auto posteriorPointVariance(const std::vector<V>& points)
    {
        return model.posteriorPointVariance(points);
    }
    bool ownsNativeObservation(const V& point) const
    {
        return model.ownsNativeObservation(point);
    }
    double nearestNativeDistance(const V& point) const
    {
        return model.nearestNativeDistance(point);
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
    {
        std::vector<PotentialEvaluation> values(q.size());
        std::vector<V> unowned;
        std::vector<std::size_t> unownedIndices;
        for (std::size_t index = 0; index < q.size(); ++index) {
            if (!model.nativeObservation(q[index], values[index])) {
                unowned.push_back(q[index]);
                unownedIndices.push_back(index);
            }
        }
        if (!unowned.empty()) {
            const auto predicted = model.evaluate(unowned);
            for (std::size_t index = 0; index < unownedIndices.size(); ++index)
                values[unownedIndices[index]] = predicted[index];
        }
        return values;
    }
    bool nativeObservation(const V& point, PotentialEvaluation& value) const
    {
        return model.nativeObservation(point, value);
    }
};

Json residualJson(const LineIntegralNEBResult& result)
{
    const auto residual = bench::spatialResiduals(result);
    return {{"maximum_interior_optimization_force", residual.interiorMaximum},
            {"maximum_endpoint_optimization_force", residual.endpointMaximum},
            {"sum_interior_transverse_force_norms", residual.transverseSum},
            {"maximum_endpoint_energy_error_Ha", residual.endpointEnergyError},
            {"turning_orientations_qualified", residual.orientations},
            {"satisfies_published_SI_force_criteria", residual.satisfies()}};
}
}  // namespace

int main(int argc, char** argv)
{
    Json report{{"converged", false},
                {"native_tunneling_factor_computed", false}};
    Path output;
    bool outputCreated = false;
    std::unique_ptr<gpr::potentials::CbeMethaneOracle> oracle;
    const auto totalStart = Clock::now();
    try {
        if (argc < 5)
            throw std::invalid_argument(
                "Expected CBE-library readcon-library "
                "initial-180K-fullring.con "
                "new-output-directory [--target-ring=150K-fullring.con] "
                "[--nodes=10,20,40] [--fit-sites=64] [--maximum-outer=64] "
                "[--time-step-scale=1] [--fire-alpha=0.1] "
                "[--minimum-time-step-fraction=0] [--inner-iterations=500] "
                "[--seed-temperature=180|150] "
                "[--methods=native|gpridge|both] "
                "[--maximum-native-iterations=20000] "
                "[--jctc-compatible=true|false] "
                "[--geometric-forces=false|true] [--path-method=neb|string] "
                "[--acquisition=all-images|one-point|uncertainty-batch] "
                "[--native-trust-radius=0.01] "
                "[--contour-energy-Ha=E] "
                "[--jacobi-beads=0|even-full-ring-size] "
                "[--rate-beads=0|even-full-ring-size] "
                "[--map-time-step-atomic-units=4] [--map-end-tolerance=1e-3]");
        Path targetFile;
        std::vector<std::size_t> spatialCounts{10, 20, 40};
        std::size_t fitSites = 64, maximumOuter = 64, maximumNative = 20000;
        std::size_t jacobiBeads = 0, rateBeads = 0;
        double timeStepScale = 1., fireAlpha = .1, minimumTimeStepFraction = 0.;
        double nativeTrustRadius = .01;
        double mapTimeStep = 4., mapEndTolerance = 1e-3;
        std::size_t innerIterations = 500;
        double contourEnergyOverride = 0.;
        bool hasContourEnergyOverride = false;
        std::string seedTemperature = "180", methodSelection = "both";
        std::string acquisition = "all-images";
        std::string pathMethod = "neb";
        bool geometricForces = false;
        bool jctcCompatible = false;
        for (int argument = 5; argument < argc; ++argument) {
            const std::string option = argv[argument];
            const auto at = option.find('=');
            if (at == std::string::npos)
                throw std::invalid_argument("Expected --name=value");
            const auto key = option.substr(0, at),
                       value = option.substr(at + 1);
            if (key == "--target-ring")
                targetFile = value;
            else if (key == "--fit-sites")
                fitSites = std::stoul(value);
            else if (key == "--maximum-outer")
                maximumOuter = std::stoul(value);
            else if (key == "--time-step-scale")
                timeStepScale = std::stod(value);
            else if (key == "--fire-alpha")
                fireAlpha = std::stod(value);
            else if (key == "--minimum-time-step-fraction")
                minimumTimeStepFraction = std::stod(value);
            else if (key == "--inner-iterations")
                innerIterations = std::stoul(value);
            else if (key == "--native-trust-radius")
                nativeTrustRadius = std::stod(value);
            else if (key == "--contour-energy-Ha") {
                contourEnergyOverride = std::stod(value);
                hasContourEnergyOverride = true;
            } else if (key == "--seed-temperature")
                seedTemperature = value;
            else if (key == "--methods")
                methodSelection = value;
            else if (key == "--jctc-compatible") {
                if (value != "false" && value != "true")
                    throw std::invalid_argument(
                        "JCTC compatibility must be true or false");
                jctcCompatible = value == "true";
            } else if (key == "--acquisition")
                acquisition = value;
            else if (key == "--path-method")
                pathMethod = value;
            else if (key == "--maximum-native-iterations")
                maximumNative = std::stoul(value);
            else if (key == "--jacobi-beads")
                jacobiBeads = std::stoul(value);
            else if (key == "--rate-beads")
                rateBeads = std::stoul(value);
            else if (key == "--map-time-step-atomic-units")
                mapTimeStep = std::stod(value);
            else if (key == "--map-end-tolerance")
                mapEndTolerance = std::stod(value);
            else if (key == "--geometric-forces") {
                if (value != "false" && value != "true")
                    throw std::invalid_argument(
                        "Geometric search forces must be true or false");
                geometricForces = value == "true";
            } else if (key == "--nodes") {
                spatialCounts.clear();
                std::istringstream input(value);
                std::string count;
                while (std::getline(input, count, ','))
                    spatialCounts.push_back(std::stoul(count));
            } else
                throw std::invalid_argument(
                    "Unknown spatial benchmark option: " + key);
        }
        if (!(timeStepScale > 0) || !std::isfinite(timeStepScale) ||
            !(fireAlpha >= 0 && fireAlpha <= 1) || !std::isfinite(fireAlpha) ||
            !(minimumTimeStepFraction >= 0 && minimumTimeStepFraction <= 1) ||
            !std::isfinite(minimumTimeStepFraction) || !innerIterations ||
            !(mapTimeStep > 0.) || !std::isfinite(mapTimeStep) ||
            !(mapEndTolerance > 0.) || !std::isfinite(mapEndTolerance) ||
            (hasContourEnergyOverride &&
             !std::isfinite(contourEnergyOverride)) ||
            !maximumNative ||
            (acquisition != "all-images" && acquisition != "one-point" &&
             acquisition != "uncertainty-batch") ||
            (pathMethod != "neb" && pathMethod != "string") ||
            (seedTemperature != "180" && seedTemperature != "150") ||
            (methodSelection != "both" && methodSelection != "native" &&
             methodSelection != "gpridge"))
            throw std::invalid_argument(
                "Finite declared timestep and supported spatial diagnostic "
                "modes required");
        if ((jacobiBeads && (jacobiBeads < 4 || jacobiBeads % 2)) ||
            (rateBeads && (rateBeads < 4 || rateBeads % 2)))
            throw std::invalid_argument(
                "JCTC ring bead counts must be even and at least four");
        std::vector<std::string> methods;
        if (methodSelection == "both")
            methods = {"native", "gpridge"};
        else
            methods = {methodSelection};
        if (spatialCounts.empty() || fitSites < 3 || !maximumOuter)
            throw std::invalid_argument(
                "Positive spatial refinement and fitting budgets required");
        for (auto count: spatialCounts)
            if (count < 3 || count > 512)
                throw std::invalid_argument(
                    "Spatial node counts must lie between three and 512");
        output = argv[4];
        if (!std::filesystem::create_directory(output))
            throw std::invalid_argument(
                "A new spatial benchmark output directory is required");
        outputCreated = true;
        auto initial = loadRing(argv[2], argv[3]);
        V masses(18);
        for (std::size_t atom = 0; atom < 6; ++atom)
            masses.segment<3>(3 * atom).setConstant(
                amu * (atom == 1 ? 12.0107 : 1.00794));
        V origin = V::Zero(18);
        for (const auto& x: initial.physical)
            origin += x / double(fullBeads);
        const MassMetric metric(masses, origin);
        oracle =
            std::make_unique<gpr::potentials::CbeMethaneOracle>(argv[1], 1e-5);
        report.update({{"protocol",
                        "native-verified spatial LI-NEB at a declared "
                        "conventional end-bead energy"},
                       {"initial_temperature_K", startTemperature},
                       {"reference_temperature_K", targetTemperature},
                       {"full_conventional_beads", fullBeads},
                       {"independent_conventional_beads", independentBeads},
                       {"spatial_node_counts", spatialCounts},
                       {"mass_convention", "author-2025"},
                       {"time_step_scale", timeStepScale},
                       {"FIRE_alpha0", fireAlpha},
                       {"minimum_time_step_fraction", minimumTimeStepFraction},
                       {"inner_iterations", innerIterations},
                       {"seed_temperature_K", std::stod(seedTemperature)},
                       {"spatial_methods", methods},
                       {"geometric_search_forces", geometricForces},
                       {"maximum_native_iterations", maximumNative},
                       {"matched_180_to_150_seed", seedTemperature == "180"},
                       {"amu_in_electron_masses", amu},
                       {"boltzmann_Ha_per_K", kb},
                       {"masses_electron", vectorJson(masses)},
                       {"gradient_difference_step_bohr", 1e-5},
                       {"native_energy_calls_per_gradient", 37},
                       {"potential",
                        "Corchado-Bravo-Espinosa-Garcia methane abstraction"},
                       {"potential_library_sha256", gpr::sha256File(argv[1])},
                       {"initial_CON_sha256", gpr::sha256File(argv[3])},
                       {"published_comparison",
                        {{"native_potential_gradient_calls", 360},
                         {"GP_potential_gradient_calls", 33},
                         {"source", "10.1021/acs.jctc.5c00673 section 4.1"},
                         {"interpretation",
                          "published comparison values; not measured by this "
                          "executable"}}}});
        std::filesystem::copy_file(argv[3], output / "initial-180K.con");
        report["initial_reference"] =
            verifyReference(initial, masses, startTemperature, *oracle);
        save(output / "benchmark.json", report);
        if (!report["initial_reference"]["qualified"].get<bool>())
            throw std::runtime_error(
                "The supplied180 K ring fails native stationarity or collapse "
                "checks");

        Reference target;
        const auto targetStart = Clock::now();
        const auto targetCalls = oracle->gradientCalls(),
                   targetEnergies = oracle->energyCalls();
        if (!targetFile.empty()) {
            target = loadRing(argv[2], targetFile);
            if (target.prototype.ids != initial.prototype.ids)
                throw std::invalid_argument(
                    "Initial and target reference atom identities differ");
            std::filesystem::copy_file(targetFile, output / "target-150K.con");
            report["target_source"] = {
                {"mode", "retained CON with independent native verification"},
                {"CON_sha256", gpr::sha256File(targetFile.string())},
                {"reference_construction_cost",
                 "external and not measured in this invocation"}};
        } else {
            PathPotential native;
            native.evaluate = [&](const V& x) { return oracle->evaluate(x); };
            native.hessian = [&](const V& x) {
                return bench::nativeForceHessian(x, native);
            };
            std::vector<V> half;
            V stacked(independentBeads * 18),
                repeatedMasses(independentBeads * 18);
            for (std::size_t j = 0; j < independentBeads; ++j) {
                half.push_back(metric.weighted(initial.physical[j]));
                stacked.segment<18>(18 * j) = initial.physical[j];
                repeatedMasses.segment<18>(18 * j) = masses;
            }
            const M rigid = molecularRigidModes(stacked, repeatedMasses);
            PathConstraints gauge;
            gauge.target = V::Zero(rigid.cols());
            for (std::size_t j = 0; j < independentBeads; ++j) {
                gauge.normals.push_back(rigid.middleRows(18 * j, 18));
                gauge.target += gauge.normals.back().transpose() * half[j];
            }
            PotentialPathOptions options;
            options.duration = 1 / (kb * targetTemperature);
            options.forceTolerance = physicalRingTolerance /
                                     std::sqrt(fullBeads * masses.maxCoeff());
            options.maximumIterations = 100;
            options.maximumStep = 10.;
            options.constraintTolerance = 1e-9;
            options.linearTolerance = 1e-7;
            const auto result = optimizeReflectedPotentialPath(
                half, metric, native, gauge, options);
            report["target_source"] = {
                {"mode", "native reflected Newton continuation from180 to150K"},
                {"converged", result.converged},
                {"failure", result.failure},
                {"iterations", result.iterations},
                {"accepted_steps", result.acceptedSteps},
                {"solver_energy_gradient_requests", result.evaluations},
                {"solver_native_Hessian_requests", result.hessianEvaluations},
                {"native_gradient_calls_including_Hessian_construction",
                 oracle->gradientCalls() - targetCalls},
                {"native_energy_calls", oracle->energyCalls() - targetEnergies},
                {"Hessian_gradient_difference_step_bohr", 1e-3},
                {"not_the_published_optimizer",
                 "Full native Newton is distinct from the paper quasi-Newton "
                 "comparator"}};
            if (!result.converged) {
                save(output / "benchmark.json", report);
                throw std::runtime_error("Native150 K continuation failed: " +
                                         result.failure);
            }
            target.prototype = initial.prototype;
            target.physical = result.physicalPath;
            saveConPath(argv[2], output / "target-150K-frames",
                        target.prototype, target.physical, masses);
        }
        report["target_reference"] =
            verifyReference(target, masses, targetTemperature, *oracle);
        report["target_preparation_seconds"] = elapsed(targetStart);
        report["target_preparation_gradient_calls"] =
            oracle->gradientCalls() - targetCalls;
        report["target_preparation_energy_calls"] =
            oracle->energyCalls() - targetEnergies;
        if (!report["target_reference"]["qualified"].get<bool>())
            throw std::runtime_error(
                "The150 K reference fails native stationarity or collapse "
                "checks");
        const double finiteRingEndBeadEnergy = target.values.front().energy;
        const double energy = hasContourEnergyOverride
                                  ? contourEnergyOverride
                                  : finiteRingEndBeadEnergy;
        const double otherEnergy = target.values[independentBeads - 1].energy;
        report["contour"] = {
            {"construction", hasContourEnergyOverride
                                 ? "explicit contour-energy override"
                                 : "native V at target full-ring frame0; "
                                   "explicit finite-ring end-bead convention"},
            {"energy_Ha", energy},
            {"finite_ring_end_bead_energy_Ha", finiteRingEndBeadEnergy},
            {"explicit_contour_energy_override", hasContourEnergyOverride},
            {"opposite_end_bead_energy_Ha", otherEnergy},
            {"finite_ring_end_bead_energy_difference_Ha",
             finiteRingEndBeadEnergy - otherEnergy},
            {"contour_energy_minus_opposite_end_bead_energy_Ha",
             energy - otherEnergy},
            {"continuum_turning_energy_asserted", false},
            {"target_temperature_asserted_from_contour", false},
            {"phase",
             "bond-centred reflection; both end beads are half a discrete time "
             "step from the turning plane"}};
        std::vector<V> initialHalf;
        const auto& seedReference = seedTemperature == "180" ? initial : target;
        for (std::size_t j = 0; j < independentBeads; ++j)
            initialHalf.push_back(metric.weighted(seedReference.physical[j]));
        const double endpointGradient = std::max(
            metric.gradient(initial.values.front().gradient).norm(),
            metric.gradient(initial.values[independentBeads - 1].gradient)
                .norm());
        if (!(endpointGradient > 0))
            throw std::runtime_error(
                "The native endpoint normal is unresolved");
        const auto commonCalls = oracle->gradientCalls(),
                   commonEnergies = oracle->energyCalls();
        report["shared_preparation_gradient_calls"] = commonCalls;
        report["shared_preparation_energy_calls"] = commonEnergies;
        report["cases"] = Json::array();
        bool allConverged = true;
        for (const auto nodes: spatialCounts) {
            const auto seed = bench::massArcResample(initialHalf, nodes);
            const auto caseDirectory =
                output / ("spatial-" + std::to_string(nodes));
            std::filesystem::create_directory(caseDirectory);
            saveConPath(argv[2], caseDirectory / "common-seed",
                        initial.prototype, physicalPath(seed, metric), masses);
            double length = 0;
            for (std::size_t j = 1; j < seed.size(); ++j)
                length += (seed[j] - seed[j - 1]).norm();
            LineIntegralNEBOptions options;
            const double coefficientTimeStep = .05 / atomicTimeFs;
            options.energy = energy;
            options.timeStep = timeStepScale * coefficientTimeStep;
            options.maximumTimeStep = 3 * options.timeStep;
            options.initialMixing = fireAlpha;
            options.minimumTimeStep =
                minimumTimeStepFraction * options.timeStep;
            options.spring = .1 / (coefficientTimeStep * coefficientTimeStep);
            options.contour = .2 / (endpointGradient * coefficientTimeStep *
                                    coefficientTimeStep);
            options.maximumStep = std::max(1., .5 * length / (nodes - 1));
            options.forceTolerance =
                jctcCompatible ? 1e-3
                               : std::min(1e-3, 5e-3 / double(nodes - 2));
            options.energyTolerance = contourTolerance;
            options.maximumIterations = maximumNative;
            options.geometricPreconditioning = geometricForces;
            options.jctcCompatible = jctcCompatible;
            if (jctcCompatible) {
                options.maximumStep = 100.;
                options.actionForceCutoff = 1e-4;
                options.endpointEnergyConvergeValue = 1e-3;
                options.endpointGradientTolerance = 1e-3;
                options.transverseForceSumTolerance = 5e-3;
                options.springForceFloor = 5e-3;
                options.constraintUpdateInterval = 20;
            }
            Json comparison{
                {"nodes", nodes},
                {"seed",
                 "equal mass-arc interpolation of declared native half ring"},
                {"energy_Ha", energy},
                {"spring", options.spring},
                {"contour_coefficient", options.contour},
                {"contour_scaling",
                 "0.2/(dt^2*larger initial endpoint mass-gradient norm)"},
                {"coefficient_endpoint_gradient_mass_coordinates",
                 endpointGradient},
                {"coefficient_time_step_atomic_units", coefficientTimeStep},
                {"time_step_atomic_units", options.timeStep},
                {"maximum_time_step_atomic_units", options.maximumTimeStep},
                {"FIRE_alpha0", options.initialMixing},
                {"minimum_time_step_atomic_units", options.minimumTimeStep},
                {"maximum_step_mass_coordinates", options.maximumStep},
                {"jctc_compatible_force_model", jctcCompatible},
                {"jctc_action_gradient_cutoff_Ha", options.actionForceCutoff},
                {"jctc_constraint_update_interval",
                 options.constraintUpdateInterval},
                {"raw_force_tolerance", options.forceTolerance},
                {"energy_tolerance_Ha", options.energyTolerance},
                {"action_quadrature", "paper momentum trapezoid"},
                {"stopping_rule",
                 "maximum force bound sufficient for all three SI criteria, "
                 "plus native contour tolerance"},
                {"FIRE_implementation",
                 "shared C++ FIRE alpha0=0.1, delay5, increase1.1, "
                 "decrease0.5, shrink0.99"}};
            for (const auto& method: methods) {
                const auto directory = caseDirectory / method;
                std::filesystem::create_directory(directory);
                const auto calls = oracle->gradientCalls(),
                           energies = oracle->energyCalls();
                const auto searchStart = Clock::now();
                auto native = [&](const std::vector<V>& q) {
                    std::vector<PotentialEvaluation> values;
                    for (const auto& point: q) {
                        auto value = oracle->evaluate(metric.physical(point));
                        values.push_back(
                            {value.energy, metric.gradient(value.gradient)});
                    }
                    return values;
                };
                LineIntegralNEBResult result;
                Json extra = Json::object();
                if (method == "native") {
                    Json history = Json::array();
                    const auto optimizer = pathMethod == "string"
                                               ? optimizeLineIntegralString
                                               : optimizeLineIntegralNEB;
                    result = optimizer(
                        seed, native, options,
                        [&](const LineIntegralNEBResult& state) {
                            if (state.iterations % 100 == 0) {
                                Json point{
                                    {"iterations", state.iterations},
                                    {"native_gradient_calls",
                                     state.evaluations},
                                    {"maximum_force", state.state.maximumForce},
                                    {"endpoint_energy_error_Ha",
                                     state.state.endpointEnergyError}};
                                history.push_back(point);
                                save(directory / "progress.json", point);
                            }
                        },
                        nullptr);
                    extra["native_progress"] = history;
                } else {
                    gpr::InputParameters parameters;
                    parameters.sigma2.value = 1e-14;
                    parameters.jitter_sigma2.value = 1e-14;
                    parameters.magnSigma2.value = 1.;
                    parameters.max_iter.value = 20;
                    parameters.report_level.value = 0;
                    parameters.optimization_alg.value = "MAP_LBFGS_opt";
                    // A full band of archived responses remains available
                    // beside every required current site, including rejected
                    // proposals.
                    LocalSpatialModel model(parameters, metric,
                                            std::max(2 * nodes, fitSites));
                    GPLineIntegralNEBOptions gp;
                    gp.path = options;
                    gp.maximumOuterIterations = maximumOuter;
                    gp.innerIterations = innerIterations;
                    gp.nativeRecoveryIterations = 8;
                    gp.stringMethod = pathMethod == "string";
                    gp.geometricSurrogateForces = geometricForces;
                    gp.maximumProposalDisplacement =
                        jctcCompatible ? .1 : options.maximumStep;
                    gp.nativeTrustRadius = nativeTrustRadius;
                    Json history = Json::array();
                    auto retainProgress =
                        [&](const GPLineIntegralNEBResult& state) {
                            if (acquisition == "all-images") {
                                model.current = state.native.path;
                                model.values = state.native.native;
                            }
                            Json point{
                                {"outer_iterations", state.outerIterations},
                                {"native_gradient_calls",
                                 oracle->gradientCalls() - calls},
                                {"GP_refits", state.refits},
                                {"selective_native_queries",
                                 state.selectiveNativeQueries},
                                {"inner_trust_region_exits",
                                 state.innerTrustRegionExits},
                                {"full_band_validations",
                                 state.fullBandValidations},
                                {"current_band_native_qualified",
                                 state.native.converged}};
                            if (state.native.state.force.size() == nodes) {
                                point["maximum_force"] =
                                    state.native.state.maximumForce;
                                point["maximum_endpoint_energy_error_Ha"] =
                                    state.native.state.endpointEnergyError;
                                point["sum_interior_transverse_force_norms"] =
                                    state.native.state.transverseForceSum;
                            }
                            if (state.native.converged) {
                                point["maximum_force"] =
                                    state.native.state.maximumForce;
                                point["endpoint_energy_error_Ha"] =
                                    state.native.state.endpointEnergyError;
                            }
                            history.push_back(point);
                            save(directory / "progress.json", point);
                        };
                    const auto optimized =
                        acquisition != "all-images"
                            ? bench::optimizeSelectiveSpatialGP(
                                  seed, native, model, gp,
                                  std::max(2 * nodes, fitSites), retainProgress,
                                  acquisition == "uncertainty-batch" ? 1e-3
                                                                     : 0.)
                            : optimizeGPLineIntegralNEB(seed, native, model, gp,
                                                        retainProgress);
                    result = optimized.native;
                    extra = {{"GP_outer_iterations", optimized.outerIterations},
                             {"GP_native_progress", history},
                             {"GP_refits", optimized.refits},
                             {"GP_selective_native_queries",
                              optimized.selectiveNativeQueries},
                             {"GP_native_trust_radius", gp.nativeTrustRadius},
                             {"GP_native_trust_metric",
                              "minimum fitted-length-scale-normalized "
                              "inverse-distance feature distance"},
                             {"GP_inner_trust_region_exits",
                              optimized.innerTrustRegionExits},
                             {"GP_full_band_validations",
                              optimized.fullBandValidations},
                             {"GP_acquisition_policy", acquisition},
                             {"GP_cartesian_force_uncertainty_threshold",
                              acquisition == "uncertainty-batch" ? 1e-3 : 0.},
                             {"path_method", pathMethod},
                             {"GP_posterior_validation_sigma",
                              bench::spatialPosteriorValidationSigma},
                             {"GP_full_band_validation_policy",
                              "two-sigma posterior force-risk screening; "
                              "convergence still requires native full-band "
                              "forces and contour checks"},
                             {"GP_surrogate_evaluations",
                              optimized.surrogateEvaluations},
                             {"GP_fit_seconds", model.fitSeconds},
                             {"GP_owned_native_observations",
                              model.model.observations()},
                             {"GP_fitted_observations",
                              model.model.fittedObservations()},
                             {"GP_requested_fitted_sites", fitSites},
                             {"GP_minimum_history_site_capacity", nodes},
                             {"GP_maximum_fitted_sites", model.maximumSites},
                             {"GP_hyperparameter_iteration_limit", 20},
                             {"GP_hyperparameters_converged",
                              model.model.hyperparametersConverged()},
                             {"GP_training_source",
                              "native spatial-search returns only"},
                             {"GP_acceptance",
                              "all-image native force descent and native "
                              "turning-contour correction"},
                             {"native_interior_correction_calls",
                              optimized.interiorCorrectionPoints}};
                }
                Json measured{
                    {"converged", result.converged},
                    {"failure", result.failure},
                    {"search_seconds", elapsed(searchStart)},
                    {"iterations", result.iterations},
                    {"native_gradient_calls", oracle->gradientCalls() - calls},
                    {"native_energy_calls", oracle->energyCalls() - energies},
                    {"native_gradient_calls_including_shared_preparation",
                     commonCalls + oracle->gradientCalls() - calls},
                    {"reported_native_gradient_requests", result.evaluations}};
                measured.update(extra);
                measured.update(residualJson(result));
                measured["endpoint_normal_linearization"] = Json::array();
                for (const auto endpoint:
                     {std::size_t(0), result.native.size() - 1}) {
                    const double gradient =
                        result.native[endpoint].gradient.norm();
                    const double stiffness = options.contour * gradient;
                    measured["endpoint_normal_linearization"].push_back(
                        {{"node", endpoint},
                         {"gradient_norm_mass_coordinates", gradient},
                         {"normal_restoring_stiffness", stiffness},
                         {"maximum_step_squared_stiffness",
                          options.maximumTimeStep * options.maximumTimeStep *
                              stiffness},
                         {"Verlet_frozen_normal_stability_upper_bound", 4.},
                         {"full_band_stability_asserted", false}});
                }
                measured["positions_bohr"] =
                    coordinatesJson(physicalPath(result.path, metric));
                measured["native_energies_Ha"] = Json::array();
                for (const auto& value: result.native)
                    measured["native_energies_Ha"].push_back(value.energy);
                measured["full_round_trip_momentum_trapezoid_action"] =
                    2 * result.state.abbreviatedAction;
                if (result.converged) {
                    if (!bench::spatialResiduals(result).satisfies())
                        throw std::runtime_error(
                            "Spatial solver success fails the explicit "
                            "published force criteria");
                    const auto cartesianPath =
                        physicalPath(result.path, metric);
                    const auto turningPoints =
                        bench::refineJctcMAPTurningPoints(
                            cartesianPath, energy,
                            [&](const V& x) { return oracle->evaluate(x); },
                            [&](const V& x) { return oracle->energy(x); });
                    LineIntegralNEBResult turningPointPath = result;
                    turningPointPath.path.clear();
                    for (const auto& x: turningPoints.path)
                        turningPointPath.path.push_back(metric.weighted(x));
                    turningPointPath.native.front() =
                        oracle->evaluate(turningPoints.path.front());
                    turningPointPath.native.back() =
                        oracle->evaluate(turningPoints.path.back());
                    measured["fixed_geometry_native_quadrature"] =
                        Json::array();
                    for (const auto subdivisions: {1u, 2u, 4u, 8u, 16u, 32u}) {
                        try {
                            const auto quadrature =
                                bench::refineSpatialQuadrature(
                                    turningPointPath, energy, subdivisions, kb,
                                    [&](const V& q) {
                                        return oracle->energy(
                                            metric.physical(q));
                                    });
                            measured["fixed_geometry_native_quadrature"]
                                .push_back(
                                    {{"subdivisions_per_link", subdivisions},
                                     {"period_atomic_units", quadrature.period},
                                     {"temperature_K", quadrature.temperature},
                                     {"temperature_difference_from_reference_K",
                                      quadrature.temperature -
                                          targetTemperature},
                                     {"round_trip_abbreviated_action",
                                      quadrature.abbreviatedAction},
                                     {"canonical_action_over_hbar",
                                      quadrature.canonicalAction},
                                     {"additional_native_energy_only_calls",
                                      quadrature.nativeEnergyCalls}});
                        } catch (const std::exception& error) {
                            measured["fixed_geometry_native_quadrature"]
                                .push_back(
                                    {{"subdivisions_per_link", subdivisions},
                                     {"failure", error.what()}});
                        }
                    }
                    try {
                        const auto ringSeed =
                            bench::sampleBondCenteredJacobiRing(
                                turningPointPath, energy, kb,
                                jacobiBeads ? jacobiBeads : fullBeads, 32,
                                [&](const V& q) {
                                    return oracle->energy(metric.physical(q));
                                });
                        const auto ringPhysical =
                            physicalPath(ringSeed.positions, metric);
                        const auto jacobiRingFile =
                            "jacobi-ring-" +
                            std::to_string(jacobiBeads ? jacobiBeads
                                                       : fullBeads) +
                            ".json";
                        save(directory / jacobiRingFile,
                             {{"positions_bohr", coordinatesJson(ringPhysical)},
                              {"construction",
                               "Euclidean-time inversion of "
                               "native-energy-refined Jacobi path"},
                              {"beads", jacobiBeads ? jacobiBeads : fullBeads},
                              {"bead_phase", "bond-centred reflection"},
                              {"contour_energy_Ha", energy},
                              {"period_atomic_units", ringSeed.period},
                              {"temperature_K", ringSeed.temperature},
                              {"target_temperature_K", targetTemperature},
                              {"temperature_difference_from_target_K",
                               ringSeed.temperature - targetTemperature},
                              {"energy_refinement_subdivisions_per_link", 32},
                              {"additional_native_energy_only_calls",
                               ringSeed.nativeEnergyCalls}});
                        measured["jacobi_ring_seed"] = {
                            {"file", jacobiRingFile},
                            {"period_atomic_units", ringSeed.period},
                            {"beads", jacobiBeads ? jacobiBeads : fullBeads},
                            {"temperature_K", ringSeed.temperature},
                            {"additional_native_energy_only_calls",
                             ringSeed.nativeEnergyCalls}};
                    } catch (const std::exception& error) {
                        measured["jacobi_ring_seed_failure"] = error.what();
                    }
                    if (rateBeads) {
                        try {
                            const auto trajectory = bench::integrateJctcMAP(
                                turningPoints.path, masses,
                                [&](const V& x) { return oracle->evaluate(x); },
                                [&](const V& x) { return oracle->energy(x); },
                                mapTimeStep, 3.1668152e-6, 1000000,
                                mapEndTolerance);
                            const auto ring = bench::sampleJctcBondCenteredRing(
                                trajectory, rateBeads);
                            save(
                                directory / "jctc-map-rate-ring.json",
                                {{"positions_bohr", coordinatesJson(ring)},
                                 {"construction",
                                  "common-contour endpoint projection; "
                                  "natural-cubic MAP spline; constrained "
                                  "inverted-potential RK4; bond-centred time "
                                  "samples"},
                                 {"full_beads", rateBeads},
                                 {"half_period_atomic_units",
                                  trajectory.halfPeriod},
                                 {"period_atomic_units", trajectory.period},
                                 {"temperature_K", trajectory.temperature},
                                 {"integration_time_step_atomic_units",
                                  mapTimeStep},
                                 {"endpoint_tolerance_path_fraction",
                                  mapEndTolerance},
                                 {"trajectory_steps",
                                  trajectory.samples.size() - 1},
                                 {"maximum_energy_drift_Ha",
                                  trajectory.maximumEnergyDrift},
                                 {"turning_point_energy_evaluations",
                                  turningPoints.energyEvaluations},
                                 {"turning_point_initial_maximum_energy_"
                                  "residual_Ha",
                                  turningPoints.initialMaximumEnergyResidual},
                                 {"turning_point_maximum_displacement_bohr",
                                  turningPoints.maximumDisplacement},
                                 {"turning_point_maximum_energy_residual_Ha",
                                  turningPoints.maximumEnergyResidual},
                                 {"cartesian_path_nodes", cartesianPath.size()},
                                 {"source_contour_energy_Ha", energy}});
                            measured["jctc_map_rate_path"] = {
                                {"file", "jctc-map-rate-ring.json"},
                                {"full_beads", rateBeads},
                                {"period_atomic_units", trajectory.period},
                                {"temperature_K", trajectory.temperature},
                                {"temperature_difference_from_reference_K",
                                 trajectory.temperature - targetTemperature},
                                {"trajectory_steps",
                                 trajectory.samples.size() - 1},
                                {"integration_time_step_atomic_units",
                                 mapTimeStep},
                                {"endpoint_tolerance_path_fraction",
                                 mapEndTolerance},
                                {"maximum_energy_drift_Ha",
                                 trajectory.maximumEnergyDrift},
                                {"turning_point_energy_evaluations",
                                 turningPoints.energyEvaluations},
                                {"turning_point_initial_maximum_energy_"
                                 "residual_Ha",
                                 turningPoints.initialMaximumEnergyResidual},
                                {"turning_point_maximum_displacement_bohr",
                                 turningPoints.maximumDisplacement},
                                {"turning_point_maximum_energy_residual_Ha",
                                 turningPoints.maximumEnergyResidual}};
                        } catch (const std::exception& error) {
                            measured["jctc_map_rate_path_failure"] =
                                error.what();
                        }
                    }
                } else
                    allConverged = false;
                saveConPath(argv[2], directory / "path", initial.prototype,
                            physicalPath(result.path, metric), masses);
                save(directory / "result.json", measured);
                comparison[method] = measured;
                std::cout << "nodes=" << nodes << " method=" << method
                          << " converged=" << result.converged
                          << " native_gradients="
                          << measured["native_gradient_calls"]
                          << " maximum_force=" << result.state.maximumForce
                          << '\n'
                          << std::flush;
            }
            report["cases"].push_back(comparison);
            save(output / "benchmark.json", report);
        }
        report["converged"] = allConverged;
        report["total_native_gradient_calls"] = oracle->gradientCalls();
        report["total_native_energy_calls"] = oracle->energyCalls();
        report["total_seconds"] = elapsed(totalStart);
        save(output / "benchmark.json", report);
        std::cout << report.dump(2) << '\n';
        return allConverged ? 0 : 1;
    } catch (const std::exception& error) {
        report["failure"] = error.what();
        report["converged"] = false;
        if (oracle) {
            report["total_native_gradient_calls"] = oracle->gradientCalls();
            report["total_native_energy_calls"] = oracle->energyCalls();
        }
        report["total_seconds"] = elapsed(totalStart);
        if (outputCreated) {
            try {
                save(output / "benchmark.json", report);
            } catch (...) {
            }
        }
        std::cerr << error.what() << '\n';
        return 1;
    }
}
