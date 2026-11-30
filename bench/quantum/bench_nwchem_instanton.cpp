// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "NwchemNativeStore.h"
#include "ReadconMolecules.h"
#include "gpr/quantum/GPLineIntegralNEB.h"
#include "gpr/quantum/MolecularBlockRate.h"
#include "gpr/quantum/NativeGPPath.h"
#include "gpr/quantum/ReflectedPotentialPath.h"
#include "gpr/quantum/SurrogatePathTrust.h"

namespace {
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
using Json = nlohmann::json;
using Path = std::filesystem::path;
constexpr double angstromPerBohr = .529177210903;
constexpr double electronMassesPerAmu = 1822.888486209;
constexpr double boltzmannHaPerK = 3.166811563455557e-6;
constexpr double atomicTimePs = 2.4188843265857e-5;
constexpr double referenceForceTolerance = 1e-7;
constexpr double referenceEnergyTolerance = 1e-8;
constexpr double coordinateMatchTolerance = 1e-10;
constexpr double massMatchTolerance = 1e-9;

Json vectorJson(const V& v)
{
    return std::vector<double>(v.data(), v.data() + v.size());
}
Json matrixJson(const M& matrix)
{
    Json rows = Json::array();
    for (Eigen::Index r = 0; r < matrix.rows(); ++r)
        rows.push_back(vectorJson(V(matrix.row(r).transpose())));
    return rows;
}
void writeJson(const Path& path, const Json& value)
{
    std::ofstream stream(path);
    stream << std::setprecision(17) << value.dump(2) << '\n';
    if (!stream)
        throw std::runtime_error("Cannot retain molecular benchmark record");
}
std::string number(std::size_t n)
{
    std::ostringstream out;
    out << std::setfill('0') << std::setw(6) << n;
    return out.str();
}
V vectorFromJson(const Json& value, Eigen::Index size)
{
    const auto values = value.get<std::vector<double>>();
    if (values.size() != static_cast<std::size_t>(size))
        throw std::invalid_argument(
            "Retained molecular vector dimensions differ");
    V result = Eigen::Map<const V>(values.data(), size);
    if (!result.allFinite())
        throw std::invalid_argument("Nonfinite retained molecular vector");
    return result;
}

struct Reference {
    bench::Molecule molecule;
    V masses, eigenvalues;
    M massHessian, modes;
    double energy{};
    Json record;
};
Reference loadReference(const char* readcon, const Path& directory,
                        const std::string& role, const std::string& dispersion)
{
    std::ifstream input(directory / "stationary.json");
    if (!input)
        throw std::invalid_argument(
            "Native stationary reference record is absent");
    Reference result;
    input >> result.record;
    const auto& record = result.record;
    if (record.at("reference_role") != role ||
        record.at("dispersion") != dispersion ||
        record.at("functional") != "B3LYP" ||
        record.at("basis") != "6-31G* spherical" ||
        record.at("grid") != "huge" || record.at("charge") != 0 ||
        record.at("multiplicity") != 1 || !record.at("converged").get<bool>() ||
        record.at("index").get<int>() != (role == "minimum" ? 0 : 1) ||
        record.at("analytic_hessian_calls").get<std::size_t>() == 0)
        throw std::invalid_argument(
            "Qualified native reference with the matching Hamiltonian "
            "required");
    const double recordedForce =
        record.at("gradient_norm_Ha_Bohr").get<double>();
    const double recordedTolerance =
        record.at("force_tolerance_Ha_Bohr").get<double>();
    if (!std::isfinite(recordedForce) || recordedForce < 0 ||
        !(recordedTolerance > 0) ||
        recordedTolerance > referenceForceTolerance ||
        recordedForce > recordedTolerance)
        throw std::invalid_argument(
            "Retained molecular reference does not meet its force tolerance");
    const auto frames = bench::readMolecules(
        readcon, (directory / "stationary.con").c_str(), 1 / angstromPerBohr);
    if (frames.size() != 1)
        throw std::invalid_argument(
            "A stationary CON must contain one geometry");
    result.molecule = frames.front();
    const auto d = result.molecule.positions.size();
    if (d < 9 || result.molecule.numbers !=
                     record.at("atomic_numbers").get<std::vector<int>>())
        throw std::invalid_argument(
            "Retained molecular atom order differs from CON");
    const V positions = vectorFromJson(record.at("positions_bohr"), d);
    result.masses = vectorFromJson(record.at("masses_electron"), d);
    if ((positions - result.molecule.positions).norm() >
            coordinateMatchTolerance ||
        (result.masses - electronMassesPerAmu * result.molecule.masses).norm() >
            massMatchTolerance)
        throw std::invalid_argument(
            "Retained molecular coordinates or masses differ from CON");
    if (!(result.masses.array() > 0).all())
        throw std::invalid_argument(
            "Positive retained molecular masses required");
    result.energy = record.at("energy_Ha").get<double>();
    if (!std::isfinite(result.energy))
        throw std::invalid_argument("Finite native reference energy required");
    const auto& h = record.at("mass_hessian_atomic_units");
    if (h.size() != static_cast<std::size_t>(d))
        throw std::invalid_argument(
            "Retained native Hessian dimensions differ");
    result.massHessian.resize(d, d);
    for (Eigen::Index row = 0; row < d; ++row)
        result.massHessian.row(row) = vectorFromJson(h.at(row), d).transpose();
    if ((result.massHessian - result.massHessian.transpose()).norm() > 1e-12)
        throw std::invalid_argument(
            "Retained native mass Hessian must be symmetric");
    const M basis = molecularInternalBasis(positions, result.masses);
    if (basis.cols() != d - 6)
        throw std::invalid_argument(
            "A nonlinear isolated molecular reference is required");
    Eigen::SelfAdjointEigenSolver<M> eig(
        M(basis.transpose() * result.massHessian * basis));
    if (eig.info() != Eigen::Success)
        throw std::runtime_error(
            "Retained molecular Hessian eigensolve failed");
    result.eigenvalues = eig.eigenvalues();
    result.modes = basis * eig.eigenvectors();
    const V recordedEigenvalues =
        vectorFromJson(record.at("internal_mass_eigenvalues"), d - 6);
    if ((result.eigenvalues - recordedEigenvalues).norm() > 1e-12 ||
        (result.eigenvalues.array() < 0).count() !=
            (role == "minimum" ? 0 : 1) ||
        result.eigenvalues.cwiseAbs().minCoeff() < 1e-12)
        throw std::invalid_argument(
            "Retained native Hessian does not reproduce its resolved "
            "stationary index");
    return result;
}

struct WarmStartGeometry {
    std::vector<V> halfPhysical;
    double maximumPairDifference{}, maximumFoldDisplacement{};
};
WarmStartGeometry validateWarmStartFrames(
    const std::vector<bench::Molecule>& frames, const Reference& minimum,
    const Reference& saddle, std::size_t nodes)
{
    if (nodes < 8 || nodes % 2 || frames.size() != nodes)
        throw std::invalid_argument(
            "Warm-start CON must contain exactly the requested even full-ring "
            "frame count");
    const auto d = minimum.masses.size();
    for (const auto& frame: frames) {
        if (frame.positions.size() != d || !frame.positions.allFinite() ||
            frame.masses.size() != d || !frame.masses.allFinite() ||
            frame.numbers != minimum.molecule.numbers ||
            frame.numbers != saddle.molecule.numbers ||
            frame.ids != minimum.molecule.ids ||
            frame.ids != saddle.molecule.ids ||
            (electronMassesPerAmu * frame.masses - minimum.masses).norm() >
                massMatchTolerance ||
            (electronMassesPerAmu * frame.masses - saddle.masses).norm() >
                massMatchTolerance)
            throw std::invalid_argument(
                "Warm-start CON atom identity, ordering or masses differ "
                "from the native stationary references");
    }
    WarmStartGeometry result;
    for (std::size_t node = 0; node < nodes / 2; ++node) {
        const V& left = frames[node].positions;
        const V& right = frames[nodes - 1 - node].positions;
        const double difference = (left - right).norm();
        result.maximumPairDifference =
            std::max(result.maximumPairDifference, difference);
        if (difference > coordinateMatchTolerance)
            throw std::invalid_argument(
                "Warm-start CON is not a time-reflected full ring within "
                "the coordinate tolerance");
        const V folded = left + .5 * (right - left);
        result.maximumFoldDisplacement =
            std::max({result.maximumFoldDisplacement, (folded - left).norm(),
                      (folded - right).norm()});
        result.halfPhysical.push_back(folded);
    }
    return result;
}

using NativeValue = bench::NativeValue;
using NativeStore = bench::NwchemNativeStore;

double reflectedForceNorm(const std::vector<V>& path,
                          const std::vector<PotentialEvaluation>& values,
                          const MassMetric& metric, double duration)
{
    if (path.size() < 2 || path.size() != values.size() || !(duration > 0) ||
        !std::isfinite(duration))
        throw std::invalid_argument(
            "Matching reflected native force inputs and positive duration "
            "required");
    const double h = duration / (2 * path.size());
    const double spring = 1 / (h * h);
    double maximum = 0;
    for (std::size_t j = 0; j < path.size(); ++j) {
        V gradient = metric.gradient(values[j].gradient);
        if (j) gradient += spring * (path[j] - path[j - 1]);
        if (j + 1 < path.size()) gradient += spring * (path[j] - path[j + 1]);
        maximum = std::max(maximum, gradient.norm());
    }
    return maximum;
}

gpr::AtomsConfiguration configurationFor(const std::vector<int>& numbers)
{
    std::map<int, int> populations, types;
    for (int element: numbers)
        ++populations[element];
    int index = 0;
    for (const auto& [element, count]: populations)
        types[element] = index++;
    gpr::AtomsConfiguration configuration;
    configuration.atoms_mov.type.resize(1, numbers.size());
    for (std::size_t atom = 0; atom < numbers.size(); ++atom)
        configuration.atoms_mov.type(0, atom) = types.at(numbers[atom]);
    configuration.atoms_froz_active.type.resize(1, 0);
    configuration.atoms_froz_active.positions.resize(1, 0);
    configuration.pairtype.resize(types.size(), types.size());
    configuration.pairtype.setConstant(-1);
    configuration.n_pt = 0;
    for (const auto& [first, a]: types)
        for (const auto& [second, b]: types)
            if (a <= b && (a != b || populations.at(first) > 1)) {
                configuration.pairtype(a, b) = configuration.n_pt;
                configuration.pairtype(b, a) = configuration.n_pt++;
            }
    for (auto& value: configuration.cell)
        value = 0.;
    return configuration;
}

Path retainPath(const Path& output, std::size_t stage, std::size_t step,
                const char* readcon, const bench::Molecule& source,
                const PotentialPathResult& result, double temperature,
                const Json& searchProfile)
{
    const auto directory =
        output / ("path-" + number(stage) + "-" + number(step));
    if (!std::filesystem::create_directory(directory))
        throw std::runtime_error(
            "A new molecular checkpoint directory is required");
    const auto half = result.physicalPath.size() / 2;
    Json names = Json::array(), reconstruction = Json::array();
    for (std::size_t node = 0; node < half; ++node) {
        auto molecule = source;
        molecule.positions = result.physicalPath[node];
        const auto name = "node-" + number(node) + ".con";
        bench::writeIsolatedMoleculeCon(readcon, directory / name, molecule,
                                        angstromPerBohr);
        names.push_back(name);
    }
    for (std::size_t node = 0; node < 2 * half; ++node)
        reconstruction.push_back(node < half ? node : 2 * half - 1 - node);
    Json checkpoint{{"temperature_K", temperature},
                    {"half_ring_con_files", names},
                    {"full_ring_reconstruction", reconstruction},
                    {"converged", result.converged},
                    {"failure", result.failure},
                    {"full_mass_force", result.fullForce},
                    {"constraint_residual", result.constraintResidual},
                    {"action_relative_to_reactant", result.action},
                    {"accepted_steps_in_chunk", result.acceptedSteps}};
    checkpoint["native_residual_merit"] = surrogatePathResidualMerit(result);
    checkpoint.update(searchProfile);
    writeJson(directory / "path.json", checkpoint);
    return directory;
}
}  // namespace

int main(int argc, char** argv)
{
    Json report{{"converged", false}, {"native_rate_computed", false}};
    Path output;
    bool outputCreated = false;
    std::unique_ptr<NativeStore> store;
    const auto start = std::chrono::steady_clock::now();
    try {
        double probeContraction = 0.;
        Path cacheSource, cacheRuntime;
        bool probeSpecified = false;
        bool taylorSurrogate = false, taylorSpecified = false;
        bool refinementRequested = false, refinementSpecified = false;
        while (argc > 1 && std::string(argv[argc - 1]).rfind("--", 0) == 0) {
            const std::string option = argv[--argc];
            const auto separator = option.find('=');
            if (separator == std::string::npos ||
                separator + 1 == option.size())
                throw std::invalid_argument(
                    "Trailing options require --name=value");
            const auto name = option.substr(0, separator),
                       value = option.substr(separator + 1);
            if (name == "--native-probe-contraction") {
                if (probeSpecified)
                    throw std::invalid_argument(
                        "Supply the native probe contraction only once");
                std::size_t consumed = 0;
                probeContraction = std::stod(value, &consumed);
                if (consumed != value.size())
                    throw std::invalid_argument(
                        "Native probe contraction must be one numeric value");
                probeSpecified = true;
            } else if (name == "--native-taylor-surrogate") {
                if (taylorSpecified || (value != "true" && value != "false"))
                    throw std::invalid_argument(
                        "Supply one native Taylor surrogate boolean true or "
                        "false");
                taylorSpecified = true;
                taylorSurrogate = value == "true";
            } else if (name == "--native-jacobian-refinement") {
                if (refinementSpecified ||
                    (value != "true" && value != "false"))
                    throw std::invalid_argument(
                        "Supply one native Jacobian refinement boolean true or "
                        "false");
                refinementSpecified = true;
                refinementRequested = value == "true";
            } else if (name == "--native-cache") {
                if (!cacheSource.empty())
                    throw std::invalid_argument(
                        "Supply one native cache directory");
                cacheSource = value;
            } else if (name == "--native-cache-runtime") {
                if (!cacheRuntime.empty())
                    throw std::invalid_argument(
                        "Supply one native cache runtime manifest");
                cacheRuntime = value;
            } else {
                throw std::invalid_argument(
                    "Unknown molecular benchmark option: " + name);
            }
        }
        if (cacheSource.empty() != cacheRuntime.empty())
            throw std::invalid_argument(
                "Native cache import requires both --native-cache and "
                "--native-cache-runtime");
        if (argc < 10 || argc > 17)
            throw std::invalid_argument(
                "Expected NWChem readcon minimum-reference-directory "
                "saddle-reference-directory "
                "none|d3 temperature-K even-full-nodes workers "
                "new-output-directory "
                "[native|gpridge|gpridge-surrogate] [maximum-iterations] "
                "[GP-fit-sites] "
                "[reserved-history-sites] [amplitude-bohr] "
                "[mass-force-tolerance] [fullring.con] "
                "[--native-probe-contraction=<value>] "
                "[--native-taylor-surrogate=true|false] "
                "[--native-jacobian-refinement=true|false] "
                "[--native-cache=<result-directory> "
                "--native-cache-runtime=<runtime.sha256>]");
        const std::string dispersion = argv[5],
                          method = argc > 10 ? argv[10] : "gpridge";
        const double temperature = std::stod(argv[6]);
        const auto nodes = std::stoull(argv[7]), workers = std::stoull(argv[8]);
        const auto maximumIterations = argc > 11 ? std::stoull(argv[11]) : 100;
        const auto fitSites = argc > 12 ? std::stoull(argv[12]) : 48;
        const auto historySites = argc > 13 ? std::stoull(argv[13]) : 16;
        const double amplitude = argc > 14 ? std::stod(argv[14]) : .10;
        const double forceTolerance = argc > 15 ? std::stod(argv[15]) : 5e-9;
        const bool warmStartRequested = argc > 16;
        const bool nativeJacobianRefinement =
            refinementSpecified ? refinementRequested : method == "gpridge";
        if (nativeJacobianRefinement && method != "gpridge")
            throw std::invalid_argument(
                "Native Jacobian refinement requires GP-preconditioned native "
                "mode");
        if (taylorSurrogate && method != "gpridge-surrogate")
            throw std::invalid_argument(
                "Native Taylor calibration requires surrogate path mode");
        if (!(probeContraction >= 0 && probeContraction < 1) ||
            !std::isfinite(probeContraction) ||
            (!nativeJacobianRefinement && probeContraction > 0))
            throw std::invalid_argument(
                "A finite probe contraction in [0,1) requires GP search "
                "refinement");
        if ((dispersion != "none" && dispersion != "d3") ||
            (method != "native" && method != "gpridge" &&
             method != "gpridge-surrogate") ||
            !(temperature > 0) || !std::isfinite(temperature) || nodes < 8 ||
            nodes % 2 || !workers || !maximumIterations || !(amplitude > 0) ||
            !std::isfinite(amplitude) || !(forceTolerance > 0) ||
            !std::isfinite(forceTolerance) || fitSites < 2 ||
            historySites >= fitSites)
            throw std::invalid_argument(
                "Explicit finite molecular benchmark parameters required");
        output = argv[9];
        if (!std::filesystem::create_directory(output))
            throw std::invalid_argument(
                "A new molecular benchmark output directory is required");
        outputCreated = true;
        const auto minimum =
            loadReference(argv[2], argv[3], "minimum", dispersion);
        const auto saddle =
            loadReference(argv[2], argv[4], "saddle", dispersion);
        if (minimum.molecule.numbers != saddle.molecule.numbers ||
            minimum.masses.size() != saddle.masses.size() ||
            (minimum.masses - saddle.masses).norm() > 1e-12)
            throw std::invalid_argument(
                "Minimum and saddle require identical atom order and masses");
        const auto d = minimum.masses.size();
        const double crossover = std::sqrt(-saddle.eigenvalues[0]) /
                                 (2 * std::numbers::pi * boltzmannHaPerK);
        if (temperature >= crossover)
            throw std::invalid_argument(
                "Instanton temperature must lie below the measured crossover");
        const double barrier = saddle.energy - minimum.energy;
        if (!(barrier > 0))
            throw std::invalid_argument(
                "A positive matched molecular barrier is required");
        report.update(
            {{"temperature_K", temperature},
             {"nodes", nodes},
             {"workers", workers},
             {"search_method", method},
             {"native_probe_contraction", probeContraction},
             {"gp_fit_sites", fitSites},
             {"reserved_history_sites", historySites},
             {"maximum_iterations_per_temperature", maximumIterations},
             {"initial_amplitude_bohr", amplitude},
             {"mass_force_tolerance", forceTolerance},
             {"constraint_tolerance", 1e-9},
             {"reference_force_tolerance_Ha_Bohr", referenceForceTolerance},
             {"reference_energy_tolerance_Ha", referenceEnergyTolerance},
             {"coordinate_match_tolerance_bohr", coordinateMatchTolerance},
             {"mass_match_tolerance_electron", massMatchTolerance},
             {"functional", "B3LYP"},
             {"basis", "6-31G* spherical"},
             {"grid", "huge"},
             {"dispersion", dispersion},
             {"charge", 0},
             {"multiplicity", 1},
             {"crossover_K", crossover},
             {"classical_barrier_Ha", barrier},
             {"atomic_numbers", minimum.molecule.numbers},
             {"masses_electron", vectorJson(minimum.masses)},
             {"angstrom_per_bohr", angstromPerBohr},
             {"electron_masses_per_amu", electronMassesPerAmu},
             {"boltzmann_Ha_per_K", boltzmannHaPerK},
             {"atomic_time_ps", atomicTimePs},
             {"symmetry_factor", 1.},
             {"mass_convention", "retained native stationary references"},
             {"reference_construction_native_calls",
              minimum.record.at("native_calls").get<std::size_t>() +
                  saddle.record.at("native_calls").get<std::size_t>()}});
        WarmStartGeometry warmGeometry;
        if (warmStartRequested) {
            const Path source = std::filesystem::absolute(argv[16]);
            report["warm_start"] = {{"source", source.string()},
                                    {"geometry_validated", false},
                                    {"native_values_imported", false}};
            if (source.extension() != ".con")
                throw std::invalid_argument(
                    "A warm-start geometry must be a native full-ring CON");
            const Path frozen = output / "warm-start.con";
            std::filesystem::copy_file(source, frozen);
            const auto warmFrames = bench::readMolecules(
                argv[2], frozen.c_str(), 1 / angstromPerBohr);
            warmGeometry =
                validateWarmStartFrames(warmFrames, minimum, saddle, nodes);
            report["warm_start"].update(
                {{"retained_con", frozen.filename().string()},
                 {"geometry_validated", true},
                 {"full_ring_frames", warmFrames.size()},
                 {"independent_reflected_frames",
                  warmGeometry.halfPhysical.size()},
                 {"atom_identity_and_masses_validated", true},
                 {"maximum_reflection_pair_difference_bohr",
                  warmGeometry.maximumPairDifference},
                 {"maximum_fold_displacement_bohr",
                  warmGeometry.maximumFoldDisplacement},
                 {"reflection_tolerance_bohr", coordinateMatchTolerance},
                 {"coordinate_units", "angstrom in CON; bohr internally"},
                 {"initial_temperature_K", temperature}});
        }
        for (const auto& [name, reference]:
             std::vector<std::pair<std::string, const Reference*>>{
                 {"minimum", &minimum}, {"saddle", &saddle}}) {
            const auto directory = output / name;
            std::filesystem::create_directory(directory);
            writeJson(directory / "stationary.json", reference->record);
            const Path referenceSource = name == "minimum" ? argv[3] : argv[4];
            std::filesystem::copy_file(referenceSource / "stationary.con",
                                       directory / "stationary.con");
        }
        std::vector<std::string> elements;
        for (int element: minimum.molecule.numbers) {
            if (element == 1)
                elements.emplace_back("H");
            else if (element == 6)
                elements.emplace_back("C");
            else if (element == 7)
                elements.emplace_back("N");
            else if (element == 8)
                elements.emplace_back("O");
            else
                throw std::invalid_argument(
                    "Only H/C/N/O molecular benchmarks are supported");
        }
        for (const char* name:
             {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"})
            if (setenv(name, "1", 1) != 0)
                throw std::runtime_error(
                    "Cannot set one numerical thread per native worker");
        store = std::make_unique<NativeStore>(argv[1], output, elements,
                                              dispersion == "d3", workers);
        if (!cacheSource.empty()) {
            store->importClosedReturns(cacheSource, cacheRuntime);
            report["native_cache"] = {
                {"source", std::filesystem::canonical(cacheSource).string()},
                {"retained_manifest", "native-import/manifest.json"},
                {"reference_and_final_validation_exclude_imported_entries",
                 true}};
            report.update(store->accounting());
        }
        const auto verified = store->batch(
            {minimum.molecule.positions, saddle.molecule.positions}, false,
            false);
        for (std::size_t j = 0; j < verified.size(); ++j) {
            const auto& reference = j == 0 ? minimum : saddle;
            report[j == 0 ? "minimum_native_verification"
                          : "saddle_native_verification"] = {
                {"energy_difference_Ha",
                 verified[j].value.energy - reference.energy},
                {"gradient_norm_Ha_Bohr", verified[j].value.gradient.norm()}};
            if (std::abs(verified[j].value.energy - reference.energy) >
                    referenceEnergyTolerance ||
                verified[j].value.gradient.norm() > referenceForceTolerance)
                throw std::runtime_error(
                    "Fresh native forces or energy do not reproduce the "
                    "retained stationary reference");
        }
        report["native_reference_verification_calls"] = store->calls();
        MassMetric metric(minimum.masses, saddle.molecule.positions);
        PathPotential native;
        native.evaluate = [&](const V& x) {
            return store->compute(x, false).value;
        };
        native.evaluateBatch = [&](const std::vector<V>& x) {
            const auto returned = store->batch(x, false);
            std::vector<PotentialEvaluation> values;
            for (const auto& point: returned)
                values.push_back(point.value);
            return values;
        };
        native.hessian = [&](const V& x) {
            return store->compute(x, true).hessian;
        };
        std::unique_ptr<LineIntegralGPModel> model;
        std::unique_ptr<NativeGPPath<LineIntegralGPModel>> learned;
        auto search = native;
        if (method == "gpridge" || method == "gpridge-surrogate") {
            gpr::InputParameters parameters;
            parameters.sigma2.value = 1e-14;
            parameters.jitter_sigma2.value = 1e-14;
            parameters.magnSigma2.value = 1.;
            parameters.max_iter.value = 100;
            parameters.report_level.value = 0;
            parameters.optimization_alg.value = "MAP_LBFGS_opt";
            model = std::make_unique<LineIntegralGPModel>(
                parameters, configurationFor(minimum.molecule.numbers), metric);
            model->addObservations(
                {metric.weighted(minimum.molecule.positions), V::Zero(d)},
                {{verified[0].value.energy,
                  metric.gradient(verified[0].value.gradient)},
                 {verified[1].value.energy,
                  metric.gradient(verified[1].value.gradient)}});
            if (!cacheSource.empty()) {
                std::vector<V> importedCoordinates;
                std::vector<PotentialEvaluation> importedValues;
                const auto authenticated = output / "native-import";
                std::vector<Path> records;
                for (const auto& entry:
                     std::filesystem::directory_iterator(authenticated))
                    if (entry.is_directory() &&
                        entry.path().filename().string().rfind("record-", 0) ==
                            0)
                        records.push_back(entry.path() / "return.json");
                std::sort(records.begin(), records.end());
                for (const auto& file: records) {
                    std::ifstream input(file);
                    if (!input)
                        throw std::runtime_error(
                            "Cannot read authenticated GP observation");
                    Json record;
                    input >> record;
                    if (!record.at("returned").get<bool>() ||
                        record.contains("failure"))
                        throw std::runtime_error(
                            "Invalid authenticated GP observation");
                    importedCoordinates.push_back(metric.weighted(
                        vectorFromJson(record.at("positions_bohr"), d)));
                    importedValues.push_back(
                        {record.at("energy_Ha").get<double>(),
                         metric.gradient(vectorFromJson(
                             record.at("gradient_Ha_Bohr"), d))});
                }
                report["gp_imported_energy_gradient_records_loaded"] =
                    records.size();
                report["gp_imported_archive_sites_added"] =
                    model->addObservations(importedCoordinates, importedValues);
                report["gp_native_cost_accounting"] =
                    "Include every imported native measurement used to preload "
                    "the GP archive";
            }
            learned = std::make_unique<NativeGPPath<LineIntegralGPModel>>(
                *model, metric, native, fitSites, historySites);
            learned->calibrateSearchCurvature(saddle.molecule.positions,
                                              metric.roots().asDiagonal() *
                                                  saddle.massHessian *
                                                  metric.roots().asDiagonal());
            if (method == "gpridge-surrogate")
                search =
                    taylorSurrogate
                        ? learned->taylorSurrogatePotential(verified[1].value)
                        : learned->surrogatePotential();
            else
                search = learned->potential();
            report["native_taylor_surrogate"] = taylorSurrogate;
        }
        const auto referenceCalls = store->calls(),
                   referenceHessians = store->hessianCalls();
        const auto half = nodes / 2;
        const V direction = saddle.modes.col(0);
        const double physicalScale =
            direction.cwiseQuotient(metric.roots()).cwiseAbs().maxCoeff();
        std::vector<V> folded;
        if (warmStartRequested) {
            for (const auto& position: warmGeometry.halfPhysical)
                folded.push_back(metric.weighted(position));
        } else {
            for (std::size_t node = 0; node < half; ++node)
                folded.push_back(
                    (amplitude / physicalScale) *
                    std::cos(2 * std::numbers::pi * (node + .5) / nodes) *
                    direction);
        }
        std::vector<double> temperatures{
            warmStartRequested ? temperature
                               : std::max(temperature, .95 * crossover)};
        while (temperatures.back() > temperature)
            temperatures.push_back(
                std::max(temperature, temperatures.back() - 25.));
        report["temperature_schedule_K"] = temperatures;
        report["native_jacobian_refinement"] = nativeJacobianRefinement;
        report["cooling"] = Json::array();
        PotentialPathResult solution;
        ReflectedSearchCache searchCache;
        auto searchProfile = [&] {
            Json profile{
                {"native_probe_contraction", probeContraction},
                {"native_search_probes", searchCache.probes()},
                {"native_search_probes_accepted", searchCache.acceptedProbes()},
                {"native_search_probes_reused", searchCache.reusedProbes()},
                {"native_path_calls", store->calls() - referenceCalls},
                {"native_path_analytic_hessian_calls",
                 store->hessianCalls() - referenceHessians},
                {"native_cache_hits_total", store->cacheHits()},
                {"search_profile_scope",
                 "cumulative path search; excludes physical prefactor"},
                {"search_timer_overlap",
                 "matrix assembly includes GP fits and curvature; preparation "
                 "and application are components of GP curvature"}};
            if (method != "native") {
                profile.update(
                    {{"search_factorizations", searchCache.factorizations()},
                     {"search_matrix_reuses", searchCache.reuses()},
                     {"search_kkt_solves", searchCache.solves()},
                     {"search_merit_solves", searchCache.meritSolves()},
                     {"search_matrix_assembly_seconds",
                      searchCache.assemblySeconds()},
                     {"search_factorization_seconds",
                      searchCache.factorizationSeconds()},
                     {"search_solve_seconds", searchCache.solveSeconds()},
                     {"search_merit_algebra_seconds",
                      searchCache.meritAlgebraSeconds()}});
            }
            if (learned) {
                profile.update(
                    {{"gp_fits", learned->fits()},
                     {"gp_fit_seconds", learned->fitSeconds()},
                     {"gp_native_callback_seconds",
                      learned->nativeCallbackSeconds()},
                     {"gp_observation_seconds", learned->observationSeconds()},
                     {"gp_observation_identity_comparisons",
                      model->observationIdentityComparisons()},
                     {"gp_search_hessians", learned->searchHessians()},
                     {"gp_reference_search_hessians",
                      learned->referenceSearchHessians()},
                     {"gp_native_curvature_reference",
                      learned->hasSearchCurvatureReference()},
                     {"gp_owned_observations", model->observations()},
                     {"gp_search_curvature_seconds",
                      learned->searchCurvatureSeconds()},
                     {"gp_curvature_preparation_seconds",
                      learned->curvaturePreparationSeconds()},
                     {"gp_curvature_application_seconds",
                      learned->curvatureApplicationSeconds()}});
            }
            profile.update(store->accounting());
            return profile;
        };
        std::size_t acceptedTotal = 0, attemptedTotal = 0;
        std::size_t nativeValidationBatches = 0;
        constexpr std::size_t surrogateStepsPerValidation = 5;
        for (std::size_t stage = 0; stage < temperatures.size(); ++stage) {
            solution = PotentialPathResult{};
            std::size_t stageAttempts = 0;
            const double current = temperatures[stage];
            PotentialPathOptions options;
            options.duration = 1 / (boltzmannHaPerK * current);
            options.energyShift = minimum.energy;
            options.forceTolerance = forceTolerance;
            options.maximumIterations =
                method == "gpridge-surrogate"
                    ? std::min(surrogateStepsPerValidation,
                               static_cast<std::size_t>(maximumIterations))
                    : 1;
            options.nativeJacobianRefinement = nativeJacobianRefinement;
            options.nativeJacobianProbeContraction = probeContraction;
            options.maximumStep = 10.;
            options.constraintTolerance = 1e-9;
            options.linearTolerance = 1e-7;
            V stacked(half * d), stackMass(half * d);
            for (std::size_t node = 0; node < half; ++node) {
                stacked.segment(node * d, d) = metric.physical(folded[node]);
                stackMass.segment(node * d, d) = minimum.masses;
            }
            const M rigid = molecularRigidModes(stacked, stackMass);
            PathConstraints gauge;
            gauge.target = V::Zero(rigid.cols());
            for (std::size_t node = 0; node < half; ++node) {
                gauge.normals.push_back(rigid.middleRows(node * d, d));
                gauge.target += gauge.normals.back().transpose() * folded[node];
            }
            PathPotential nativeObserver;
            double currentNativeMerit = std::numeric_limits<double>::infinity();
            constexpr double maximumProposalRadius = 10.;
            double proposalRadius = maximumProposalRadius;
            if (method == "gpridge-surrogate") {
                nativeObserver = learned->potential();
                std::vector<V> physical;
                physical.reserve(folded.size());
                for (const auto& point: folded)
                    physical.push_back(metric.physical(point));
                const auto values = nativeObserver.evaluateBatch(physical);
                (void)search.searchHessian(physical.front());
                solution = assessReflectedPotentialPath(folded, metric, values,
                                                        gauge, options);
                currentNativeMerit = surrogatePathResidualMerit(solution);
                const auto initial =
                    retainPath(output, stage, 0, argv[2], saddle.molecule,
                               solution, current, searchProfile());
                report["last_checkpoint"] = initial.filename().string();
                writeJson(output / "native-search-progress.json",
                          {{"stage", stage},
                           {"temperature_K", current},
                           {"native_qualified_force", solution.fullForce},
                           {"stage_converged", solution.converged},
                           {"last_checkpoint", initial.filename().string()},
                           {"profile", searchProfile()}});
            }
            std::size_t stageAccepted = 0;
            for (std::size_t step = method == "gpridge-surrogate" ? 1 : 0;
                 !solution.converged && stageAttempts < maximumIterations;
                 ++step) {
                options.maximumIterations =
                    method == "gpridge-surrogate"
                        ? std::min(surrogateStepsPerValidation,
                                   static_cast<std::size_t>(maximumIterations) -
                                       stageAttempts)
                        : 1;
                if (method == "native") {
                    std::vector<V> points;
                    for (const auto& point: folded)
                        points.push_back(metric.physical(point));
                    (void)store->batch(points, true);
                }
                PotentialPathResult nativeQualified;
                double modelCurrentMerit = 0.;
                const double radiusUsed = proposalRadius;
                if (method == "gpridge-surrogate") {
                    nativeQualified = solution;
                    options.maximumStep = proposalRadius;
                    std::vector<V> acceptedPhysical;
                    for (const auto& point: folded)
                        acceptedPhysical.push_back(metric.physical(point));
                    // Exact retained native values anchor the accepted ring;
                    // rejected observations remain in the model archive.
                    (void)nativeObserver.evaluateBatch(acceptedPhysical);
                    const auto predicted =
                        search.evaluateBatch(acceptedPhysical);
                    modelCurrentMerit =
                        surrogatePathResidualMerit(assessReflectedPotentialPath(
                            folded, metric, predicted, gauge, options));
                }
                try {
                    solution = optimizeReflectedPotentialPath(
                        folded, metric, search, gauge, options, &searchCache);
                } catch (...) {
                    report.update(searchProfile());
                    throw;
                }
                const auto proposalIterations =
                    std::max<std::size_t>(1, solution.iterations);
                bool surrogateNativeAccepted = false;
                bool surrogateNativeEvaluated = false;
                double surrogateNativeCandidateForce =
                    std::numeric_limits<double>::quiet_NaN();
                double candidateNativeMerit =
                    std::numeric_limits<double>::quiet_NaN();
                double modelTrialMerit =
                    std::numeric_limits<double>::quiet_NaN();
                double agreementRatio =
                    std::numeric_limits<double>::quiet_NaN();
                double proposalDisplacement = 0.;
                if (method == "gpridge-surrogate") {
                    if (solution.path.size() != nodes)
                        throw std::runtime_error("Incomplete GP path proposal");
                    std::vector<V> candidate(solution.path.begin(),
                                             solution.path.begin() + half);
                    for (std::size_t node = 0; node < half; ++node)
                        proposalDisplacement =
                            std::max(proposalDisplacement,
                                     (candidate[node] - folded[node]).norm());
                    if (proposalDisplacement > radiusUsed) {
                        const double scale = radiusUsed / proposalDisplacement;
                        for (std::size_t node = 0; node < half; ++node)
                            candidate[node] =
                                folded[node] +
                                scale * (candidate[node] - folded[node]);
                        proposalDisplacement = radiusUsed;
                    }
                    std::vector<V> physical;
                    physical.reserve(candidate.size());
                    for (const auto& point: candidate)
                        physical.push_back(metric.physical(point));
                    const auto predicted = search.evaluateBatch(physical);
                    modelTrialMerit =
                        surrogatePathResidualMerit(assessReflectedPotentialPath(
                            candidate, metric, predicted, gauge, options));
                    if (modelTrialMerit < modelCurrentMerit) {
                        const auto values =
                            nativeObserver.evaluateBatch(physical);
                        surrogateNativeEvaluated = true;
                        auto candidateAssessment = assessReflectedPotentialPath(
                            candidate, metric, values, gauge, options);
                        surrogateNativeCandidateForce =
                            candidateAssessment.fullForce;
                        candidateNativeMerit =
                            surrogatePathResidualMerit(candidateAssessment);
                        const auto decision = assessSurrogatePathTrust(
                            currentNativeMerit, candidateNativeMerit,
                            modelCurrentMerit, modelTrialMerit, radiusUsed,
                            maximumProposalRadius,
                            proposalDisplacement >= .9 * radiusUsed,
                            candidateAssessment.constraintResidual <=
                                options.constraintTolerance);
                        surrogateNativeAccepted =
                            decision.accepted || candidateAssessment.converged;
                        proposalRadius = decision.nextRadius;
                        if (decision.agreementDefined)
                            agreementRatio = decision.agreementRatio;
                        if (surrogateNativeAccepted) {
                            currentNativeMerit = candidateNativeMerit;
                            folded = candidate;
                            solution = std::move(candidateAssessment);
                        }
                    } else {
                        proposalRadius *= .5;
                    }
                    if (!surrogateNativeAccepted)
                        solution = std::move(nativeQualified);
                    solution.acceptedSteps = surrogateNativeAccepted ? 1 : 0;
                }
                attemptedTotal += proposalIterations;
                stageAttempts += proposalIterations;
                if (surrogateNativeEvaluated) ++nativeValidationBatches;
                acceptedTotal += solution.acceptedSteps;
                stageAccepted += solution.acceptedSteps;
                if (solution.physicalPath.size() != nodes)
                    throw std::runtime_error(
                        "The reflected solver returned an incomplete molecular "
                        "ring");
                const auto checkpoint =
                    retainPath(output, stage, step, argv[2], saddle.molecule,
                               solution, current, searchProfile());
                report.update(searchProfile());
                report["last_checkpoint"] = checkpoint.filename().string();
                report["actual_temperature_K"] = current;
                report["full_force"] = solution.fullForce;
                if (method == "gpridge-surrogate") {
                    report["native_candidate_force"] =
                        surrogateNativeCandidateForce;
                    report["native_candidate_accepted"] =
                        surrogateNativeAccepted;
                    report["native_qualified_force"] = solution.fullForce;
                    report["native_candidate_evaluated"] =
                        surrogateNativeEvaluated;
                    report["native_residual_merit"] = currentNativeMerit;
                    report["native_candidate_residual_merit"] =
                        candidateNativeMerit;
                    report["model_current_residual_merit"] = modelCurrentMerit;
                    report["model_candidate_residual_merit"] = modelTrialMerit;
                    report["native_model_merit_agreement"] = agreementRatio;
                    report["proposal_radius_used"] = radiusUsed;
                    report["proposal_radius_next"] = proposalRadius;
                    report["proposal_maximum_bead_mass_displacement"] =
                        proposalDisplacement;
                }
                report["accepted_steps"] = acceptedTotal;
                report["gp_search_factorizations"] =
                    searchCache.factorizations();
                report["gp_search_factor_reuses"] = searchCache.reuses();
                report["attempted_steps"] = attemptedTotal;
                report["stage_attempted_steps"] = stageAttempts;
                double cartesianForceSquared = 0.;
                for (const auto& gradient: solution.fullGradient)
                    cartesianForceSquared +=
                        metric.roots().cwiseProduct(gradient).squaredNorm();
                report["full_cartesian_gradient_norm_Ha_Bohr"] =
                    std::sqrt(cartesianForceSquared);
                report["native_validation_batches"] =
                    nativeValidationBatches +
                    (method == "gpridge-surrogate" ? stage + 1 : 0);
                report["native_initial_validation_batches"] =
                    method == "gpridge-surrogate" ? stage + 1 : 0;
                report["native_candidate_validation_batches"] =
                    nativeValidationBatches;
                report["surrogate_steps_per_native_validation"] =
                    method == "gpridge-surrogate" ? surrogateStepsPerValidation
                                                  : 1;
                report["native_path_calls"] = store->calls() - referenceCalls;
                report["native_path_analytic_hessian_calls"] =
                    store->hessianCalls() - referenceHessians;
                writeJson(output / "native-path.json", report);
                folded.assign(solution.path.begin(),
                              solution.path.begin() + half);
                if (solution.converged) break;
                if (!solution.acceptedSteps && method != "gpridge-surrogate")
                    throw std::runtime_error(solution.failure);
            }
            if (!solution.converged)
                throw std::runtime_error("Molecular path iteration limit");
            report["actual_temperature_K"] = current;
            report["full_force"] = solution.fullForce;
            report["native_residual_merit"] =
                surrogatePathResidualMerit(solution);
            report["accepted_steps"] = acceptedTotal;
            report["attempted_steps"] = attemptedTotal;
            report["native_validation_batches"] =
                nativeValidationBatches +
                (method == "gpridge-surrogate" ? stage + 1 : 0);
            report["native_candidate_validation_batches"] =
                nativeValidationBatches;
            report["native_initial_validation_batches"] =
                method == "gpridge-surrogate" ? stage + 1 : 0;
            double qualifiedCartesianSquared = 0.;
            for (const auto& gradient: solution.fullGradient)
                qualifiedCartesianSquared +=
                    metric.roots().cwiseProduct(gradient).squaredNorm();
            report["full_cartesian_gradient_norm_Ha_Bohr"] =
                std::sqrt(qualifiedCartesianSquared);
            double spread = 0;
            for (const auto& point: folded)
                spread = std::max(spread, (point - folded.front()).norm());
            if (!(spread > 1e-6) ||
                !(solution.action < options.duration * barrier))
                throw std::runtime_error(
                    "A noncollapsed instanton below the static saddle action "
                    "is required");
            Json cooling = searchProfile();
            cooling.update({{"temperature_K", current},
                            {"full_force", solution.fullForce},
                            {"accepted_steps", stageAccepted},
                            {"action_relative_to_reactant", solution.action}});
            report["cooling"].push_back(cooling);
        }
        report.update(searchProfile());
        report.update(store->accounting());
        report["converged"] = true;
        report["native_path_calls"] = store->calls() - referenceCalls;
        report["native_path_analytic_hessian_calls"] =
            store->hessianCalls() - referenceHessians;
        if (learned) {
            report["gp_fits"] = learned->fits();
            report["gp_fit_seconds"] = learned->fitSeconds();
            report["gp_search_hessians"] = learned->searchHessians();
            report["gp_reference_search_hessians"] =
                learned->referenceSearchHessians();
            report["gp_native_curvature_reference"] =
                learned->hasSearchCurvatureReference();
            report["gp_owned_observations"] = model->observations();
        }
        writeJson(output / "native-path.json", report);
        const auto callsBeforePrefactor = store->calls(),
                   hessiansBeforePrefactor = store->hessianCalls();
        const auto prefactorStart = std::chrono::steady_clock::now();
        std::vector<V> halfPhysical(solution.physicalPath.begin(),
                                    solution.physicalPath.begin() + half);
        const auto finalNative = store->batch(halfPhysical, true, false);
        std::vector<M> hessians;
        std::vector<PotentialEvaluation> values;
        for (std::size_t node = 0; node < nodes; ++node) {
            const auto index = node < half ? node : nodes - 1 - node;
            hessians.push_back(finalNative[index].hessian);
            values.push_back(finalNative[index].value);
        }
        const double beta = 1 / (boltzmannHaPerK * temperature),
                     h = beta / nodes;
        double action = 0, force = 0;
        for (std::size_t node = 0; node < nodes; ++node) {
            const auto next = (node + 1) % nodes,
                       previous = (node + nodes - 1) % nodes;
            const V residual = metric.gradient(values[node].gradient) +
                               (2 * solution.path[node] -
                                solution.path[previous] - solution.path[next]) /
                                   (h * h);
            force = std::max(force, residual.norm());
            action +=
                h * (values[node].energy - minimum.energy) +
                (solution.path[next] - solution.path[node]).squaredNorm() /
                    (2 * h);
        }
        report["fresh_prefactor_full_force"] = force;
        report["action_relative_to_reactant"] = action;
        report["native_prefactor_calls"] =
            store->calls() - callsBeforePrefactor;
        report["native_prefactor_analytic_hessian_calls"] =
            store->hessianCalls() - hessiansBeforePrefactor;
        if (force > forceTolerance) {
            report["converged"] = false;
            throw std::runtime_error(
                "Native analytic-Hessian returns do not reproduce path "
                "stationarity");
        }
        const auto fluctuations = molecularBlockFluctuations(
            solution.physicalPath, minimum.masses, hessians, beta);
        const double logRate = molecularBlockLogUnimolecularRate(
            fluctuations, minimum.eigenvalues,
            molecularLogInertiaDeterminant(minimum.molecule.positions,
                                           minimum.masses),
            action, nodes, beta);
        const double ratePs = std::exp(logRate - std::log(atomicTimePs));
        if (!(ratePs > 0) || !std::isfinite(ratePs))
            throw std::runtime_error(
                "The absolute molecular rate is not representable as a "
                "positive finite number");
        report.update(
            {{"native_rate_computed", true},
             {"rate_ps_inverse", ratePs},
             {"log_rate_atomic_units", logRate},
             {"log_rate_ps_inverse", logRate - std::log(atomicTimePs)},
             {"nonphase_negative_modes",
              fluctuations.determinant.inertia.negative},
             {"phase_equation_residual", fluctuations.phaseEquationResidual},
             {"phase_rayleigh", fluctuations.phaseRayleigh},
             {"log_vibrational_partition",
              fluctuations.logVibrationalPartition},
             {"prefactor_seconds",
              std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                            prefactorStart)
                  .count()}});
        report.update(store->accounting());
        report["total_seconds"] = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - start)
                                      .count();
        writeJson(output / "native-path.json", report);
        std::cout << report.dump(2) << '\n';
        return 0;
    } catch (const std::exception& error) {
        report["failure"] = error.what();
        report["native_rate_computed"] = false;
        if (store) {
            report.update(store->accounting());
        }
        report["total_seconds"] = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - start)
                                      .count();
        if (outputCreated) {
            try {
                writeJson(output / "native-path.json", report);
            } catch (...) {
            }
        }
        std::cerr << error.what() << '\n';
        return 1;
    }
}
