// SPDX-License-Identifier: MIT
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <numbers>
#include <optional>

#include "MolecularStationarity.h"
#include "PathHessianResidualGP.h"
#include "ReadconMolecules.h"
#include "gpr/potentials/CbeMethaneOracle.h"
#include "gpr/quantum/AmplitudeContinuation.h"
#include "gpr/quantum/GPLineIntegralNEB.h"
#include "gpr/quantum/MolecularBlockRate.h"
#include "gpr/quantum/MolecularRingRate.h"
#include "gpr/quantum/NativeGPPath.h"
#include "gpr/quantum/ReflectedPotentialPath.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

static std::vector<M> molecularLogRateHessianGradients(
    const std::vector<V>& positions, const V& masses,
    const std::vector<M>& physicalHessians, double beta)
{
    const std::size_t n = positions.size();
    const Eigen::Index d = masses.size(), nd = n * d;
    if (n < 4 || n % 2 || physicalHessians.size() != n || d < 9 || d % 3 ||
        !(beta > 0) || !std::isfinite(beta))
        throw std::invalid_argument(
            "Rate sensitivity requires a finite even molecular ring and "
            "Hessians");
    const double h = beta / n;
    const V roots = masses.array().sqrt(), inverse = roots.cwiseInverse();
    V stacked(nd), stackMass(nd), phase(nd);
    std::vector<M> curvatures;
    curvatures.reserve(n);
    std::vector<gaussian::Segment> links;
    links.reserve(n);
    for (std::size_t j = 0; j < n; ++j) {
        if (positions[j].size() != d || physicalHessians[j].rows() != d ||
            physicalHessians[j].cols() != d || !positions[j].allFinite() ||
            !physicalHessians[j].allFinite())
            throw std::invalid_argument(
                "Rate sensitivity received inconsistent molecular ring data");
        const M curvature =
            inverse.asDiagonal() *
            (.5 * (physicalHessians[j] + physicalHessians[j].transpose())) *
            inverse.asDiagonal();
        curvatures.push_back(curvature);
        stacked.segment(j * d, d) = positions[j];
        stackMass.segment(j * d, d) = masses;
    }
    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t next = (j + 1) % n;
        gaussian::Segment link;
        link.A = M::Identity(d, d) / h + .5 * h * curvatures[j];
        link.rightA = M::Identity(d, d) / h + .5 * h * curvatures[next];
        link.L = M::Identity(d, d) / h;
        link.logDetL = -d * std::log(h);
        link.duration = h;
        link.minimumCausticDistance = std::numeric_limits<double>::infinity();
        links.push_back(std::move(link));
    }
    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t next = (j + 1) % n, previous = (j + n - 1) % n;
        phase.segment(j * d, d) =
            roots.cwiseProduct(positions[next] - positions[previous]);
    }
    const M rigid = molecularRigidModes(stacked, stackMass);
    if (rigid.cols() != 6)
        throw std::domain_error(
            "Rate sensitivity requires six molecular rigid modes");
    for (int repeat = 0; repeat < 2; ++repeat)
        phase -= rigid * (rigid.transpose() * phase);
    if (!(phase.norm() > 0))
        throw std::domain_error(
            "Rate sensitivity requires a resolved ring phase");
    phase.normalize();
    M normals(nd, 7);
    normals.leftCols(6) = rigid;
    normals.col(6) = phase;
    const auto projected = gaussian::restrictedTraceInverseDiagonalBlocks(
        links, normals, M::Identity(d, d));
    if (projected.blocks.size() != n)
        throw std::runtime_error(
            "Restricted inverse returned the wrong bead count");
    std::vector<M> gradients;
    gradients.reserve(n);
    for (const M& block: projected.blocks) {
        M gradient =
            -.5 * h * inverse.asDiagonal() * block * inverse.asDiagonal();
        gradients.push_back(.5 * (gradient + gradient.transpose()));
    }
    return gradients;
}

int main(int argc, char** argv)
{
    try {
        if (argc < 8 || argc > 23)
            throw std::invalid_argument(
                "Expected CBE-library readcon-library geometry temperature "
                "nodes new-output-directory amplitude-bohr "
                "[mass-force-tolerance] [compare|block] "
                "[native|gpridge|saddle-hessian] [GP-fit-sites] "
                "[readcon|author-2025] [native-probe-contraction] "
                "[dense|sparse] [native-jacobian-refinement=true|false] "
                "[reflected|amplitude|amplitude-direct] [initial-ring.json] "
                "[first|highest-energy-frame] [gp-prefactor=true|false] "
                "[Hessian-fit-sites] [full|online Hessian acquisition] "
                "[full-native reference kappa]");
        const std::string prefactorMethod = argc >= 10 ? argv[9] : "compare";
        const std::string searchMethod = argc >= 11 ? argv[10] : "native";
        const std::size_t fitSites = argc >= 12 ? std::stoul(argv[11]) : 24;
        const std::string massConvention = argc >= 13 ? argv[12] : "readcon";
        const double probeContraction = argc >= 14 ? std::stod(argv[13]) : 0.;
        const std::string searchAlgebra = argc >= 15 ? argv[14] : "dense";
        const std::string nativeJacobianRefinement =
            argc >= 16 ? argv[15] : "true";
        const std::string pathChart = argc >= 17 ? argv[16] : "reflected";
        const std::string initialRingFile = argc >= 18 ? argv[17] : "";
        const std::string saddleGuess = argc >= 19 ? argv[18] : "first";
        const std::string gpPrefactorOption = argc >= 20 ? argv[19] : "false";
        const std::size_t residualHessianSites =
            argc >= 21 ? std::stoul(argv[20]) : 20;
        const std::string hessianAcquisition = argc >= 22 ? argv[21] : "full";
        const double nativeReferenceKappa =
            argc >= 23 ? std::stod(argv[22]) : 0.;
        const bool gpPrefactor = gpPrefactorOption == "true";
        const bool onlineHessianAcquisition = hessianAcquisition == "online";
        if (hessianAcquisition != "full" && !onlineHessianAcquisition)
            throw std::invalid_argument(
                "Hessian acquisition mode must be full or online");
        if (onlineHessianAcquisition &&
            (!gpPrefactor || searchMethod != "gpridge" ||
             !(nativeReferenceKappa > 0) ||
             !std::isfinite(nativeReferenceKappa)))
            throw std::invalid_argument(
                "Online Hessian acquisition requires a GPridge fit and a "
                "positive full-native reference kappa");
        if (gpPrefactorOption != "true" && gpPrefactorOption != "false")
            throw std::invalid_argument(
                "GP Hessian prefactor must be explicitly true or false");
        if (gpPrefactor && searchMethod != "gpridge")
            throw std::invalid_argument(
                "GP Hessian prefactors require the fitted GPridge search "
                "model");
        if (saddleGuess != "first" && saddleGuess != "highest-energy-frame")
            throw std::invalid_argument(
                "Saddle guess must be first or highest-energy-frame");
        if (nativeJacobianRefinement != "true" &&
            nativeJacobianRefinement != "false")
            throw std::invalid_argument(
                "Native Jacobian refinement must be explicitly true or false");
        if (searchMethod == "native" && nativeJacobianRefinement == "false")
            throw std::invalid_argument(
                "Native Jacobian refinement is a surrogate search option");
        if (pathChart != "reflected" && pathChart != "amplitude" &&
            pathChart != "amplitude-direct")
            throw std::invalid_argument(
                "Path chart must be explicitly reflected, amplitude, or "
                "amplitude-direct");
        const bool amplitudeChart = pathChart != "reflected";
        if (searchAlgebra != "dense" && searchAlgebra != "sparse")
            throw std::invalid_argument(
                "Explicit dense or sparse search algebra required");
        if (searchAlgebra == "sparse" && searchMethod == "native")
            throw std::invalid_argument(
                "Sparse search algebra requires search-curvature refinement");
        if (!(probeContraction >= 0 && probeContraction < 1) ||
            !std::isfinite(probeContraction) ||
            (searchMethod == "native" && probeContraction > 0))
            throw std::invalid_argument(
                "A finite probe contraction in [0,1) requires search-curvature "
                "refinement");
        if (massConvention != "readcon" && massConvention != "author-2025")
            throw std::invalid_argument(
                "Explicit readcon or author-2025 mass convention required");
        if (searchMethod != "native" && searchMethod != "gpridge" &&
            searchMethod != "saddle-hessian")
            throw std::invalid_argument(
                "Explicit native, gpridge or saddle-hessian search required");
        if (prefactorMethod != "compare" && prefactorMethod != "block")
            throw std::invalid_argument(
                "Explicit compare or block prefactor method required");
        const double temperature = std::stod(argv[4]),
                     amplitude = std::stod(argv[7]);
        const std::size_t n = std::stoul(argv[5]);
        if (!(temperature > 0) || n < 8 || n % 2 || !(amplitude > 0))
            throw std::invalid_argument(
                "Positive temperature/amplitude and even node count at least "
                "eight required");
        const std::filesystem::path output = argv[6];
        if (!std::filesystem::create_directory(output))
            throw std::invalid_argument(
                "New benchmark output directory required");
        auto frames = bench::readMolecules(argv[2], argv[3], 1 / .529177210903);
        for (const auto& frame: frames)
            if (frame.numbers != std::vector<int>{1, 6, 1, 1, 1, 1} ||
                frame.positions.size() != 18 || !frame.positions.allFinite())
                throw std::invalid_argument(
                    "CBE requires finite native H,C,H,H,H,H molecular frames");
        gpr::potentials::CbeMethaneOracle oracle(argv[1]);
        std::size_t saddleGuessFrame = 0;
        if (saddleGuess == "highest-energy-frame") {
            double highestEnergy = -std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < frames.size(); ++j) {
                const double energy = oracle.energy(frames[j].positions);
                if (energy > highestEnergy) {
                    highestEnergy = energy;
                    saddleGuessFrame = j;
                }
            }
        }
        const auto& molecule = frames.at(saddleGuessFrame);
        const bool authorConstants = massConvention == "author-2025";
        const double amu = authorConstants ? 1822.8885 : 1822.888486209;
        const double kb = authorConstants ? 3.1668152e-6 : 3.166811563455557e-6;
        V atomicMasses = molecule.masses;
        if (authorConstants)
            for (std::size_t atom = 0; atom < molecule.numbers.size(); ++atom)
                atomicMasses.segment<3>(3 * atom).setConstant(
                    molecule.numbers[atom] == 6 ? 12.0107 : 1.00794);
        const V masses = amu * atomicMasses;
        const nlohmann::json constants{
            {"mass_convention", massConvention},
            {"amu_in_electron_masses", amu},
            {"boltzmann_Ha_per_K", kb},
            {"masses_amu",
             std::vector<double>(atomicMasses.data(),
                                 atomicMasses.data() + atomicMasses.size())},
            {"masses_electron",
             std::vector<double>(masses.data(), masses.data() + masses.size())},
            {"source",
             authorConstants
                 ? "https://github.com/Phyzch/i-pi-GPR-LINEB/blob/"
                   "22125fd06dba5217d75942056fbd5af32f626098/i-pi/ipi/utils/"
                   "units.py"
                 : "readcon input masses and benchmark atomic-unit constants"}};
        PathPotential native;
        std::vector<V> referencePositions;
        std::vector<PotentialEvaluation> referenceValues;
        bool retainReference = true;
        native.evaluate = [&](const V& x) {
            auto value = oracle.evaluate(x);
            if (retainReference) {
                referencePositions.push_back(x);
                referenceValues.push_back(value);
            }
            return value;
        };
        native.hessian = [&](const V& x) {
            return bench::nativeForceHessian(x, native);
        };
        const auto start = std::chrono::steady_clock::now();
        const auto saddle = bench::refineMolecularStationaryPoint(
            molecule.positions, masses, native);
        retainReference = false;
        auto save = [&](const std::string& name, const nlohmann::json& data) {
            std::ofstream file(output / name);
            file << data.dump(2) << '\n';
            if (!file)
                throw std::runtime_error(
                    "Cannot retain molecular benchmark record");
        };
        save("constants.json", constants);
        nlohmann::json referenceSamples = nlohmann::json::array();
        for (std::size_t j = 0; j < referencePositions.size(); ++j)
            referenceSamples.push_back(
                {{"positions_bohr",
                  std::vector<double>(referencePositions[j].data(),
                                      referencePositions[j].data() +
                                          referencePositions[j].size())},
                 {"energy_Ha", referenceValues[j].energy},
                 {"gradient_Ha_Bohr",
                  std::vector<double>(
                      referenceValues[j].gradient.data(),
                      referenceValues[j].gradient.data() +
                          referenceValues[j].gradient.size())}});
        save("reference-observations.json",
             {{"constants", constants}, {"native_samples", referenceSamples}});
        save("saddle.json",
             {{"constants", constants},
              {"initial_geometry_file", argv[3]},
              {"initial_geometry_frame", saddleGuessFrame},
              {"saddle_guess_selection", saddleGuess},
              {"converged", saddle.converged},
              {"failure", saddle.failure},
              {"energy_Ha", saddle.energy},
              {"gradient_norm_Ha_Bohr", saddle.gradient.norm()},
              {"iterations", saddle.iterations},
              {"positions_bohr",
               std::vector<double>(saddle.x.data(),
                                   saddle.x.data() + saddle.x.size())},
              {"mass_eigenvalues",
               std::vector<double>(saddle.internalEigenvalues.data(),
                                   saddle.internalEigenvalues.data() +
                                       saddle.internalEigenvalues.size())},
              {"gradient_calls", oracle.gradientCalls()},
              {"energy_calls", oracle.energyCalls()}});
        if (!saddle.converged) throw std::runtime_error(saddle.failure);
        if ((saddle.internalEigenvalues.array() < 0).count() != 1)
            throw std::runtime_error(
                "Native molecular reference must have index one");
        const double duration = 1 / (kb * temperature);
        const double crossover = std::sqrt(-saddle.internalEigenvalues[0]) /
                                 (2 * std::numbers::pi * kb);
        if (temperature >= crossover)
            throw std::invalid_argument(
                "Native temperature must lie below the measured crossover");
        const auto referenceGradientCalls = oracle.gradientCalls(),
                   referenceEnergyCalls = oracle.energyCalls();
        const double referenceSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
        const auto pathStart = std::chrono::steady_clock::now();
        MassMetric metric(masses, saddle.x);
        const V direction = saddle.internalModes.col(0);
        std::unique_ptr<LineIntegralGPModel> gp;
        std::unique_ptr<NativeGPPath<LineIntegralGPModel>> learned;
        PathPotential searchPotential = native;
        std::size_t referenceObservationsAdded = 0, constantSearchHessians = 0;
        const M saddlePhysicalHessian = metric.roots().asDiagonal() *
                                        saddle.massHessian *
                                        metric.roots().asDiagonal();
        if (searchMethod == "gpridge") {
            gpr::AtomsConfiguration configuration;
            configuration.atoms_mov.type.resize(1, 6);
            configuration.atoms_mov.type << 0, 1, 0, 0, 0, 0;
            configuration.atoms_froz_active.type.resize(1, 0);
            configuration.atoms_froz_active.positions.resize(1, 0);
            configuration.pairtype.resize(2, 2);
            configuration.pairtype << 0, 1, 1, -1;
            configuration.n_pt = 2;
            configuration.cell[0] = configuration.cell[4] =
                configuration.cell[8] = 100.;
            gpr::InputParameters parameters;
            parameters.sigma2.value = 1e-14;
            parameters.jitter_sigma2.value = 1e-14;
            parameters.magnSigma2.value = 1.;
            parameters.max_iter.value = 100;
            parameters.report_level.value = 0;
            parameters.optimization_alg.value = "MAP_LBFGS_opt";
            gp = std::make_unique<LineIntegralGPModel>(parameters,
                                                       configuration, metric);
            std::vector<V> weightedPositions;
            std::vector<PotentialEvaluation> weightedValues;
            for (std::size_t j = 0; j < referencePositions.size(); ++j) {
                weightedPositions.push_back(
                    metric.weighted(referencePositions[j]));
                weightedValues.push_back(
                    {referenceValues[j].energy,
                     metric.gradient(referenceValues[j].gradient)});
            }
            referenceObservationsAdded =
                gp->addObservations(weightedPositions, weightedValues);
            learned = std::make_unique<NativeGPPath<LineIntegralGPModel>>(
                *gp, metric, native, fitSites, fitSites / 2);
            learned->calibrateSearchCurvature(saddle.x, saddlePhysicalHessian);
            searchPotential = learned->potential();
        } else if (searchMethod == "saddle-hessian") {
            searchPotential.searchHessian = [&](const V& x) -> M {
                if (x.size() != saddle.x.size() || !x.allFinite())
                    throw std::invalid_argument(
                        "Finite compatible search coordinates required");
                ++constantSearchHessians;
                return saddlePhysicalHessian;
            };
        }
        const M rigid = bench::molecularRigidModes(saddle.x, masses);
        const auto r = rigid.cols();
        const double physicalScale =
            direction.cwiseQuotient(metric.roots()).cwiseAbs().maxCoeff();
        std::vector<V> initial;
        PathConstraints constraints;
        constraints.target = V::Zero(r + 2);
        for (std::size_t j = 0; j < n; ++j) {
            const double angle = 2 * std::numbers::pi * j / n;
            initial.push_back((amplitude / physicalScale) * std::cos(angle) *
                              direction);
            M normals = M::Zero(masses.size(), r + 2);
            normals.leftCols(r) = rigid / std::sqrt(double(n));
            normals.col(r) = std::sin(angle) * direction / std::sqrt(n / 2.);
            normals.col(r + 1) =
                std::cos(angle) * direction / std::sqrt(n / 2.);
            constraints.normals.push_back(normals);
            constraints.target += normals.transpose() * initial.back();
        }
        std::optional<std::size_t> initialRingSourceNodes;
        bool initialRingResampled = false;
        if (!initialRingFile.empty()) {
            std::ifstream input(initialRingFile);
            if (!input)
                throw std::runtime_error("Cannot open initial ring JSON");
            nlohmann::json seed;
            input >> seed;
            const auto& positions = seed.at("positions_bohr");
            if (positions.size() < 2)
                throw std::invalid_argument(
                    "Initial ring seed needs at least two positions");
            std::vector<V> seedPositions;
            seedPositions.reserve(positions.size());
            for (const auto& row: positions) {
                const auto values = row.get<std::vector<double>>();
                if (values.size() !=
                    static_cast<std::size_t>(metric.dimension()))
                    throw std::invalid_argument(
                        "Initial ring coordinate count differs from the "
                        "molecule");
                seedPositions.emplace_back(
                    Eigen::Map<const V>(values.data(), values.size()));
            }
            for (std::size_t j = 0; j < n; ++j) {
                const double sourceCoordinate =
                    double(j) * double(seedPositions.size()) / double(n);
                const auto left =
                    static_cast<std::size_t>(std::floor(sourceCoordinate));
                const auto right = (left + 1) % seedPositions.size();
                const double fraction = sourceCoordinate - double(left);
                initial[j] =
                    metric.weighted((1. - fraction) * seedPositions[left] +
                                    fraction * seedPositions[right]);
            }
            constraints.target.setZero();
            for (std::size_t j = 0; j < n; ++j)
                constraints.target +=
                    constraints.normals[j].transpose() * initial[j];
            initialRingSourceNodes = seedPositions.size();
            initialRingResampled = seedPositions.size() != n;
        }
        const std::vector<V> amplitudeSeed = initial;
        AmplitudeContinuationOptions options;
        options.path.duration = duration;
        options.path.energyShift = saddle.energy;
        options.path.forceTolerance = argc >= 9 ? std::stod(argv[8]) : 5e-8;
        options.path.maximumIterations = 100;
        options.path.maximumStep = 10.;
        options.path.constraintTolerance = 1e-9;
        options.path.linearTolerance = 1e-7;
        options.maximumSamples = 20;
        options.path.nativeJacobianRefinement =
            searchMethod != "native" && nativeJacobianRefinement == "true";
        options.path.nativeJacobianProbeContraction = probeContraction;
        ReflectedSearchCache searchCache;
        searchCache.useSparseSolver(searchAlgebra == "sparse");
        AffinePathBoundary cyclicBoundary;
        cyclicBoundary.twist =
            M::Identity(metric.dimension(), metric.dimension());
        cyclicBoundary.offset = V::Zero(metric.dimension());
        auto appendSearchProfile = [&](nlohmann::json& record) {
            record["native_probe_contraction"] = probeContraction;
            record["search_algebra"] = searchAlgebra;
            if (options.path.nativeJacobianRefinement) {
                record["search_factorizations"] = searchCache.factorizations();
                record["search_sparse_factorizations"] =
                    searchCache.sparseFactorizations();
                record["search_sparse_dense_fallbacks"] =
                    searchCache.sparseDenseFallbacks();
                record["search_sparse_factor_active"] =
                    searchCache.usingSparseSolver();
                record["search_sparse_fallback_reason"] =
                    searchCache.sparseFallbackReason();
                record["search_equation_residual_checks"] =
                    searchCache.searchResidualChecks();
                record["search_equation_residual_seconds"] =
                    searchCache.searchResidualCheckSeconds();
                record["search_matrix_reuses"] = searchCache.reuses();
                record["search_kkt_solves"] = searchCache.solves();
                record["search_merit_solves"] = searchCache.meritSolves();
                record["search_matrix_assembly_seconds"] =
                    searchCache.assemblySeconds();
                record["search_factorization_seconds"] =
                    searchCache.factorizationSeconds();
                record["search_solve_seconds"] = searchCache.solveSeconds();
                record["search_merit_algebra_seconds"] =
                    searchCache.meritAlgebraSeconds();
                record["native_search_probes"] = searchCache.probes();
                record["native_search_probes_accepted"] =
                    searchCache.acceptedProbes();
                record["native_search_probes_reused"] =
                    searchCache.reusedProbes();
            }
            if (learned) {
                record["gp_fit_seconds"] = learned->fitSeconds();
                record["gp_native_callback_seconds"] =
                    learned->nativeCallbackSeconds();
                record["gp_observation_seconds"] =
                    learned->observationSeconds();
                record["gp_observation_identity_comparisons"] =
                    gp->observationIdentityComparisons();
                record["gp_search_curvature_seconds"] =
                    learned->searchCurvatureSeconds();
                record["gp_curvature_preparation_seconds"] =
                    learned->curvaturePreparationSeconds();
                record["gp_curvature_application_seconds"] =
                    learned->curvatureApplicationSeconds();
            }
            record["search_profile_scope"] =
                "cumulative path search; excludes physical prefactor";
            record["search_timer_overlap"] =
                "matrix assembly includes GP fits and curvature; preparation "
                "and application are components of GP curvature; search solve "
                "includes original-matrix residual checks and any "
                "solve-triggered dense fallback";
        };
        const double startTemperature =
            pathChart == "amplitude-direct"
                ? temperature
                : std::min(temperature >= 300. ? temperature
                                               : std::min(300., .9 * crossover),
                           crossover);
        std::vector<double> temperatures{startTemperature};
        while (temperatures.back() > temperature) {
            const double current = temperatures.back();
            const double coolingStep =
                amplitudeChart ? 10. : (current > 200. ? 25. : 10.);
            temperatures.push_back(
                std::max(temperature, current - coolingStep));
        }
        AmplitudeContinuationResult result;
        nlohmann::json cooling = nlohmann::json::array();
        bool hasConvergedAmplitudePath = false;
        double actualTemperature = startTemperature;
        bool reflected = false;
        std::size_t temperatureIndex = 0;
        while (temperatureIndex < temperatures.size()) {
            const double current = temperatures[temperatureIndex];
            actualTemperature = current;
            options.path.duration = 1 / (kb * current);
            constraints.target.setZero();
            for (std::size_t j = 0; j < n; ++j)
                constraints.target +=
                    constraints.normals[j].transpose() * initial[j];
            if (amplitudeChart) {
                result = continuePotentialPathAmplitude(
                    initial, metric, searchPotential, cyclicBoundary,
                    constraints, options);
                if (!result.converged && hasConvergedAmplitudePath) {
                    initial = amplitudeSeed;
                    constraints.target.setZero();
                    for (std::size_t j = 0; j < n; ++j)
                        constraints.target +=
                            constraints.normals[j].transpose() * initial[j];
                    result = continuePotentialPathAmplitude(
                        initial, metric, searchPotential, cyclicBoundary,
                        constraints, options);
                }
            } else {
                const std::size_t half = n / 2;
                std::vector<V> folded;
                V stacked(half * 18), stackMass(half * 18);
                for (std::size_t j = 0; j < half; ++j) {
                    folded.push_back(
                        reflected ? initial[j]
                                  : V(.5 * (initial[j] + initial[j + 1])));
                    stacked.segment(18 * j, 18) =
                        metric.physical(folded.back());
                    stackMass.segment(18 * j, 18) = masses;
                }
                const M generators = molecularRigidModes(stacked, stackMass);
                PathConstraints gauge;
                gauge.target = V::Zero(generators.cols());
                for (std::size_t j = 0; j < half; ++j) {
                    gauge.normals.push_back(generators.middleRows(18 * j, 18));
                    gauge.target +=
                        gauge.normals.back().transpose() * folded[j];
                }
                auto path = optimizeReflectedPotentialPath(
                    folded, metric, searchPotential, gauge, options.path,
                    &searchCache);
                result = AmplitudeContinuationResult{};
                result.converged = path.converged;
                result.failure = path.failure;
                AmplitudeSample sample;
                sample.path = std::move(path);
                result.samples.push_back(std::move(sample));
                reflected = true;
            }
            nlohmann::json point{
                {"temperature_K", current},
                {"converged", result.converged},
                {"failure", result.failure},
                {"path_chart", amplitudeChart
                                   ? "full-ring amplitude continuation"
                                   : "time-reflected half ring"},
                {"native_gradient_calls",
                 oracle.gradientCalls() - referenceGradientCalls}};
            if (!result.samples.empty()) {
                const auto& solution = result.solution();
                point["full_force"] = solution.fullForce;
                point["iterations"] = solution.iterations;
                point["accepted_steps"] = solution.acceptedSteps;
                point["evaluations"] = solution.evaluations;
                point["hessian_evaluations"] = solution.hessianEvaluations;
                point["search_hessian_evaluations"] =
                    solution.searchHessianEvaluations;
            }
            appendSearchProfile(point);
            cooling.push_back(point);
            save("cooling.json", cooling);
            if (!result.converged) {
                if (amplitudeChart && temperatureIndex > 0) {
                    const double previous = temperatures[temperatureIndex - 1];
                    const double step = previous - current;
                    if (step > 0.25) {
                        temperatures.insert(
                            temperatures.begin() + temperatureIndex, current);
                        temperatures[temperatureIndex] = current + 0.5 * step;
                        continue;
                    }
                }
                break;
            }
            initial = result.solution().path;
            if (amplitudeChart) hasConvergedAmplitudePath = true;
            if (pathChart == "reflected") options.upperFactor = 1.25;
            ++temperatureIndex;
        }
        nlohmann::json samples = nlohmann::json::array();
        for (const auto& sample: result.samples)
            samples.push_back(
                {{"coordinate", sample.coordinate},
                 {"full_force", sample.path.fullForce},
                 {"conditional_force", sample.path.conditionalForce},
                 {"action_over_hbar", sample.path.actionOverHbar},
                 {"failure", sample.path.failure},
                 {"evaluations", sample.path.evaluations},
                 {"hessian_evaluations", sample.path.hessianEvaluations},
                 {"search_hessian_evaluations",
                  sample.path.searchHessianEvaluations},
                 {"iterations", sample.path.iterations},
                 {"accepted_steps", sample.path.acceptedSteps},
                 {"normal_forces",
                  std::vector<double>(sample.path.normalForces.data(),
                                      sample.path.normalForces.data() +
                                          sample.path.normalForces.size())}});
        nlohmann::json report{
            {"constants", constants},
            {"temperature_K", temperature},
            {"nodes", n},
            {"crossover_K", crossover},
            {"actual_temperature_K", actualTemperature},
            {"cooling", cooling},
            {"initial_ring_json", initialRingFile},
            {"mass_force_tolerance", options.path.forceTolerance},
            {"converged", result.converged},
            {"failure", result.failure},
            {"samples", samples},
            {"native_rate_computed", false},
            {"native_path_gradient_calls",
             oracle.gradientCalls() - referenceGradientCalls},
            {"native_path_energy_calls",
             oracle.energyCalls() - referenceEnergyCalls},
            {"reference_gradient_calls", referenceGradientCalls},
            {"reference_energy_calls", referenceEnergyCalls},
            {"reference_native_samples_retained", referencePositions.size()},
            {"reference_seconds", referenceSeconds},
            {"path_seconds", std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - pathStart)
                                 .count()},
            {"seconds", std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - start)
                            .count()}};
        if (initialRingSourceNodes) {
            report["initial_ring_source_nodes"] = *initialRingSourceNodes;
            report["initial_ring_resampled"] = initialRingResampled;
        }
        if (!result.samples.empty()) {
            const auto& solution = result.solution();
            report["full_force"] = solution.fullForce;
            report["action_relative_to_saddle"] = solution.action;
            report["selected"] = result.selected;
            nlohmann::json ring = nlohmann::json::array();
            for (const auto& x: solution.physicalPath)
                ring.push_back(
                    std::vector<double>(x.data(), x.data() + x.size()));
            save("ring.json",
                 {{"constants", constants},
                  {"positions_bohr", ring},
                  {"atom_order", molecule.numbers},
                  {"masses_electron",
                   std::vector<double>(masses.data(),
                                       masses.data() + masses.size())}});
        }
        appendSearchProfile(report);
        report["native_tunneling_factor_computed"] = false;
        report["search_method"] = searchMethod;
        report["native_jacobian_refinement"] =
            options.path.nativeJacobianRefinement;
        report["native_jacobian_refinement_mode"] = nativeJacobianRefinement;
        report["search_curvature_model"] =
            searchMethod == "native" ? "native physical Hessian"
            : searchMethod == "saddle-hessian"
                ? "retained native saddle Hessian"
                : "retained native saddle Hessian plus GP curvature difference";
        if (searchMethod == "saddle-hessian")
            report["constant_search_hessians"] = constantSearchHessians;
        if (learned) {
            report["gp_fit_sites_limit"] = fitSites;
            report["gp_reserved_history_sites"] = fitSites / 2;
            report["gp_reference_observations_added"] =
                referenceObservationsAdded;
            report["gp_fits"] = learned->fits();
            report["gp_fit_seconds"] = learned->fitSeconds();
            report["gp_search_hessians"] = learned->searchHessians();
            report["gp_reference_search_hessians"] =
                learned->referenceSearchHessians();
            report["gp_native_curvature_reference"] =
                learned->hasSearchCurvatureReference();
            report["gp_owned_observations"] = gp->observations();
            report["gp_fit_observations"] = gp->fittedObservations();
            report["gp_hyperparameters_converged"] =
                gp->hyperparametersConverged();
        }
        report["native_block_tunneling_factor_computed"] = false;
        report["prefactor_method"] = prefactorMethod;
        if (result.converged) {
            const auto pathCalls = oracle.gradientCalls();
            const auto fluctuationStart = std::chrono::steady_clock::now();
            try {
                const auto& solution = result.solution();
                std::vector<M> hessians;
                double nativeHessianSeconds = 0.;
                if (onlineHessianAcquisition)
                    hessians.assign(
                        solution.physicalPath.size(),
                        M::Zero(metric.dimension(), metric.dimension()));
                else
                    for (const auto& x: solution.physicalPath) {
                        const auto hessianStart =
                            std::chrono::steady_clock::now();
                        hessians.push_back(native.hessian(x));
                        nativeHessianSeconds +=
                            std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - hessianStart)
                                .count();
                    }
                report["native_physical_hessian_evaluations"] =
                    onlineHessianAcquisition ? 0 : hessians.size();
                report["native_physical_hessian_seconds"] =
                    nativeHessianSeconds;
                report["hessian_acquisition_mode"] = hessianAcquisition;
                if (onlineHessianAcquisition)
                    report["full_native_reference_kappa"] =
                        nativeReferenceKappa;
                std::optional<double> denseLogKappa;
                if (!onlineHessianAcquisition) {
                    if (prefactorMethod == "compare") {
                        const auto denseStart =
                            std::chrono::steady_clock::now();
                        const auto fluctuations = molecularRingFluctuations(
                            solution.physicalPath, masses, hessians, duration);
                        report["dense_prefactor_seconds"] =
                            std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - denseStart)
                                .count();
                        const double logKappa = molecularLogTunnelingFactor(
                            fluctuations, saddle.internalEigenvalues,
                            molecularLogInertiaDeterminant(saddle.x, masses),
                            solution.actionOverHbar, duration);
                        const double kappa = std::exp(logKappa);
                        denseLogKappa = logKappa;
                        if (!std::isfinite(kappa))
                            throw std::runtime_error(
                                "Native tunneling factor is nonfinite");
                        report["native_tunneling_factor_computed"] = true;
                        report["kappa"] = kappa;
                        report["log_kappa"] = logKappa;
                        report["phase_overlap"] = fluctuations.phaseOverlap;
                        report["phase_eigenvalue"] =
                            fluctuations.phaseEigenvalue;
                        report["phase_relative_curvature"] =
                            fluctuations.phaseRelativeCurvature;
                        report["nonphase_negative_modes"] =
                            fluctuations.negativeModes;
                        report["rigid_modes"] = fluctuations.rigidModes;
                        report["log_vibrational_partition"] =
                            fluctuations.logVibrationalPartition;
                        report["log_TST_vibrational_partition"] =
                            molecularLogTstVibrationalPartition(
                                saddle.internalEigenvalues, duration);
                        report["log_ring_inertia_determinant"] =
                            fluctuations.logRotationalInertiaDeterminant;
                        report["log_TST_inertia_determinant"] =
                            molecularLogInertiaDeterminant(saddle.x, masses);
                        report["ring_link_mass_displacement"] =
                            fluctuations.linkMassDisplacement;
                    }
                    const auto blockStart = std::chrono::steady_clock::now();
                    const auto blocks = molecularBlockFluctuations(
                        solution.physicalPath, masses, hessians, duration);
                    const double blockLogKappa =
                        molecularBlockLogTunnelingFactor(
                            blocks, saddle.internalEigenvalues,
                            molecularLogInertiaDeterminant(saddle.x, masses),
                            solution.actionOverHbar, duration);
                    report["block_prefactor_seconds"] =
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - blockStart)
                            .count();
                    report["block_kappa"] = std::exp(blockLogKappa);
                    report["block_phase_equation_residual"] =
                        blocks.phaseEquationResidual;
                    report["block_nonphase_negative_modes"] =
                        blocks.determinant.inertia.negative;
                    if (!std::isfinite(blockLogKappa))
                        throw std::runtime_error(
                            "Nonfinite native block tunneling factor");
                    if (denseLogKappa) {
                        report["block_dense_relative_kappa_difference"] =
                            std::abs(
                                std::expm1(blockLogKappa - *denseLogKappa));
                        if (report["block_dense_relative_kappa_difference"]
                                .get<double>() > 1e-3)
                            throw std::runtime_error(
                                "Block and spectral native prefactors "
                                "disagree");
                    } else {
                        report["kappa"] = std::exp(blockLogKappa);
                        report["log_kappa"] = blockLogKappa;
                        report["nonphase_negative_modes"] =
                            blocks.determinant.inertia.negative;
                        report["rigid_modes"] = 6;
                        report["log_vibrational_partition"] =
                            blocks.logVibrationalPartition;
                        report["log_ring_inertia_determinant"] =
                            blocks.logRotationalInertiaDeterminant;
                        report["ring_link_mass_displacement"] =
                            blocks.linkMassDisplacement;
                        report["native_tunneling_factor_computed"] = true;
                    }
                    report["native_block_tunneling_factor_computed"] = true;
                    std::optional<double> reference;
                    if (temperature == 300.) {
                        if (n == 40) reference = 11.80;
                        if (n == 160) reference = 10.01;
                        if (n == 320) reference = 9.93;
                    }
                    if (temperature == 150.) {
                        if (n == 40) reference = 4.63e5;
                        if (n == 160) reference = 9.54e4;
                        if (n == 320) reference = 8.82e4;
                    }
                    if (reference) {
                        report["published_reference_kappa"] = *reference;
                        report["relative_reference_error"] = std::abs(
                            report["kappa"].get<double>() / (*reference) - 1);
                    }
                }
                if (gpPrefactor) {
                    if (!learned || !searchPotential.searchHessian)
                        throw std::runtime_error(
                            "A fitted GPridge search model is required for the "
                            "GP Hessian prefactor");
                    const auto fitStart = std::chrono::steady_clock::now();
                    const M finalSearchCurvature =
                        searchPotential.searchHessian(
                            solution.physicalPath.back());
                    if (finalSearchCurvature.rows() != metric.dimension() ||
                        finalSearchCurvature.cols() != metric.dimension() ||
                        !finalSearchCurvature.allFinite() ||
                        gp->fittedObservations() == 0)
                        throw std::runtime_error(
                            "GPridge did not retain a fitted model for the "
                            "instanton Hessian prediction");
                    report["gp_hessian_prefactor_fit_seconds"] =
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - fitStart)
                            .count();
                    const auto predictionStart =
                        std::chrono::steady_clock::now();
                    std::vector<M> predictedHessians;
                    predictedHessians.reserve(solution.physicalPath.size());
                    for (const auto& x: solution.physicalPath) {
                        auto action = gp->prepareHessian(metric.weighted(x));
                        if (!action)
                            throw std::runtime_error(
                                "Fitted GPridge model cannot prepare a Hessian "
                                "prediction");
                        M massHessian(metric.dimension(), metric.dimension());
                        for (Eigen::Index axis = 0; axis < metric.dimension();
                             ++axis) {
                            V column;
                            if (!action(V::Unit(metric.dimension(), axis),
                                        column) ||
                                column.size() != metric.dimension() ||
                                !column.allFinite())
                                throw std::runtime_error(
                                    "GPridge Hessian prediction returned an "
                                    "invalid action");
                            massHessian.col(axis) = column;
                        }
                        const M cartesian =
                            metric.roots().asDiagonal() *
                            M(.5 * (massHessian + massHessian.transpose())) *
                            metric.roots().asDiagonal();
                        if (!cartesian.allFinite())
                            throw std::runtime_error(
                                "GPridge Cartesian Hessian prediction is "
                                "nonfinite");
                        predictedHessians.push_back(cartesian);
                    }
                    report["gp_hessian_prediction_seconds"] =
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - predictionStart)
                            .count();
                    std::optional<double> gpReference;
                    if (temperature == 300.) {
                        if (n == 40) gpReference = 11.80;
                        if (n == 160) gpReference = 10.01;
                        if (n == 320) gpReference = 9.93;
                    }
                    if (temperature == 150.) {
                        if (n == 40) gpReference = 4.63e5;
                        if (n == 160) gpReference = 9.54e4;
                        if (n == 320) gpReference = 8.82e4;
                    }
                    try {
                        std::optional<double> gpLogKappa;
                        if (prefactorMethod == "compare") {
                            const auto gpFluctuations =
                                molecularRingFluctuations(
                                    solution.physicalPath, masses,
                                    predictedHessians, duration);
                            gpLogKappa = molecularLogTunnelingFactor(
                                gpFluctuations, saddle.internalEigenvalues,
                                molecularLogInertiaDeterminant(saddle.x,
                                                               masses),
                                solution.actionOverHbar, duration);
                            if (!std::isfinite(*gpLogKappa))
                                throw std::runtime_error(
                                    "GPridge Hessian prefactor is nonfinite");
                        }
                        const auto gpBlocks = molecularBlockFluctuations(
                            solution.physicalPath, masses, predictedHessians,
                            duration);
                        const double gpBlockLogKappa =
                            molecularBlockLogTunnelingFactor(
                                gpBlocks, saddle.internalEigenvalues,
                                molecularLogInertiaDeterminant(saddle.x,
                                                               masses),
                                solution.actionOverHbar, duration);
                        if (!std::isfinite(gpBlockLogKappa))
                            throw std::runtime_error(
                                "GPridge block Hessian prefactor is nonfinite");
                        const double gpKappa = std::exp(gpBlockLogKappa);
                        const double comparisonLogKappa =
                            onlineHessianAcquisition
                                ? std::log(nativeReferenceKappa)
                                : report.at("log_kappa").get<double>();
                        report["gp_hessian_prefactor"] = {
                            {"training_energy_gradient_observations",
                             gp->fittedObservations()},
                            {"training_hessian_observations", 0},
                            {"training_hyperparameters_converged",
                             gp->hyperparametersConverged()},
                            {"predicted_bead_hessians",
                             predictedHessians.size()},
                            {"new_native_calls", 0},
                            {"block_kappa", gpKappa},
                            {"native_kappa_relative_difference",
                             std::abs(std::expm1(gpBlockLogKappa -
                                                 comparisonLogKappa))},
                            {"action_over_hbar", solution.actionOverHbar},
                            {"nonphase_negative_modes",
                             gpBlocks.determinant.inertia.negative},
                            {"phase_equation_residual",
                             gpBlocks.phaseEquationResidual}};
                        if (gpLogKappa) {
                            report["gp_hessian_prefactor"]["dense_kappa"] =
                                std::exp(*gpLogKappa);
                            report["gp_hessian_prefactor"]
                                  ["dense_block_relative_difference"] =
                                      std::abs(std::expm1(gpBlockLogKappa -
                                                          *gpLogKappa));
                        }
                        if (gpReference)
                            report["gp_hessian_prefactor"]
                                  ["published_reference_kappa"] = *gpReference,
    report["gp_hessian_prefactor"]["relative_published_error"] =
                                std::abs(gpKappa / (*gpReference) - 1.);
                    } catch (const std::exception& error) {
                        report["gp_hessian_prefactor_failure"] = error.what();
                    }
                    if (!onlineHessianAcquisition) {
                        const auto sensitivity =
                            molecularLogRateHessianGradients(
                                solution.physicalPath, masses, hessians,
                                duration);
                        std::size_t bead = 0;
                        Eigen::Index axis = 0;
                        double largest = 0., scale = 1.;
                        for (std::size_t j = 0; j < hessians.size(); ++j) {
                            scale = std::max(scale,
                                             hessians[j].cwiseAbs().maxCoeff());
                            for (Eigen::Index a = 0; a < hessians[j].rows();
                                 ++a)
                                if (std::abs(sensitivity[j](a, a)) > largest) {
                                    largest = std::abs(sensitivity[j](a, a));
                                    bead = j;
                                    axis = a;
                                }
                        }
                        nlohmann::json finiteDifferences =
                            nlohmann::json::array();
                        auto shiftedLogKappa = [&](double displacement) {
                            auto shifted = hessians;
                            shifted[bead](axis, axis) += displacement;
                            const auto ring = molecularBlockFluctuations(
                                solution.physicalPath, masses, shifted,
                                duration);
                            return molecularBlockLogTunnelingFactor(
                                ring, saddle.internalEigenvalues,
                                molecularLogInertiaDeterminant(saddle.x,
                                                               masses),
                                solution.actionOverHbar, duration);
                        };
                        for (const double relativeStep:
                             {1e-3, 1e-4, 1e-5, 1e-6}) {
                            const double step = relativeStep * scale;
                            const double finiteDifference =
                                (shiftedLogKappa(step) -
                                 shiftedLogKappa(-step)) /
                                (2 * step);
                            finiteDifferences.push_back(
                                {{"relative_step", relativeStep},
                                 {"derivative", finiteDifference},
                                 {"relative_error",
                                  std::abs(finiteDifference -
                                           sensitivity[bead](axis, axis)) /
                                      std::max({1e-12,
                                                std::abs(finiteDifference),
                                                std::abs(sensitivity[bead](
                                                    axis, axis))})}});
                        }
                        report["native_log_rate_hessian_gradient_check"] = {
                            {"bead", bead},
                            {"cartesian_axis", axis},
                            {"analytic", sensitivity[bead](axis, axis)},
                            {"finite_differences", finiteDifferences}};
                    }
                    if (!onlineHessianAcquisition) {
                        const auto residualFitStart =
                            std::chrono::steady_clock::now();
                        const auto calibrated =
                            bench::fitPeriodicHessianResiduals(
                                solution.physicalPath, masses, hessians,
                                predictedHessians,
                                std::min<std::size_t>(
                                    residualHessianSites,
                                    solution.physicalPath.size()));
                        std::optional<double> calibratedLogKappa;
                        if (prefactorMethod == "compare") {
                            const auto calibratedFluctuations =
                                molecularRingFluctuations(
                                    solution.physicalPath, masses,
                                    calibrated.prediction, duration);
                            calibratedLogKappa = molecularLogTunnelingFactor(
                                calibratedFluctuations,
                                saddle.internalEigenvalues,
                                molecularLogInertiaDeterminant(saddle.x,
                                                               masses),
                                solution.actionOverHbar, duration);
                        }
                        const auto calibratedBlocks =
                            molecularBlockFluctuations(
                                solution.physicalPath, masses,
                                calibrated.prediction, duration);
                        const double calibratedBlockLogKappa =
                            molecularBlockLogTunnelingFactor(
                                calibratedBlocks, saddle.internalEigenvalues,
                                molecularLogInertiaDeterminant(saddle.x,
                                                               masses),
                                solution.actionOverHbar, duration);
                        if ((calibratedLogKappa &&
                             !std::isfinite(*calibratedLogKappa)) ||
                            !std::isfinite(calibratedBlockLogKappa))
                            throw std::runtime_error(
                                "Residual-calibrated GPridge Hessian prefactor "
                                "is nonfinite");
                        double hessianError = 0., hessianReference = 0.;
                        for (std::size_t j = 0; j < hessians.size(); ++j) {
                            hessianError +=
                                (calibrated.prediction[j] - hessians[j])
                                    .squaredNorm();
                            hessianReference += hessians[j].squaredNorm();
                        }
                        nlohmann::json anchors = nlohmann::json::array();
                        for (const auto index: calibrated.trainingIndices)
                            anchors.push_back(index);
                        const double calibratedKappa =
                            std::exp(calibratedBlockLogKappa);
                        report["gp_residual_calibrated_hessian_prefactor"] = {
                            {"training_hessian_observations",
                             calibrated.trainingIndices.size()},
                            {"training_hessian_indices", anchors},
                            {"training_energy_gradient_observations",
                             gp->fittedObservations()},
                            {"new_native_calls_beyond_full_native_reference",
                             0},
                            {"periodic_kernel",
                             "squared exponential in normalized mass "
                             "arclength"},
                            {"kernel_length_scale", calibrated.lengthScale},
                            {"leave_one_out_relative_rms",
                             calibrated.leaveOneOutRelativeRms},
                            {"all_bead_relative_hessian_frobenius_error",
                             std::sqrt(hessianError /
                                       std::max(hessianReference, 1e-300))},
                            {"native_hessian_seconds_for_full_ring",
                             nativeHessianSeconds},
                            {"estimated_native_hessian_seconds_for_training_"
                             "sites",
                             nativeHessianSeconds *
                                 double(calibrated.trainingIndices.size()) /
                                 double(hessians.size())},
                            {"gp_prediction_seconds",
                             report["gp_hessian_prediction_seconds"]},
                            {"residual_fit_seconds",
                             std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() -
                                 residualFitStart)
                                 .count()},
                            {"block_kappa", calibratedKappa},
                            {"native_kappa_relative_difference",
                             std::abs(std::expm1(
                                 calibratedBlockLogKappa -
                                 report.at("log_kappa").get<double>()))},
                            {"nonphase_negative_modes",
                             calibratedBlocks.determinant.inertia.negative},
                            {"phase_equation_residual",
                             calibratedBlocks.phaseEquationResidual}};
                        if (calibratedLogKappa) {
                            report["gp_residual_calibrated_hessian_prefactor"]
                                  ["dense_kappa"] =
                                      std::exp(*calibratedLogKappa);
                            report["gp_residual_calibrated_hessian_prefactor"]
                                  ["dense_block_relative_difference"] =
                                      std::abs(
                                          std::expm1(calibratedBlockLogKappa -
                                                     *calibratedLogKappa));
                        }
                        if (gpReference)
                            report
                                ["gp_residual_calibrated_hessian_prefactor"]
                                ["published_reference_kappa"] = *gpReference,
                               report
                                   ["gp_residual_calibrated_hessian_prefactor"]
                                   ["relative_published_error"] = std::abs(
                                       calibratedKappa / (*gpReference) - 1.);
                    }

                    try {
                        const auto activeStart =
                            std::chrono::steady_clock::now();
                        const std::size_t budget = std::min<std::size_t>(
                            residualHessianSites, solution.physicalPath.size());
                        const std::size_t initialBudget =
                            std::min<std::size_t>(10, budget);
                        auto initialFit = bench::fitPeriodicHessianResiduals(
                            solution.physicalPath, masses, hessians,
                            predictedHessians, initialBudget);
                        const auto nativeCallsBeforeHessianAcquisition =
                            oracle.gradientCalls();
                        if (onlineHessianAcquisition)
                            for (const auto index: initialFit.trainingIndices) {
                                const auto hessianStart =
                                    std::chrono::steady_clock::now();
                                hessians[index] = native.hessian(
                                    solution.physicalPath[index]);
                                nativeHessianSeconds +=
                                    std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() -
                                        hessianStart)
                                        .count();
                            }
                        auto activeFit = bench::fitPeriodicHessianResiduals(
                            solution.physicalPath, masses, hessians,
                            predictedHessians, budget, 1e-8,
                            initialFit.trainingIndices);
                        std::vector<bench::PathHessianMatrix> observedResiduals;
                        observedResiduals.reserve(hessians.size());
                        for (std::size_t j = 0; j < hessians.size(); ++j)
                            observedResiduals.push_back(
                                bench::PathHessianMatrix::Zero(masses.size(),
                                                               masses.size()));
                        for (const auto index: activeFit.trainingIndices)
                            observedResiduals[index] =
                                hessians[index] - predictedHessians[index];
                        const auto phases = bench::periodicMassArclengthPhase(
                            solution.physicalPath, masses);
                        nlohmann::json acquisitionTrace =
                            nlohmann::json::array();
                        double influenceSeconds = 0.;
                        while (activeFit.trainingIndices.size() < budget) {
                            const auto influenceStart =
                                std::chrono::steady_clock::now();
                            const auto qualification =
                                molecularBlockFluctuations(
                                    solution.physicalPath, masses,
                                    activeFit.prediction, duration);
                            if (qualification.determinant.inertia.negative !=
                                    1 ||
                                qualification.determinant.inertia.zero)
                                throw std::domain_error(
                                    "Rate-aware Hessian design requires an "
                                    "index-one fitted ring");
                            const auto gradients =
                                molecularLogRateHessianGradients(
                                    solution.physicalPath, masses,
                                    activeFit.prediction, duration);
                            influenceSeconds +=
                                std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() -
                                    influenceStart)
                                    .count();
                            double predictedLogRateVariance = 0.,
                                   predictedVarianceReduction = 0.;
                            const auto next =
                                bench::selectNextRateWeightedHessianSite(
                                    phases, gradients, observedResiduals,
                                    activeFit.trainingIndices,
                                    activeFit.lengthScale, 1.5 / double(budget),
                                    1e-8, &predictedLogRateVariance,
                                    &predictedVarianceReduction);
                            acquisitionTrace.push_back(
                                {{"measured_hessian_sites",
                                  activeFit.trainingIndices.size()},
                                 {"selected_ring_index", next},
                                 {"linearized_hessian_log_kappa_std",
                                  std::sqrt(predictedLogRateVariance)},
                                 {"maximum_predicted_variance_reduction",
                                  predictedVarianceReduction}});
                            auto selected = activeFit.trainingIndices;
                            selected.push_back(next);
                            if (onlineHessianAcquisition) {
                                const auto hessianStart =
                                    std::chrono::steady_clock::now();
                                hessians[next] =
                                    native.hessian(solution.physicalPath[next]);
                                nativeHessianSeconds +=
                                    std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() -
                                        hessianStart)
                                        .count();
                            }
                            observedResiduals[next] =
                                hessians[next] - predictedHessians[next];
                            activeFit = bench::fitPeriodicHessianResiduals(
                                solution.physicalPath, masses, hessians,
                                predictedHessians, budget, 1e-8, selected);
                        }
                        const auto activeBlocks = molecularBlockFluctuations(
                            solution.physicalPath, masses, activeFit.prediction,
                            duration);
                        const double activeLogKappa =
                            molecularBlockLogTunnelingFactor(
                                activeBlocks, saddle.internalEigenvalues,
                                molecularLogInertiaDeterminant(saddle.x,
                                                               masses),
                                solution.actionOverHbar, duration);
                        if (!std::isfinite(activeLogKappa) ||
                            activeBlocks.determinant.inertia.negative != 1 ||
                            activeBlocks.determinant.inertia.zero)
                            throw std::domain_error(
                                "Rate-aware Hessian fit did not produce a "
                                "resolved one-index rate");
                        double finalPredictedLogRateVariance = 0.,
                               nextPredictedVarianceReduction = 0.;
                        const auto finalSensitivityStart =
                            std::chrono::steady_clock::now();
                        const auto finalGradients =
                            molecularLogRateHessianGradients(
                                solution.physicalPath, masses,
                                activeFit.prediction, duration);
                        influenceSeconds +=
                            std::chrono::duration<double>(
                                std::chrono::steady_clock::now() -
                                finalSensitivityStart)
                                .count();
                        if (activeFit.trainingIndices.size() <
                            solution.physicalPath.size()) {
                            const auto varianceStart =
                                std::chrono::steady_clock::now();
                            (void)bench::selectNextRateWeightedHessianSite(
                                phases, finalGradients, observedResiduals,
                                activeFit.trainingIndices,
                                activeFit.lengthScale, 1.5 / double(budget),
                                1e-8, &finalPredictedLogRateVariance,
                                &nextPredictedVarianceReduction);
                            influenceSeconds +=
                                std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() -
                                    varianceStart)
                                    .count();
                        }
                        double activeHessianError = 0.,
                               activeHessianReference = 0.;
                        if (!onlineHessianAcquisition)
                            for (std::size_t j = 0; j < hessians.size(); ++j) {
                                activeHessianError +=
                                    (activeFit.prediction[j] - hessians[j])
                                        .squaredNorm();
                                activeHessianReference +=
                                    hessians[j].squaredNorm();
                            }
                        nlohmann::json activeIndices = nlohmann::json::array();
                        for (const auto index: activeFit.trainingIndices)
                            activeIndices.push_back(index);
                        const double activeKappa = std::exp(activeLogKappa);
                        report["native_physical_hessian_evaluations"] =
                            onlineHessianAcquisition
                                ? activeFit.trainingIndices.size()
                                : hessians.size();
                        report["native_physical_hessian_seconds"] =
                            nativeHessianSeconds;
                        if (onlineHessianAcquisition) {
                            report["native_tunneling_factor_computed"] = false;
                            report["native_block_tunneling_factor_computed"] =
                                false;
                        }
                        report["gp_rate_weighted_hessian_prefactor"] = {
                            {"selection_policy",
                             "greedy reduction of component-scaled linearized "
                             "log-rate posterior variance"},
                            {"residual_scale_model",
                             "separable empirical covariance across symmetric "
                             "Hessian components with one pooled "
                             "pseudo-observation"},
                            {"coverage_max_mass_arclength_gap",
                             1.5 / double(budget)},
                            {"initial_uniform_hessian_labels", initialBudget},
                            {"training_hessian_observations",
                             activeFit.trainingIndices.size()},
                            {"training_hessian_indices", activeIndices},
                            {"acquisition_mode", hessianAcquisition},
                            {"native_hessian_calls_for_training_sites",
                             onlineHessianAcquisition
                                 ? activeFit.trainingIndices.size()
                                 : 0},
                            {"full_reference_hessian_calls",
                             onlineHessianAcquisition ? 0 : hessians.size()},
                            {"training_energy_gradient_observations",
                             gp->fittedObservations()},
                            {"native_gradient_calls_during_hessian_acquisition",
                             onlineHessianAcquisition
                                 ? oracle.gradientCalls() -
                                       nativeCallsBeforeHessianAcquisition
                                 : 0},
                            {"full_ring_hessian_sites",
                             solution.physicalPath.size()},
                            {"potential_native_hessian_calls_avoided_if_run_"
                             "online",
                             solution.physicalPath.size() -
                                 activeFit.trainingIndices.size()},
                            {"training_hessian_site_fraction",
                             double(activeFit.trainingIndices.size()) /
                                 double(solution.physicalPath.size())},
                            {"kernel_length_scale", activeFit.lengthScale},
                            {"leave_one_out_relative_rms",
                             activeFit.leaveOneOutRelativeRms},
                            {"all_bead_relative_hessian_frobenius_error",
                             onlineHessianAcquisition
                                 ? nlohmann::json(nullptr)
                                 : nlohmann::json(std::sqrt(
                                       activeHessianError /
                                       std::max(activeHessianReference,
                                                1e-300)))},
                            {"rate_influence_seconds", influenceSeconds},
                            {"linearized_hessian_log_kappa_std",
                             std::sqrt(finalPredictedLogRateVariance)},
                            {"linearized_hessian_log_kappa_variance",
                             finalPredictedLogRateVariance},
                            {"next_site_predicted_variance_reduction",
                             nextPredictedVarianceReduction},
                            {"uncertainty_scope",
                             "Fixed native path and action; Hessian residual "
                             "model only"},
                            {"uncertainty_calibration",
                             "Component scales are estimated from selected "
                             "residuals; the standard deviation is diagnostic, "
                             "not a validated bound"},
                            {"acquisition_trace", acquisitionTrace},
                            {"adaptive_selection_seconds",
                             std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - activeStart)
                                 .count()},
                            {"native_hessian_seconds", nativeHessianSeconds},
                            {"block_kappa", activeKappa},
                            {"native_kappa_relative_difference",
                             std::abs(std::expm1(
                                 activeLogKappa -
                                 (onlineHessianAcquisition
                                      ? std::log(nativeReferenceKappa)
                                      : report.at("log_kappa")
                                            .get<double>())))},
                            {"nonphase_negative_modes",
                             activeBlocks.determinant.inertia.negative},
                            {"phase_equation_residual",
                             activeBlocks.phaseEquationResidual}};
                        if (gpReference) {
                            report["gp_rate_weighted_hessian_prefactor"]
                                  ["published_reference_kappa"] = *gpReference;
                            report["gp_rate_weighted_hessian_prefactor"]
                                  ["relative_published_error"] = std::abs(
                                      activeKappa / (*gpReference) - 1.);
                        }
                    } catch (const std::exception& error) {
                        report["gp_rate_weighted_hessian_prefactor_failure"] =
                            error.what();
                    }
                }
            } catch (const std::exception& error) {
                report["fluctuation_failure"] = error.what();
            }
            report["native_fluctuation_gradient_calls"] =
                oracle.gradientCalls() - pathCalls;
            report["fluctuation_seconds"] =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              fluctuationStart)
                    .count();
        }
        report["total_seconds"] = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - start)
                                      .count();
        save("native-path.json", report);
        std::cout << report.dump(2) << '\n';
        return result.converged &&
                       report["native_tunneling_factor_computed"].get<bool>() &&
                       report["native_block_tunneling_factor_computed"]
                           .get<bool>()
                   ? 0
                   : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
