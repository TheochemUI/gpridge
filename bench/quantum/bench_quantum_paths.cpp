// SPDX-License-Identifier: MIT
#include <gpr_optim/QuantumGaussianSegments.h>
#include <gpr_optim/QuantumGaussianTwistedRestriction.h>
#include <gpr_optim/QuantumPotentialPath.h>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace gpr::quantum;
using DenseMatrix = Eigen::MatrixXd;
using DenseVector = Eigen::VectorXd;

namespace {
struct Case {
    bool periodic;
    int dimension, nodes;
};
struct Result {
    double force{}, action{}, barrier{}, logCofactor{}, seconds{};
    std::uint64_t evaluations{}, hessians{}, positive{}, negative{}, zero{};
};
std::vector<Case> cases()
{
    std::vector<Case> out;
    for (bool periodic: {false, true})
        for (int d: {1, 2, 8, 32})
            for (int n: {24, 48})
                out.push_back({periodic, d, n});
    return out;
}
std::string family(bool periodic)
{
    return periodic ? "periodic_cosine" : "quartic_bath";
}
Result computeCase(const Case& input)
{
    const bool periodic = input.periodic;
    const int dimension = input.dimension, count = input.nodes;
    DenseVector masses(dimension);
    for (int i = 0; i < dimension; ++i)
        masses[i] = 1 + .2 * i;
    MassMetric metric(masses, DenseVector::Zero(dimension));
    PathPotential potential;
    potential.evaluate = [periodic](const DenseVector& x) {
        PotentialEvaluation point;
        const double a = x[0] * x[0] - 1;
        point.energy = periodic ? 1 - std::cos(x[0]) : a * a;
        point.gradient = DenseVector::Zero(x.size());
        point.gradient[0] = periodic ? std::sin(x[0]) : 4 * x[0] * a;
        for (Eigen::Index i = 1; i < x.size(); ++i) {
            const double c = .25 / (i + 1), w = 1 + .1 * i,
                         b = x[i] - c * (periodic ? std::sin(x[0]) : x[0]);
            point.energy += .5 * w * w * b * b;
            point.gradient[0] -=
                w * w * c * (periodic ? std::cos(x[0]) : 1) * b;
            point.gradient[i] = w * w * b;
        }
        return point;
    };
    potential.hessian = [periodic](const DenseVector& x) {
        DenseMatrix h = DenseMatrix::Zero(x.size(), x.size());
        h(0, 0) = periodic ? std::cos(x[0]) : 12 * x[0] * x[0] - 4;
        for (Eigen::Index i = 1; i < x.size(); ++i) {
            const double c = .25 / (i + 1), w = 1 + .1 * i;
            h(0, 0) +=
                w * w *
                (periodic ? c * c * std::pow(std::cos(x[0]), 2) +
                                c * std::sin(x[0]) * (x[i] - c * std::sin(x[0]))
                          : c * c);
            h(i, i) = w * w;
            h(0, i) = h(i, 0) = -w * w * c * (periodic ? std::cos(x[0]) : 1);
        }
        return h;
    };
    PotentialPathOptions options;
    options.duration = 8;
    options.hbar = .1;
    options.forceTolerance = 1e-8;
    options.maximumStep = .3;
    options.maximumIterations = 64;
    std::vector<DenseVector> initial;
    PathConstraints constraints;
    double norm = 0;
    for (int j = 0; j < count; ++j) {
        const double t = (j - .5 * (count - 1)) * options.duration / count;
        const double x = periodic ? 4 * std::atan(std::exp(t))
                                  : std::tanh(std::sqrt(2.) * t);
        const double v = periodic ? 2 / std::cosh(t) : 1 - x * x;
        DenseVector point(dimension), direction(dimension);
        point[0] = x;
        direction[0] = v;
        for (int i = 1; i < dimension; ++i) {
            point[i] = .25 * (periodic ? std::sin(x) : x) / (i + 1);
            direction[i] = .25 * v * (periodic ? std::cos(x) : 1) / (i + 1);
        }
        initial.push_back(metric.weighted(point));
        direction = direction.cwiseProduct(metric.roots());
        constraints.normals.push_back(direction);
        norm += direction.squaredNorm();
    }
    constraints.target = DenseVector::Zero(1);
    DenseVector normal(count * dimension);
    for (int j = 0; j < count; ++j) {
        constraints.normals[j] /= std::sqrt(norm);
        constraints.target += constraints.normals[j].transpose() * initial[j];
        normal.segment(j * dimension, dimension) = constraints.normals[j];
    }
    AffinePathBoundary boundary{-DenseMatrix::Identity(dimension, dimension),
                                DenseVector::Zero(dimension)};
    if (periodic) {
        boundary.twist.setIdentity();
        boundary.offset[0] = 2 * std::numbers::pi * metric.roots()[0];
    }
    const auto start = std::chrono::steady_clock::now();
    const auto result = optimizePotentialPath(initial, metric, potential,
                                              boundary, constraints, options);
    if (!result.converged) throw std::runtime_error(result.failure);
    std::vector<gaussian::Segment> segments;
    const double h = options.duration / count;
    for (int j = 0; j < count; ++j) {
        const DenseVector next =
            j + 1 < count ? result.path[j + 1]
                          : DenseVector(boundary.twist * result.path.front() +
                                        boundary.offset);
        segments.push_back(gaussian::exactSegment(
            metric.hessian(potential.hessian(
                metric.physical(.5 * (result.path[j] + next)))),
            h));
    }
    const auto transverse =
        gaussian::restrictedTraceDeterminant(segments, boundary.twist, normal);
    transverse.logPositiveDensity(options.hbar);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();

    const auto bounds =
        std::minmax_element(result.energies.begin(), result.energies.end());
    return {result.fullForce,
            result.action,
            *bounds.second - *bounds.first,
            *transverse.logAbsNormalizedDet,
            seconds,
            result.evaluations,
            result.hessianEvaluations,
            transverse.inertia.positive,
            transverse.inertia.negative,
            transverse.inertia.zero};
}

std::vector<Result> computeCases(const std::vector<Case>& inputs, int workers)
{
    std::vector<Result> results(inputs.size());
    std::vector<std::exception_ptr> failures(inputs.size());
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    auto work = [&] {
        for (;;) {
            const auto index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= inputs.size()) return;
            try {
                results[index] = computeCase(inputs[index]);
            } catch (...) {
                failures[index] = std::current_exception();
            }
        }
    };
    try {
        for (int worker = 0; worker < workers; ++worker)
            pool.emplace_back(work);
    } catch (...) {
        for (auto& thread: pool)
            thread.join();
        throw;
    }
    for (auto& thread: pool)
        thread.join();
    for (std::size_t index = 0; index < failures.size(); ++index)
        if (failures[index]) {
            try {
                std::rethrow_exception(failures[index]);
            } catch (const std::exception& error) {
                throw std::runtime_error(
                    family(inputs[index].periodic) +
                    " dimension=" + std::to_string(inputs[index].dimension) +
                    " nodes=" + std::to_string(inputs[index].nodes) + ": " +
                    error.what());
            } catch (...) {
                throw std::runtime_error("Unknown case failure");
            }
        }
    return results;
}

bool close(double left, double right)
{
    return std::abs(left - right) <=
           1e-12 * std::max({1., std::abs(left), std::abs(right)});
}
std::vector<std::string> fields(const std::string& line)
{
    std::vector<std::string> out;
    std::istringstream input(line);
    std::string value;
    while (std::getline(input, value, ','))
        out.push_back(value);
    if (!line.empty() && line.back() == ',') out.emplace_back();
    return out;
}
double real(const std::string& text)
{
    std::size_t end = 0;
    const double value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value))
        throw std::runtime_error("Expected finite CSV number");
    return value;
}
std::uint64_t integer(const std::string& text)
{
    if (text.empty() ||
        text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Expected unsigned CSV integer");
    std::size_t end = 0;
    const auto value = std::stoull(text, &end);
    if (end != text.size()) throw std::runtime_error("Invalid CSV integer");
    return value;
}
using Key = std::tuple<std::string, std::uint64_t, std::uint64_t>;
using Table = std::map<Key, Result>;
Table readCsv(const std::string& filename)
{
    std::ifstream input(filename);
    if (!input) throw std::runtime_error("Cannot read " + filename);
    std::string line;
    if (!std::getline(input, line))
        throw std::runtime_error("Missing CSV header");
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const auto header = fields(line);
    std::map<std::string, std::size_t> columns;
    for (std::size_t col = 0; col < header.size(); ++col)
        if (!columns.emplace(header[col], col).second)
            throw std::runtime_error("Duplicate CSV column");
    const std::array<const char*, 15> required = {"family",
                                                  "ranks",
                                                  "threads",
                                                  "dimension",
                                                  "nodes",
                                                  "full_force",
                                                  "action",
                                                  "sampled_barrier",
                                                  "energy_calls",
                                                  "hessian_calls",
                                                  "transverse_negative",
                                                  "transverse_positive",
                                                  "transverse_zero",
                                                  "log_normalized_cofactor",
                                                  "seconds"};
    for (const auto* column: required)
        if (!columns.count(column))
            throw std::runtime_error(std::string("Missing CSV column ") +
                                     column);
    Table table;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto row = fields(line);
        if (row.size() != header.size())
            throw std::runtime_error("CSV row width differs from header");
        auto at = [&](const char* key) -> const std::string& {
            return row[columns.at(key)];
        };
        const Key key{at("family"), integer(at("dimension")),
                      integer(at("nodes"))};
        bool known = false;
        for (const auto& item: cases())
            if (key == Key{family(item.periodic),
                           static_cast<std::uint64_t>(item.dimension),
                           static_cast<std::uint64_t>(item.nodes)})
                known = true;
        if (!known) throw std::runtime_error("Unknown benchmark case key");
        if (!integer(at("ranks")) ||
            (integer(at("threads")) != 1 && integer(at("threads")) != 2))
            throw std::runtime_error("Invalid rank or worker count");
        Result value{real(at("full_force")),
                     real(at("action")),
                     real(at("sampled_barrier")),
                     real(at("log_normalized_cofactor")),
                     real(at("seconds")),
                     integer(at("energy_calls")),
                     integer(at("hessian_calls")),
                     integer(at("transverse_positive")),
                     integer(at("transverse_negative")),
                     integer(at("transverse_zero"))};
        if (!table.emplace(key, value).second)
            throw std::runtime_error("Duplicate benchmark case row");
    }
    if (table.size() != 16)
        throw std::runtime_error(
            "All sixteen unique benchmark rows are required");
    return table;
}
void compareFiles(const std::vector<std::string>& files)
{
    const auto reference = readCsv(files.front());
    for (std::size_t file = 1; file < files.size(); ++file) {
        const auto candidate = readCsv(files[file]);
        for (const auto& [key, a]: reference) {
            const auto& b = candidate.at(key);
            if (!close(a.force, b.force) || !close(a.action, b.action) ||
                !close(a.barrier, b.barrier) ||
                !close(a.logCofactor, b.logCofactor) ||
                a.evaluations != b.evaluations || a.hessians != b.hessians ||
                a.positive != b.positive || a.negative != b.negative ||
                a.zero != b.zero)
                throw std::runtime_error(
                    "Numerical/count/inertia mismatch in " + files[file] +
                    " for " + std::get<0>(key) +
                    " dimension=" + std::to_string(std::get<1>(key)) +
                    " nodes=" + std::to_string(std::get<2>(key)));
        }
    }
    std::cout
        << "Compared 16 unique cases across " << files.size()
        << " files; numerical tolerance=1e-12, counts and inertia exact\n";
}
}  // namespace

int main(int argc, char** argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        if (provided < MPI_THREAD_FUNNELED)
            throw std::runtime_error("MPI_THREAD_FUNNELED is required");
        int workers = 1;
        if (argc >= 2 && std::string(argv[1]) == "--compare") {
            if (ranks != 1 || argc < 4)
                throw std::runtime_error(
                    "--compare requires one rank and at least two CSV files");
            std::vector<std::string> files;
            for (int i = 2; i < argc; ++i)
                files.emplace_back(argv[i]);
            compareFiles(files);
            MPI_Finalize();
            return 0;
        }
        if (argc != 1) {
            if (argc != 3 || std::string(argv[1]) != "--threads" ||
                (std::string(argv[2]) != "1" && std::string(argv[2]) != "2"))
                throw std::runtime_error(
                    "Expected --threads 1|2 or --compare FILE FILE...");
            workers = std::stoi(argv[2]);
        }
        const auto inputs = cases();
        MPI_Barrier(MPI_COMM_WORLD);
        const auto results = computeCases(inputs, workers);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& r = results[i];
            const double values[] = {r.action, r.force, r.barrier,
                                     r.logCofactor};
            double low[4], high[4];
            MPI_Allreduce(values, low, 4, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
            MPI_Allreduce(values, high, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            for (int field = 0; field < 4; ++field)
                if (!close(low[field], high[field]))
                    throw std::runtime_error(
                        "Rank numerical invariance failed");
            const std::uint64_t counts[] = {r.evaluations, r.hessians,
                                            r.positive, r.negative, r.zero};
            std::uint64_t lo[5], hi[5];
            MPI_Allreduce(counts, lo, 5, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
            MPI_Allreduce(counts, hi, 5, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
            for (int field = 0; field < 5; ++field)
                if (lo[field] != hi[field])
                    throw std::runtime_error(
                        "Rank count or inertia invariance failed");
        }
        if (!rank) {
            std::cout << "family,ranks,threads,dimension,nodes,full_force,"
                         "action,sampled_barrier,energy_calls,hessian_calls,"
                         "transverse_negative,transverse_positive,transverse_"
                         "zero,log_normalized_cofactor,seconds\n";
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                const auto& input = inputs[i];
                const auto& r = results[i];
                std::cout << std::setprecision(17) << family(input.periodic)
                          << ',' << ranks << ',' << workers << ','
                          << input.dimension << ',' << input.nodes << ','
                          << r.force << ',' << r.action << ',' << r.barrier
                          << ',' << r.evaluations << ',' << r.hessians << ','
                          << r.negative << ',' << r.positive << ',' << r.zero
                          << ',' << r.logCofactor << ',' << r.seconds << '\n';
            }
        }
        MPI_Finalize();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
