// SPDX-License-Identifier: MIT
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../../support/TemporaryDirectory.h"
#include "bench/quantum/NwchemNativeStore.h"
#include "gpr/quantum/MolecularGeometry.h"

namespace {
using V = Eigen::VectorXd;
using Path = std::filesystem::path;
using Json = nlohmann::json;
using Store = gpr::quantum::bench::NwchemNativeStore;
std::size_t checks = 0;
void check(bool value, const std::string& message)
{
    ++checks;
    if (!value) throw std::runtime_error(message);
}
void write(const Path& path, const std::string& bytes)
{
    std::ofstream output(path, std::ios::binary);
    output << bytes;
    if (!output) throw std::runtime_error("Cannot write batch fixture");
}
std::string read(const Path& path)
{
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
}
struct Activity {
    std::size_t active = 0, peak = 0, hessian = 0, gradient = 0;
    std::size_t started = 0, finished = 0;
    bool mixed = false;
};
struct ActivityLock {
    int descriptor;
    explicit ActivityLock(const Path& root)
        : descriptor(
              open((root / "lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600))
    {
        if (descriptor < 0 || flock(descriptor, LOCK_EX))
            throw std::runtime_error("Cannot lock batch fixture activity");
    }
    ~ActivityLock()
    {
        flock(descriptor, LOCK_UN);
        close(descriptor);
    }
};
template <class Function>
Activity activity(const Path& root, Function&& function)
{
    ActivityLock lock(root);
    Activity state;
    std::ifstream input(root / "activity");
    if (input &&
        !(input >> state.active >> state.peak >> state.hessian >>
          state.gradient >> state.started >> state.finished >> state.mixed))
        throw std::runtime_error("Invalid batch fixture activity");
    function(state);
    std::ostringstream bytes;
    bytes << state.active << ' ' << state.peak << ' ' << state.hessian << ' '
          << state.gradient << ' ' << state.started << ' ' << state.finished
          << ' ' << state.mixed << '\n';
    write(root / "activity", bytes.str());
    return state;
}
Activity activity(const Path& root)
{
    return activity(root, [](Activity&) {});
}
struct ActiveCall {
    Path root;
    bool curvature;
    ActiveCall(Path directory, bool hessian)
        : root(std::move(directory)), curvature(hessian)
    {
        activity(root, [&](Activity& state) {
            ++state.active;
            ++state.started;
            ++(curvature ? state.hessian : state.gradient);
            state.peak = std::max(state.peak, state.active);
            state.mixed = state.mixed || (state.hessian && state.gradient);
        });
    }
    ~ActiveCall()
    {
        activity(root, [&](Activity& state) {
            --state.active;
            ++state.finished;
            --(curvature ? state.hessian : state.gradient);
        });
    }
};
template <class Predicate>
void waitFor(Predicate&& predicate)
{
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("Batch fixture barrier did not release");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}
Path phase(const Path& base, const std::string& name, bool gated = false)
{
    const auto root = base / name;
    std::filesystem::create_directory(root);
    if (setenv("NWCHEM_BATCH_FIXTURE_ROOT", root.c_str(), 1))
        throw std::runtime_error("Cannot set batch fixture root");
    if (!gated) write(root / "release", "release\n");
    return root;
}
std::jthread releaseGate(const Path& root)
{
    // The pool has two workers, so a closed gate can hold only two calls.
    // Waiting for four starts releases on a timeout before the second
    // worker enters, and Hessian and energy-gradient calls never overlap.
    return std::jthread([root] {
        waitFor([&] {
            const auto state = activity(root);
            return state.hessian > 0 && state.gradient > 0;
        });
        write(root / "release", "release\n");
    });
}
int nativeFixture()
{
    const auto text = read("point.nw");
    const bool curvature =
        text.find("task dft frequencies\n") != std::string::npos;
    std::istringstream input(text);
    std::string line;
    while (std::getline(input, line) && line.rfind("geometry ", 0) != 0) { }
    std::vector<std::string> elements;
    std::vector<double> coordinates;
    while (std::getline(input, line) && line != "end") {
        std::istringstream row(line);
        std::string element;
        double x, y, z;
        if (!(row >> element >> x >> y >> z))
            throw std::runtime_error("Invalid fake native coordinates");
        elements.push_back(element);
        coordinates.insert(coordinates.end(), {x, y, z});
    }
    if (coordinates.size() != 27)
        throw std::runtime_error("Nine-atom fixture required");
    const char* configured = std::getenv("NWCHEM_BATCH_FIXTURE_ROOT");
    if (!configured) throw std::runtime_error("Batch fixture root is absent");
    const Path root(configured);
    ActiveCall active(root, curvature);
    waitFor([&] { return std::filesystem::exists(root / "release"); });
    const bool failureOrder = std::filesystem::exists(root / "failure-order");
    if (failureOrder && coordinates[0] == -1.)
        waitFor([&] { return activity(root).finished >= 3; });
    std::cout << std::setprecision(17) << "Total DFT energy = ";
    if (failureOrder && coordinates[0] == -1.)
        std::cout << "invalid\n";
    else
        std::cout << coordinates[0] << '\n';
    std::cout << "DFT ENERGY GRADIENTS\n";
    for (std::size_t atom = 0; atom < elements.size(); ++atom) {
        const auto index =
            failureOrder && coordinates[0] == -2. && atom == 0 ? 99 : atom + 1;
        std::cout << index << ' ' << elements[atom];
        for (std::size_t axis = 0; axis < 3; ++axis)
            std::cout << ' ' << coordinates[3 * atom + axis];
        for (std::size_t axis = 0; axis < 3; ++axis)
            std::cout << ' ' << coordinates[3 * atom + axis];
        std::cout << '\n';
    }
    std::ostringstream precise;
    precise << std::setprecision(17)
            << "task_gradient%1%begin%total energy%1%a.u.\n"
            << coordinates[0] << '\n'
            << "task_gradient%1%end%total energy%\n"
            << "task_gradient%1%begin%total gradient%3 9%a.u.\n";
    for (double coordinate: coordinates)
        precise << coordinate << '\n';
    precise << "task_gradient%1%end%total gradient%\n";
    write("point.ecce", precise.str());
    if (curvature) {
        std::ostringstream hessian;
        for (std::size_t row = 0; row < coordinates.size(); ++row)
            for (std::size_t column = 0; column <= row; ++column)
                hessian << (row == column ? "2D0\n" : "0D0\n");
        write("point.hess", hessian.str());
    }
    return 0;
}
V geometry(double marker)
{
    V x(27);
    x << marker, .25, .125, 0., 0., 0., 1.2, .2, -.1, -.3, 1.1, .4, .1, -1., .3,
        .4, .3, 1.2, -1.1, -.8, .5, .8, -.6, -1., 1.4, 1.2, .9;
    return x;
}
struct Fixture {
    Path root, executable, runtime;
    std::vector<std::string> elements{"H", "C", "N", "O", "H",
                                      "C", "N", "O", "H"};
    Fixture(Path base, const Path& program)
        : root(std::move(base)),
          executable(std::filesystem::canonical(program)),
          runtime(root / "runtime.sha256")
    {
        write(runtime, gpr::sha256File(executable.string()) + "  " +
                           executable.string() + "\n");
    }
    Store store(const std::string& name) const
    {
        const auto output = root / name;
        std::filesystem::create_directory(output);
        return Store(executable, output, elements, false, 2);
    }
};
void valueMatches(const gpr::quantum::bench::NativeValue& value, const V& point,
                  bool hessian)
{
    check(value.value.energy == point[0] &&
              value.value.gradient.size() == point.size() &&
              (value.value.gradient.array() == point.array()).all(),
          "Mixed batch changes input order or exact native values");
    if (hessian)
        check(value.hessian.rows() == point.size() &&
                  value.hessian.cols() == point.size() &&
                  (value.hessian -
                   2. * Eigen::MatrixXd::Identity(point.size(), point.size()))
                          .norm() == 0.,
              "Mixed batch loses an analytic Hessian request");
    else
        check(value.hessian.size() == 0,
              "EG-only batch item acquires a Hessian");
}
void auditReturns(const Path& output, const std::vector<V>& points,
                  const std::vector<bool>& curvature)
{
    std::vector<bool> seen(points.size(), false);
    std::size_t count = 0;
    for (const auto& file:
         std::filesystem::directory_iterator(output / "native-returns")) {
        check(file.path().extension() == ".json",
              "Batch leaves an unfinished return file");
        const auto record = Json::parse(read(file.path()));
        check(record.at("returned") == true,
              "Successful batch leaves a failed return");
        const auto coordinates =
            record.at("positions_bohr").get<std::vector<double>>();
        const V x = Eigen::Map<const V>(coordinates.data(), coordinates.size());
        bool found = false;
        for (std::size_t i = 0; i < points.size(); ++i)
            if (!seen[i] && x.size() == points[i].size() &&
                (x.array() == points[i].array()).all() &&
                record.at("analytic_hessian_requested") == curvature[i]) {
                seen[i] = found = true;
                break;
            }
        check(found,
              "Return JSON changes exact coordinates or derivative ownership");
        ++count;
    }
    check(count == points.size(),
          "Batch return count differs from fresh requests");
}
void mixedBudget(const Fixture& fixture)
{
    phase(fixture.root, "reference-activity");
    auto store = fixture.store("owned");
    const std::vector<V> references{geometry(101.), geometry(102.)};
    const auto referenceValues = store.batch(references, false);
    for (std::size_t i = 0; i < references.size(); ++i)
        valueMatches(referenceValues[i], references[i], false);
    std::vector<V> points;
    std::vector<bool> mask;
    for (std::size_t i = 0; i < 20; ++i) {
        points.push_back(geometry(.75 + .125 * double((7 * i) % 20)));
        mask.push_back(i % 2 == 0);
    }
    const auto root = phase(fixture.root, "mixed-activity", true);
    auto gate = releaseGate(root);
    const auto returned = store.batch(points, mask);
    gate.join();
    for (std::size_t i = 0; i < points.size(); ++i)
        valueMatches(returned[i], points[i], mask[i]);
    check(store.calls() == 22 && store.hessianCalls() == 10,
          "Two references and twenty mixed sites do not cost 22 calls and 10 "
          "Hessians");
    const auto state = activity(root);
    check(state.peak <= 2 && state.active == 0 && state.started == 20 &&
              state.finished == 20,
          "Mixed derivative requests exceed one worker pool or return before "
          "joining");
    check(state.mixed,
          "Hessian and EG requests never overlap in the same batch");
    auto allPoints = references;
    allPoints.insert(allPoints.end(), points.begin(), points.end());
    const V masses = V::Ones(27);
    for (const auto& point: allPoints)
        check(gpr::quantum::molecularInternalBasis(point, masses).cols() == 21,
              "Batch fixture does not have a nonsingular nonlinear internal "
              "basis");
    std::vector<bool> allMask{false, false};
    allMask.insert(allMask.end(), mask.begin(), mask.end());
    auditReturns(fixture.root / "owned", allPoints, allMask);
    const auto reused = store.batch({points[4], points[0], points[8]}, false);
    valueMatches(reused[0], points[4], true);
    valueMatches(reused[1], points[0], true);
    valueMatches(reused[2], points[8], true);
    check(store.calls() == 22 && store.hessianCalls() == 10 &&
              store.cacheHits() == 3,
          "Owned Hessians are not reusable supersets of EG requests");
    V close = points[0];
    close[0] =
        std::nextafter(close[0], std::numeric_limits<double>::infinity());
    const auto distinct = store.batch({close}, std::vector<bool>{false});
    valueMatches(distinct[0], close, false);
    check(distinct[0].value.energy != returned[0].value.energy &&
              store.calls() == 23 && store.hessianCalls() == 10,
          "A nextafter coordinate merges with an owned Cartesian observation");
    const auto promoted = store.batch({points[1]}, std::vector<bool>{true});
    valueMatches(promoted[0], points[1], true);
    check(store.calls() == 24 && store.hessianCalls() == 11,
          "An EG-only observation incorrectly supplies an analytic Hessian");
    allPoints.push_back(close);
    allMask.push_back(false);
    allPoints.push_back(points[1]);
    allMask.push_back(true);
    auditReturns(fixture.root / "owned", allPoints, allMask);
}
void importedReuse(const Fixture& fixture)
{
    phase(fixture.root, "import-activity");
    const V point = geometry(50.);
    auto source = fixture.store("source");
    valueMatches(source.compute(point, true), point, true);
    auto destination = fixture.store("destination");
    destination.importClosedReturns(fixture.root / "source", fixture.runtime);
    const auto imported =
        destination.batch({point, point}, std::vector<bool>{true, false});
    valueMatches(imported[0], point, true);
    valueMatches(imported[1], point, true);
    check(destination.calls() == 0 && destination.hessianCalls() == 0 &&
              destination.accounting().at(
                  "imported_exact_geometry_cache_hits") == 2,
          "Mixed batch does not reuse imported Hessian ownership for H and EG");
    const auto fresh =
        destination.batch({point}, std::vector<bool>{true}, false);
    valueMatches(fresh[0], point, true);
    check(destination.calls() == 1 && destination.hessianCalls() == 1,
          "Mixed batch final verification reuses an imported observation");
    const auto owned = destination.batch({point, point},
                                         std::vector<bool>{false, true}, false);
    valueMatches(owned[0], point, true);
    valueMatches(owned[1], point, true);
    check(destination.calls() == 1 && destination.hessianCalls() == 1 &&
              destination.accounting().at(
                  "imported_exact_geometry_cache_hits") == 2,
          "Import exclusion also excludes an owned fresh Hessian superset");
}
void rejectedMask(const Fixture& fixture)
{
    const auto root = phase(fixture.root, "mask-activity");
    auto store = fixture.store("mask");
    bool refused = false;
    try {
        store.batch({geometry(1.), geometry(2.)}, std::vector<bool>{true});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused && store.calls() == 0 && store.hessianCalls() == 0 &&
              activity(root).started == 0,
          "A mismatched derivative mask launches native work");
    check(store.batch({}, std::vector<bool>{}).empty() && store.calls() == 0,
          "An empty mixed batch launches native work");
}
void orderedFailures(const Fixture& fixture)
{
    const auto root = phase(fixture.root, "failure-activity", true);
    write(root / "failure-order", "enabled\n");
    auto store = fixture.store("failures");
    auto gate = releaseGate(root);
    std::string failure;
    try {
        store.batch(
            {geometry(-1.), geometry(-2.), geometry(-3.), geometry(-4.)},
            std::vector<bool>{true, false, true, false});
    } catch (const std::exception& error) {
        failure = error.what();
    }
    gate.join();
    check(failure == "Invalid NWChem energy record",
          "Mixed batch does not retain the lowest-input-index failure");
    const auto state = activity(root);
    check(state.active == 0 && state.finished == 4 && state.started == 4 &&
              state.peak <= 2,
          "Mixed batch throws before joining all workers and retaining later "
          "results");
    check(store.calls() == 4 && store.hessianCalls() == 2,
          "Mixed failed batch loses requested native or Hessian accounting");
    std::size_t failures = 0, successes = 0;
    for (const auto& file: std::filesystem::directory_iterator(
             fixture.root / "failures/native-returns")) {
        check(file.path().extension() == ".json",
              "Failure leaves an unfinished return record");
        const auto record = Json::parse(read(file.path()));
        if (record.at("returned").get<bool>())
            ++successes;
        else
            ++failures;
    }
    check(failures == 2 && successes == 2,
          "Mixed batch does not retain every failed and successful native "
          "result");
}
}  // namespace

int main(int argc, char** argv)
{
    std::optional<gpr_test::TemporaryDirectory> directory;
    try {
        if (argc == 2 && std::string(argv[1]) == "point.nw")
            return nativeFixture();
        directory.emplace("nwchem-mixed-batch");
        const Path& root = directory->path();
        if (setenv("NWCHEM_BASIS_LIBRARY", root.c_str(), 1))
            throw std::runtime_error(
                "Cannot set mixed-batch fixture basis directory");
        Fixture fixture(root, argv[0]);
        mixedBudget(fixture);
        importedReuse(fixture);
        rejectedMask(fixture);
        orderedFailures(fixture);
        std::cout << checks << " mixed-derivative batch contract checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        if (directory) {
            directory->keep();
            std::cerr << "Evidence: " << directory->path().string() << '\n';
        }
        return 1;
    }
}
