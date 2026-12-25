// SPDX-License-Identifier: MIT
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "../../support/TemporaryDirectory.h"
#include "bench/quantum/NwchemNativeStore.h"

namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
using Json = nlohmann::json;
using Path = std::filesystem::path;
using Store = gpr::quantum::bench::NwchemNativeStore;
std::size_t checks = 0;
void check(bool value, const std::string& message)
{
    ++checks;
    if (!value) throw std::runtime_error(message);
}
template <class F>
void rejects(F&& function, const std::string& message)
{
    bool rejected = false;
    try {
        function();
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, message);
}
void write(const Path& path, const std::string& bytes)
{
    std::ofstream output(path);
    output << bytes;
    output.close();
    if (!output) throw std::runtime_error("Cannot write test fixture");
}
std::string read(const Path& path)
{
    std::ifstream input(path);
    return std::string(std::istreambuf_iterator<char>(input), {});
}
Json readJson(const Path& path)
{
    return Json::parse(read(path));
}
void writeJson(const Path& path, const Json& record)
{
    write(path, record.dump(2));
}

const std::string nativeOutput =
    "Total DFT energy = -1.25\nDFT ENERGY GRADIENTS\n"
    "1 H 1 2 3 .125 -.25 .5\n";
const std::string preciseOutput =
    "task_gradient%1%begin%total energy%1%a.u.\n-1.25\n"
    "task_gradient%1%end%total energy%\n"
    "task_gradient%1%begin%total gradient%3 1%a.u.\n"
    ".125 -.25 .5\n"
    "task_gradient%1%end%total gradient%\n";
const std::string hessianOutput = "2D0\n0D0\n3D0\n0D0\n0D0\n4D0\n";
std::string inputText(const std::string& coordinates, bool curvature = true)
{
    return "start point\necce_print point.ecce\nmemory total 1500 mb\ncharge "
           "0\n"
           "geometry units bohr nocenter noautosym noautoz\nH " +
           coordinates +
           "\nend\nbasis spherical\n * library 6-31g*\nend\ndft\n"
           " xc b3lyp\n mult 1\n iterations 500\n direct\n grid huge nodisk\n"
           " convergence energy 1e-11 density 1e-10 gradient 1e-10\nend\n" +
           (curvature ? "hessian\n thresh 1e-10\nend\n" : "") +
           "task dft gradient\n" + (curvature ? "task dft frequencies\n" : "");
}

struct Fixture {
    Path root, source, point, record, executable, runtime;
    V x = (V(3) << 1., 2., 3.).finished();
    V y = (V(3) << 4., 5., 6.).finished();
    std::string originalInput;
    explicit Fixture(const Path& base, const std::string& name)
        : root(base / name),
          source(root / "source"),
          point(source / "native" / "point-42"),
          record(source / "native-returns" / "return-000003.json"),
          executable(root / "native-launch"),
          runtime(root / "runtime.sha256")
    {
        std::filesystem::create_directories(point);
        std::filesystem::create_directory(source / "native-returns");
        write(point / "point.nw", inputText("1 2 3"));
        write(point / "point.out", nativeOutput);
        write(point / "point.ecce", preciseOutput);
        write(point / "point.hess", hessianOutput);
        writeJson(record, {{"request", 3},
                           {"positions_bohr", {1., 2., 3.}},
                           {"returned", true},
                           {"analytic_hessian_requested", true},
                           {"energy_Ha", -1.25},
                           {"gradient_Ha_Bohr", {.125, -.25, .5}},
                           {"physical_hessian_Ha_Bohr2",
                            {{2., 0., 0.}, {0., 3., 0.}, {0., 0., 4.}}}});
        const auto second = source / "native" / "point-3";
        std::filesystem::create_directory(second);
        write(second / "point.nw", inputText("4 5 6", false));
        write(second / "point.out", nativeOutput);
        write(second / "point.ecce", preciseOutput);
        writeJson(source / "native-returns" / "return-000042.json",
                  {{"request", 42},
                   {"positions_bohr", {4., 5., 6.}},
                   {"returned", true},
                   {"analytic_hessian_requested", false},
                   {"energy_Ha", -1.25},
                   {"gradient_Ha_Bohr", {.125, -.25, .5}}});
        writeJson(source / "native-returns" / "return-000005.json",
                  {{"request", 5},
                   {"returned", false},
                   {"failure", "native task failed"}});
        // A nonclosed temporary record cannot become a cache observation.
        write(source / "native-returns" / "return-000006.json.tmp", "{");
        write(executable,
              "#!/bin/sh\ncat > point.out <<'EOF'\n" + nativeOutput +
                  "EOF\ncat > point.ecce <<'EOF'\n" + preciseOutput +
                  "EOF\ncat > point.hess <<'EOF'\n" + hessianOutput + "EOF\n");
        if (chmod(executable.c_str(), 0700))
            throw std::runtime_error("Cannot mark fixture executable");
        write(root / "native-library", "frozen native dependency\n");
        write(runtime, gpr::sha256File(executable.string()) +
                           "  native-launch\n" +
                           gpr::sha256File((root / "native-library").string()) +
                           "  native-library\n");
        originalInput = read(point / "point.nw");
    }
    Store store(const std::string& name = "destination",
                bool dispersion = false,
                std::vector<std::string> elements = {"H"})
    {
        const auto output = root / name;
        std::filesystem::create_directory(output);
        return Store(executable, output, elements, dispersion, 2);
    }
};

void accepted(const Path& base)
{
    Fixture f(base, "accepted");
    auto store = f.store();
    store.importClosedReturns(f.source, f.runtime);
    auto accounting = store.accounting();
    check(store.calls() == 0 && store.hessianCalls() == 0,
          "Import performs no native evaluation");
    check(
        accounting.at("imported_energy_gradient_records") == 2 &&
            accounting.at("imported_analytic_hessian_records") == 1,
        "Imported E/G and analytic Hessian observations have separate counts");
    const auto first = store.compute(f.x, true);
    check(first.value.energy == -1.25 &&
              (first.value.gradient - (V(3) << .125, -.25, .5).finished())
                      .norm() == 0 &&
              first.hessian.diagonal() == (V(3) << 2., 3., 4.).finished(),
          "Imported native units, values and Hessian are preserved exactly");
    const auto batch = store.batch({f.x, f.y, f.x}, false);
    check(batch.size() == 3 && store.calls() == 0 && store.cacheHits() == 4,
          "Parallel exact cache use performs no fresh native calls");
    accounting = store.accounting();
    check(
        accounting.at("imported_exact_geometry_cache_hits") == 4 &&
            accounting.at("distinct_imported_records_used") == 2 &&
            accounting.at("distinct_imported_hessian_records_used") == 1 &&
            accounting.at("native_calls_including_used_imported_records") == 2,
        "Repeated cache hits never multiply all-in source call cost");
    const auto evidence =
        readJson(f.root / "destination/native-import/manifest.json");
    check(evidence.at("records").size() == 2 &&
              evidence.at("failed_records_excluded") == 1 &&
              evidence.at("records")[0].at("source_native_point") ==
                  f.point.string(),
          "Closed return ownership follows exact input and not request order");
    check(evidence.at("runtime_files")[0].at("path") ==
              std::filesystem::canonical(f.executable).string(),
          "Relative runtime paths resolve against the source manifest");
    check(read(f.point / "point.nw") == f.originalInput,
          "Import leaves source inputs unchanged");
    const auto frozen = f.root / "destination/native-import/record-000000";
    check(read(frozen / "point.nw") == f.originalInput &&
              gpr::sha256File((frozen / "point.hess").string()) ==
                  evidence.at("records")[0]
                      .at("sha256")
                      .at("point.hess")
                      .get<std::string>(),
          "Frozen native evidence retains verified source bytes");
    const auto fresh = store.compute(f.x, true, false);
    check(fresh.value.energy == -1.25 && store.calls() == 1 &&
              store.hessianCalls() == 1,
          "Final verification excludes imported observations");
    store.compute(f.x, true, false);
    check(store.calls() == 1,
          "Final verification can reuse an owned fresh observation");
    accounting = store.accounting();
    check(
        accounting.at("native_calls_including_all_imported_records") == 3 &&
            accounting.at(
                "analytic_hessian_calls_including_all_imported_records") == 2 &&
            accounting.at("imported_exact_geometry_cache_hits") == 4,
        "Fresh calls and imported records remain distinct in total cost");
    const auto returned =
        readJson(f.root / "destination/native-returns/return-000000.json");
    check(returned.at("returned") == true &&
              !std::filesystem::exists(
                  f.root / "destination/native-returns/return-000000.json.tmp"),
          "Fresh closed records publish atomically");
    rejects([&] { store.importClosedReturns(f.source, f.runtime); },
            "A store cannot import into an active calculation");
}
void rejectionCases(const Path& base)
{
    {
        Fixture f(base, "dispersion");
        auto store = f.store("destination", true);
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "Different D3 Hamiltonian is rejected");
        check(
            store.calls() == 0 &&
                store.accounting().at("imported_energy_gradient_records") == 0,
            "Rejected import does not own observations or evaluate native "
            "forces");
    }
    {
        Fixture f(base, "element");
        auto store = f.store("destination", false, {"C"});
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "Different atomic identity is rejected");
    }
    {
        Fixture f(base, "grid");
        auto text = read(f.point / "point.nw");
        text.replace(text.find("grid huge"), 9, "grid medium");
        write(f.point / "point.nw", text);
        auto store = f.store();
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "Different native numerical settings are rejected");
    }
    {
        Fixture f(base, "coordinates");
        auto record = readJson(f.record);
        record["positions_bohr"][0] = 1.0000000000001;
        writeJson(f.record, record);
        auto store = f.store();
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "Near coordinates are not an exact native observation");
    }
    {
        Fixture f(base, "gradient");
        auto record = readJson(f.record);
        record["gradient_Ha_Bohr"][0] = -.125;
        writeJson(f.record, record);
        auto store = f.store();
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "A force sign or gradient mismatch is rejected");
    }
    {
        Fixture f(base, "energy");
        auto record = readJson(f.record);
        record["energy_Ha"] = std::nextafter(-1.25, 0.);
        writeJson(f.record, record);
        auto store = f.store();
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "Even one representable energy mismatch is rejected");
    }
    {
        Fixture f(base, "hessian");
        write(f.point / "point.hess", "2\n0\n3\n0\n0\n5\n");
        auto store = f.store();
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "Native Hessian values must match their closed return");
    }
    {
        Fixture f(base, "display-only");
        write(f.point / "point.ecce", "");
        auto store = f.store();
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "Rounded display gradients cannot replace full-precision "
                "native records");
    }
    {
        Fixture f(base, "nonfinite");
        write(f.point / "point.hess", "2\n0\n3\n0\n0\nnan\n");
        auto store = f.store();
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "Nonfinite native Hessians are rejected");
    }
    {
        Fixture f(base, "runtime");
        write(f.root / "native-library", "changed\n");
        auto store = f.store();
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "A changed pinned native dependency is rejected");
    }
    {
        Fixture f(base, "launcher");
        write(f.executable, "#!/bin/sh\nexit 17\n");
        auto store = f.store();
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "A changed native launcher is rejected");
    }
    {
        Fixture f(base, "unlisted-launcher");
        write(f.runtime, gpr::sha256File((f.root / "native-library").string()) +
                             "  native-library\n");
        auto store = f.store();
        rejects([&] { store.importClosedReturns(f.source, f.runtime); },
                "A runtime manifest must pin the configured launcher");
    }
    {
        Fixture f(base, "false-success");
        auto record = readJson(f.record);
        record["failure"] = "failed native process";
        writeJson(f.record, record);
        auto store = f.store();
        rejects(
            [&] { store.importClosedReturns(f.source, f.runtime); },
            "An inconsistent success flag does not close a failed native task");
    }
}
}  // namespace

int main()
{
    gpr_test::TemporaryDirectory directory("nwchem-native-cache");
    const Path& root = directory.path();
    try {
        setenv("NWCHEM_BASIS_LIBRARY", root.c_str(), 1);
        accepted(root);
        rejectionCases(root);
        std::cout << checks << " native cache checks\n";
        return 0;
    } catch (const std::exception& error) {
        directory.keep();
        std::cerr << error.what() << "\nEvidence: " << root.string() << '\n';
        return 1;
    }
}
