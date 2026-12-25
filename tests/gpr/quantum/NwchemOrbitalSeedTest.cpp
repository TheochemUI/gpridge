// SPDX-License-Identifier: MIT
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../support/TemporaryDirectory.h"
#include "gpr/auxiliary/Sha256.h"
#include "gpr/potentials/NwchemGradientOracle.h"

namespace {
using V = Eigen::VectorXd;
using Path = std::filesystem::path;
using Oracle = gpr::potentials::NwchemGradientOracle;
using Settings = gpr::potentials::NwchemNumericalSettings;
std::size_t checks = 0;
void check(bool value, const std::string& message)
{
    ++checks;
    if (!value) throw std::runtime_error(message);
}
template <class Function>
void rejects(Function&& function, const std::string& message)
{
    bool refused = false;
    try {
        function();
    } catch (const std::exception&) {
        refused = true;
    }
    check(refused, message);
}
void write(const Path& path, const std::string& bytes)
{
    std::ofstream output(path, std::ios::binary);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    output.close();
    if (!output) throw std::runtime_error("Cannot write orbital test fixture");
}
std::string read(const Path& path)
{
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
}
struct Fixture {
    Path root, executable, seed;
    std::vector<std::string> elements{"H", "C", "N", "O", "H",
                                      "C", "N", "O", "H"};
    V positions = V(27), gradient = V(27);
    std::string seedBytes, nativeOutput, preciseOutput, hessianOutput;
    explicit Fixture(const Path& base)
        : root(base),
          executable(root / "native-launch"),
          seed(root / "source.movecs")
    {
        for (Eigen::Index k = 0; k < positions.size(); ++k) {
            positions[k] = .125 * double(k - 5);
            gradient[k] = .125 * double(k + 1);
        }
        seedBytes = "arbitrary orbital guess\n";
        seedBytes.push_back('\0');
        seedBytes += "frozen binary seed\n";
        write(seed, seedBytes);
        std::ostringstream display, precise, hessian;
        display << std::setprecision(17)
                << "Total DFT energy = -1.25\nDFT ENERGY GRADIENTS\n";
        for (std::size_t atom = 0; atom < elements.size(); ++atom) {
            display << atom + 1 << ' ' << elements[atom];
            for (std::size_t axis = 0; axis < 3; ++axis)
                display << ' ' << positions[3 * atom + axis];
            for (std::size_t axis = 0; axis < 3; ++axis)
                display << ' ' << gradient[3 * atom + axis];
            display << '\n';
        }
        nativeOutput = display.str();
        precise << std::setprecision(17)
                << "task_gradient%1%begin%total energy%1%a.u.\n-1.25\n"
                << "task_gradient%1%end%total energy%\n"
                << "task_gradient%1%begin%total gradient%3 9%a.u.\n";
        for (Eigen::Index k = 0; k < gradient.size(); ++k)
            precise << gradient[k] << '\n';
        precise << "task_gradient%1%end%total gradient%\n";
        preciseOutput = precise.str();
        for (Eigen::Index row = 0; row < positions.size(); ++row)
            for (Eigen::Index column = 0; column <= row; ++column)
                hessian << (row == column ? "2D0\n" : "0D0\n");
        hessianOutput = hessian.str();
        launch(executable);
    }
    void launch(const Path& file, const std::string& effect = "") const
    {
        write(file,
              "#!/bin/sh\nset -eu\n"
              "if grep -Fq 'vectors input seed.movecs output point.movecs' "
              "point.nw; then\n"
              " test -f seed.movecs\nfi\n" +
                  effect + "cat <<'NATIVE'\n" + nativeOutput +
                  "NATIVE\n"
                  "cat > point.ecce <<'PRECISE'\n" +
                  preciseOutput +
                  "PRECISE\n"
                  "cat > point.hess <<'HESSIAN'\n" +
                  hessianOutput +
                  "HESSIAN\n"
                  "printf 'completed orbital fixture\\n' > point.movecs\n");
        if (chmod(file.c_str(), 0700))
            throw std::runtime_error("Cannot mark orbital fixture executable");
    }
};
std::string coldInput(const Fixture& fixture, bool curvature)
{
    std::ostringstream input;
    input << std::setprecision(17)
          << "start point\necce_print point.ecce\nmemory total 1500 mb\ncharge "
             "0\n"
          << "geometry units bohr nocenter noautosym noautoz\n";
    for (std::size_t atom = 0; atom < fixture.elements.size(); ++atom)
        input << fixture.elements[atom] << ' ' << fixture.positions[3 * atom]
              << ' ' << fixture.positions[3 * atom + 1] << ' '
              << fixture.positions[3 * atom + 2] << '\n';
    input << "end\nbasis spherical\n * library 6-31g*\nend\ndft\n"
          << " xc b3lyp\n mult 1\n iterations 500\n direct\n grid huge nodisk\n"
          << " convergence energy 1e-11 density 1e-10 gradient 1e-10\nend\n";
    if (curvature) input << "hessian\n thresh 1e-10\nend\n";
    input << "task dft gradient\n";
    if (curvature) input << "task dft frequencies\n";
    return input.str();
}
void inputContracts(const Fixture& fixture)
{
    Oracle oracle(fixture.executable, fixture.root / "input-default",
                  fixture.elements);
    const std::string vectors =
        " vectors input seed.movecs output point.movecs\n";
    for (bool curvature: {false, true}) {
        const auto cold = oracle.inputText(fixture.positions, curvature);
        const auto warm = oracle.orbitalInputText(fixture.positions, curvature);
        check(cold == coldInput(fixture, curvature),
              "Cold canonical input changes");
        auto expected = cold;
        const auto dftEnd = expected.find("\nend\n", expected.find("\ndft\n"));
        check(dftEnd != std::string::npos, "Fixture lacks a DFT block");
        expected.insert(dftEnd + 1, vectors);
        check(warm == expected,
              "Orbital input changes more than the DFT vectors directive");
        check(oracle.inputText(fixture.positions, curvature) == cold,
              "Orbital input construction changes the cold input contract");
    }
    Settings settings;
    settings.grid = Settings::Grid::Medium;
    Oracle configured(fixture.executable, fixture.root / "input-configured",
                      fixture.elements, true, settings);
    const auto configuredCold = configured.inputText(fixture.positions, true);
    auto configuredWarm = configured.orbitalInputText(fixture.positions, true);
    const auto vectorsAt = configuredWarm.find(vectors);
    check(vectorsAt != std::string::npos,
          "Configured orbital input lacks vectors");
    configuredWarm.erase(vectorsAt, vectors.size());
    check(configuredWarm == configuredCold,
          "Orbital input changes configured settings");
    check(configuredCold.find("grid medium nodisk\n") != std::string::npos &&
              configuredCold.find(" disp vdw 3\n") != std::string::npos &&
              configuredCold.find(
                  " convergence energy 1e-11 density 1e-10 gradient 1e-10\n") !=
                  std::string::npos,
          "Orbital settings do not retain the requested strict Hamiltonian");
}
void returnedContracts(const Fixture& fixture)
{
    Oracle oracle(fixture.executable, fixture.root / "returned",
                  fixture.elements);
    const auto sourceHash = gpr::sha256File(fixture.seed.string());
    const auto warm =
        oracle.computeWithOrbitals(fixture.positions, false, fixture.seed);
    const auto point = fixture.root / "returned" / "point-0";
    check(warm.first.energy == -1.25 &&
              (warm.first.gradient - fixture.gradient).norm() == 0. &&
              warm.second.size() == 0,
          "Orbital-seeded call does not parse the retained full-precision "
          "result");
    check(read(fixture.seed) == fixture.seedBytes &&
              gpr::sha256File(fixture.seed.string()) == sourceHash,
          "Orbital-seeded call modifies the source guess");
    check(read(point / "seed.movecs") == fixture.seedBytes &&
              read(point / "seed.sha256") == sourceHash + "\n",
          "Orbital-seeded call does not freeze the seed and exact SHA256 "
          "manifest");
    check(read(point / "point.nw") ==
              oracle.orbitalInputText(fixture.positions, false),
          "Retained orbital input differs from its canonical contract");
    const auto replay =
        oracle.readRetainedWithOrbitals(point, fixture.positions, false);
    check(replay.first.energy == warm.first.energy &&
              (replay.first.gradient - warm.first.gradient).norm() == 0.,
          "Orbital retained replay changes the parsed result");
    rejects([&] { oracle.readRetained(point, fixture.positions, false); },
            "Cold retained reader accepts orbital-seeded input");
    const auto cold = oracle.compute(fixture.positions, false);
    const auto coldPoint = fixture.root / "returned" / "point-1";
    check(cold.first.energy == -1.25 &&
              (cold.first.gradient - fixture.gradient).norm() == 0.,
          "Cold compute result changes after an orbital-seeded call");
    check(read(coldPoint / "point.nw") == coldInput(fixture, false) &&
              !std::filesystem::exists(coldPoint / "seed.movecs") &&
              !std::filesystem::exists(coldPoint / "seed.sha256"),
          "Cold compute unexpectedly acquires orbital-seed state");
    check(
        oracle.readRetained(coldPoint, fixture.positions, false).first.energy ==
            -1.25,
        "Cold retained reader rejects an unchanged cold call");
    rejects(
        [&] {
            oracle.readRetainedWithOrbitals(coldPoint, fixture.positions,
                                            false);
        },
        "Orbital retained reader accepts a cold call without a seed");
    const auto curvature =
        oracle.computeWithOrbitals(fixture.positions, true, fixture.seed);
    check(curvature.first.energy == -1.25 &&
              (curvature.second - 2. * Eigen::MatrixXd::Identity(27, 27))
                      .norm() == 0.,
          "Orbital-seeded curvature call changes Hessian parsing");
    check(oracle.calls() == 3 && oracle.hessianCalls() == 1,
          "Cold and orbital-seeded calls do not share native accounting");
    check(read(fixture.seed) == fixture.seedBytes,
          "Orbital curvature call modifies the original seed");
}
void retainedRejections(const Fixture& fixture)
{
    Oracle oracle(fixture.executable, fixture.root / "replay-control",
                  fixture.elements);
    const auto point = fixture.root / "returned" / "point-0";
    const auto input = read(point / "point.nw");
    const auto digest = read(point / "seed.sha256");
    auto replay = [&] {
        oracle.readRetainedWithOrbitals(point, fixture.positions, false);
    };
    std::filesystem::rename(point / "seed.sha256", point / "manifest.saved");
    rejects(replay, "Orbital replay accepts a missing seed manifest");
    std::filesystem::rename(point / "manifest.saved", point / "seed.sha256");
    write(point / "seed.sha256", std::string(64, '0') + "\n");
    rejects(replay, "Orbital replay accepts a corrupted seed digest");
    write(point / "seed.sha256", digest + "extra\n");
    rejects(replay, "Orbital replay accepts noncanonical seed manifest bytes");
    write(point / "seed.sha256", digest);
    std::filesystem::rename(point / "seed.movecs", point / "seed.saved");
    rejects(replay, "Orbital replay accepts a missing copied seed");
    std::filesystem::rename(point / "seed.saved", point / "seed.movecs");
    write(point / "seed.movecs", fixture.seedBytes + "changed\n");
    rejects(replay, "Orbital replay accepts a changed copied seed");
    write(point / "seed.movecs", fixture.seedBytes);
    write(point / "point.nw", input + " ");
    rejects(replay, "Orbital replay accepts a noncanonical input file");
    write(point / "point.nw", input);
    V shifted = fixture.positions;
    shifted[0] += .125;
    rejects([&] { oracle.readRetainedWithOrbitals(point, shifted, false); },
            "Orbital replay accepts different coordinates");
    rejects(
        [&] {
            oracle.readRetainedWithOrbitals(point, fixture.positions, true);
        },
        "Orbital replay accepts a different curvature request");
    rejects(
        [&] {
            oracle.computeWithOrbitals(fixture.positions, false,
                                       fixture.root / "absent.movecs");
        },
        "Orbital compute accepts a missing source seed");
    check(read(fixture.seed) == fixture.seedBytes &&
              read(point / "point.nw") == input,
          "Rejected orbital replays modify the source seed or canonical input");
    check(oracle.readRetainedWithOrbitals(point, fixture.positions, false)
                  .first.energy == -1.25,
          "Restored orbital retained fixture is not readable");
}
void processRejections(const Fixture& fixture)
{
    const auto mutateSeed = fixture.root / "mutate-seed-launch";
    fixture.launch(mutateSeed, "printf 'changed\\n' >> seed.movecs\n");
    Oracle changed(mutateSeed, fixture.root / "mutated-seed", fixture.elements);
    rejects(
        [&] {
            changed.computeWithOrbitals(fixture.positions, false, fixture.seed);
        },
        "Orbital call accepts a process that changes the frozen seed");
    const auto mutateBoth = fixture.root / "mutate-both-launch";
    const std::string replacement = "replaced seed\n";
    const auto replacementHash =
        gpr::sha256Hex(replacement.data(), replacement.size());
    fixture.launch(mutateBoth,
                   "printf 'replaced seed\\n' > seed.movecs\n"
                   "printf '" +
                       replacementHash + "\\n' > seed.sha256\n");
    Oracle replaced(mutateBoth, fixture.root / "mutated-both",
                    fixture.elements);
    rejects(
        [&] {
            replaced.computeWithOrbitals(fixture.positions, false,
                                         fixture.seed);
        },
        "Orbital call accepts replacement of both the seed and digest");
    const auto mutateInput = fixture.root / "mutate-input-launch";
    fixture.launch(mutateInput, "printf ' ' >> point.nw\n");
    Oracle altered(mutateInput, fixture.root / "mutated-input",
                   fixture.elements);
    rejects(
        [&] {
            altered.computeWithOrbitals(fixture.positions, false, fixture.seed);
        },
        "Orbital call accepts a process that changes its canonical input");
    const auto fail = fixture.root / "failed-launch";
    fixture.launch(fail, "trap 'exit 17' EXIT\n");
    Oracle failed(fail, fixture.root / "failed", fixture.elements);
    rejects(
        [&] {
            failed.computeWithOrbitals(fixture.positions, false, fixture.seed);
        },
        "Orbital call accepts a failed process with complete fixture records");
    check(read(fixture.seed) == fixture.seedBytes,
          "Rejected native processes modify the external seed source");
}
}  // namespace

int main()
{
    gpr_test::TemporaryDirectory directory("nwchem-orbital-seed");
    const Path& root = directory.path();
    try {
        if (setenv("NWCHEM_BASIS_LIBRARY", root.c_str(), 1))
            throw std::runtime_error(
                "Cannot set orbital fixture basis directory");
        Fixture fixture(root);
        inputContracts(fixture);
        returnedContracts(fixture);
        retainedRejections(fixture);
        processRejections(fixture);
        std::cout << checks
                  << " orbital-seed file and process contract checks\n";
        return 0;
    } catch (const std::exception& error) {
        directory.keep();
        std::cerr << error.what() << "\nEvidence: " << root.string() << '\n';
        return 1;
    }
}
