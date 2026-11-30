// SPDX-License-Identifier: MIT
#pragma once
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <utility>

#include "gpr/auxiliary/Sha256.h"
#include "gpr/quantum/PotentialPath.h"

namespace gpr::potentials {
// Explicit numerical profiles retain the same molecular Hamiltonian while
// separating quadrature and electronic convergence in reproducibility checks.
struct NwchemNumericalSettings {
    enum class Grid { Huge, Medium };
    enum class Scf { Strict, Author2025 };
    Grid grid = Grid::Huge;
    Scf scf = Scf::Strict;
    void validate() const
    {
        if ((grid != Grid::Huge && grid != Grid::Medium) ||
            (scf != Scf::Strict && scf != Scf::Author2025))
            throw std::invalid_argument("Unsupported NWChem numerical profile");
    }
    const char* gridName() const
    {
        validate();
        return grid == Grid::Huge ? "huge" : "medium";
    }
    const char* scfName() const
    {
        validate();
        return scf == Scf::Strict ? "strict" : "author2025";
    }
};
// File-backed native NWChem energy/gradient calls in atomic units. A unique
// directory retains every input, output and failed call. No shell interprets
// the executable or its arguments, and the coordinate frame is preserved.
class NwchemGradientOracle {
    std::filesystem::path executable_, root_;
    std::vector<std::string> elements_;
    bool dispersion_;
    const NwchemNumericalSettings settings_;
    std::atomic<std::size_t> calls_{};
    std::atomic<std::size_t> hessianCalls_{};

public:
    NwchemGradientOracle(std::filesystem::path executable,
                         std::filesystem::path root,
                         std::vector<std::string> elements,
                         bool dispersion = false,
                         NwchemNumericalSettings settings = {})
        : executable_(std::filesystem::absolute(executable)),
          root_(std::filesystem::absolute(root)),
          elements_(std::move(elements)),
          dispersion_(dispersion),
          settings_(settings)
    {
        settings_.validate();
        if (elements_.empty() ||
            !std::filesystem::is_regular_file(executable_) ||
            !std::filesystem::create_directory(root_))
            throw std::invalid_argument(
                "Native NWChem executable and new oracle directory required");
        for (const auto& element: elements_)
            if (element != "H" && element != "C" && element != "N" &&
                element != "O")
                throw std::invalid_argument(
                    "Unsupported JCTC benchmark element");
    }
    // Canonical input text is the coordinate, Hamiltonian and
    // numerical-settings contract shared by fresh calls and retained native
    // observations.
    std::string inputText(const Eigen::VectorXd& positions,
                          bool curvature) const
    {
        if (positions.size() !=
                static_cast<Eigen::Index>(3 * elements_.size()) ||
            !positions.allFinite())
            throw std::invalid_argument(
                "Finite native NWChem molecular coordinates required");
        std::ostringstream input;
        input
            << "start point\necce_print point.ecce\nmemory total 1500 "
               "mb\ncharge 0\ngeometry units bohr nocenter noautosym noautoz\n"
            << std::setprecision(17);
        for (std::size_t atom = 0; atom < elements_.size(); ++atom)
            input << elements_[atom] << ' ' << positions[3 * atom] << ' '
                  << positions[3 * atom + 1] << ' ' << positions[3 * atom + 2]
                  << '\n';
        input << "end\nbasis spherical\n * library 6-31g*\nend\ndft\n xc "
                 "b3lyp\n mult 1\n iterations 500\n direct\n grid "
              << settings_.gridName() << " nodisk\n";
        if (settings_.scf == NwchemNumericalSettings::Scf::Strict)
            input << " convergence energy 1e-11 density 1e-10 gradient 1e-10\n";
        else
            input << " convergence energy 1e-6 density 1e-5 gradient 5e-4\n";
        if (dispersion_) input << " disp vdw 3\n";
        input << "end\n";
        if (curvature) input << "hessian\n thresh 1e-10\nend\n";
        input << "task dft gradient\n";
        if (curvature) input << "task dft frequencies\n";
        return input.str();
    }
    // Orbitals change the initial guess while all native task settings match
    // the canonical cold input.
    std::string orbitalInputText(const Eigen::VectorXd& positions,
                                 bool curvature) const
    {
        auto text = inputText(positions, curvature);
        const auto end = text.find("end\n", text.find("\ndft\n"));
        text.insert(end, " vectors input seed.movecs output point.movecs\n");
        return text;
    }

private:
    static std::string verifyOrbitalSeed(const std::filesystem::path& directory,
                                         const std::string& expectedDigest = {})
    {
        const auto digest =
            gpr::sha256File((directory / "seed.movecs").string());
        if (digest.empty() ||
            (!expectedDigest.empty() && digest != expectedDigest))
            throw std::runtime_error(
                "Retained NWChem orbital seed hash differs");
        std::ifstream manifest(directory / "seed.sha256", std::ios::binary);
        if (!manifest)
            throw std::runtime_error(
                "Retained NWChem orbital seed hash is absent");
        const std::string recorded((std::istreambuf_iterator<char>(manifest)),
                                   {});
        if (recorded != digest + "\n")
            throw std::runtime_error(
                "Retained NWChem orbital seed hash differs");
        return digest;
    }

    std::pair<quantum::PotentialEvaluation, Eigen::MatrixXd> computeInput(
        const Eigen::VectorXd& positions, bool curvature,
        const std::filesystem::path* orbitalSeed)
    {
        if (positions.size() !=
                static_cast<Eigen::Index>(3 * elements_.size()) ||
            !positions.allFinite())
            throw std::invalid_argument(
                "Finite native NWChem molecular coordinates required");
        const auto directory = root_ / ("point-" + std::to_string(calls_++));
        if (!std::filesystem::create_directory(directory))
            throw std::runtime_error("NWChem point directory must be new");
        std::string orbitalDigest;
        if (orbitalSeed) {
            if (!std::filesystem::is_regular_file(*orbitalSeed))
                throw std::invalid_argument(
                    "NWChem orbital seed must be a regular file");
            const auto digest = gpr::sha256File(orbitalSeed->string());
            if (digest.empty())
                throw std::runtime_error("Cannot hash NWChem orbital seed");
            orbitalDigest = digest;
            std::filesystem::copy_file(*orbitalSeed, directory / "seed.movecs");
            if (gpr::sha256File(orbitalSeed->string()) != digest ||
                gpr::sha256File((directory / "seed.movecs").string()) != digest)
                throw std::runtime_error(
                    "NWChem orbital seed changed during retention");
            std::ofstream manifest(directory / "seed.sha256", std::ios::binary);
            manifest << digest << '\n';
            if (!manifest)
                throw std::runtime_error(
                    "Cannot retain NWChem orbital seed hash");
        }
        {
            std::ofstream input(directory / "point.nw");
            input << (orbitalSeed ? orbitalInputText(positions, curvature)
                                  : inputText(positions, curvature));
            if (!input)
                throw std::runtime_error("Cannot write native NWChem input");
            if (curvature) ++hessianCalls_;
        }
        if (orbitalSeed) verifyOrbitalSeed(directory, orbitalDigest);
        std::vector<std::string> environment;
        for (char** entry = ::environ; entry && *entry; ++entry)
            environment.emplace_back(*entry);
        if (!std::getenv("NWCHEM_BASIS_LIBRARY")) {
            const auto basis = executable_.parent_path().parent_path() /
                               "share/nwchem/libraries";
            if (!std::filesystem::is_directory(basis))
                throw std::runtime_error(
                    "Native NWChem basis directory is absent");
            environment.push_back("NWCHEM_BASIS_LIBRARY=" + basis.string() +
                                  "/");
        }
        std::vector<char*> env;
        for (auto& item: environment)
            env.push_back(item.data());
        env.push_back(nullptr);
        char* arguments[] = {const_cast<char*>(executable_.c_str()),
                             const_cast<char*>("point.nw"), nullptr};
        const pid_t child = fork();
        if (child < 0) throw std::runtime_error("Cannot start native NWChem");
        if (child == 0) {
            if (chdir(directory.c_str()) != 0) _exit(125);
            const int output =
                open("point.out", O_CREAT | O_EXCL | O_WRONLY, 0600);
            if (output < 0 || dup2(output, STDOUT_FILENO) < 0 ||
                dup2(output, STDERR_FILENO) < 0)
                _exit(125);
            close(output);
            execve(executable_.c_str(), arguments, env.data());
            _exit(127);
        }
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(child, &status, 0);
        } while (waited < 0 && errno == EINTR);
        if (orbitalSeed) verifyOrbitalSeed(directory, orbitalDigest);
        if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
            throw std::runtime_error(
                "Native NWChem failed; retained point output identifies the "
                "calculation");
        return orbitalSeed
                   ? readRetainedWithOrbitals(directory, positions, curvature)
                   : readRetained(directory, positions, curvature);
    }

public:
    std::pair<quantum::PotentialEvaluation, Eigen::MatrixXd> compute(
        const Eigen::VectorXd& positions, bool curvature)
    {
        return computeInput(positions, curvature, nullptr);
    }
    // The source guess stays outside the task's input and output files.
    std::pair<quantum::PotentialEvaluation, Eigen::MatrixXd>
    computeWithOrbitals(const Eigen::VectorXd& positions, bool curvature,
                        const std::filesystem::path& seedFile)
    {
        return computeInput(positions, curvature, &seedFile);
    }
    // The caller owns proof that the retained task returned successfully.
    // Reparse the same full-precision records used by fresh evaluations.
private:
    std::pair<quantum::PotentialEvaluation, Eigen::MatrixXd> readRetainedInput(
        const std::filesystem::path& directory,
        const Eigen::VectorXd& positions, bool curvature, bool orbitals) const
    {
        std::ifstream input(directory / "point.nw", std::ios::binary);
        if (!input)
            throw std::runtime_error("Retained native NWChem input is absent");
        const std::string text((std::istreambuf_iterator<char>(input)), {});
        if (text != (orbitals ? orbitalInputText(positions, curvature)
                              : inputText(positions, curvature)))
            throw std::invalid_argument(
                "Retained NWChem coordinates or input settings differ");
        std::ifstream output(directory / "point.out");
        std::string line;
        quantum::PotentialEvaluation result;
        result.gradient = Eigen::VectorXd::Zero(positions.size());
        bool energy = false, gradient = false;
        while (std::getline(output, line)) {
            const auto marker = line.find("Total DFT energy =");
            if (marker != std::string::npos) {
                std::istringstream value(line.substr(marker + 18));
                if (!(value >> result.energy))
                    throw std::runtime_error("Invalid NWChem energy record");
                energy = true;
            }
            if (line.find("DFT ENERGY GRADIENTS") != std::string::npos) {
                std::size_t found = 0;
                while (found < elements_.size() && std::getline(output, line)) {
                    std::istringstream row(line);
                    int index;
                    std::string element;
                    double x, y, z, gx, gy, gz;
                    if (!(row >> index >> element >> x >> y >> z >> gx >> gy >>
                          gz))
                        continue;
                    if (index != static_cast<int>(found + 1) ||
                        element != elements_[found])
                        throw std::runtime_error(
                            "NWChem gradient atom identity differs");
                    result.gradient.segment<3>(3 * found) =
                        Eigen::Vector3d(gx, gy, gz);
                    ++found;
                }
                if (found != elements_.size())
                    throw std::runtime_error(
                        "Incomplete NWChem gradient table");
                gradient = true;
            }
        }
        // The display table rounds gradients to six decimal places. The
        // native task record retains the force precision required by Newton.
        std::ifstream machine(directory / "point.ecce");
        bool preciseEnergy = false, preciseGradient = false;
        while (std::getline(machine, line)) {
            if (line.rfind("task_gradient%", 0) != 0) continue;
            const std::string gradientKey = "%begin%total gradient%",
                              energyKey = "%begin%total energy%";
            const auto gradientAt = line.find(gradientKey),
                       energyAt = line.find(energyKey);
            if (energyAt != std::string::npos) {
                if (!(machine >> result.energy))
                    throw std::runtime_error(
                        "Invalid full-precision NWChem energy");
                preciseEnergy = true;
            }
            if (gradientAt != std::string::npos) {
                const auto begin = gradientAt + gradientKey.size(),
                           end = line.find('%', begin);
                if (end == std::string::npos)
                    throw std::runtime_error(
                        "Missing native NWChem gradient dimensions");
                std::istringstream dimensions(line.substr(begin, end - begin));
                std::size_t rows, atoms;
                if (!(dimensions >> rows >> atoms) || rows != 3 ||
                    atoms != elements_.size())
                    throw std::runtime_error(
                        "Native NWChem gradient dimensions differ");
                for (Eigen::Index k = 0; k < positions.size(); ++k)
                    if (!(machine >> result.gradient[k]))
                        throw std::runtime_error(
                            "Incomplete full-precision NWChem gradient");
                machine >> std::ws;
                std::string finish;
                std::getline(machine, finish);
                if (finish.find("%end%total gradient%") == std::string::npos)
                    throw std::runtime_error(
                        "Invalid native NWChem gradient termination");
                preciseGradient = true;
            }
        }
        if (!preciseEnergy || !preciseGradient)
            throw std::runtime_error(
                "Full-precision native NWChem task output required");
        if (!energy || !gradient || !std::isfinite(result.energy) ||
            !result.gradient.allFinite())
            throw std::runtime_error(
                "Native NWChem energy/gradient result is incomplete");
        Eigen::MatrixXd hessian;
        if (curvature) {
            std::ifstream file(directory / "point.hess");
            hessian.resize(positions.size(), positions.size());
            for (Eigen::Index i = 0; i < positions.size(); ++i)
                for (Eigen::Index j = 0; j <= i; ++j) {
                    std::string token;
                    if (!(file >> token))
                        throw std::runtime_error(
                            "Incomplete native NWChem Hessian");
                    for (auto& c: token)
                        if (c == 'D' || c == 'd') c = 'E';
                    std::size_t consumed = 0;
                    const double value = std::stod(token, &consumed);
                    if (consumed != token.size() || !std::isfinite(value))
                        throw std::runtime_error(
                            "Invalid native NWChem Hessian value");
                    hessian(i, j) = hessian(j, i) = value;
                }
            std::string extra;
            if (file >> extra)
                throw std::runtime_error("Extra native NWChem Hessian records");
        }
        return {std::move(result), std::move(hessian)};
    }

public:
    std::pair<quantum::PotentialEvaluation, Eigen::MatrixXd> readRetained(
        const std::filesystem::path& directory,
        const Eigen::VectorXd& positions, bool curvature) const
    {
        return readRetainedInput(directory, positions, curvature, false);
    }
    std::pair<quantum::PotentialEvaluation, Eigen::MatrixXd>
    readRetainedWithOrbitals(const std::filesystem::path& directory,
                             const Eigen::VectorXd& positions,
                             bool curvature) const
    {
        const auto digest = verifyOrbitalSeed(directory);
        auto result = readRetainedInput(directory, positions, curvature, true);
        verifyOrbitalSeed(directory, digest);
        return result;
    }
    quantum::PotentialEvaluation evaluate(const Eigen::VectorXd& positions)
    {
        return compute(positions, false).first;
    }
    Eigen::MatrixXd hessian(const Eigen::VectorXd& positions)
    {
        return compute(positions, true).second;
    }
    auto evaluateWithHessian(const Eigen::VectorXd& positions)
    {
        return compute(positions, true);
    }
    std::size_t calls() const noexcept
    {
        return calls_.load();
    }
    std::size_t hessianCalls() const noexcept
    {
        return hessianCalls_.load();
    }
};
}  // namespace gpr::potentials
