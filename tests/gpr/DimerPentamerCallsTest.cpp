// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// The python TestDimer LJ pentamer, pinned at the same oracle counts as
// python/tests/test_dimer_pentamer_calls.py. The parameter block is the
// one GPDimer.run builds: canonical readcon dimer defaults, then the
// python GP defaults (lambda 10, lambda_limit 1e20, noise 1e-4), fmax
// 0.05 and 200 outer steps. The orientation is numpy
// Generator(PCG64, seed 42).standard_normal((5, 3)), normalized and
// scaled by 0.01 (numpy 2.5.5). Masses are ASE's Ne mass, 20.1797.

#include <gtest/gtest.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gpr/AtomicDimer.h"
#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/ForceNorm.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/potentials/PotentialWrapper.h"

namespace {

constexpr double kFmax = 0.05;
constexpr double kSaddleEnergy = -8.480628;
constexpr double kNeonMass = 20.1797;
constexpr int kAtoms = 5;

// numpy 2.5.5: Generator(42).standard_normal((5, 3)), normalized, times 0.01.
constexpr double kOrientation[15] = {
    0.0008855403779416295, -0.003022304884372348,  0.0021808913241645545,
    0.0027333815193518844, -0.005669916631290541,  -0.003784272721384704,
    0.0003715178651232852, -0.0009190347484652404, -4.8825958092650634e-05,
    -0.002479036759715254, 0.002555624435783889,   0.0022603464335335995,
    0.0001918922592761502, 0.003275883338256932,   0.001358632079182291};

// The Python pin's oracle is ASE's LennardJones. NumPy's power ufunc does
// not round like a scalar cube, so a reimplementation drifts by an ulp and
// the longer max-atom search takes a different path. This worker is that
// calculator: epsilon = 1, sigma = 1, rc = 30, smooth = False, cell 30 A,
// pbc off.
class AseLennardJones {
public:
    AseLennardJones() : AseLennardJones(defaultPython(), kScript) { }

    AseLennardJones(const char* python_bin, const char* script)
    {
        int to_child[2] = {-1, -1};
        int from_child[2] = {-1, -1};
        if (pipe(to_child) != 0 || pipe(from_child) != 0)
            throw std::runtime_error("ASE oracle pipe failed");
        pid_ = fork();
        if (pid_ < 0) {
            close(to_child[0]);
            close(to_child[1]);
            close(from_child[0]);
            close(from_child[1]);
            throw std::runtime_error("ASE oracle fork failed");
        }
        if (pid_ == 0) {
            dup2(to_child[0], STDIN_FILENO);
            dup2(from_child[1], STDOUT_FILENO);
            close(to_child[0]);
            close(to_child[1]);
            close(from_child[0]);
            close(from_child[1]);
            execlp(python_bin, python_bin, "-c", script,
                   static_cast<char*>(nullptr));
            _exit(127);
        }
        close(to_child[0]);
        close(from_child[1]);
        to_child_ = to_child[1];
        from_child_ = from_child[0];
        char ready = 0;
        if (!readAll(from_child_, &ready, 1) || ready != 'R') {
            throw std::runtime_error("ASE oracle startup failed: " +
                                     describeChildExit());
        }
    }

    ~AseLennardJones()
    {
        if (to_child_ >= 0) close(to_child_);
        if (from_child_ >= 0) close(from_child_);
        if (pid_ > 0) {
            int status = 0;
            while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) { }
        }
    }

    AseLennardJones(const AseLennardJones&) = delete;
    AseLennardJones& operator=(const AseLennardJones&) = delete;

    void evaluate(const double* positions, double* forces, double* energy)
    {
        if (!writeAll(to_child_, positions, sizeof(double) * 3 * kAtoms)) {
            throw std::runtime_error("ASE oracle write failed: " +
                                     describeChildExit());
        }
        double reply[1 + 3 * kAtoms];
        if (!readAll(from_child_, reply, sizeof(reply))) {
            throw std::runtime_error("ASE oracle read failed: " +
                                     describeChildExit());
        }
        if (energy) *energy = reply[0];
        if (forces) std::memcpy(forces, reply + 1, sizeof(double) * 3 * kAtoms);
    }

private:
    static const char* defaultPython()
    {
        const char* env = std::getenv("GPR_ASE_PYTHON");
        return (env != nullptr && env[0] != '\0') ? env : "python3";
    }

    static ssize_t writeWithoutSigpipe(int fd, const void* data,
                                       std::size_t bytes)
    {
        sigset_t sigpipe_mask;
        sigemptyset(&sigpipe_mask);
        sigaddset(&sigpipe_mask, SIGPIPE);
        sigset_t old_mask;
        const bool masked =
            pthread_sigmask(SIG_BLOCK, &sigpipe_mask, &old_mask) == 0;
        bool was_pending = false;
        if (masked) {
            sigset_t pending;
            sigemptyset(&pending);
            was_pending = sigpending(&pending) == 0 &&
                          sigismember(&pending, SIGPIPE) == 1;
        }

        ssize_t wrote = -1;
        int saved_errno = 0;
        do {
            wrote = ::write(fd, data, bytes);
            saved_errno = errno;
        } while (wrote < 0 && saved_errno == EINTR);

        if (masked) {
            if (wrote < 0 && saved_errno == EPIPE && !was_pending) {
                timespec zero{0, 0};
                sigtimedwait(&sigpipe_mask, nullptr, &zero);
            }
            pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
        }
        errno = saved_errno;
        return wrote;
    }

    static bool writeAll(int fd, const void* data, std::size_t bytes)
    {
        const auto* cursor = static_cast<const char*>(data);
        while (bytes > 0) {
            const ssize_t wrote = writeWithoutSigpipe(fd, cursor, bytes);
            if (wrote <= 0) return false;
            cursor += wrote;
            bytes -= static_cast<std::size_t>(wrote);
        }
        return true;
    }

    static bool readAll(int fd, void* data, std::size_t bytes)
    {
        auto* cursor = static_cast<char*>(data);
        while (bytes > 0) {
            ssize_t got = -1;
            do {
                got = ::read(fd, cursor, bytes);
            } while (got < 0 && errno == EINTR);
            if (got <= 0) return false;
            cursor += got;
            bytes -= static_cast<std::size_t>(got);
        }
        return true;
    }

    std::string describeChildExit()
    {
        if (to_child_ >= 0) {
            close(to_child_);
            to_child_ = -1;
        }
        if (from_child_ >= 0) {
            close(from_child_);
            from_child_ = -1;
        }
        if (pid_ <= 0) return "child process already closed";
        int status = 0;
        pid_t rc = -1;
        do {
            rc = waitpid(pid_, &status, 0);
        } while (rc < 0 && errno == EINTR);
        pid_ = -1;
        if (rc < 0)
            return std::string("waitpid failed: ") + std::strerror(errno);
        if (WIFEXITED(status)) {
            return "child exited with status " +
                   std::to_string(WEXITSTATUS(status));
        }
        if (WIFSIGNALED(status)) {
            return "child terminated by signal " +
                   std::to_string(WTERMSIG(status));
        }
        return "child stopped unexpectedly";
    }

    static constexpr const char* kScript =
        "import sys\n"
        "import numpy as np\n"
        "from ase import Atoms\n"
        "from ase.calculators.lj import LennardJones\n"
        "atoms = Atoms('Ne5', positions=np.zeros((5, 3)), "
        "cell=[30.0, 30.0, 30.0], pbc=False)\n"
        "atoms.calc = LennardJones(epsilon=1.0, sigma=1.0, rc=30.0, "
        "smooth=False)\n"
        "stdin = sys.stdin.buffer\n"
        "stdout = sys.stdout.buffer\n"
        "stdout.write(b'R')\n"
        "stdout.flush()\n"
        "while True:\n"
        "    raw = stdin.read(15 * 8)\n"
        "    if len(raw) < 15 * 8:\n"
        "        break\n"
        "    coords = np.frombuffer(raw, dtype='<f8').copy().reshape(5, 3)\n"
        "    atoms.set_positions(coords)\n"
        "    energy = np.float64(atoms.get_potential_energy())\n"
        "    forces = np.ascontiguousarray(atoms.get_forces(), "
        "dtype='<f8').reshape(-1)\n"
        "    stdout.write(energy.tobytes())\n"
        "    stdout.write(forces.tobytes())\n"
        "    stdout.flush()\n";

    int to_child_ = -1;
    int from_child_ = -1;
    pid_t pid_ = -1;
};

AseLennardJones& aseOracle()
{
    static AseLennardJones oracle;
    return oracle;
}

struct Pin {
    ConvergenceNormType norm;
    gpr::GPModelProfile profile;
    int lower;
    const char* name;
};

std::vector<double> componentPositions(const std::string& path)
{
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string line;
    while (std::getline(in, line)) {
        if (line == "Coordinates of Component 1") break;
    }
    std::vector<double> coords;
    for (int atom = 0; atom < kAtoms; ++atom) {
        if (!std::getline(in, line))
            throw std::runtime_error("short coordinate block in " + path);
        std::istringstream row(line);
        double x = 0.0, y = 0.0, z = 0.0;
        row >> x >> y >> z;
        coords.push_back(x);
        coords.push_back(y);
        coords.push_back(z);
    }
    return coords;
}

gpr::Coord startGeometry()
{
    const std::vector<double> reactant =
        componentPositions("examples/lj-pentamer/reactant.con");
    const std::vector<double> product =
        componentPositions("examples/lj-pentamer/product.con");
    gpr::Coord positions(1, 3 * kAtoms);
    for (int i = 0; i < 3 * kAtoms; ++i)
        positions(0, i) = 0.6 * reactant[i] + 0.4 * product[i];
    return positions;
}

gpr::AtomsConfiguration pentamerConfig(const gpr::Coord& positions)
{
    gpr::AtomsConfiguration cfg;
    cfg.positions = positions;
    cfg.is_frozen.resize(1, kAtoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, kAtoms);
    for (int atom = 0; atom < kAtoms; ++atom)
        cfg.id(0, atom) = atom;
    cfg.atomicNrs.resize(1, kAtoms);
    cfg.atomicNrs.setConstant(10);
    cfg.atomic_masses = Eigen::VectorXd::Constant(kAtoms, kNeonMass);
    cfg.type.resize(1, kAtoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(kAtoms);
    cfg.atoms_mov.type.setZero();
    cfg.atoms_mov.positions = positions;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype.setConstant(EMPTY);
    cfg.n_pt = 0;
    aux::ProblemSetUp setup;
    setup.setPairtypeForMovingAtoms(cfg.atoms_mov.type, cfg.n_pt, cfg.pairtype);
    return cfg;
}

gpr::InputParameters pythonDimerParameters(ConvergenceNormType norm)
{
    gpr::InputParameters params;
    gpr::CanonicalDimerDefaultOptions options;
    options.report_level = 0;
    gpr::applyCanonicalReadconDimerDefaults(params, options);
    params.gp_sigma2.value = 1e-4;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-4;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 400;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.lambda_limit.value = 1e20;
    params.lambda.value = 10.0;
    params.check_derivative.value = "false";
    params.T_dimer.value = kFmax;
    params.num_bigiter.value = 200;
    params.convergence_force_norm.value = static_cast<int>(norm);
    return params;
}

class PentamerPinTest : public ::testing::TestWithParam<Pin> { };

TEST_P(PentamerPinTest, CertifiedSaddleAtThePinnedCallCount)
{
    const Pin pin = GetParam();
    const gpr::Coord positions = startGeometry();
    const gpr::AtomsConfiguration cfg = pentamerConfig(positions);
    const gpr::InputParameters params = pythonDimerParameters(pin.norm);
    EXPECT_DOUBLE_EQ(params.prior_nu.value, 20.0);
    EXPECT_DOUBLE_EQ(params.prior_s2.value, 1.0);

    gpr::Observation initial;
    initial.R.resize(0, 3 * kAtoms);
    initial.E.resize(0, 1);
    initial.G.resize(0, 3 * kAtoms);
    gpr::Observation middle;
    middle.R = positions;
    middle.E.resize(0, 1);
    middle.G.resize(0, 3 * kAtoms);
    gpr::Coord orientation(1, 3 * kAtoms);
    for (int i = 0; i < 3 * kAtoms; ++i)
        orientation(0, i) = kOrientation[i];

    atmd::AtomicDimer dimer;
    dimer.initialize(params, initial, middle, orientation, cfg);
    ASSERT_NE(dimer.getGPRModel(), nullptr);
    // GPDimer applies Surrogate.map() before the profile. The C++ model
    // default leaves the HS-SVD backend on and the PSIS grid off.
    auto* model = dimer.getGPRModel();
    model->setUncertaintyMode(gpr::UncertaintyMode::MAP);
    model->setUsePsisLaplace(false);
    model->setUsePsisDeterministicGrid(true);
    model->setUseDeltaMethod(false);
    model->setRFFFeaturesRequested(0);
    model->setHssvdBackend(false);
    model->setDisableOutputNormalization(false);
    model->setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::SCG);
    model->setModelProfile(pin.profile);
    // Start the ASE worker before the search so the fork happens outside
    // the dimer's evaluation.
    (void)aseOracle();

    pot::PotentialWrapper lj([](long n, const double* r, const int*,
                                double* force, double* energy, double*,
                                const double*) {
        if (n != kAtoms)
            throw std::runtime_error("pentamer oracle expects 5 atoms");
        aseOracle().evaluate(r, force, energy);
    });
    dimer.execute(lj);

    const auto calls = dimer.getTotalForceCalls();
    EXPECT_TRUE(dimer.getConverged()) << pin.name << " calls=" << calls;
    EXPECT_TRUE(dimer.getForceStopCertified()) << pin.name;
    EXPECT_EQ(dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::ForceConverged)
        << pin.name;
    EXPECT_GE(calls, pin.lower) << pin.name;
    EXPECT_LE(calls, pin.lower + 3) << pin.name;

    const Eigen::VectorXd final_coord = dimer.getFinalCoordOfMidPoint();
    ASSERT_EQ(final_coord.size(), 3 * kAtoms);
    std::vector<double> final_forces(static_cast<std::size_t>(3 * kAtoms));
    double final_energy = 0.0;
    aseOracle().evaluate(final_coord.data(), final_forces.data(),
                         &final_energy);
    EXPECT_NEAR(final_energy, kSaddleEnergy, 1e-3) << pin.name;
    const double force =
        gpr::forceNorm(Eigen::Map<const Eigen::VectorXd>(final_forces.data(),
                                                         final_coord.size()),
                       pin.norm);
    EXPECT_LT(force, kFmax) << pin.name;
}

INSTANTIATE_TEST_SUITE_P(
    LjPentamer, PentamerPinTest,
    ::testing::Values(Pin{ConvergenceNormType::L2_NORM,
                          gpr::GPModelProfile::EXTENDED, 49, "l2+extended"},
                      Pin{ConvergenceNormType::L2_NORM,
                          gpr::GPModelProfile::GPRD_ZBL, 56, "l2+gprd_zbl"},
                      Pin{ConvergenceNormType::MAX_FORCE_ON_ATOM,
                          gpr::GPModelProfile::EXTENDED, 52,
                          "max_force_on_atom+extended"},
                      Pin{ConvergenceNormType::MAX_FORCE_ON_ATOM,
                          gpr::GPModelProfile::GPRD_ZBL, 56,
                          "max_force_on_atom+gprd_zbl"}));

TEST(AseOraclePipeTest,
     MissingModuleAndBrokenPipeReportReadableErrorWithoutSigpipe)
{
    double coords[3 * kAtoms] = {};
    double forces[3 * kAtoms] = {};
    double energy = 0.0;

    // 1. Missing python module must throw a readable runtime_error naming
    // exit status rather than failing with generic "read failed" or SIGPIPE.
    try {
        AseLennardJones missing("python3",
                                "import definitely_nonexistent_ase_mod_xyz\n");
        missing.evaluate(coords, forces, &energy);
        FAIL() << "expected std::runtime_error for missing module";
    } catch (const std::runtime_error& err) {
        const std::string msg = err.what();
        EXPECT_NE(msg.find("exit"), std::string::npos) << msg;
    }

    // 2. Writing to a child that closed stdin and exited must not kill the
    // test with SIGPIPE (exit 141); it must throw with the child's exit code.
    try {
        AseLennardJones broken("python3",
                               "import sys\n"
                               "sys.stdin.close()\n"
                               "sys.stdout.buffer.write(b'R')\n"
                               "sys.stdout.buffer.flush()\n"
                               "sys.exit(42)\n");
        broken.evaluate(coords, forces, &energy);
        FAIL() << "expected std::runtime_error for broken pipe";
    } catch (const std::runtime_error& err) {
        const std::string msg = err.what();
        EXPECT_NE(msg.find("42"), std::string::npos) << msg;
    }
}

}  // namespace
