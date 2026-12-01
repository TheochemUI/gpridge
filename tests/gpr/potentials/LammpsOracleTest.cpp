// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// LAMMPS as the gpridge oracle. The force test compares liblammps_engine.so
// with a direct `lmp` run of the same pair style. The searches start from
// examples/lammps: a free Ne between two frozen neighbours, lj/cut 10.0,
// epsilon 0.2 eV, sigma 2.5 A. The barrier sits at x = 8.

#include <gtest/gtest.h>
#include <sys/wait.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gpr/potentials/EnginePotential.h"
#include "gpr/potentials/EngineRegistry.h"
#include "readcon-core.h"
#include "readcon-core.hpp"

namespace {

std::string envOrEmpty(const char* name)
{
    const char* value = std::getenv(name);
    return value != nullptr ? value : std::string();
}

std::string quote(const std::string& text)
{
    std::string out = "'";
    for (char c: text) {
        if (c == '\'')
            out += "'\\''";
        else
            out += c;
    }
    out += "'";
    return out;
}

struct Proc {
    int code = -1;
    std::string out;
    std::string err;
};

Proc run(const std::filesystem::path& dir, const std::vector<std::string>& args)
{
    const auto out_path = dir / "stdout.txt";
    const auto err_path = dir / "stderr.txt";
    std::string cmd = "cd " + quote(dir.string()) + " &&";
    for (const auto& arg: args)
        cmd += " " + quote(arg);
    cmd += " > " + quote(out_path.string()) + " 2> " + quote(err_path.string());
    Proc proc;
    const int status = std::system(cmd.c_str());
    if (status < 0 || !WIFEXITED(status))
        proc.code = status < 0 ? status : -1;
    else
        proc.code = WEXITSTATUS(status);
    std::ifstream out(out_path);
    std::ifstream err(err_path);
    proc.out.assign(std::istreambuf_iterator<char>(out), {});
    proc.err.assign(std::istreambuf_iterator<char>(err), {});
    return proc;
}

std::string requireEnv(const char* name)
{
    const std::string value = envOrEmpty(name);
    if (value.empty()) {
        ADD_FAILURE() << name << " is required for the LAMMPS oracle tests";
    }
    return value;
}

double ljEnergy(double r, double eps, double sigma)
{
    const double sr6 = std::pow(sigma / r, 6.0);
    return 4.0 * eps * (sr6 * sr6 - sr6);
}

double ljForce(double r, double eps, double sigma)
{
    const double sr6 = std::pow(sigma / r, 6.0);
    // Magnitude. The right-hand atom's force is the negation: attraction
    // pulls it toward the left atom.
    return std::fabs(24.0 * eps * (2.0 * sr6 * sr6 - sr6) / r);
}

}  // namespace

TEST(LammpsOracle, EngineAgreesWithADirectLammpsRun)
{
    const std::string engine = requireEnv("GPR_LAMMPS_ENGINE");
    const std::string lammps_bin = requireEnv("LAMMPS_BIN");
    const std::string lammpc = requireEnv("LAMMPC_LIBRARY");
    if (engine.empty() || lammps_bin.empty() || lammpc.empty()) return;
    ASSERT_EQ(setenv("LAMMPC_LIBRARY", lammpc.c_str(), 1), 0);

    const auto dir =
        std::filesystem::temp_directory_path() / "gpr-lammps-force";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream in(dir / "in.force");
        in << "units metal\n"
           << "atom_style atomic\n"
           << "boundary f f f\n"
           << "atom_modify map array\n"
           << "region box block 0 20 0 20 0 20\n"
           << "create_box 1 box\n"
           << "mass 1 20.180\n"
           << "pair_style lj/cut 10.0\n"
           << "pair_coeff 1 1 0.2 2.5\n"
           << "create_atoms 1 single 5.0 5.0 5.0\n"
           << "create_atoms 1 single 8.0 5.0 5.0\n"
           << "thermo_style custom step pe\n"
           << "run 0\n"
           << "write_dump all custom dump.force id type x y z fx fy fz "
              "modify format float %.17g\n";
    }
    const Proc lmp = run(dir, {lammps_bin, "-in", "in.force", "-log",
                               "log.lammps", "-screen", "none"});
    ASSERT_EQ(lmp.code, 0) << lmp.out << lmp.err;

    double lmp_energy = 0.0;
    {
        std::ifstream log(dir / "log.lammps");
        std::string line;
        std::string last;
        while (std::getline(log, line)) {
            const auto first = line.find_first_not_of(" \t");
            if (first == std::string::npos) continue;
            const std::string text = line.substr(first);
            if (text.empty() || text[0] < '0' || text[0] > '9') continue;
            std::istringstream probe(text);
            double step = 0.0;
            double energy = 0.0;
            // The run footer starts with a percentage. The thermo row is
            // step and potential energy, indented.
            if (!(probe >> step >> energy)) continue;
            last = text;
        }
        std::istringstream row(last);
        double step = 0.0;
        row >> step >> lmp_energy;
        ASSERT_TRUE(row) << last;
    }
    double lmp_fx = 0.0;
    {
        std::ifstream dump(dir / "dump.force");
        std::string line;
        bool atoms = false;
        int seen = 0;
        while (std::getline(dump, line)) {
            if (line == "ITEM: ATOMS id type x y z fx fy fz") {
                atoms = true;
                continue;
            }
            if (!atoms || line.rfind("ITEM:", 0) == 0) continue;
            int id = 0;
            int type = 0;
            double x = 0, y = 0, z = 0, fx = 0, fy = 0, fz = 0;
            std::istringstream row(line);
            row >> id >> type >> x >> y >> z >> fx >> fy >> fz;
            if (id == 2) lmp_fx = fx;
            ++seen;
        }
        ASSERT_EQ(seen, 2);
    }

    const double expected_e = ljEnergy(3.0, 0.2, 2.5);
    const double expected_f = ljForce(3.0, 0.2, 2.5);
    EXPECT_NEAR(lmp_energy, expected_e, 1e-8);
    // Atom 2 sits at larger x, so the attractive force on it is negative.
    EXPECT_NEAR(lmp_fx, -expected_f, 1e-8);

    pot::EngineRequest request;
    request.potential = "lammps";
    request.lammps_params_path = (std::filesystem::path(MESON_SOURCE_ROOT) /
                                  "examples/lammps/lj-cut.params")
                                     .string();
    request.engine_dir = std::filesystem::path(engine).parent_path().string();
    std::string err;
    auto opened = pot::openEngine(request, err);
    ASSERT_NE(opened, nullptr) << err;
    const double positions[6] = {5, 5, 5, 8, 5, 5};
    const int z[2] = {10, 10};
    const double box[9] = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    double forces[6] = {};
    double energy = 0.0;
    ASSERT_EQ(opened->force(2, positions, z, box, forces, &energy, nullptr), 0);
    EXPECT_NEAR(energy, lmp_energy, 1e-8);
    EXPECT_NEAR(forces[0], -lmp_fx, 1e-8);
    EXPECT_NEAR(forces[3], lmp_fx, 1e-8);
    EXPECT_NEAR(forces[1], 0.0, 1e-8);
    EXPECT_NEAR(forces[4], 0.0, 1e-8);
    std::filesystem::remove_all(dir);
}

TEST(LammpsOracle, DimerConvergesOnTheKnownBarrier)
{
    const std::string gprd = requireEnv("GPRD_BIN");
    const std::string engine = requireEnv("GPR_LAMMPS_ENGINE");
    const std::string lammpc = requireEnv("LAMMPC_LIBRARY");
    if (gprd.empty() || engine.empty() || lammpc.empty()) return;
    const auto root = std::filesystem::path(MESON_SOURCE_ROOT);
    const auto dir =
        std::filesystem::temp_directory_path() / "gpr-lammps-dimer";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const Proc proc = run(
        dir, {gprd, "--pos", (root / "examples/lammps/saddle.con").string(),
              "--orient", (root / "examples/lammps/orient.dat").string(),
              "--potential", "lammps", "--lammps-params",
              (root / "examples/lammps/lj-cut.params").string(), "--engine-dir",
              std::filesystem::path(engine).parent_path().string(),
              "--gp-nonperiodic", "true", "--gp-observation-archive", "off"});
    ASSERT_EQ(proc.code, 0) << proc.out << proc.err;
    EXPECT_NE(proc.out.find("Final midpoint curvature:"), std::string::npos)
        << proc.out;
    const auto curv = proc.out.find("Final midpoint curvature:");
    ASSERT_NE(curv, std::string::npos);
    double curvature = 0.0;
    {
        std::istringstream row(proc.out.substr(curv));
        std::string word;
        row >> word >> word >> word >> curvature;
    }
    EXPECT_LT(curvature, 0.0) << proc.out;
    const auto marker = proc.out.find("Final midpoint coordinates");
    ASSERT_NE(marker, std::string::npos) << proc.out;
    const auto end = proc.out.find("End of final midpoint coordinates", marker);
    ASSERT_NE(end, std::string::npos) << proc.out;
    std::istringstream coords(proc.out.substr(marker, end - marker));
    std::vector<double> xs;
    std::vector<double> ys;
    std::string skip;
    std::getline(coords, skip);  // the heading
    double x = 0, y = 0, z = 0;
    while (coords >> x >> y >> z) {
        xs.push_back(x);
        ys.push_back(y);
    }
    ASSERT_FALSE(xs.empty()) << proc.out;
    // One line is the free atom. Three lines are frozen, free, frozen.
    const std::size_t free = xs.size() == 1 ? 0 : 1;
    ASSERT_LT(free, xs.size()) << proc.out;
    EXPECT_NEAR(xs[free], 8.0, 0.05) << proc.out;
    EXPECT_NEAR(ys[free], 10.0, 1e-6);
    std::filesystem::remove_all(dir);
}

TEST(LammpsOracle, NebConvergesOnTheKnownBarrier)
{
    const std::string gprn = requireEnv("GPRN_BIN");
    const std::string engine = requireEnv("GPR_LAMMPS_ENGINE");
    const std::string lammpc = requireEnv("LAMMPC_LIBRARY");
    if (gprn.empty() || engine.empty() || lammpc.empty()) return;
    const auto root = std::filesystem::path(MESON_SOURCE_ROOT);
    const auto dir = std::filesystem::temp_directory_path() / "gpr-lammps-neb";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const Proc proc =
        run(dir, {gprn,
                  "--reactant",
                  (root / "examples/lammps/reactant.con").string(),
                  "--product",
                  (root / "examples/lammps/product.con").string(),
                  "--potential",
                  "lammps",
                  "--lammps-params",
                  (root / "examples/lammps/lj-cut.params").string(),
                  "--engine-dir",
                  std::filesystem::path(engine).parent_path().string(),
                  "--nebmode",
                  "gp_oie",
                  "--nimages",
                  "3",
                  "--gp-nonperiodic",
                  "true",
                  "--gp-observation-archive",
                  "off",
                  "--output",
                  (dir / "path.h5").string(),
                  "--con-output",
                  (dir / "path.con").string()});
    ASSERT_EQ(proc.code, 0) << proc.out << proc.err;
    EXPECT_NE(proc.out.find("Barrier energy (eV):"), std::string::npos)
        << proc.out;
    EXPECT_NE(proc.out.find("Saddle oracled: yes"), std::string::npos)
        << proc.out;

    std::ifstream con(dir / "path.con");
    ASSERT_TRUE(con.good()) << proc.out;
    std::vector<double> free_x;
    std::string line;
    std::vector<double> xs;
    std::vector<int> flags;
    bool coordinates = false;
    while (std::getline(con, line)) {
        if (line.rfind("Coordinates of", 0) == 0) {
            coordinates = true;
            continue;
        }
        if (line.find(" of Component") != std::string::npos) {
            coordinates = false;
            continue;
        }
        if (!coordinates) continue;
        std::istringstream row(line);
        double x = 0, y = 0, z = 0;
        int fixed = -1;
        int id = -1;
        if (!(row >> x >> y >> z >> fixed >> id)) continue;
        // 0 is moving. Any other value is frozen: legacy 1, or the spec
        // axis mask (7 when every axis is frozen).
        xs.push_back(x);
        flags.push_back(fixed);
        if (xs.size() == 3) {
            EXPECT_NE(flags[0], 0);
            EXPECT_EQ(flags[1], 0);
            EXPECT_NE(flags[2], 0);
            free_x.push_back(xs[1]);
            xs.clear();
            flags.clear();
        }
    }
    ASSERT_GE(free_x.size(), 3u) << proc.out;
    bool at_barrier = false;
    for (double x: free_x)
        if (std::abs(x - 8.0) < 0.05) at_barrier = true;
    EXPECT_TRUE(at_barrier) << proc.out;
    std::filesystem::remove_all(dir);
}

// One element, two frozen atoms. The path file is spec-v3: a frozen atom
// is the axis mask, and each image carries energy / neb_band / neb_bead.
TEST(LammpsOracle, SingleComponentPathKeepsFrozenAtomsAndEnergy)
{
    const std::string gprn = requireEnv("GPRN_BIN");
    if (gprn.empty()) return;
    const auto dir = std::filesystem::temp_directory_path() / "gpr-path-frozen";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto frame = [](double free_x) {
        std::ostringstream text;
        text << "single component Ne, two frozen neighbours\n"
             << "lj path\n"
             << "20.0 20.0 20.0\n"
             << "90.0 90.0 90.0\n"
             << "header3\n"
             << "header4\n"
             << "1\n"
             << "3\n"
             << "20.180\n"
             << "Ne\n"
             << "Coordinates of Component 1\n"
             << "4.0 10.0 10.0 1 0\n"
             << free_x << " 10.0 10.0 0 1\n"
             << "12.0 10.0 10.0 1 2\n";
        return text.str();
    };
    {
        std::ofstream reactant(dir / "reactant.con");
        reactant << frame(6.0);
        std::ofstream product(dir / "product.con");
        product << frame(9.0);
    }
    const Proc proc = run(dir, {gprn,
                                "--reactant",
                                (dir / "reactant.con").string(),
                                "--product",
                                (dir / "product.con").string(),
                                "--potential",
                                "lj",
                                "--nebmode",
                                "standard",
                                "--nimages",
                                "3",
                                "--max-iterations",
                                "1",
                                "--converged-force",
                                "1",
                                "--idpp",
                                "false",
                                "--climbing-image",
                                "false",
                                "--gp-observation-archive",
                                "off",
                                "--output",
                                (dir / "path.h5").string(),
                                "--con-output",
                                (dir / "path.con").string()});
    ASSERT_TRUE(proc.code == 0 || proc.code == 2) << proc.out << proc.err;

    const readcon::Trajectory band(dir / "path.con", false);
    ASSERT_GE(band.size(), 3u) << proc.out;
    for (std::size_t i = 0; i < band.size(); ++i) {
        const readcon::ConFrame frame = band.at(i);
        const readcon::RKRConFrame* raw = frame.get_handle();
        EXPECT_TRUE(std::isfinite(readcon::rkr_frame_energy(raw))) << proc.out;
        EXPECT_TRUE(std::isfinite(readcon::rkr_frame_fmax(raw))) << proc.out;
        EXPECT_NE(readcon::rkr_frame_neb_bead(raw), static_cast<uint64_t>(-1));
        EXPECT_EQ(readcon::rkr_frame_neb_band(raw), 0u);
        char* meta = readcon::rkr_frame_metadata_json(raw);
        ASSERT_NE(meta, nullptr);
        const std::string json(meta);
        readcon::rkr_free_string(meta);
        EXPECT_NE(json.find("\"energy\""), std::string::npos) << json;
        EXPECT_NE(json.find("\"neb_bead\""), std::string::npos) << json;
        EXPECT_NE(json.find("\"role\""), std::string::npos) << json;

        readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(raw);
        ASSERT_NE(cf, nullptr);
        ASSERT_EQ(cf->num_atoms, 3u);
        int frozen = 0;
        int moving = 0;
        for (uintptr_t a = 0; a < cf->num_atoms; ++a) {
            const auto& atom = cf->atoms[a];
            if (atom.is_fixed) {
                ++frozen;
                EXPECT_TRUE(atom.fixed_x && atom.fixed_y && atom.fixed_z);
            } else {
                ++moving;
                EXPECT_FALSE(atom.fixed_x || atom.fixed_y || atom.fixed_z);
            }
        }
        EXPECT_EQ(frozen, 2);
        EXPECT_EQ(moving, 1);
        readcon::free_c_frame(cf);
    }
    std::filesystem::remove_all(dir);
}
