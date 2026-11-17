// SPDX-License-Identifier: MIT
// Fluctuation prefactor of a converged instanton on a kink-graded element mesh.
//
//   element_prefactor plan  BETA PATH_DIR OUT_DIR ORDER FINE COARSE SUPPORT_TOL
//   element_prefactor score BETA OUT_DIR NODE_DIR ORDER REACTANT_HESSIAN_EVA2
//
// plan reads a dense uniform sampling of the orbit written by
// si-gpridge-cpmd --path-at --path-only (path_tau.f64, path_x_bohr.f64,
// path_velocity_mass_weighted.f64, path_masses_au.f64, all in atomic units).
// Kinks sit at the peaks of the mass-weighted speed; each window spans the
// samples where the speed exceeds 1e-3 of its peak. The reference turning
// point is the middle of the longest stretch below that speed, the dwell. The
// support is every mesh node whose mass-weighted distance from that point
// exceeds SUPPORT_TOL (sqrt(m_e) bohr). It writes mesh_boundaries.f64,
// mesh_tau_over_beta.f64 (every node, for --path-at) and
// support_tau_over_beta.f64 with support_index.txt (for --hill-nodes).
//
// score reads, from the host run on those files, path_velocity_mass_weighted.f64
// at every mesh node (the time-shift zero mode), path_masses_au.f64 and
// hill_nodes_w.f64 (mass-weighted Hessians at the support nodes). The reference
// is the reactant Hessian (eV/A^2 over the mobile coordinates, as the host
// writes it), converted with the host's constants. It prints
//
//   D        = log |det' J / det J_R| from the bordered Fredholm ratio plus the tail,
//   hill_raw = -D/2 - sum_a log 2 sinh(beta w_R,a / 2) + log beta,
//
// the second in the convention of the host's uniform Hill ratio, so the host's
// ln kappa = hill_raw + phase + sum log 2 sinh(saddle) - action applies to it.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>

#include "gpr/quantum/ElementFluctuation.h"

using namespace gpr::quantum::elementfluct;

namespace {
// The host's unit constants (spectral-instanton src/bin/common/cpmd.rs).
constexpr double BOHR_PER_ANGSTROM = 1.8897261254578281;
constexpr double HARTREE_PER_EV = 1.0 / 27.211386245988;

std::vector<double> load(const std::string& path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot read " + path);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    std::vector<double> v(bytes / 8);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    return v;
}

void save(const std::string& path, const std::vector<double>& v)
{
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(8 * v.size()));
}

int plan(double beta, const std::string& pathDir, const std::string& outDir, int order, double fine, double coarse,
         double tolerance)
{
    const auto tau = load(pathDir + "/path_tau.f64");
    const auto x = load(pathDir + "/path_x_bohr.f64"), v = load(pathDir + "/path_velocity_mass_weighted.f64");
    const auto masses = load(pathDir + "/path_masses_au.f64");
    const auto n = static_cast<Eigen::Index>(tau.size()), d = static_cast<Eigen::Index>(masses.size());
    if (n < 16 || static_cast<Eigen::Index>(x.size()) != n * d || static_cast<Eigen::Index>(v.size()) != n * d)
        throw std::runtime_error("path samples do not match the mass vector");
    Vector speed(n);
    for (Eigen::Index t = 0; t < n; ++t) speed(t) = Eigen::Map<const Vector>(v.data() + t * d, d).norm();
    const double peak = speed.maxCoeff(), slow = 1e-3 * peak;
    // Kink centres: periodic local maxima above a fifth of the peak.
    std::vector<double> centres;
    double halfWidth = 0;
    for (Eigen::Index t = 0; t < n; ++t) {
        const double here = speed(t), before = speed((t + n - 1) % n), after = speed((t + 1) % n);
        if (here < .2 * peak || here < before || here <= after) continue;
        centres.push_back(tau[t]);
        Eigen::Index left = 0, right = 0;
        while (left < n && speed((t - left - 1 + 2 * n) % n) > slow) ++left;
        while (right < n && speed((t + right + 1) % n) > slow) ++right;
        halfWidth = std::max(halfWidth, beta * static_cast<double>(std::max(left, right) + 1) / n);
    }
    if (centres.empty()) throw std::runtime_error("no kink found on the path");
    // Reference turning point: the middle of the longest periodic stretch below slow.
    Eigen::Index bestStart = 0, bestLength = 0;
    for (Eigen::Index t = 0; t < n; ++t) {
        if (speed(t) > slow || speed((t + n - 1) % n) <= slow) continue;
        Eigen::Index length = 0;
        while (length < n && speed((t + length) % n) <= slow) ++length;
        if (length > bestLength) bestStart = t, bestLength = length;
    }
    const Eigen::Index dwell = bestLength > 0 ? (bestStart + bestLength / 2) % n : 0;
    const Eigen::Map<const Vector> xRef(x.data() + dwell * d, d);
    const Mesh mesh = kinkMesh(beta, centres, halfWidth, fine, coarse, order);
    const Nodes nodes = meshNodes(mesh);
    std::vector<double> all, supportTau;
    std::ofstream index(outDir + "/support_index.txt");
    for (Eigen::Index g = 0; g < nodes.tau.size(); ++g) {
        all.push_back(nodes.tau(g) / beta);
        // Nearest dense sample; the support decision needs no interpolation accuracy.
        const auto t = static_cast<Eigen::Index>(std::lround(nodes.tau(g) / beta * n)) % n;
        double distance2 = 0;
        for (Eigen::Index a = 0; a < d; ++a) {
            const double dx = x[t * d + a] - xRef(a);
            distance2 += masses[a] * dx * dx;
        }
        if (std::sqrt(distance2) > tolerance) {
            supportTau.push_back(nodes.tau(g) / beta);
            index << g << "\n";
        }
    }
    save(outDir + "/mesh_boundaries.f64", mesh.boundaries);
    save(outDir + "/mesh_tau_over_beta.f64", all);
    save(outDir + "/support_tau_over_beta.f64", supportTau);
    std::cout << "plan: " << centres.size() << " kinks, window +-" << halfWidth << " au, dwell at tau/beta "
              << tau[dwell] / beta << ", " << nodes.tau.size() << " nodes, " << supportTau.size() << " in the support\n";
    return 0;
}

int score(double beta, const std::string& outDir, const std::string& nodeDir, int order, const std::string& reactantPath)
{
    Mesh mesh;
    mesh.boundaries = load(outDir + "/mesh_boundaries.f64");
    mesh.order = order;
    const Nodes nodes = meshNodes(mesh);
    const Eigen::Index n = nodes.tau.size();
    std::vector<Eigen::Index> support;
    {
        std::ifstream in(outDir + "/support_index.txt");
        for (Eigen::Index g; in >> g;) support.push_back(g);
    }
    const auto masses = load(nodeDir + "/path_masses_au.f64");
    const auto d = static_cast<Eigen::Index>(masses.size());
    const auto velocity = load(nodeDir + "/path_velocity_mass_weighted.f64");
    const auto w = load(nodeDir + "/hill_nodes_w.f64");
    const auto hEva2 = load(reactantPath);
    if (static_cast<Eigen::Index>(velocity.size()) != n * d ||
        static_cast<Eigen::Index>(w.size()) != static_cast<Eigen::Index>(support.size()) * d * d ||
        static_cast<Eigen::Index>(hEva2.size()) != d * d)
        throw std::runtime_error("node files do not match the mesh, support or mass vector");
    Matrix reference(d, d);
    for (Eigen::Index a = 0; a < d; ++a)
        for (Eigen::Index b = 0; b < d; ++b)
            reference(a, b) = hEva2[a * d + b] * HARTREE_PER_EV / (BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM) /
                              std::sqrt(masses[a] * masses[b]);
    reference = (.5 * (reference + reference.transpose())).eval();
    std::map<Eigen::Index, Eigen::Index> slot;
    for (std::size_t i = 0; i < support.size(); ++i) slot[support[i]] = static_cast<Eigen::Index>(i);
    const auto curvature = [&](Eigen::Index g) {
        const auto it = slot.find(g);
        if (it == slot.end()) return reference;
        return Matrix(Eigen::Map<const Matrix>(w.data() + it->second * d * d, d, d).transpose());
    };
    const Vector zero = Eigen::Map<const Vector>(velocity.data(), n * d);
    const FredholmRatio ratio = fredholmLogRatio(mesh, d, support, curvature, reference, zero);
    const double tail = tailCorrection(mesh, reference, curvature);
    const double D = ratio.logAbs + tail;
    Eigen::SelfAdjointEigenSolver<Matrix> modes(reference);
    double log2sinh = 0;
    for (Eigen::Index a = 0; a < d; ++a) {
        const double x = beta * std::sqrt(modes.eigenvalues()(a)) / 2;
        log2sinh += x + std::log1p(-std::exp(-2 * x));  // log 2 sinh x
    }
    const double hillRaw = -.5 * D - log2sinh + std::log(beta);
    std::cout << std::setprecision(12) << "score: " << n << " nodes, " << support.size() << " support, B "
              << ratio.norm << ", sign " << ratio.sign << "\nD " << D << " (Fredholm " << ratio.logAbs << ", tail " << tail
              << ")\nhill_raw " << hillRaw << "\n";
    return 0;
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "plan" && argc == 9)
            return plan(std::stod(argv[2]), argv[3], argv[4], std::stoi(argv[5]), std::stod(argv[6]), std::stod(argv[7]),
                        std::stod(argv[8]));
        if (mode == "score" && argc == 7)
            return score(std::stod(argv[2]), argv[3], argv[4], std::stoi(argv[5]), argv[6]);
        std::cerr << "usage: element_prefactor plan BETA PATH_DIR OUT_DIR ORDER FINE COARSE SUPPORT_TOL\n"
                     "       element_prefactor score BETA OUT_DIR NODE_DIR ORDER REACTANT_HESSIAN_EVA2\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "element_prefactor: " << e.what() << "\n";
        return 1;
    }
}
