// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../neb/MullerBrownBand.h"
#include "RestoreLinalgThreads.h"
#include "gpr/Enums.h"
#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/linalg/Backend.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/LocalExecutor.h"
#include "gpr/linalg/SafeMath.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/potentials/OracleBatch.h"
#include "readcon-core.h"
#include "structures/Structures.h"

#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "gpr/linalg/DistributedState.h"
#include "gpr/linalg/MpiCommunicator.h"
#endif

#ifdef GPR_LINALG_SLATE
#include "gpr/linalg/SlateKernels.h"
#endif

namespace {

int atomicNumberFromSymbol(const std::string& sym)
{
    static const std::map<std::string, int> kTable = {
        {"H", 1},   {"B", 5},   {"C", 6},   {"N", 7},   {"O", 8},   {"F", 9},
        {"Na", 11}, {"Mg", 12}, {"Al", 13}, {"Si", 14}, {"P", 15},  {"S", 16},
        {"Cl", 17}, {"K", 19},  {"Ca", 20}, {"Ti", 22}, {"Fe", 26}, {"Cu", 29},
        {"Zn", 30}, {"Br", 35}, {"Pd", 46}, {"I", 53},  {"Pt", 78}, {"Au", 79},
    };
    const auto it = kTable.find(sym);
    if (it == kTable.end())
        throw std::invalid_argument("unsupported element symbol in fixture: " +
                                    sym);
    return it->second;
}

std::string symbolFromAtomicNumber(int z)
{
    static const std::map<int, std::string> kRev = {
        {1, "H"},   {5, "B"},   {6, "C"},   {7, "N"},   {8, "O"},   {9, "F"},
        {11, "Na"}, {12, "Mg"}, {13, "Al"}, {14, "Si"}, {15, "P"},  {16, "S"},
        {17, "Cl"}, {19, "K"},  {20, "Ca"}, {22, "Ti"}, {26, "Fe"}, {29, "Cu"},
        {30, "Zn"}, {35, "Br"}, {46, "Pd"}, {53, "I"},  {78, "Pt"}, {79, "Au"},
    };
    const auto it = kRev.find(z);
    if (it == kRev.end())
        throw std::invalid_argument("unsupported atomic number in fixture: " +
                                    std::to_string(z));
    return it->second;
}

struct CellEndpoints {
    int n_atoms = 0;
    std::vector<int> z;
    Eigen::VectorXd rA;
    Eigen::VectorXd rB;
};

CellEndpoints loadTwoFrameXyz(const std::string& path)
{
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open xyz: " + path);
    CellEndpoints out;
    std::string line;
    for (int frame = 0; frame < 2; ++frame) {
        if (!std::getline(in, line))
            throw std::runtime_error("truncated xyz header: " + path);
        const int n = std::stoi(line);
        if (frame == 0) {
            out.n_atoms = n;
            out.z.resize(static_cast<std::size_t>(n));
            out.rA.resize(3 * n);
            out.rB.resize(3 * n);
        } else if (n != out.n_atoms) {
            throw std::runtime_error("mismatched atom count in xyz: " + path);
        }
        if (!std::getline(in, line))
            throw std::runtime_error("missing comment line in xyz: " + path);
        Eigen::VectorXd& dst = (frame == 0) ? out.rA : out.rB;
        for (int i = 0; i < n; ++i) {
            if (!std::getline(in, line))
                throw std::runtime_error("truncated atom row in xyz: " + path);
            std::istringstream iss(line);
            std::string sym;
            double x = 0.0, y = 0.0, zc = 0.0;
            iss >> sym >> x >> y >> zc;
            if (frame == 0)
                out.z[static_cast<std::size_t>(i)] =
                    atomicNumberFromSymbol(sym);
            dst(3 * i) = x;
            dst(3 * i + 1) = y;
            dst(3 * i + 2) = zc;
        }
    }
    return out;
}

std::pair<double, Eigen::VectorXd> evaluateEvbGradient(
    const CellEndpoints& cell, const Eigen::VectorXd& x)
{
    const int n = cell.n_atoms;
    Eigen::VectorXd grad = Eigen::VectorXd::Zero(3 * n);
    const int npairs = n * (n - 1) / 2;
    std::vector<double> u(npairs), uA(npairs), uB(npairs), w(npairs);
    std::vector<int> pi(npairs), pj(npairs);
    int idx = 0;
    const auto pair_dist = [](const Eigen::VectorXd& p, int a, int b) {
        const double dx = p(3 * a) - p(3 * b);
        const double dy = p(3 * a + 1) - p(3 * b + 1);
        const double dz = p(3 * a + 2) - p(3 * b + 2);
        return std::sqrt(dx * dx + dy * dy + dz * dz + 1e-24);
    };
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j, ++idx) {
            pi[idx] = i;
            pj[idx] = j;
            const double d = pair_dist(x, i, j);
            const double dA = pair_dist(cell.rA, i, j);
            const double dB = pair_dist(cell.rB, i, j);
            u[idx] = 1.0 / d;
            uA[idx] = 1.0 / dA;
            uB[idx] = 1.0 / dB;
            w[idx] = gpr::safemath::expScalar(-0.35 * std::min(dA, dB));
        }
    }
    constexpr double kStiff = 18.0;
    constexpr double kV12 = 0.35;
    constexpr double kDeltaE = 0.08;
    double EA = 0.0, EB = kDeltaE;
    for (int p = 0; p < npairs; ++p) {
        const double da = u[p] - uA[p];
        const double db = u[p] - uB[p];
        EA += 0.5 * kStiff * w[p] * da * da;
        EB += 0.5 * kStiff * w[p] * db * db;
    }
    const double diff = EA - EB;
    const double disc = std::sqrt(diff * diff + 4.0 * kV12 * kV12);
    const double cA = 0.5 * (1.0 - diff / disc);
    const double cB = 0.5 * (1.0 + diff / disc);
    const double energy = 0.5 * (EA + EB - disc);
    for (int p = 0; p < npairs; ++p) {
        const int i = pi[p], j = pj[p];
        const double dx = x(3 * i) - x(3 * j);
        const double dy = x(3 * i + 1) - x(3 * j + 1);
        const double dz = x(3 * i + 2) - x(3 * j + 2);
        const double r2 = dx * dx + dy * dy + dz * dz + 1e-24;
        const double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
        const double dE_du =
            kStiff * w[p] * (cA * (u[p] - uA[p]) + cB * (u[p] - uB[p]));
        // Gradient dE/dx_i = -dE_du * (x_i - x_j) / r^3
        const double coef = -dE_du * inv_r3;
        grad(3 * i) += coef * dx;
        grad(3 * i + 1) += coef * dy;
        grad(3 * i + 2) += coef * dz;
        grad(3 * j) -= coef * dx;
        grad(3 * j + 1) -= coef * dy;
        grad(3 * j + 2) -= coef * dz;
    }
    return {energy, grad};
}

gpr::AtomsConfiguration buildAtomsConfig(const CellEndpoints& cell)
{
    gpr::AtomsConfiguration cfg;
    const auto n = static_cast<gpr::Index_t>(cell.n_atoms);
    cfg.positions.resize(1, 3 * n);
    for (gpr::Index_t k = 0; k < 3 * n; ++k)
        cfg.positions(0, k) = cell.rA(k);
    cfg.is_frozen.resize(1, n);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n);
    cfg.atomicNrs.resize(1, n);
    cfg.type.resize(1, n);

    std::map<int, gpr::Index_t> species_to_type;
    for (gpr::Index_t i = 0; i < n; ++i) {
        cfg.id(0, i) = i;
        const int z = cell.z[i];
        cfg.atomicNrs(0, i) = z;
        auto [it, inserted] = species_to_type.emplace(
            z, static_cast<gpr::Index_t>(species_to_type.size()));
        (void)inserted;
        cfg.type(0, i) = it->second;
    }
    cfg.atoms_mov.resize(n);
    cfg.atoms_mov.type = cfg.type;
    for (gpr::Index_t i = 0; i < n; ++i) {
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));
    }
    const auto n_types = static_cast<gpr::Index_t>(species_to_type.size());
    cfg.pairtype.resize(n_types, n_types);
    gpr::Index_t pt = 0;
    for (gpr::Index_t a = 0; a < n_types; ++a) {
        for (gpr::Index_t b = a; b < n_types; ++b) {
            cfg.pairtype(a, b) = pt;
            cfg.pairtype(b, a) = pt;
            ++pt;
        }
    }
    cfg.n_pt = pt;
    return cfg;
}

gpr::InputParameters buildGpParams(int nprow)
{
    gpr::InputParameters p;
    for (int i = 0; i < 9; ++i)
        p.cell_dimensions.value[i] = (i % 4 == 0) ? 30.0 : 0.0;
    p.gp_sigma2.value = 1e-7;
    p.jitter_sigma2.value = 1e-6;
    p.sigma2.value = 1e-7;
    p.magnSigma2.value = 1.0;
    p.constSigma2.value = 1.0;
    p.prior_mu.value = 0.0;
    p.prior_nu.value = 20.0;
    p.prior_s2.value = 1.0;
    p.optimization_alg.value = "rgmin:lbfgs";
    p.max_iter.value = 8;
    p.tolerance_func.value = 1e-5;
    p.tolerance_sol.value = 1e-5;
    p.scalapack_block_size.value = 64;
    p.scalapack_nprow.value = nprow;
    return p;
}

std::string serializeBandCon(const CellEndpoints& cell,
                             const std::vector<Eigen::VectorXd>& images,
                             const std::vector<double>& energies,
                             const std::vector<Eigen::VectorXd>& gradients)
{
    std::vector<readcon::RKRConFrame*> frames;
    frames.reserve(images.size());
    const double lengths[3] = {30.0, 30.0, 30.0};
    const double angles[3] = {90.0, 90.0, 90.0};
    for (std::size_t img = 0; img < images.size(); ++img) {
        auto* builder = readcon::rkr_frame_new(lengths, angles, nullptr,
                                               nullptr, nullptr, nullptr);
        if (builder == nullptr) {
            ADD_FAILURE() << "rkr_frame_new returned null";
            for (auto* f: frames)
                readcon::free_rkr_frame(f);
            return {};
        }
        readcon::rkr_frame_builder_set_energy(builder, energies[img]);
        for (int i = 0; i < cell.n_atoms; ++i) {
            const std::string sym =
                symbolFromAtomicNumber(cell.z[static_cast<std::size_t>(i)]);
            const double force[3] = {-gradients[img](3 * i),
                                     -gradients[img](3 * i + 1),
                                     -gradients[img](3 * i + 2)};
            readcon::rkr_frame_add_atom_full(
                builder, sym.c_str(), images[img](3 * i),
                images[img](3 * i + 1), images[img](3 * i + 2), false, false,
                false, static_cast<std::uint64_t>(i), 12.0, nullptr, force);
        }
        frames.push_back(readcon::rkr_frame_builder_build(&builder));
    }
    char* text = nullptr;
    std::uintptr_t text_len = 0;
    std::string result;
    if (readcon::rkr_write_frames_to_string(frames.data(), frames.size(), &text,
                                            &text_len) ==
            readcon::RKR_STATUS_SUCCESS &&
        text != nullptr) {
        result.assign(text, text_len);
        readcon::rkr_free_string(text);
    }
    for (auto* f: frames)
        readcon::free_rkr_frame(f);
    return result;
}

void expectBitIdenticalBytes(const double* actual, const double* expected,
                             std::size_t count, const std::string& context)
{
    ASSERT_EQ(std::memcmp(actual, expected, count * sizeof(double)), 0)
        << "Bitwise drift in " << context << " (max |diff| = " <<
        [&] {
            double m = 0.0;
            for (std::size_t i = 0; i < count; ++i)
                m = std::max(m, std::abs(actual[i] - expected[i]));
            return m;
        }()
        << ")";
}

struct CellSnapshot {
    Eigen::VectorXd theta;
    Eigen::MatrixXd factor;
    Eigen::VectorXd alpha;
    Eigen::MatrixXd prediction;
    Eigen::VectorXd spectral_alpha;
    Eigen::MatrixXd spectral_prediction;
    Eigen::VectorXd pred_e;
    Eigen::MatrixXd pred_g;
    Eigen::VectorXd pred_var;
    std::string band_con;
    int oracle_calls = 0;
};

CellSnapshot runCellPipeline(const CellEndpoints& cell, int n_train, int nprow,
                             int threads
#ifdef GPR_LINALG_SCALAPACK
                             ,
                             MPI_Comm comm
#endif
)
{
    gpr::linalg::configureLinalgThreads(threads);
    gpr::linalg::configureKernelThreads(1);

    const gpr::AtomsConfiguration atoms = buildAtomsConfig(cell);
    const gpr::InputParameters params = buildGpParams(nprow);

    gpr::Observation train;
    train.R.resize(n_train, 3 * cell.n_atoms);
    train.E.resize(n_train, 1);
    train.G.resize(n_train, 3 * cell.n_atoms);
    for (int k = 0; k < n_train; ++k) {
        const double t =
            (n_train > 1) ? static_cast<double>(k) / (n_train - 1) : 0.0;
        Eigen::VectorXd x = (1.0 - t) * cell.rA + t * cell.rB;
        for (int d = 0; d < x.size(); ++d)
            x(d) += 0.015 * gpr::safemath::sinCertified(0.37 * (k + 1) +
                                                        0.13 * (d + 1));
        const auto [e, g] = evaluateEvbGradient(cell, x);
        train.R.row(k) = x.transpose();
        train.E(k, 0) = e;
        train.G.row(k) = g.transpose();
    }

#ifdef GPR_LINALG_SCALAPACK
    auto communicator = std::make_shared<gpr::linalg::MpiCommunicator>(comm);
    gpr::GaussianProcessRegression gp(communicator);
#else
    gpr::GaussianProcessRegression gp;
#endif
    gp.initialize(params, atoms);
    gp.optimize(train);

    CellSnapshot snap;
    snap.theta = gp.fittedKernelParameters();
    snap.spectral_alpha = gp.getAlpha();
    gpr::Observation query;
    query.R.resize(3, train.R.cols());
    query.R.row(0) = train.R.row(0);
    query.R.row(1) = 0.37 * train.R.row(0) + 0.63 * train.R.row(n_train - 1);
    query.R.row(2) = train.R.row(n_train - 1);
    gp.calculatePotential(query);
    snap.spectral_prediction.resize(query.R.rows(), 1 + query.G.cols());
    snap.spectral_prediction.col(0) = query.E.transpose();
    snap.spectral_prediction.rightCols(query.G.cols()) = query.G;
    snap.pred_e =
        Eigen::Map<const Eigen::VectorXd>(query.E.data(), query.E.size());
    snap.pred_g = query.G;
    {
        gpr::Observation query_var = query;
        gp.calculateVariance(query_var);
        snap.pred_var.resize(query_var.E.size() + query_var.G.size());
        snap.pred_var.head(query_var.E.size()) =
            Eigen::Map<const Eigen::VectorXd>(query_var.E.data(),
                                              query_var.E.size());
        snap.pred_var.tail(query_var.G.size()) =
            Eigen::Map<const Eigen::VectorXd>(query_var.G.data(),
                                              query_var.G.size());
    }

    constexpr int posterior_order = 130;
    gpr::EigenMatrix covariance(posterior_order, posterior_order);
    for (int j = 0; j < posterior_order; ++j) {
        for (int i = 0; i < posterior_order; ++i) {
            covariance(i, j) = 1.0 / static_cast<double>(1 + std::abs(i - j));
        }
        covariance(j, j) += posterior_order;
    }
    Eigen::VectorXd targets(posterior_order);
    for (int i = 0; i < posterior_order; ++i)
        targets(i) = gpr::safemath::sinCertified(0.17 * (i + 1)) + 0.01 * i;
    gpr::EigenMatrix dense_factor;
#ifdef GPR_LINALG_SCALAPACK
    auto& posterior_state = gpr::linalg::DistributedState::instance();
    if (!gpr::linalg::cholesky(covariance, dense_factor, posterior_state))
        throw std::runtime_error("canonical posterior Cholesky failed");
    snap.alpha = gpr::linalg::back_solve(
        dense_factor,
        gpr::linalg::forward_solve(dense_factor, targets, posterior_state),
        posterior_state);
    {
        if (posterior_state.has_cached_L()) {
            snap.factor = posterior_state.gather(
                posterior_state.cached_L(), posterior_state.cached_L_desc(),
                posterior_state.cached_n(), posterior_state.cached_n());
            snap.factor.template triangularView<Eigen::StrictlyUpper>()
                .setZero();
        } else {
            snap.factor = dense_factor;
        }
    }
#else
    if (!gpr::linalg::cholesky(covariance, dense_factor))
        throw std::runtime_error("canonical posterior Cholesky failed");
    snap.factor = dense_factor;
    snap.alpha = gpr::linalg::back_solve(
        dense_factor, gpr::linalg::forward_solve(dense_factor, targets));
#endif
    snap.prediction.resize(3, 1);
    for (int query_index = 0; query_index < 3; ++query_index) {
        gpr::linalg::CompensatedSum prediction;
        for (int i = 0; i < posterior_order; ++i)
            prediction.addProduct(
                gpr::safemath::cosCertified(0.07 * (query_index + 1) * (i + 1)),
                snap.alpha(i));
        snap.prediction(query_index, 0) = prediction.value();
    }

#ifdef GPR_LINALG_SCALAPACK
    int world_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    const bool run_global_neb = (comm == MPI_COMM_WORLD) || (world_size == 1);
#else
    const bool run_global_neb = true;
#endif
    if (run_global_neb) {
#ifdef GPR_LINALG_SCALAPACK
        auto& world_st = gpr::linalg::DistributedState::instance();
        world_st.configure(64, nprow, true);
        world_st.initialize(64, nprow);
#endif
        gpr::neb::GPNEBConfig neb_cfg;
        neb_cfg.mode = gpr::neb::NEBMode::GP_OIE;
        neb_cfg.max_outer_iter = 2;
        neb_cfg.max_inner_iter_gp = 10;
        neb_cfg.evals_per_iter = 1;
        neb_cfg.climbing_image = true;
        neb_cfg.verbose = false;
        neb_cfg.n_atoms = cell.n_atoms;
        neb_cfg.atomic_numbers = cell.z;
        neb_cfg.gp_setup = [atoms, params](gpr::InputParameters& p_out,
                                           gpr::AtomsConfiguration& a_out) {
            p_out = params;
            a_out = atoms;
        };
        auto oracle = [&cell](const Eigen::VectorXd& x) {
            return evaluateEvbGradient(cell, x);
        };
        auto neb_res = gpr::neb::gpNEB(oracle, cell.rA, cell.rB, 4, neb_cfg);
        snap.oracle_calls = neb_res.oracle_calls;
        std::vector<Eigen::VectorXd> band_pos;
        std::vector<double> band_e;
        std::vector<Eigen::VectorXd> band_g;
        const int n_total_images = neb_res.path->numImages();
        for (int im = 0; im < n_total_images; ++im) {
            const Eigen::VectorXd pos = neb_res.path->image(im).positions;
            const auto [e, g] = evaluateEvbGradient(cell, pos);
            band_pos.push_back(pos);
            band_e.push_back(e);
            band_g.push_back(g);
        }
        snap.band_con = serializeBandCon(cell, band_pos, band_e, band_g);
    }
    return snap;
}

#ifdef GPR_LINALG_SCALAPACK
std::vector<int> validGridRows(int np)
{
    std::vector<int> rows;
    for (int r = 1; r <= np; ++r) {
        if (np % r == 0) rows.push_back(r);
    }
    return rows;
}
#endif

CellEndpoints loadConPair(const std::string& r_path, const std::string& p_path)
{
    auto parse_one = [](const std::string& path, std::vector<int>& z_out,
                        Eigen::VectorXd& pos_out) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open con: " + path);
        std::string line;
        for (int skip = 0; skip < 6; ++skip)
            if (!std::getline(in, line))
                throw std::runtime_error("bad con header: " + path);
        if (!std::getline(in, line))
            throw std::runtime_error("missing ntypes: " + path);
        const int ntypes = std::stoi(line);
        if (!std::getline(in, line))
            throw std::runtime_error("missing counts: " + path);
        std::vector<int> counts(static_cast<std::size_t>(ntypes), 0);
        {
            std::istringstream iss(line);
            for (int t = 0; t < ntypes; ++t)
                iss >> counts[t];
        }
        if (!std::getline(in, line))
            throw std::runtime_error("missing masses: " + path);
        int total = 0;
        for (int c: counts)
            total += c;
        z_out.clear();
        z_out.reserve(static_cast<std::size_t>(total));
        pos_out.resize(3 * total);
        int cursor = 0;
        for (int t = 0; t < ntypes; ++t) {
            if (!std::getline(in, line))
                throw std::runtime_error("missing element symbol: " + path);
            std::string sym;
            {
                std::istringstream iss(line);
                iss >> sym;
            }
            const int z = atomicNumberFromSymbol(sym);
            if (!std::getline(in, line))
                throw std::runtime_error("missing component header: " + path);
            for (int a = 0; a < counts[t]; ++a, ++cursor) {
                if (!std::getline(in, line))
                    throw std::runtime_error("missing atom coords: " + path);
                std::istringstream iss(line);
                double x = 0.0, y = 0.0, zc = 0.0;
                iss >> x >> y >> zc;
                z_out.push_back(z);
                pos_out(3 * cursor) = x;
                pos_out(3 * cursor + 1) = y;
                pos_out(3 * cursor + 2) = zc;
            }
        }
    };
    CellEndpoints out;
    std::vector<int> zB;
    parse_one(r_path, out.z, out.rA);
    parse_one(p_path, zB, out.rB);
    out.n_atoms = static_cast<int>(out.z.size());
    return out;
}

}  // namespace

// A local GP band has no distributed factorization that would start MPI
// as a side effect. Verify both the ownership of the measurements and
// every rank's copy of the path after the last measurement.
TEST(DeterministicRanksThreadsTest, LocalBandSharesTheOracleAcrossRanks)
{
    gpr::test_helpers::RestoreLinalgThreads restore;
#ifdef GPR_LINALG_SCALAPACK
    gpr::linalg::DistributedState::instance().initialize();
#endif
    const auto layout = pot::OracleBatchLayout::world();
    const char* dump_dir = std::getenv("GPR_DUMP_BAND_CON_DIR");
    const char* omp_threads = std::getenv("OMP_NUM_THREADS");
    const std::string omp_label =
        omp_threads && *omp_threads ? omp_threads : "1";
    std::string reference;
    for (int threads: {1, 2, 4, 8}) {
        SCOPED_TRACE(threads);
        gpr::linalg::configureLinalgThreads(threads);
        std::ostringstream band;
        band << std::hexfloat;
        const auto record = [&](const Eigen::VectorXd& x) {
            band << x.size();
            for (const double value: x)
                band << ' ' << value;
            band << '\n';
        };
        int calls = 0;
        const auto result = gpr::test_helpers::mullerBrownBand(
            gpr::neb::NEBMode::GP_LOCAL, false, false,
            [&](const auto&, const auto& live) {
                band << "window " << live.size() << '\n';
                for (const auto& x: live)
                    record(x);
            },
            [&](const Eigen::VectorXd& x) {
                ++calls;
                return gpr::test_helpers::mb_oracle(x);
            });
        int total = calls;
        int workers = calls > 0;
#ifdef GPR_LINALG_SCALAPACK
        MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_INT, MPI_SUM, layout.comm);
        MPI_Allreduce(MPI_IN_PLACE, &workers, 1, MPI_INT, MPI_SUM, layout.comm);
#endif
        EXPECT_EQ(total, result.oracle_calls);
        EXPECT_GE(workers, std::min(layout.nprocs, 2));
        EXPECT_TRUE(result.converged);
        EXPECT_LT(result.returned_true_force, 0.5);
        EXPECT_NE(result.path, nullptr);
        if (!result.path) continue;
        band << "calls " << total << ' ' << result.oracle_calls_endpoints << ' '
             << result.oracle_calls_initial << ' ' << result.oracle_calls_outer
             << ' ' << result.oracle_calls_validation << ' '
             << result.outer_iterations << ' ' << result.hyperparameter_refits
             << ' ' << result.fixed_theta_refreshes << '\n'
             << result.max_energy_image << ' ' << result.barrier_energy << ' '
             << result.returned_true_force << '\n';
        for (const double force: result.max_force_history)
            band << force << ' ';
        band << '\n';
        for (int i = 0; i < result.path->numImages(); ++i) {
            const auto& image = result.path->image(i);
            EXPECT_TRUE(image.evaluated);
            EXPECT_TRUE(std::isfinite(image.energy));
            EXPECT_TRUE(image.positions.allFinite());
            EXPECT_TRUE(image.gradient.allFinite());
            band << i << ' ' << image.evaluated << ' ' << image.energy << '\n';
            record(image.positions);
            record(image.gradient);
        }
        const std::string bytes = band.str();
        if (reference.empty()) reference = bytes;
        EXPECT_TRUE(bytes == reference)
            << "local band changed with thread count";
        if (dump_dir && *dump_dir) {
            const std::string path = std::string(dump_dir) + "/local_np" +
                                     std::to_string(layout.nprocs) + "_rank" +
                                     std::to_string(layout.rank) + "_t" +
                                     std::to_string(threads) + "_o" +
                                     omp_label + ".txt";
            std::ofstream out(path);
            out << bytes;
            out.close();
            EXPECT_TRUE(out.good()) << path;
        }
    }
}

#ifdef GPR_LINALG_SLATE
TEST(DeterministicRanksThreadsTest,
     SlateKernelsBitIdenticalAcrossThreadsAndProcessGrids)
{
    gpr::test_helpers::RestoreLinalgThreads restore;

    // Non-tile-aligned oxirane-scale order: 7 * 82 = 574, cached_n = 2 * 82.
    constexpr int m = 574;
    constexpr int cached_n = 164;
    constexpr int ncols = 82;

    gpr::EigenMatrix Xf(m, 72);
    for (int j = 0; j < 72; ++j)
        for (int i = 0; i < m; ++i)
            Xf(i, j) = gpr::safemath::sinCertified(0.013 * (i + 1) * (j + 1)) +
                       0.25 * gpr::safemath::cosCertified(0.017 * (i + j + 2));
    const gpr::EigenMatrix C =
        Xf * Xf.transpose() + 0.5 * gpr::EigenMatrix::Identity(m, m);
    Eigen::VectorXd y(m);
    for (int i = 0; i < m; ++i)
        y(i) = gpr::safemath::sinCertified(0.11 * (i + 1)) -
               0.3 * gpr::safemath::cosCertified(0.07 * (i + 1));
    gpr::EigenMatrix B(m, ncols);
    for (int j = 0; j < ncols; ++j)
        for (int i = 0; i < m; ++i)
            B(i, j) =
                gpr::safemath::cosCertified(0.009 * (i + 1) + 0.015 * (j + 1));

    // Reference at np=1 (MPI_COMM_SELF), grid 1x1, threads=1.
    gpr::linalg::DistributedState::instance().initialize();
    auto self_comm =
        std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF);
    gpr::linalg::DistributedState ref_st(self_comm);
    ref_st.configure(64, 1, true);
    ref_st.initialize(64, 1);
    gpr::linalg::configureLinalgThreads(1);

    int ref_desc[9];
    auto ref_l_buf = ref_st.scatter(C, m, m, ref_desc);
    ASSERT_TRUE(gpr::linalg::slate_kernels::potrf_lower(ref_l_buf.data(),
                                                        ref_desc, m, ref_st));
    const gpr::EigenMatrix ref_L =
        ref_st.gather(ref_l_buf.data(), ref_desc, m, m);

    auto ref_inv_buf = ref_l_buf;
    ASSERT_TRUE(gpr::linalg::slate_kernels::potri_lower(ref_inv_buf.data(),
                                                        ref_desc, m, ref_st));
    const gpr::EigenMatrix ref_inv =
        ref_st.gather(ref_inv_buf.data(), ref_desc, m, m);

    int ref_desc_y[9];
    auto ref_y_buf = ref_st.scatter_colvector_root(y, m, ref_desc_y);
    ASSERT_TRUE(gpr::linalg::slate_kernels::trsm_left_lower(
        ref_l_buf.data(), ref_desc, m, ref_y_buf.data(), ref_desc_y, 1, false,
        ref_st));
    const Eigen::VectorXd ref_yf =
        ref_st.gather(ref_y_buf.data(), ref_desc_y, m, 1, true).col(0);
    ASSERT_TRUE(gpr::linalg::slate_kernels::trsm_left_lower(
        ref_l_buf.data(), ref_desc, m, ref_y_buf.data(), ref_desc_y, 1, true,
        ref_st));
    const Eigen::VectorXd ref_yb =
        ref_st.gather(ref_y_buf.data(), ref_desc_y, m, 1, true).col(0);

    int ref_desc_b[9], ref_desc_p[9];
    auto ref_b_buf = ref_st.scatter(B, m, ncols, ref_desc_b);
    ASSERT_TRUE(gpr::linalg::slate_kernels::trsm_left_lower(
        ref_l_buf.data(), ref_desc, m, ref_b_buf.data(), ref_desc_b, ncols,
        false, ref_st));
    const gpr::EigenMatrix ref_B_solved =
        ref_st.gather(ref_b_buf.data(), ref_desc_b, m, ncols);
    auto ref_p_buf = ref_st.alloc_local(ncols, ncols, ref_desc_p);
    ASSERT_TRUE(gpr::linalg::slate_kernels::gram_lower(
        ref_b_buf.data(), ref_desc_b, m, ncols, ref_p_buf.data(), ref_desc_p,
        ref_st));
    const gpr::EigenMatrix ref_P =
        ref_st.gather(ref_p_buf.data(), ref_desc_p, ncols, ncols);

    int ref_desc_old[9];
    auto ref_old_buf = ref_st.scatter(C.topLeftCorner(cached_n, cached_n),
                                      cached_n, cached_n, ref_desc_old);
    ASSERT_TRUE(gpr::linalg::slate_kernels::potrf_lower(
        ref_old_buf.data(), ref_desc_old, cached_n, ref_st));
    const gpr::EigenMatrix L_old =
        ref_st.gather(ref_old_buf.data(), ref_desc_old, cached_n, cached_n);
    gpr::EigenMatrix C_seeded = C;
    C_seeded.topLeftCorner(cached_n, cached_n) = L_old;
    auto ref_app_buf = ref_st.scatter(C_seeded, m, m, ref_desc);
    ASSERT_TRUE(gpr::linalg::slate_kernels::rank_block_cholesky_append_lower(
        ref_app_buf.data(), ref_desc, m, cached_n, ref_st));
    const gpr::EigenMatrix ref_L_app =
        ref_st.gather(ref_app_buf.data(), ref_desc, m, m);

    int np = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    auto world_comm =
        std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);

    for (const int nprow: validGridRows(np)) {
        gpr::linalg::DistributedState st(world_comm);
        st.configure(64, nprow, true);
        st.initialize(64, nprow);
        for (const int thr: {1, 2, 4, 8}) {
            gpr::linalg::configureLinalgThreads(thr);
            const std::string tag = "np=" + std::to_string(np) +
                                    " grid=" + std::to_string(st.nprow()) +
                                    "x" + std::to_string(st.npcol()) +
                                    " thr=" + std::to_string(thr);

            int desc[9];
            auto l_buf = st.scatter(C, m, m, desc);
            ASSERT_TRUE(gpr::linalg::slate_kernels::potrf_lower(l_buf.data(),
                                                                desc, m, st));
            const gpr::EigenMatrix L = st.gather(l_buf.data(), desc, m, m);
            for (int j = 0; j < m; ++j)
                expectBitIdenticalBytes(L.col(j).data() + j,
                                        ref_L.col(j).data() + j, m - j,
                                        "potrf " + tag);

            auto inv_buf = l_buf;
            ASSERT_TRUE(gpr::linalg::slate_kernels::potri_lower(inv_buf.data(),
                                                                desc, m, st));
            const gpr::EigenMatrix inv = st.gather(inv_buf.data(), desc, m, m);
            for (int j = 0; j < m; ++j)
                expectBitIdenticalBytes(inv.col(j).data() + j,
                                        ref_inv.col(j).data() + j, m - j,
                                        "potri " + tag);

            int desc_y[9];
            auto y_buf = st.scatter_colvector_root(y, m, desc_y);
            ASSERT_TRUE(gpr::linalg::slate_kernels::trsm_left_lower(
                l_buf.data(), desc, m, y_buf.data(), desc_y, 1, false, st));
            const Eigen::VectorXd yf =
                st.gather(y_buf.data(), desc_y, m, 1, true).col(0);
            expectBitIdenticalBytes(yf.data(), ref_yf.data(), m,
                                    "trsm_vec_fwd " + tag);

            ASSERT_TRUE(gpr::linalg::slate_kernels::trsm_left_lower(
                l_buf.data(), desc, m, y_buf.data(), desc_y, 1, true, st));
            const Eigen::VectorXd yb =
                st.gather(y_buf.data(), desc_y, m, 1, true).col(0);
            expectBitIdenticalBytes(yb.data(), ref_yb.data(), m,
                                    "trsm_vec_bwd " + tag);

            int desc_b[9], desc_p[9];
            auto b_buf = st.scatter(B, m, ncols, desc_b);
            ASSERT_TRUE(gpr::linalg::slate_kernels::trsm_left_lower(
                l_buf.data(), desc, m, b_buf.data(), desc_b, ncols, false, st));
            const gpr::EigenMatrix B_solved =
                st.gather(b_buf.data(), desc_b, m, ncols);
            expectBitIdenticalBytes(B_solved.data(), ref_B_solved.data(),
                                    static_cast<std::size_t>(B_solved.size()),
                                    "trsm_mat " + tag);

            auto p_buf = st.alloc_local(ncols, ncols, desc_p);
            ASSERT_TRUE(gpr::linalg::slate_kernels::gram_lower(
                b_buf.data(), desc_b, m, ncols, p_buf.data(), desc_p, st));
            const gpr::EigenMatrix P =
                st.gather(p_buf.data(), desc_p, ncols, ncols);
            for (int j = 0; j < ncols; ++j)
                expectBitIdenticalBytes(P.col(j).data() + j,
                                        ref_P.col(j).data() + j, ncols - j,
                                        "gram_lower " + tag);

            auto app_buf = st.scatter(C_seeded, m, m, desc);
            ASSERT_TRUE(
                gpr::linalg::slate_kernels::rank_block_cholesky_append_lower(
                    app_buf.data(), desc, m, cached_n, st));
            const gpr::EigenMatrix L_app =
                st.gather(app_buf.data(), desc, m, m);
            for (int j = 0; j < m; ++j)
                expectBitIdenticalBytes(L_app.col(j).data() + j,
                                        ref_L_app.col(j).data() + j, m - j,
                                        "append " + tag);
        }
    }
}
#endif

#ifdef GPR_LINALG_SCALAPACK
TEST(DeterministicRanksThreadsTest,
     DistributedGemmTsqrAndInverseDiagonalBitIdenticalAcrossRanksAndThreads)
{
    gpr::test_helpers::RestoreLinalgThreads restore;

    constexpr int m_gemm = 96, k_gemm = 80, n_gemm = 150;
    gpr::EigenMatrix A(m_gemm, k_gemm), B(k_gemm, n_gemm);
    for (int j = 0; j < k_gemm; ++j)
        for (int i = 0; i < m_gemm; ++i)
            A(i, j) =
                gpr::safemath::sinCertified(0.03 * (i + 1) + 0.05 * (j + 1));
    for (int j = 0; j < n_gemm; ++j)
        for (int i = 0; i < k_gemm; ++i)
            B(i, j) =
                gpr::safemath::cosCertified(0.02 * (i + 1) - 0.04 * (j + 1));
    const gpr::EigenMatrix symmetric =
        A.leftCols(32).transpose() * A.leftCols(32) +
        gpr::EigenMatrix::Identity(32, 32);

    constexpr int nobs = 48, nmodes = 210;
    gpr::EigenMatrix Design(nobs, nmodes);
    for (int j = 0; j < nmodes; ++j)
        for (int i = 0; i < nobs; ++i)
            Design(i, j) =
                gpr::safemath::sinCertified(0.019 * (i + 1) * (j + 1)) /
                (1.0 + 0.02 * j);

    gpr::linalg::DistributedState::instance().initialize();
    auto self_comm =
        std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_SELF);
    gpr::linalg::DistributedState ref_st(self_comm);
    ref_st.configure(64, 1, true);
    ref_st.initialize(64, 1);
    gpr::linalg::configureLinalgThreads(1);

    gpr::EigenMatrix ref_C;
    ASSERT_TRUE(gpr::linalg::distributed_gemm_nn(A, B, ref_C, ref_st));

    gpr::EigenMatrix ref_U, ref_V;
    Eigen::VectorXd ref_S;
    ASSERT_TRUE(gpr::linalg::distributed_thin_svd_tsqr(
        Design, nobs, nmodes, ref_U, ref_S, ref_V, ref_st));

    int np = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    auto world_comm =
        std::make_shared<gpr::linalg::MpiCommunicator>(MPI_COMM_WORLD);
    for (const int nprow: validGridRows(np)) {
        gpr::linalg::DistributedState st(world_comm);
        st.configure(64, nprow, true);
        st.initialize(64, nprow);
        int c0 = 0, ccount = 0;
        st.col_block_range(nmodes, c0, ccount);
        const int local_active = ccount > 0 ? 1 : 0;
        int active_ranks = 0;
        MPI_Allreduce(&local_active, &active_ranks, 1, MPI_INT, MPI_SUM,
                      MPI_COMM_WORLD);
        EXPECT_EQ(active_ranks, np)
            << "distributed TSQR silently left a rank idle";
        const gpr::EigenMatrix local_design = Design.middleCols(c0, ccount);
        for (const int thr: {1, 2, 4}) {
            gpr::linalg::configureLinalgThreads(thr);
            const std::string tag = "np=" + std::to_string(np) +
                                    " nprow=" + std::to_string(nprow) +
                                    " thr=" + std::to_string(thr);
            gpr::EigenMatrix C_out;
            ASSERT_TRUE(gpr::linalg::distributed_gemm_nn(A, B, C_out, st));
            expectBitIdenticalBytes(C_out.data(), ref_C.data(),
                                    static_cast<std::size_t>(C_out.size()),
                                    "distributed_gemm_nn " + tag);
            if (np > 1) {
                Eigen::VectorXd evals;
                gpr::EigenMatrix evecs;
                const char* driver = nullptr;
                ASSERT_TRUE(gpr::linalg::distributed_symmetric_eigen(
                    symmetric, evals, evecs, &driver, st));
                ASSERT_NE(driver, nullptr);
                EXPECT_EQ(std::string(driver).find("serial"), std::string::npos)
                    << "multi-rank eigensolve used a serial fallback: "
                    << driver;
                EXPECT_LT(
                    (symmetric * evecs - evecs * evals.asDiagonal()).norm(),
                    1e-10 * symmetric.norm());
            }

            gpr::EigenMatrix U_out, V_out;
            Eigen::VectorXd S_out;
            ASSERT_TRUE(gpr::linalg::distributed_thin_svd_tsqr(
                local_design, nobs, nmodes, U_out, S_out, V_out, st));
            expectBitIdenticalBytes(S_out.data(), ref_S.data(),
                                    static_cast<std::size_t>(S_out.size()),
                                    "tsqr_S " + tag);
            expectBitIdenticalBytes(U_out.data(), ref_U.data(),
                                    static_cast<std::size_t>(U_out.size()),
                                    "tsqr_U " + tag);
            expectBitIdenticalBytes(V_out.data(), ref_V.data(),
                                    static_cast<std::size_t>(V_out.size()),
                                    "tsqr_V " + tag);
        }
    }
}
#endif

TEST(
    DeterministicRanksThreadsTest,
    OxiraneHnccsGrignardBandCallsAndHyperparametersBitIdenticalAcrossRanksGridsThreads)
{
    gpr::test_helpers::RestoreLinalgThreads restore;

    struct CaseSpec {
        const char* name;
        const char* rel_a;
        const char* rel_b;
        int n_train;
    };
    const std::vector<CaseSpec> cases = {
        {"16_oxirane", "bench_data/birkholz/16_oxirane/initial.xyz", nullptr,
         7},
        {"19_hnccs", "bench_data/baker/endpoints/19_hnccs/reactant.con",
         "bench_data/baker/endpoints/19_hnccs/product.con", 10},
        {"11_grignard", "bench_data/birkholz/11_grignard/initial.xyz", nullptr,
         5},
    };

#ifdef GPR_LINALG_SCALAPACK
    gpr::linalg::DistributedState::instance().initialize();
    int np = 1, myrank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    const std::vector<int> grid_rows = validGridRows(np);
#else
    const int np = 1, myrank = 0;
    const std::vector<int> grid_rows = {1};
#endif
    const char* dump_dir = std::getenv("GPR_DUMP_BAND_CON_DIR");
    const char* omp_threads = std::getenv("OMP_NUM_THREADS");
    const std::string omp_label =
        omp_threads != nullptr && omp_threads[0] != '\0' ? omp_threads : "1";

    for (const auto& spec: cases) {
        SCOPED_TRACE(spec.name);
        const CellEndpoints cell = spec.rel_b != nullptr
                                       ? loadConPair(spec.rel_a, spec.rel_b)
                                       : loadTwoFrameXyz(spec.rel_a);

        std::string first_world_band;
        int first_world_calls = -1;

        for (const int nprow: grid_rows) {
#ifdef GPR_LINALG_SCALAPACK
            const CellSnapshot ref =
                runCellPipeline(cell, spec.n_train, nprow, 1, MPI_COMM_WORLD);
#else
            const CellSnapshot ref =
                runCellPipeline(cell, spec.n_train, nprow, 1);
#endif
            for (const int thr: {1, 2, 4, 8}) {
                const std::string tag = std::string(spec.name) +
                                        " nprow=" + std::to_string(nprow) +
                                        " thr=" + std::to_string(thr);
                CellSnapshot got;
                if (thr == 1) {
                    got = ref;
                } else {
#ifdef GPR_LINALG_SCALAPACK
                    got = runCellPipeline(cell, spec.n_train, nprow, thr,
                                          MPI_COMM_WORLD);
#else
                    got = runCellPipeline(cell, spec.n_train, nprow, thr);
#endif
                }
                expectBitIdenticalBytes(
                    got.theta.data(), ref.theta.data(),
                    static_cast<std::size_t>(ref.theta.size()), "theta " + tag);
                expectBitIdenticalBytes(
                    got.factor.data(), ref.factor.data(),
                    static_cast<std::size_t>(ref.factor.size()),
                    "factor " + tag);
                ASSERT_GT(got.factor.size(), 0) << tag;
                expectBitIdenticalBytes(
                    got.alpha.data(), ref.alpha.data(),
                    static_cast<std::size_t>(ref.alpha.size()), "alpha " + tag);
                expectBitIdenticalBytes(
                    got.prediction.data(), ref.prediction.data(),
                    static_cast<std::size_t>(ref.prediction.size()),
                    "prediction " + tag);
                expectBitIdenticalBytes(
                    got.spectral_alpha.data(), ref.spectral_alpha.data(),
                    static_cast<std::size_t>(ref.spectral_alpha.size()),
                    "spectral alpha " + tag);
                expectBitIdenticalBytes(
                    got.spectral_prediction.data(),
                    ref.spectral_prediction.data(),
                    static_cast<std::size_t>(ref.spectral_prediction.size()),
                    "spectral prediction " + tag);

                expectBitIdenticalBytes(
                    got.pred_e.data(), ref.pred_e.data(),
                    static_cast<std::size_t>(ref.pred_e.size()),
                    "pred_e " + tag);
                expectBitIdenticalBytes(
                    got.pred_g.data(), ref.pred_g.data(),
                    static_cast<std::size_t>(ref.pred_g.size()),
                    "pred_g " + tag);
                expectBitIdenticalBytes(
                    got.pred_var.data(), ref.pred_var.data(),
                    static_cast<std::size_t>(ref.pred_var.size()),
                    "pred_var " + tag);

                ASSERT_FALSE(got.band_con.empty()) << tag;
                EXPECT_EQ(got.oracle_calls, ref.oracle_calls)
                    << "oracle call-count mismatch for " << tag;
                EXPECT_EQ(got.band_con, ref.band_con)
                    << "band.con byte mismatch across threads for " << tag;
                if (first_world_band.empty()) {
                    first_world_band = got.band_con;
                    first_world_calls = got.oracle_calls;
                } else {
                    EXPECT_EQ(got.band_con, first_world_band)
                        << "band.con byte mismatch across grids/threads for "
                        << tag;
                    EXPECT_EQ(got.oracle_calls, first_world_calls)
                        << "oracle call-count mismatch across grids/threads "
                           "for "
                        << tag;
                }
                if (dump_dir != nullptr && dump_dir[0] != '\0' && myrank == 0) {
                    const std::string out_path =
                        std::string(dump_dir) + "/" + spec.name + "_np" +
                        std::to_string(np) + "_r" + std::to_string(nprow) +
                        "_t" + std::to_string(thr) + "_o" + omp_label + ".con";
                    std::ofstream out(out_path, std::ios::binary);
                    ASSERT_TRUE(static_cast<bool>(out)) << out_path;
                    out.write(got.band_con.data(), static_cast<std::streamsize>(
                                                       got.band_con.size()));
                    std::ofstream calls(out_path + ".calls", std::ios::binary);
                    ASSERT_TRUE(static_cast<bool>(calls))
                        << out_path << ".calls";
                    calls << got.oracle_calls << '\n';
                    std::ofstream posterior(out_path + ".posterior",
                                            std::ios::binary);
                    ASSERT_TRUE(static_cast<bool>(posterior))
                        << out_path << ".posterior";
                    const auto write = [&](const auto& value) {
                        const std::uint64_t rows =
                            static_cast<std::uint64_t>(value.rows());
                        const std::uint64_t cols =
                            static_cast<std::uint64_t>(value.cols());
                        posterior.write(reinterpret_cast<const char*>(&rows),
                                        sizeof(rows));
                        posterior.write(reinterpret_cast<const char*>(&cols),
                                        sizeof(cols));
                        posterior.write(
                            reinterpret_cast<const char*>(value.data()),
                            static_cast<std::streamsize>(value.size() *
                                                         sizeof(double)));
                    };
                    write(got.theta);
                    write(got.factor);
                    write(got.alpha);
                    write(got.prediction);
                    write(got.spectral_alpha);
                    write(got.spectral_prediction);
                    write(got.pred_e);
                    write(got.pred_g);
                    write(got.pred_var);
                }
            }
        }
    }
}
