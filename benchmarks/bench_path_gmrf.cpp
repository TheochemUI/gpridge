// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// Along-path Matern field against the dense derivative GP on one archive.
//
// Usage: bench_path_gmrf REACTANT.con ARCHIVE_DIR TYPES
//   REACTANT.con  the frame the search ran on
//   ARCHIVE_DIR   a band obs-archive: kernel.txt and training/
//   TYPES         --gp-environment-types, or - for none
//
// The path coordinate of a configuration is its projection on the leading
// principal axis of the archived positions. The along-path energy is a
// Matern field with smoothness nu = 3/2, the SPDE
// (kappa^2 - d^2/ds^2) x = W on the linear finite-element mesh whose nodes
// are those path coordinates (Lindgren, Rue and Lindstrom 2011, alpha = 2).
// The mass matrix is lumped, so the precision is pentadiagonal. kappa is the
// value, among the mesh spacings and the path length, that maximises the
// Gaussian likelihood; the finite-mesh prior variance is the empirical
// energy variance. The observation noise is the archived likelihood variance.
//
// The dense comparison is the joint energy-and-gradient GP at the archived
// hyperparameters. Leave-one-configuration-out uses one factor: the held-out
// block residual is A_bb^{-1} (A y)_b with A = K^{-1}.

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "../gpr/ml/GaussianProcessRegression.h"
#include "../gpr/neb/ObservationArchive.h"
#include "../managers/io/ReadConLoader.h"
#include "../managers/io/ReadconAbi.h"
#include "../managers/io/SeedKernel.h"
#include "readcon-core.h"

namespace {

struct Clock {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double seconds() const
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             t0)
            .count();
    }
};

double logdet_spd(const Eigen::MatrixXd& a)
{
    Eigen::LLT<Eigen::MatrixXd> llt(a);
    if (llt.info() != Eigen::Success)
        return std::numeric_limits<double>::infinity();
    const Eigen::MatrixXd factor = llt.matrixL();
    return 2.0 * factor.diagonal().array().log().sum();
}

struct Gmrf {
    double kappa = 0.0;
    double loglik = -std::numeric_limits<double>::infinity();
    double energy_rmse = 0.0;
    double parallel_force_rmse = 0.0;
    double full_force_rmse = 0.0;
    double factor_s = 0.0;
    bool ok = false;
};

Gmrf fit_path_field(const std::vector<double>& s_in,
                    const Eigen::VectorXd& energy,
                    const Eigen::MatrixXd& gradient,
                    const Eigen::VectorXd& axis, double noise,
                    double energy_variance)
{
    Gmrf out;
    const int n0 = static_cast<int>(s_in.size());
    if (n0 < 3 || !(noise > 0.0) || !(energy_variance > 0.0)) return out;

    std::vector<int> order(static_cast<std::size_t>(n0));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return s_in[static_cast<std::size_t>(a)] <
               s_in[static_cast<std::size_t>(b)];
    });

    std::vector<double> s;
    std::vector<std::vector<int>> members;
    for (int i = 0; i < n0; ++i) {
        const int raw = order[static_cast<std::size_t>(i)];
        const double si = s_in[static_cast<std::size_t>(raw)];
        if (!s.empty() && si == s.back()) {
            members.back().push_back(raw);
            continue;
        }
        s.push_back(si);
        members.push_back({raw});
    }
    const int n = static_cast<int>(s.size());
    if (n < 3) return out;
    // Equal path coordinates share one node. Their energies are averaged.
    Eigen::VectorXd y(n);
    Eigen::VectorXd parallel(n);
    y.setZero();
    parallel.setZero();
    for (int node = 0; node < n; ++node) {
        for (int raw: members[static_cast<std::size_t>(node)]) {
            y(node) += energy(raw);
            parallel(node) += gradient.col(raw).dot(axis);
        }
        const double c =
            static_cast<double>(members[static_cast<std::size_t>(node)].size());
        y(node) /= c;
        parallel(node) /= c;
    }

    std::vector<double> h(static_cast<std::size_t>(n - 1));
    for (int i = 0; i < n - 1; ++i) {
        h[static_cast<std::size_t>(i)] =
            s[static_cast<std::size_t>(i + 1)] - s[static_cast<std::size_t>(i)];
        if (!(h[static_cast<std::size_t>(i)] > 0.0)) return out;
    }
    Eigen::VectorXd mass = Eigen::VectorXd::Zero(n);
    Eigen::MatrixXd stiff = Eigen::MatrixXd::Zero(n, n);
    mass(0) = h[0] / 2.0;
    mass(n - 1) = h[static_cast<std::size_t>(n - 2)] / 2.0;
    for (int i = 1; i < n - 1; ++i)
        mass(i) = (h[static_cast<std::size_t>(i - 1)] +
                   h[static_cast<std::size_t>(i)]) /
                  2.0;
    for (int i = 0; i < n - 1; ++i) {
        const double inv = 1.0 / h[static_cast<std::size_t>(i)];
        stiff(i, i) += inv;
        stiff(i + 1, i + 1) += inv;
        stiff(i, i + 1) -= inv;
        stiff(i + 1, i) -= inv;
    }

    const double pi = std::acos(-1.0);
    const double s_noise = 1.0 / noise;
    auto field = [&](double kappa, Eigen::MatrixXd& precision,
                     double& loglik) -> bool {
        const Eigen::MatrixXd fem =
            kappa * kappa * mass.asDiagonal().toDenseMatrix() + stiff;
        Eigen::MatrixXd unit = Eigen::MatrixXd::Zero(n, n);
        for (int k = 0; k < n; ++k) {
            unit += (fem.col(k) / mass(k)) * fem.row(k);
        }
        Eigen::LLT<Eigen::MatrixXd> unit_llt(unit);
        if (unit_llt.info() != Eigen::Success) return false;
        const Eigen::MatrixXd unit_inv =
            unit_llt.solve(Eigen::MatrixXd::Identity(n, n));
        const double mean_var = unit_inv.diagonal().mean();
        if (!(mean_var > 0.0)) return false;
        const double tau2 = mean_var / energy_variance;
        precision = tau2 * unit;
        const double logdet_q = std::log(tau2) * n + logdet_spd(unit);
        const Eigen::MatrixXd posterior =
            precision + s_noise * Eigen::MatrixXd::Identity(n, n);
        const double logdet_p = logdet_spd(posterior);
        if (!std::isfinite(logdet_q) || !std::isfinite(logdet_p)) return false;
        Eigen::LLT<Eigen::MatrixXd> post_llt(posterior);
        if (post_llt.info() != Eigen::Success) return false;
        const Eigen::VectorXd solved = post_llt.solve(y);
        // C = Q^{-1} + noise I, logdet C = n log noise + logdet P - logdet Q.
        const double quad =
            s_noise * y.squaredNorm() - s_noise * s_noise * y.dot(solved);
        loglik = -0.5 * (n * std::log(2.0 * pi) + n * std::log(noise) +
                         logdet_p - logdet_q + quad);
        return std::isfinite(loglik);
    };

    std::vector<double> kappas;
    kappas.push_back(std::sqrt(12.0) / (s.back() - s.front()));
    for (double hi: h)
        kappas.push_back(std::sqrt(12.0) / hi);
    std::sort(kappas.begin(), kappas.end());
    kappas.erase(std::unique(kappas.begin(), kappas.end()), kappas.end());

    Clock timer;
    Eigen::MatrixXd best_q;
    for (double kappa: kappas) {
        Eigen::MatrixXd precision;
        double loglik = 0.0;
        if (!field(kappa, precision, loglik)) continue;
        if (loglik > out.loglik) {
            out.loglik = loglik;
            out.kappa = kappa;
            best_q = std::move(precision);
        }
    }
    if (!(out.kappa > 0.0)) return out;

    double energy_sq = 0.0, parallel_sq = 0.0, full_sq = 0.0;
    int full_count = 0;
    for (int i = 0; i < n; ++i) {
        Eigen::MatrixXd posterior = best_q;
        posterior(i, i) += 0.0;
        for (int j = 0; j < n; ++j)
            if (j != i) posterior(j, j) += s_noise;
        // No observation at i: the conditional mean of the latent field.
        Eigen::LLT<Eigen::MatrixXd> hold(posterior);
        if (hold.info() != Eigen::Success) return out;
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n);
        for (int j = 0; j < n; ++j)
            if (j != i) rhs(j) = s_noise * y(j);
        const Eigen::VectorXd mean = hold.solve(rhs);
        const double pred = mean(i);
        const double de = pred - y(i);
        energy_sq += de * de;
        double slope = 0.0;
        int sides = 0;
        if (i > 0) {
            slope += (pred - mean(i - 1)) / h[static_cast<std::size_t>(i - 1)];
            ++sides;
        }
        if (i + 1 < n) {
            slope += (mean(i + 1) - pred) / h[static_cast<std::size_t>(i)];
            ++sides;
        }
        if (sides > 0) slope /= static_cast<double>(sides);
        const double dp = slope - parallel(i);
        parallel_sq += dp * dp;
        // The field's Cartesian gradient is the slope times the path axis.
        // Transverse components of the archived gradient are unexplained.
        const Eigen::VectorXd ghat = slope * axis;
        for (int raw: members[static_cast<std::size_t>(i)]) {
            full_sq += (ghat - gradient.col(raw)).squaredNorm();
            full_count += static_cast<int>(gradient.rows());
        }
    }
    out.factor_s = timer.seconds();
    out.energy_rmse = std::sqrt(energy_sq / static_cast<double>(n));
    out.parallel_force_rmse = std::sqrt(parallel_sq / static_cast<double>(n));
    out.full_force_rmse = std::sqrt(full_sq / static_cast<double>(full_count));
    out.ok = true;
    return out;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s REACTANT.con ARCHIVE_DIR TYPES\n",
                     argv[0]);
        return 2;
    }
    const std::string archive_dir = argv[2];
    const std::string types = argv[3];

    ::gpr::readcon_abi::requireCompatibleLibrary();
    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(argv[1]);
    if (!frame) {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    gpr::AtomsConfiguration atoms;
    gpr::Coord R_init;
    gpr::InputParameters parameters;
    {
        std::ifstream kernel(archive_dir + "/kernel.txt");
        gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms, R_init,
                                                 parameters);
        if (types != "-")
            gpr::io::loadEnvironmentAtomTypes(types, atoms, parameters);
        else if (kernel)
            gpr::io::readSeedKernelAtomTypes(kernel, atoms, parameters);
    }
    std::vector<int> z;
    for (Eigen::Index i = 0; i < atoms.atomicNrs.size(); ++i)
        z.push_back(static_cast<int>(atoms.atomicNrs(0, i)));
    std::array<double, 9> box{};
    std::copy(std::begin(parameters.cell_dimensions.value),
              std::end(parameters.cell_dimensions.value), box.begin());
    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);

    gpr::GaussianProcessRegression gp;
    gp.initialize(parameters, atoms);
    double magnitude = -1.0, noise = -1.0;
    std::vector<double> lengths;
    {
        std::ifstream kernel(archive_dir + "/kernel.txt");
        std::string line;
        while (std::getline(kernel, line)) {
            std::istringstream row(line);
            std::string key;
            row >> key;
            if (key == "magnSigma2")
                row >> magnitude;
            else if (key == "sigma2")
                row >> noise;
            else if (key == "lengthScale") {
                std::size_t count = 0;
                row >> count;
                lengths.resize(count);
                for (auto& l: lengths)
                    row >> l;
            }
        }
    }
    auto& covariance = gp.getSexpAtCovarianceFunction();
    auto& scales = covariance.getLengthScaleRef();
    if (!(magnitude > 0.0) || !(noise >= 0.0) ||
        static_cast<Eigen::Index>(lengths.size()) != scales.size()) {
        std::fprintf(
            stderr,
            "%s/kernel.txt: %zu length scales for a model of %lld pair types\n",
            archive_dir.c_str(), lengths.size(),
            static_cast<long long>(scales.size()));
        return 1;
    }
    covariance.setMagnSigma2(magnitude);
    for (Eigen::Index i = 0; i < scales.size(); ++i)
        scales.data()[i] = lengths[static_cast<std::size_t>(i)];
    gp.getLikGaussian().setSigma2(noise);

    gpr::neb::ObservationArchive archive(archive_dir + "/training", z, box);
    const auto rows = archive.fetchAll();
    const Eigen::Index D = R_init.cols();
    const Eigen::Index n = static_cast<Eigen::Index>(rows.size());
    if (n < 3 || rows.front().positions.size() != D) {
        std::fprintf(
            stderr,
            "archive has %lld rows of %lld coordinates; frame has %lld\n",
            static_cast<long long>(n),
            static_cast<long long>(n ? rows.front().positions.size() : 0),
            static_cast<long long>(D));
        return 1;
    }
    const Eigen::Index block = 1 + D;

    Eigen::MatrixXd positions(D, n);
    Eigen::VectorXd energy(n);
    Eigen::MatrixXd gradient(D, n);
    double mean_energy = 0.0;
    for (Eigen::Index c = 0; c < n; ++c) {
        positions.col(c) = rows[static_cast<std::size_t>(c)].positions;
        energy(c) = rows[static_cast<std::size_t>(c)].energy;
        gradient.col(c) = rows[static_cast<std::size_t>(c)].gradient;
        mean_energy += energy(c);
    }
    mean_energy /= static_cast<double>(n);
    energy.array() -= mean_energy;
    const double energy_variance =
        energy.squaredNorm() / static_cast<double>(n);

    const Eigen::VectorXd centre = positions.rowwise().mean();
    Eigen::MatrixXd centered = positions.colwise() - centre;
    Eigen::MatrixXd gram = centered * centered.transpose();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(gram);
    if (eig.info() != Eigen::Success) {
        std::fprintf(stderr, "path axis failed\n");
        return 1;
    }
    const Eigen::VectorXd axis = eig.eigenvectors().col(D - 1).normalized();
    std::vector<double> path(static_cast<std::size_t>(n));
    for (Eigen::Index c = 0; c < n; ++c)
        path[static_cast<std::size_t>(c)] = centered.col(c).dot(axis);

    double constant_sq = 0.0;
    for (Eigen::Index c = 0; c < n; ++c) {
        const double pred = -energy(c) / static_cast<double>(n - 1);
        const double de = pred - energy(c);
        constant_sq += de * de;
    }
    const double constant_rmse =
        std::sqrt(constant_sq / static_cast<double>(n));

    const Gmrf gmrf =
        fit_path_field(path, energy, gradient, axis, noise, energy_variance);

    Clock assemble;
    gpr::EigenMatrix X(n * block, D);
    Eigen::VectorXd index(n * block), y(n * block);
    std::vector<Eigen::Index> to_native(static_cast<std::size_t>(n * block));
    for (Eigen::Index k = 0; k < block; ++k)
        for (Eigen::Index c = 0; c < n; ++c) {
            const Eigen::Index native_row = k * n + c;
            X.row(native_row) = positions.col(c).transpose();
            index(native_row) = static_cast<double>(k);
            to_native[static_cast<std::size_t>(c * block + k)] = native_row;
            y(c * block + k) = k == 0 ? energy(c) : gradient(k - 1, c);
        }
    gpr::EigenMatrix native;
    gp.evaluateCovarianceMatrix(X, X, index, index, native);
    Eigen::MatrixXd K = native(to_native, to_native);
    K.diagonal().array() += noise;
    const double assemble_s = assemble.seconds();

    Clock factor;
    Eigen::LLT<Eigen::MatrixXd> llt(K);
    if (llt.info() != Eigen::Success) {
        std::fprintf(stderr, "dense factor failed\n");
        return 1;
    }
    const Eigen::VectorXd alpha = llt.solve(y);
    const Eigen::MatrixXd inverse =
        llt.solve(Eigen::MatrixXd::Identity(K.rows(), K.cols()));
    const double factor_s = factor.seconds();

    double energy_sq = 0.0, force_sq = 0.0;
    for (Eigen::Index c = 0; c < n; ++c) {
        const Eigen::Index b = c * block;
        const Eigen::MatrixXd block_inv = inverse.block(b, b, block, block);
        Eigen::LLT<Eigen::MatrixXd> block_llt(block_inv);
        if (block_llt.info() != Eigen::Success) {
            std::fprintf(stderr, "leave-one-out block failed\n");
            return 1;
        }
        const Eigen::VectorXd residual =
            block_llt.solve(alpha.segment(b, block));
        const Eigen::VectorXd predicted = y.segment(b, block) - residual;
        const double de = predicted(0) - energy(c);
        energy_sq += de * de;
        force_sq += (predicted.tail(D) - gradient.col(c)).squaredNorm();
    }
    const double dense_energy = std::sqrt(energy_sq / static_cast<double>(n));
    const double dense_force = std::sqrt(force_sq / static_cast<double>(n * D));

    std::printf(
        "archive %s\n"
        "configurations %lld coordinates %lld\n"
        "constant_energy_rmse %.6e\n"
        "dense_energy_rmse %.6e dense_force_rmse %.6e assemble_s %.4f factor_s "
        "%.4f\n",
        archive_dir.c_str(), static_cast<long long>(n),
        static_cast<long long>(D), constant_rmse, dense_energy, dense_force,
        assemble_s, factor_s);
    if (!gmrf.ok) {
        std::printf("path_gmrf failed\n");
        return 0;
    }
    std::printf(
        "path_kappa %.6e path_loglik %.6e path_energy_rmse %.6e "
        "path_parallel_force_rmse %.6e path_full_force_rmse %.6e path_factor_s "
        "%.4f\n",
        gmrf.kappa, gmrf.loglik, gmrf.energy_rmse, gmrf.parallel_force_rmse,
        gmrf.full_force_rmse, gmrf.factor_s);
    return 0;
}
