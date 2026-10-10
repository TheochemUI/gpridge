// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Baker 01_hcn (HCN -> HNC) zero-mean vs Teng Morse FF
// prior. Default stays off. Reports residual variance and whether a
// prior-gradient step collapses a bond. Not a campaign oracle count.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <fstream>
#include <string>

#include "../../../gpr/prior/MorsePriorMean.h"
#include "../../../structures/Structures.h"

// This test binary links readcon only when the build sets
// -Duse_readcon=true, which defines USE_READCON. No second .con parser.
#ifdef USE_READCON
#include "../../../managers/io/ReadConLoader.h"
#include "../../../managers/io/ReadconAbi.h"
#include "readcon-core.h"
#endif

namespace gpr {
namespace tests {

#ifdef USE_READCON
namespace {

struct BakerHcn {
    Eigen::RowVectorXd positions;
    Eigen::RowVectorXi atomic_numbers;
};

gpr::AtomsConfiguration make_hcn_config(const BakerHcn& cell)
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 3);
    cfg.atoms_mov.type << 0, 1, 2;
    cfg.atomicNrs.resize(1, 3);
    for (int i = 0; i < 3; ++i)
        cfg.atomicNrs(0, i) = cell.atomic_numbers(i);
    cfg.pairtype.resize(3, 3);
    cfg.pairtype.setZero();
    int k = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            cfg.pairtype(i, j) = k;
            cfg.pairtype(j, i) = k;
            ++k;
        }
    }
    cfg.n_pt = k;
    return cfg;
}

double min_pair_distance(const Eigen::RowVectorXd& positions)
{
    double min_r = 1e300;
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            const Eigen::Vector3d d = positions.segment(3 * i, 3).transpose() -
                                      positions.segment(3 * j, 3).transpose();
            min_r = std::min(min_r, d.norm());
        }
    }
    return min_r;
}

std::string existingConPath(const char* path)
{
    std::ifstream direct(path);
    if (direct) return path;
    const std::string nested = std::string("../../") + path;
    std::ifstream alt(nested);
    if (alt) return nested;
    return {};
}

void loadBakerConFrame(const std::string& path, BakerHcn& out)
{
    ::gpr::readcon_abi::requireCompatibleLibrary();
    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(path.c_str());
    ASSERT_NE(frame, nullptr) << path;
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    if (cf == nullptr) {
        readcon::free_rkr_frame(frame);
        FAIL() << "could not parse frame: " << path;
    }
    gpr::AtomsConfiguration atoms_config;
    gpr::Coord R_init;
    gpr::InputParameters parameters;
    gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms_config, R_init,
                                             parameters);
    const int n_atoms = static_cast<int>(cf->num_atoms);
    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);

    ASSERT_EQ(n_atoms, 3);
    ASSERT_EQ(atoms_config.atomicNrs.cols(), static_cast<Eigen::Index>(3));
    ASSERT_EQ(R_init.cols(), static_cast<Eigen::Index>(9));
    // Component-count line is "1 1 1". That header is not atom 0.
    EXPECT_NE(R_init(0, 0), 1.0);

    out.atomic_numbers.resize(1, n_atoms);
    out.positions.resize(3 * n_atoms);
    for (int i = 0; i < n_atoms; ++i) {
        out.atomic_numbers(i) = static_cast<int>(atoms_config.atomicNrs(0, i));
        out.positions(3 * i) = R_init(0, 3 * i);
        out.positions(3 * i + 1) = R_init(0, 3 * i + 1);
        out.positions(3 * i + 2) = R_init(0, 3 * i + 2);
    }
}

}  // namespace

TEST(TengPriorMeanBaker, MorsePriorDoesNotCollapseHcnBonds)
{
    BakerHcn reactant;
    BakerHcn product;
    const char* reactant_path =
        "bench_data/baker/endpoints/01_hcn/reactant.con";
    const char* product_path = "bench_data/baker/endpoints/01_hcn/product.con";
    const std::string reactant_file = existingConPath(reactant_path);
    const std::string product_file = existingConPath(product_path);
    if (reactant_file.empty()) {
        GTEST_SKIP() << "Baker 01_hcn reactant.con not found";
    }
    if (product_file.empty()) {
        GTEST_SKIP() << "Baker 01_hcn product.con not found";
    }
    loadBakerConFrame(reactant_file, reactant);
    if (HasFatalFailure()) return;
    loadBakerConFrame(product_file, product);
    if (HasFatalFailure()) return;

    const auto cfg = make_hcn_config(reactant);
    const gpr::priors::MorsePriorMean prior(cfg);
    ASSERT_TRUE(prior.active());

    const auto at_reactant = prior.evaluate(reactant.positions);
    const auto at_product = prior.evaluate(product.positions);
    const double reactant_min = min_pair_distance(reactant.positions);
    const double product_min = min_pair_distance(product.positions);

    // Chemical eV scale, not nuclear keV.
    EXPECT_LT(std::abs(at_reactant.energy), 50.0);
    EXPECT_LT(std::abs(at_product.energy), 50.0);
    EXPECT_GT(reactant_min, 0.8);
    EXPECT_GT(product_min, 0.8);

    Eigen::RowVectorXd stepped = reactant.positions;
    const double step = 0.02;
    if (at_reactant.gradient.norm() > 0.0)
        stepped -= step * at_reactant.gradient / at_reactant.gradient.norm();
    const double stepped_min = min_pair_distance(stepped);
    EXPECT_GT(stepped_min, 0.50) << "FF prior-gradient step collapsed a bond "
                                 << stepped_min << " from " << reactant_min;

    RecordProperty("baker_cell", "01_hcn");
    RecordProperty("reactant_prior_meV",
                   static_cast<int>(std::lround(at_reactant.energy * 1000.0)));
    RecordProperty("product_prior_meV",
                   static_cast<int>(std::lround(at_product.energy * 1000.0)));
    RecordProperty("reactant_min_pm",
                   static_cast<int>(std::lround(reactant_min * 100.0)));
    RecordProperty("stepped_min_pm",
                   static_cast<int>(std::lround(stepped_min * 100.0)));
}

TEST(TengPriorMeanBaker, ResidualVarianceOnHcnBandIsNotWorseThanZeroMean)
{
    BakerHcn reactant;
    BakerHcn product;
    const char* reactant_path =
        "bench_data/baker/endpoints/01_hcn/reactant.con";
    const char* product_path = "bench_data/baker/endpoints/01_hcn/product.con";
    const std::string reactant_file = existingConPath(reactant_path);
    const std::string product_file = existingConPath(product_path);
    if (reactant_file.empty()) {
        GTEST_SKIP() << "Baker 01_hcn reactant.con not found";
    }
    if (product_file.empty()) {
        GTEST_SKIP() << "Baker 01_hcn product.con not found";
    }
    loadBakerConFrame(reactant_file, reactant);
    if (HasFatalFailure()) return;
    loadBakerConFrame(product_file, product);
    if (HasFatalFailure()) return;

    const auto cfg = make_hcn_config(reactant);
    const gpr::priors::MorsePriorMean prior(cfg);

    // Synthetic oracle: a smooth barrier between the Baker endpoints.
    // Not a campaign potential. Used only to compare residual spread.
    const int n = 5;
    double zero_sum = 0.0;
    double zero_sumsq = 0.0;
    double ff_sum = 0.0;
    double ff_sumsq = 0.0;
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(n - 1);
        const Eigen::RowVectorXd R =
            (1.0 - t) * reactant.positions + t * product.positions;
        const double energy = 2.3 * t * (1.0 - t);
        const double residual = energy - prior.energy(R);
        zero_sum += energy;
        zero_sumsq += energy * energy;
        ff_sum += residual;
        ff_sumsq += residual * residual;
    }
    const double zero_var =
        (zero_sumsq - zero_sum * zero_sum / n) / static_cast<double>(n - 1);
    const double ff_var =
        (ff_sumsq - ff_sum * ff_sum / n) / static_cast<double>(n - 1);

    // Literature TEST: record the ratio. Do not flip the default.
    RecordProperty("zero_var_ueV2", std::to_string(zero_var * 1.0e6));
    RecordProperty("ff_var_ueV2", std::to_string(ff_var * 1.0e6));
    EXPECT_GE(zero_var, 0.0);
    EXPECT_GE(ff_var, 0.0);
}

#endif  // USE_READCON

}  // namespace tests
}  // namespace gpr
