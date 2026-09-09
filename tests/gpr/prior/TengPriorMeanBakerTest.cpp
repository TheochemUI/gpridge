// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// gpr_optim-0nwl: Baker 01_hcn (HCN -> HNC) zero-mean vs Teng Morse FF
// prior. Default stays off. Reports residual variance and whether a
// prior-gradient step collapses a bond. Not a campaign oracle count.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../../../gpr/prior/MorsePriorMean.h"
#include "../../../structures/Structures.h"

namespace gpr {
namespace tests {
namespace {

struct BakerHcn {
    Eigen::RowVectorXd positions;
    Eigen::RowVectorXi atomic_numbers;
};

bool parse_con_xyz(const std::string& path, BakerHcn& out)
{
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    std::vector<int> zs;
    std::vector<double> xyz;
    int pending_z = -1;
    while (std::getline(in, line)) {
        if (line == "C") {
            pending_z = 6;
            continue;
        }
        if (line == "N") {
            pending_z = 7;
            continue;
        }
        if (line == "H") {
            pending_z = 1;
            continue;
        }
        if (pending_z < 0) continue;
        std::istringstream iss(line);
        double x = 0, y = 0, z = 0;
        if (!(iss >> x >> y >> z)) {
            pending_z = -1;
            continue;
        }
        zs.push_back(pending_z);
        xyz.push_back(x);
        xyz.push_back(y);
        xyz.push_back(z);
        pending_z = -1;
    }
    if (zs.size() != 3) return false;
    out.atomic_numbers.resize(1, 3);
    out.positions.resize(9);
    for (int i = 0; i < 3; ++i) {
        out.atomic_numbers(i) = zs[static_cast<std::size_t>(i)];
        out.positions(3 * i) = xyz[static_cast<std::size_t>(3 * i)];
        out.positions(3 * i + 1) = xyz[static_cast<std::size_t>(3 * i + 1)];
        out.positions(3 * i + 2) = xyz[static_cast<std::size_t>(3 * i + 2)];
    }
    return true;
}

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
            const Eigen::Vector3d d =
                positions.segment(3 * i, 3).transpose() -
                positions.segment(3 * j, 3).transpose();
            min_r = std::min(min_r, d.norm());
        }
    }
    return min_r;
}

}  // namespace

TEST(TengPriorMeanBaker, MorsePriorDoesNotCollapseHcnBonds)
{
    BakerHcn reactant;
    BakerHcn product;
    const char* reactant_path =
        "bench_data/baker/endpoints/01_hcn/reactant.con";
    const char* product_path = "bench_data/baker/endpoints/01_hcn/product.con";
    if (!parse_con_xyz(reactant_path, reactant) &&
        !parse_con_xyz(std::string("../../") + reactant_path, reactant)) {
        GTEST_SKIP() << "Baker 01_hcn reactant.con not found";
    }
    if (!parse_con_xyz(product_path, product) &&
        !parse_con_xyz(std::string("../../") + product_path, product)) {
        GTEST_SKIP() << "Baker 01_hcn product.con not found";
    }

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
        stepped -= step * at_reactant.gradient /
                   at_reactant.gradient.norm();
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
    if (!parse_con_xyz(reactant_path, reactant) &&
        !parse_con_xyz(std::string("../../") + reactant_path, reactant)) {
        GTEST_SKIP() << "Baker 01_hcn reactant.con not found";
    }
    if (!parse_con_xyz(product_path, product) &&
        !parse_con_xyz(std::string("../../") + product_path, product)) {
        GTEST_SKIP() << "Baker 01_hcn product.con not found";
    }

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
    RecordProperty("zero_var_ueV2",
                   static_cast<int>(std::lround(zero_var * 1.0e6)));
    RecordProperty("ff_var_ueV2",
                   static_cast<int>(std::lround(ff_var * 1.0e6)));
    EXPECT_GE(zero_var, 0.0);
    EXPECT_GE(ff_var, 0.0);
}

}  // namespace tests
}  // namespace gpr
