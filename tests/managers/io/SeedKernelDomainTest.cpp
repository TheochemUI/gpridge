// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
#include <gtest/gtest.h>

#include <sstream>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../managers/io/SeedKernel.h"

namespace {

gpr::AtomsConfiguration atomsWithCutoff(double cutoff, double width)
{
    gpr::AtomsConfiguration atoms;
    atoms.positions.resize(1, 6);
    atoms.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    atoms.atomicNrs = gpr::FieldMatrixi::Ones(1, 2);
    atoms.type = gpr::FieldMatrixIdx::Zero(1, 2);
    atoms.is_frozen = gpr::FieldMatrixU8::Zero(1, 2);
    atoms.atoms_mov.positions = atoms.positions;
    atoms.atoms_mov.type = atoms.type;
    atoms.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    atoms.n_pt = 1;
    atoms.pair_cutoff = cutoff;
    atoms.pair_cutoff_width = width;
    return atoms;
}

void initialize(gpr::GaussianProcessRegression& gp,
                gpr::AtomsConfiguration& atoms)
{
    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 2.0;
    parameters.constSigma2.value = 0.3;
    parameters.sigma2.value = 0.1;
    parameters.gp_sigma2.value = 0.1;
    gp.initialize(parameters, atoms);
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.4);
}

}  // namespace

TEST(SeedKernelDomain, CutoffRoundTripRequiresTheSameDescriptor)
{
    auto atoms = atomsWithCutoff(1.4, 0.7);
    gpr::GaussianProcessRegression source;
    initialize(source, atoms);
    std::ostringstream contents;
    gpr::io::writeSeedKernel(contents, source, atoms);

    for (const auto cutoff: {0.0, 1.4, 2.0}) {
        for (const auto width: {0.0, 0.7}) {
            SCOPED_TRACE(cutoff);
            SCOPED_TRACE(width);
            auto destination = atomsWithCutoff(cutoff, width);
            gpr::GaussianProcessRegression gp;
            initialize(gp, destination);
            gp.getSexpAtCovarianceFunction().setMagnSigma2(3.0);
            const Eigen::VectorXd before = gp.packInlaHyperparameters();
            std::istringstream input(contents.str());
            const bool compatible = cutoff == 1.4 && width == 0.7;
            EXPECT_EQ(gpr::io::readSeedKernel(input, gp, destination, true),
                      compatible);
            if (!compatible)
                EXPECT_TRUE(gp.packInlaHyperparameters().isApprox(before, 0.0));
        }
    }
}

TEST(SeedKernelDomain, LegacySeedDescribesTheUnboundedDescriptor)
{
    auto atoms = atomsWithCutoff(0.0, 0.0);
    gpr::GaussianProcessRegression source;
    initialize(source, atoms);
    std::ostringstream contents;
    gpr::io::writeSeedKernel(contents, source, atoms);
    std::istringstream records(contents.str());
    std::string line, legacy;
    while (std::getline(records, line)) {
        if (!line.starts_with("pairCutoff ")) legacy += line + '\n';
    }
    for (const auto cutoff: {0.0, 1.4}) {
        auto destination = atomsWithCutoff(cutoff, 0.0);
        gpr::GaussianProcessRegression gp;
        initialize(gp, destination);
        std::istringstream input(legacy);
        EXPECT_EQ(gpr::io::readSeedKernel(input, gp, destination, true),
                  cutoff == 0.0);
    }
}

#ifdef GPR_USE_FEATOMIC
TEST(SeedKernelDomain, AtomicPosteriorRejectsPairSeedPersistence)
{
    auto atoms = atomsWithCutoff(0.0, 0.0);
    gpr::GaussianProcessRegression gp;
    initialize(gp, atoms);
    std::ostringstream pair_seed;
    gpr::io::writeSeedKernel(pair_seed, gp, atoms);
    gp.setAtomicEnvironmentModel(true);
    const auto before = gp.atomicEnvironmentParameterState();
    std::ostringstream output;
    EXPECT_THROW(gpr::io::writeSeedKernel(output, gp, atoms),
                 std::invalid_argument);
    EXPECT_TRUE(output.str().empty());
    std::istringstream input(pair_seed.str());
    EXPECT_FALSE(gpr::io::readSeedKernel(input, gp, atoms, false));
    EXPECT_EQ(input.tellg(), 0);
    EXPECT_EQ(gp.atomicEnvironmentParameterState().theta, before.theta);
    EXPECT_TRUE(gp.atomicEnvironmentModelEnabled());
}
#endif
