#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../../gpr/dimer/Dimer.h"
#include "../../gpr/ml/GaussianProcessRegression.h"
#include "../../gpr/neb/Session.h"
#include "../../managers/io/GpState.h"
#include "../support/TemporaryDirectory.h"

#ifdef USE_CAPNP
#include "schema/params.capnp.h"
#endif

#include "../../drivers/gprd/Gprd.h"
#include "../../drivers/gprd/ResolvedRun.h"

using namespace gprd::driver;

namespace {

int gprd_main_for_test(int argc, char** argv)
{
    return driverMain(argc, argv);
}

}  // namespace

namespace {

struct SeedKernelFile {
    std::filesystem::path directory =
        std::filesystem::temp_directory_path() /
        ("gprd-seed-" + std::to_string(std::random_device{}()) + "-" +
         std::to_string(std::random_device{}()));

    explicit SeedKernelFile(const std::string& contents)
    {
        if (!std::filesystem::create_directory(directory))
            throw std::runtime_error("could not create seed fixture directory");
        std::ofstream(directory / "kernel.txt") << contents;
    }

    ~SeedKernelFile()
    {
        std::filesystem::remove_all(directory);
    }
};

void configureSeedKernelDimer(atmd::AtomicDimer& dimer)
{
    auto& atoms = dimer.atoms_config;
    atoms.positions.resize(1, 9);
    atoms.positions << 0, 0, 0, 1, 0, 0, 3, 0, 0;
    atoms.atomicNrs.resize(1, 3);
    atoms.atomicNrs << 6, 1, 8;
    atoms.type.resize(1, 3);
    atoms.type << 0, 1, 2;
    atoms.is_frozen.resize(1, 3);
    atoms.is_frozen << MOVING_ATOM, MOVING_ATOM, FROZEN_ATOM;
    atoms.atoms_mov.positions = atoms.positions.leftCols(6);
    atoms.atoms_mov.type = atoms.type.leftCols(2);
    atoms.atoms_froz_active.positions = atoms.positions.rightCols(3);
    atoms.atoms_froz_active.type = atoms.type.rightCols(1);
    atoms.pairtype.resize(3, 3);
    atoms.pairtype << EMPTY, 0, 1, 0, EMPTY, 2, 1, 2, EMPTY;
    atoms.n_pt = 3;
    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 2.0;
    parameters.constSigma2.value = 0.3;
    parameters.sigma2.value = 0.1;
    parameters.gp_sigma2.value = 0.1;
    auto* gp = dimer.getGPRModel();
    gp->initialize(parameters, atoms);
    gp->getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.4);
}

#ifdef USE_CAPNP
void writeUnifiedDimerConfig(const std::string& path,
                             const std::string* curvature_mode = nullptr,
                             const int report_level = 0)
{
    const std::string toml_path = path + ".toml";
    {
        std::ofstream toml(toml_path);
        if (!toml) throw std::runtime_error("could not write TOML config");
    }
    gpr::io::UnifiedConfigMessage defaults(toml_path,
                                           gpr::io::UnifiedConfigMethod::Dimer);
    capnp::MallocMessageBuilder message;
    message.setRoot(defaults.reader());
    std::filesystem::remove(toml_path);
    auto params = message.getRoot<gpr::schema::InputParameters>();
    if (curvature_mode) {
        params.getOptimizer().getScg().setCurvatureMode(
            *curvature_mode == "exact"
                ? gpr::schema::ScgCurvatureMode::EXACT
                : gpr::schema::ScgCurvatureMode::FINITE_DIFFERENCE);
    }
    params.getDebug().setReportLevel(report_level);
    const auto serialized = capnp::messageToFlatArray(message);
    const auto bytes = serialized.asBytes();
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(bytes.begin()), bytes.size());
    if (!output) throw std::runtime_error("could not write unified config");
}
#endif

}  // namespace

#ifdef USE_READCON_DB
TEST(GprdCliTest, SeedArchiveUsesOneReaderForTheDimerProcessGroup)
{
    int rank = 0;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    gpr::linalg::DistributedState::instance().initialize();
    rank = gpr::linalg::MpiContext::world().rank;
#endif
    for (const bool training_subdirectory: {false, true}) {
        SCOPED_TRACE(training_subdirectory);
        SeedKernelFile file("");
        const auto geometry = (file.directory / "pos.con").string();
        std::ofstream(geometry)
            << "Seed archive process group\n0\n30 30 30\n90 90 90\n0 0\n"
               "0 0 0\n2\n1 1\n12.011 1.008\nC\n"
               "Coordinates of Component 1\n0 0 0 0 0\nH\n"
               "Coordinates of Component 2\n1.3 0 0 0 1\n";
        const auto archive_directory =
            file.directory / (training_subdirectory ? "training" : "seed");
        std::array<double, 9> box{};
        box[0] = box[4] = box[8] = 30.0;
        Eigen::VectorXd position(6), gradient(6);
        position << 0, 0, 0, 1.3, 0, 0;
        gradient << 0.1, -0.2, 0.3, -0.1, 0.2, -0.3;
        // Each rank can see a different local corpus. The dimer must use
        // the reader rank's rows and preserve their physical units.
        {
            gpr::neb::ObservationArchive archive(archive_directory.string(),
                                                 {6, 1}, box);
            ASSERT_TRUE(
                archive.append(position, -3.0 - rank, gradient * (rank + 1)));
        }
        gpr::InputParameters parameters;
        gpr::applyCanonicalReadconDimerDefaults(parameters, {});
        atmd::AtomicDimer dimer;
        std::vector<int> z;
        std::array<double, 9> loaded_box{};
        const auto seed_directory =
            training_subdirectory ? file.directory : archive_directory;
        setUpProblemFromCon(geometry.c_str(), nullptr, nullptr, dimer,
                            parameters, &z, &loaded_box,
                            seed_directory.c_str());
        ASSERT_EQ(dimer.getInitialObservationCount(), 1u);
        EXPECT_DOUBLE_EQ(dimer.getEnergyForAllObservationPointsRef()(0, 0),
                         -3.0);
        EXPECT_TRUE(
            dimer.getMidPointCoordForAllObservationPointsRef().row(0).isApprox(
                position.transpose(), 0.0));
        EXPECT_TRUE(
            dimer.getGradientForAllObservationPointsRef().row(0).isApprox(
                gradient.transpose(), 0.0));
        EXPECT_EQ(z, (std::vector<int>{6, 1}));
        EXPECT_EQ(loaded_box, box);
    }
}

// A frozen atom between two movers. gprn packs the archive to the
// moving atoms in file order (H then O). The dimer must open that
// composition: the full list would name the copper and drop the row.
TEST(GprdCliTest, SeedArchiveCompositionIsTheMovingAtomsInFileOrder)
{
    SeedKernelFile file("");
    const auto geometry = (file.directory / "pos.con").string();
    std::ofstream(geometry)
        << "Frozen middle seed archive\n0\n30 30 30\n90 90 90\n0 0\n"
           "0 0 0\n3\n1 1 1\n1.008 63.546 15.999\n"
           "H\nCoordinates of Component 1\n0.2 0.0 0.0 0 11\n"
           "Cu\nCoordinates of Component 2\n1.0 0.0 0.0 1 8\n"
           "O\nCoordinates of Component 3\n2.4 0.0 0.0 0 9\n";
    const auto archive_directory = file.directory / "seed";
    std::array<double, 9> box{};
    box[0] = box[4] = box[8] = 30.0;
    Eigen::VectorXd position(6), gradient(6);
    position << 0.2, 0, 0, 2.4, 0, 0;
    gradient << 0.4, -0.1, 0.2, -0.3, 0.5, -0.2;
    {
        gpr::neb::ObservationArchive archive(archive_directory.string(), {1, 8},
                                             box);
        ASSERT_TRUE(archive.append(position, -3.0, gradient));
    }
    gpr::InputParameters parameters;
    gpr::applyCanonicalReadconDimerDefaults(parameters, {});
    atmd::AtomicDimer dimer;
    std::vector<int> z;
    std::array<double, 9> loaded_box{};
    setUpProblemFromCon(geometry.c_str(), nullptr, nullptr, dimer, parameters,
                        &z, &loaded_box, archive_directory.c_str());
    EXPECT_EQ(z, (std::vector<int>{1, 8}));
    ASSERT_EQ(dimer.getInitialObservationCount(), 1u);
    EXPECT_DOUBLE_EQ(dimer.getEnergyForAllObservationPointsRef()(0, 0), -3.0);
    EXPECT_TRUE(
        dimer.getMidPointCoordForAllObservationPointsRef().row(0).isApprox(
            position.transpose(), 0.0));
    EXPECT_TRUE(dimer.getGradientForAllObservationPointsRef().row(0).isApprox(
        gradient.transpose(), 0.0));
    EXPECT_EQ(loaded_box, box);

    // The dimer's own archive is opened with this same list. A packed
    // evaluation has to be accepted.
    const auto record = file.directory / "obs-archive";
    gpr::neb::ObservationArchive written(record.string(), z, loaded_box);
    Eigen::VectorXd shifted = position;
    shifted(0) += 0.01;
    EXPECT_TRUE(written.append(shifted, -2.5, gradient));
}
#endif

TEST(GprdCliTest, SeedKernelRoundTripPreservesOutputUnitsAndDestinationNoise)
{
    atmd::AtomicDimer source, destination;
    configureSeedKernelDimer(source);
    configureSeedKernelDimer(destination);
    auto* source_gp = source.getGPRModel();
    source_gp->restoreOutputTransform(-3.0, 2.0, true);
    source_gp->getSexpAtCovarianceFunction().setMagnSigma2(5.0);
    source_gp->getSexpAtCovarianceFunction().getLengthScaleRef() << 0.2, 0.4,
        0.8;
    std::ostringstream contents;
    gpr::io::writeSeedKernel(contents, *source_gp, source.atoms_config);
    SeedKernelFile file(contents.str());
    // A handoff changes the moving geometry without changing the descriptor.
    destination.atoms_config.atoms_mov.positions(0, 0) = 0.5;
    applySeedKernel(file.directory.c_str(), destination, true);
    const auto* gp = destination.getGPRModel();
    EXPECT_DOUBLE_EQ(gp->outputMean(), -3.0);
    EXPECT_DOUBLE_EQ(gp->outputScale(), 2.0);
    EXPECT_TRUE(gp->outputMeanFrozen());
    EXPECT_DOUBLE_EQ(gp->getSexpAtCovarianceFunction().getMagnSigma2(), 5.0);
    EXPECT_TRUE(gp->getSexpAtCovarianceFunction().getLengthScaleRef().isApprox(
        source_gp->getSexpAtCovarianceFunction().getLengthScaleRef(), 0.0));
    EXPECT_DOUBLE_EQ(gp->getLikGaussian().getSigma2(), 0.025);
    EXPECT_DOUBLE_EQ(gp->getSigma2(), 0.1);
}

TEST(GprdCliTest, SeedArchivePreservesChartAndHeatComponents)
{
    for (const bool charted: {false, true}) {
        SCOPED_TRACE(::testing::Message() << "charted=" << charted);
        atmd::AtomicDimer source, destination;
        configureSeedKernelDimer(source);
        configureSeedKernelDimer(destination);
        auto* source_gp = source.getGPRModel();
        auto& covariance = source_gp->getSexpAtCovarianceFunction();
        covariance.getAtomisticLengthScaleRef() << 0.2, 0.4, 0.8;
        source_gp->restoreOutputTransform(-3.0, 2.0, true);
        ASSERT_EQ(source_gp->setLikelihoodNoiseVariance(0.004),
                  gpr::GaussianProcessRegression::
                      LikelihoodNoiseVarianceUpdate::Updated);
        gpr::Coord reference(4, 6);
        reference << 0.0, 0.1, 0.0, 1.1, 0.0, 0.0, 0.0, 0.1, 0.0, 1.2, 0.1, 0.0,
            0.0, 0.1, 0.0, 1.3, 0.0, 0.1, 0.0, 0.1, 0.0, 1.4, 0.1, 0.1;
        if (charted) {
            auto internals =
                std::make_shared<gpr::geometry::InternalCoordinateSet>(
                    2, std::vector<char>{},
                    std::vector<gpr::geometry::PrimitiveInternal>{
                        gpr::geometry::PrimitiveInternal::bond(0, 1)});
            auto chart =
                std::make_shared<gpr::geometry::InternalCoordinateChart>(
                    internals, reference.row(1).transpose());
            source_gp->setInternalCoordinateChart(chart, 0.37);
        }
        covariance.setGeodesicHeatReferencePath(reference, 0.7);
        source_gp->setGeodesicHeatPrior(covariance.geodesicHeatKernel());
        covariance.getAtomisticLengthScaleRef() *= 1.5;
        const auto expected =
            covariance.assembledOperator()->jointEnergyGradientCovariance(
                reference);
        std::ostringstream contents;
        gpr::io::writeSeedKernel(contents, *source_gp, source.atoms_config);
        SeedKernelFile file(contents.str());
        ASSERT_TRUE(
            applySeedKernel(file.directory.c_str(), destination, true, true));
        const auto& restored =
            destination.getGPRModel()->getSexpAtCovarianceFunction();
        EXPECT_EQ(restored.usesManifoldChart(), charted);
        ASSERT_TRUE(restored.usesGeodesicHeatKernel());
        EXPECT_TRUE(restored.getAtomisticLengthScaleRef().isApprox(
            covariance.getAtomisticLengthScaleRef(), 0.0));
        EXPECT_TRUE(restored.getLengthScaleRef().isApprox(
            covariance.getLengthScaleRef(), 0.0));
        EXPECT_TRUE(restored.assembledOperator()
                        ->jointEnergyGradientCovariance(reference)
                        .isApprox(expected, 1e-12));

        gpr::Observation training;
        training.R = reference;
        training.E.resize(reference.rows(), 1);
        training.G.resize(reference.rows(), reference.cols());
        for (Eigen::Index row = 0; row < reference.rows(); ++row) {
            const Eigen::Vector3d bond =
                reference.row(row).segment<3>(3).transpose() -
                reference.row(row).head<3>().transpose();
            const double stretch = bond.norm() - 1.2;
            training.E(row, 0) = -3.0 + 0.05 * stretch * stretch;
            const Eigen::Vector3d gradient = 0.1 * stretch * bond.normalized();
            training.G.row(row).head<3>() = -gradient.transpose();
            training.G.row(row).tail<3>() = gradient.transpose();
        }
        auto* destination_gp = destination.getGPRModel();
        source_gp->updateModelWithFullData(training);
        destination_gp->updateModelWithFullData(training);
        gpr::Observation source_query, destination_query;
        source_query.R = 0.5 * (reference.row(1) + reference.row(2));
        destination_query.R = source_query.R;
        source_gp->calculatePotentialDispatched(source_query);
        destination_gp->calculatePotentialDispatched(destination_query);
        EXPECT_TRUE(destination_query.E.isApprox(source_query.E, 1e-12));
        EXPECT_TRUE(destination_query.G.isApprox(source_query.G, 1e-12));
        source_gp->calculateVarianceDispatched(source_query);
        destination_gp->calculateVarianceDispatched(destination_query);
        EXPECT_TRUE(destination_query.E.isApprox(source_query.E, 1e-12));
        EXPECT_TRUE(destination_query.G.isApprox(source_query.G, 1e-12));
        Eigen::VectorXd source_action, destination_action;
        const Eigen::VectorXd direction = Eigen::VectorXd::Unit(6, 4);
        ASSERT_TRUE(source_gp->calculateMeanHessianVectorDispatched(
            source_query.R, direction, source_action));
        ASSERT_TRUE(destination_gp->calculateMeanHessianVectorDispatched(
            destination_query.R, direction, destination_action));
        EXPECT_TRUE(destination_action.isApprox(source_action, 1e-11));
    }
}

TEST(GprdCliTest, InvalidComposedSeedLeavesTheDestinationIntact)
{
    atmd::AtomicDimer source;
    configureSeedKernelDimer(source);
    auto* source_gp = source.getGPRModel();
    gpr::Coord reference(2, 6);
    reference << 0.0, 0.1, 0.0, 1.1, 0.0, 0.0, 0.0, 0.1, 0.0, 1.2, 0.1, 0.0;
    source_gp->getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(
        reference, 0.7);
    source_gp->restoreOutputTransform(-3.0, 2.0, true);
    std::ostringstream contents;
    gpr::io::writeSeedKernel(contents, *source_gp, source.atoms_config);
    for (const std::string record: {"components", "heat", "identity"}) {
        SCOPED_TRACE(record);
        std::string truncated = contents.str();
        const auto begin = truncated.find(record + " ");
        ASSERT_NE(begin, std::string::npos);
        truncated.erase(begin, truncated.find('\n', begin) - begin + 1);
        SeedKernelFile file(truncated);
        atmd::AtomicDimer destination;
        configureSeedKernelDimer(destination);
        ASSERT_FALSE(
            applySeedKernel(file.directory.c_str(), destination, false, true));
        const auto* gp = destination.getGPRModel();
        EXPECT_DOUBLE_EQ(gp->outputMean(), 0.0);
        EXPECT_DOUBLE_EQ(gp->outputScale(), 1.0);
        EXPECT_DOUBLE_EQ(gp->getSigma2(), 0.1);
        EXPECT_FALSE(
            gp->getSexpAtCovarianceFunction().usesGeodesicHeatKernel());
        EXPECT_FALSE(gp->getSexpAtCovarianceFunction().usesManifoldChart());
        EXPECT_DOUBLE_EQ(gp->getSexpAtCovarianceFunction().getMagnSigma2(),
                         2.0);
    }
}

TEST(GprdCliTest, ArchiveNoiseHandoffPreservesThePhysicalPosterior)
{
    atmd::AtomicDimer source, destination;
    configureSeedKernelDimer(source);
    configureSeedKernelDimer(destination);
    auto* source_gp = source.getGPRModel();
    auto* destination_gp = destination.getGPRModel();
    source_gp->restoreOutputTransform(-3.0, 2.0, true);
    ASSERT_EQ(
        source_gp->setLikelihoodNoiseVariance(0.004),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);
    source_gp->getSexpAtCovarianceFunction().setMagnSigma2(5.0);
    std::ostringstream contents;
    gpr::io::writeSeedKernel(contents, *source_gp, source.atoms_config);
    SeedKernelFile file(contents.str());
    std::string directory = file.directory.string();
    std::array<char*, 7> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--gp-seed-archive"),
        directory.data(),
        const_cast<char*>("--gp-seed-noise"),
        const_cast<char*>("archive"),
    };
    const auto cli = parseCli(argv.size(), argv.data());
    ASSERT_TRUE(applySeedKernel(cli.gp_seed_archive.c_str(), destination, true,
                                cli.gp_seed_noise == "archive"));
    EXPECT_DOUBLE_EQ(destination_gp->getLikGaussian().getSigma2(), 0.001);
    EXPECT_DOUBLE_EQ(destination_gp->getSigma2(), 0.004);
    EXPECT_DOUBLE_EQ(destination_gp->outputScale(), 2.0);

    gpr::Observation training;
    training.R.resize(2, 6);
    training.R << 0.0, 0.2, 0.1, 1.1, -0.1, 0.2, 0.1, 0.1, -0.1, 1.2, 0.2, 0.1;
    training.E.resize(1, 2);
    training.E << -3.2, -2.8;
    training.G.resize(2, 6);
    training.G << 0.2, -0.1, 0.3, -0.3, 0.1, -0.2, 0.1, 0.2, -0.1, -0.2, -0.1,
        0.3;
    source_gp->updateModelWithFullData(training);
    destination_gp->updateModelWithFullData(training);
    gpr::Observation expected, actual;
    expected.R = 0.5 * (training.R.topRows(1) + training.R.bottomRows(1));
    actual.R = expected.R;
    source_gp->calculatePotentialDispatched(expected);
    destination_gp->calculatePotentialDispatched(actual);
    EXPECT_TRUE(actual.E.isApprox(expected.E, 1e-12));
    EXPECT_TRUE(actual.G.isApprox(expected.G, 1e-12));
    source_gp->calculateVarianceDispatched(expected);
    destination_gp->calculateVarianceDispatched(actual);
    EXPECT_TRUE(actual.E.isApprox(expected.E, 1e-12));
    EXPECT_TRUE(actual.G.isApprox(expected.G, 1e-12));
}

TEST(GprdCliTest, InitializedDimerPreservesTheSeedBoundaryCondition)
{
    for (const bool nonperiodic: {false, true}) {
        SCOPED_TRACE(nonperiodic);
        atmd::AtomicDimer source, destination;
        configureSeedKernelDimer(source);
        gpr::InputParameters parameters;
        parameters.dimer_sep.value = 0.01;
        parameters.T_anglerot_init.value = 0.0873;
        parameters.T_anglerot_gp.value = 0.01;
        parameters.gp_nonperiodic.value = nonperiodic;
        parameters.magnSigma2.value = 2.0;
        parameters.constSigma2.value = 0.3;
        parameters.sigma2.value = 0.1;
        parameters.gp_sigma2.value = 0.1;
        const std::array<double, 9> box = {30, 0, 0, 0, 30, 0, 0, 0, 30};
        std::copy(box.begin(), box.end(), parameters.cell_dimensions.value);
        for (std::size_t i = 0; i < box.size(); ++i)
            source.atoms_config.cell[i] = nonperiodic ? 0.0 : box[i];
        auto* source_gp = source.getGPRModel();
        source_gp->initialize(parameters, source.atoms_config);
        source_gp->restoreOutputTransform(-3.0, 2.0, true);
        source_gp->getSexpAtCovarianceFunction().getLengthScaleRef() << 0.2,
            0.4, 0.8;
        std::ostringstream contents;
        gpr::io::writeSeedKernel(contents, *source_gp, source.atoms_config);
        SeedKernelFile file(contents.str());

        auto incoming = source.atoms_config;
        std::copy(box.begin(), box.end(), incoming.cell);
        gpr::Observation observations, midpoint;
        midpoint.R = incoming.atoms_mov.positions;
        gpr::Coord orientation = gpr::Coord::Zero(1, midpoint.R.cols());
        orientation(0, 0) = 1.0;
        destination.initialize(parameters, observations, midpoint, orientation,
                               incoming);
        for (std::size_t i = 0; i < box.size(); ++i) {
            EXPECT_DOUBLE_EQ(destination.atoms_config.cell[i],
                             source.atoms_config.cell[i]);
            EXPECT_DOUBLE_EQ(parameters.cell_dimensions.value[i], box[i]);
        }
        ASSERT_TRUE(
            applySeedKernel(file.directory.c_str(), destination, true, true));
        EXPECT_DOUBLE_EQ(destination.getGPRModel()->outputMean(), -3.0);
        EXPECT_DOUBLE_EQ(destination.getGPRModel()->outputScale(), 2.0);
        EXPECT_TRUE(destination.getGPRModel()
                        ->getSexpAtCovarianceFunction()
                        .getLengthScaleRef()
                        .isApprox(source_gp->getSexpAtCovarianceFunction()
                                      .getLengthScaleRef(),
                                  0.0));
    }
}

TEST(GprdCliTest, ArchiveNoiseRequiresAnArchiveArgument)
{
    std::array<char*, 5> argv = {
        const_cast<char*>("gprd"),    const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"), const_cast<char*>("--gp-seed-noise"),
        const_cast<char*>("archive"),
    };
    EXPECT_THROW(parseCli(argv.size(), argv.data()), std::invalid_argument);
}

TEST(GprdCliTest, ArchiveNoiseRequiresAValidRecordedVariance)
{
    for (const std::string replacement: {"", "sigma2 0\n"}) {
        atmd::AtomicDimer source, destination;
        configureSeedKernelDimer(source);
        configureSeedKernelDimer(destination);
        source.getGPRModel()->restoreOutputTransform(-3.0, 2.0, true);
        std::ostringstream contents;
        gpr::io::writeSeedKernel(contents, *source.getGPRModel(),
                                 source.atoms_config);
        std::string seed = contents.str();
        const auto begin = seed.find("sigma2 ");
        ASSERT_NE(begin, std::string::npos);
        seed.replace(begin, seed.find('\n', begin) - begin + 1, replacement);
        SeedKernelFile file(seed);
        ASSERT_FALSE(
            applySeedKernel(file.directory.c_str(), destination, true, true));
        const auto* gp = destination.getGPRModel();
        EXPECT_DOUBLE_EQ(gp->outputMean(), 0.0);
        EXPECT_DOUBLE_EQ(gp->outputScale(), 1.0);
        EXPECT_DOUBLE_EQ(gp->getSigma2(), 0.1);
        EXPECT_DOUBLE_EQ(gp->getLikGaussian().getSigma2(), 0.1);
        EXPECT_DOUBLE_EQ(gp->getSexpAtCovarianceFunction().getMagnSigma2(),
                         2.0);
    }
}

TEST(GprdCliTest, SeedKernelChecksElementPairAndFrozenEnvironmentIdentity)
{
    for (int mutation = 0; mutation < 4; ++mutation) {
        atmd::AtomicDimer source, destination;
        configureSeedKernelDimer(source);
        configureSeedKernelDimer(destination);
        source.getGPRModel()->getSexpAtCovarianceFunction().setMagnSigma2(5.0);
        std::ostringstream contents;
        gpr::io::writeSeedKernel(contents, *source.getGPRModel(),
                                 source.atoms_config);
        SeedKernelFile file(contents.str());
        auto& atoms = destination.atoms_config;
        if (mutation == 0) atoms.atomicNrs(0, 0) = 7;
        if (mutation == 1) std::swap(atoms.type(0, 0), atoms.type(0, 1));
        if (mutation == 2) {
            std::swap(atoms.pairtype(0, 1), atoms.pairtype(0, 2));
            std::swap(atoms.pairtype(1, 0), atoms.pairtype(2, 0));
        }
        if (mutation == 3) atoms.atoms_froz_active.positions(0, 0) += 0.1;
        applySeedKernel(file.directory.c_str(), destination, true);
        const auto* gp = destination.getGPRModel();
        EXPECT_DOUBLE_EQ(gp->getSexpAtCovarianceFunction().getMagnSigma2(),
                         2.0);
        EXPECT_DOUBLE_EQ(gp->outputScale(), 1.0);
    }
}

TEST(GprdCliTest,
     ExplicitCurvatureModeOverridesConfigurationBeforeInitialization)
{
    SeedKernelFile file("");
    std::string geometry = (file.directory / "pos.con").string();
    std::string config = (file.directory / "params").string();
    std::ofstream(geometry)
        << "Curvature configuration\n0\n30 30 30\n90 90 90\n0 0\n0 0 0\n"
           "2\n1 2\n12.011 1.008\nC\nCoordinates of Component 1\n"
           "0 0 0 0 0\nH\nCoordinates of Component 2\n"
           "1.3 0 0 0 1\n-1.5 0 0 0 2\n";

    for (const std::string configured: {"exact", "finite_difference"}) {
        SCOPED_TRACE(configured);
#ifdef USE_CAPNP
        ASSERT_NO_THROW(writeUnifiedDimerConfig(config, &configured));
#else
        std::ofstream(config) << "curvature_mode = " << configured << "\n";
#endif
        std::string explicit_mode =
            configured == "exact" ? "finite_difference" : "exact";
        std::array<char*, 7> argv = {
            const_cast<char*>("gprd"),
            const_cast<char*>("--pos"),
            geometry.data(),
            const_cast<char*>("--config"),
            config.data(),
            const_cast<char*>("--curvature-mode"),
            explicit_mode.data(),
        };
        for (const bool override_mode: {false, true}) {
            SCOPED_TRACE(override_mode);
            const auto cli =
                parseCli(override_mode ? argv.size() : 5, argv.data());
            gpr::InputParameters parameters;
            gpr::applyCanonicalReadconDimerDefaults(parameters, {});
            parameters.curvature_mode.value = explicit_mode;
            atmd::AtomicDimer dimer;
            setUpProblemFromCon(cli.pos_file.c_str(), cli.config_file.c_str(),
                                nullptr, dimer, parameters, nullptr, nullptr,
                                nullptr, nullptr, false, false,
                                nullableCStr(cli.curvature_mode));
            EXPECT_EQ(parameters.curvature_mode.value,
                      override_mode ? explicit_mode : configured);
        }

        argv[6] = const_cast<char*>("unknown-curvature");
        const auto invalid_cli = parseCli(argv.size(), argv.data());
        gpr::InputParameters parameters;
        gpr::applyCanonicalReadconDimerDefaults(parameters, {});
        atmd::AtomicDimer dimer;
        EXPECT_THROW(
            setUpProblemFromCon(
                invalid_cli.pos_file.c_str(), invalid_cli.config_file.c_str(),
                nullptr, dimer, parameters, nullptr, nullptr, nullptr, nullptr,
                false, false, nullableCStr(invalid_cli.curvature_mode)),
            std::invalid_argument);
    }
}

TEST(GprdCliTest, ExplicitReportingLevelOverridesConfiguration)
{
    SeedKernelFile file("");
    std::string geometry = (file.directory / "pos.con").string();
    std::string config = (file.directory / "params").string();
    std::ofstream(geometry)
        << "Reporting configuration\n0\n30 30 30\n90 90 90\n0 0\n0 0 0\n"
           "2\n1 2\n12.011 1.008\nC\nCoordinates of Component 1\n"
           "0 0 0 0 0\nH\nCoordinates of Component 2\n"
           "1.3 0 0 0 1\n-1.5 0 0 0 2\n";
#ifdef USE_CAPNP
    ASSERT_NO_THROW(writeUnifiedDimerConfig(config, nullptr, 2));
#else
    std::ofstream(config) << "report_level = 2\n";
#endif
    for (int requested: {-1, 0, 3}) {
        SCOPED_TRACE(requested);
        std::string level = std::to_string(requested);
        std::array<char*, 7> argv = {
            const_cast<char*>("gprd"),
            const_cast<char*>("--pos"),
            geometry.data(),
            const_cast<char*>("--config"),
            config.data(),
            const_cast<char*>("--report-level"),
            level.data(),
        };
        const auto cli = parseCli(requested < 0 ? 5 : argv.size(), argv.data());
        ASSERT_EQ(cli.report_level_provided, requested >= 0);
        gpr::InputParameters parameters;
        gpr::applyCanonicalReadconDimerDefaults(parameters, {});
        atmd::AtomicDimer dimer;
        setUpProblemFromCon(cli.pos_file.c_str(), cli.config_file.c_str(),
                            nullptr, dimer, parameters, nullptr, nullptr,
                            nullptr, nullptr, false, false, nullptr,
                            cli.report_level_provided ? cli.report_level : -1);
        EXPECT_EQ(parameters.report_level.value, requested < 0 ? 2 : requested);
    }
}

TEST(GprdCliTest, SeededConSetupRetainsReactiveTypesAndUnusedTypeSlots)
{
    SeedKernelFile file("");
    const auto geometry = (file.directory / "pos.con").string();
    std::ofstream(geometry)
        << "Reactive type handoff\n0\n30 30 30\n90 90 90\n0 0\n0 0 0\n"
           "2\n1 2\n12.011 1.008\nC\nCoordinates of Component 1\n"
           "0 0 0 0 0\nH\nCoordinates of Component 2\n"
           "1.3 0 0 0 1\n-1.5 0 0 0 2\n";
    gpr::InputParameters parameters;
    gpr::applyCanonicalReadconDimerDefaults(parameters, {});
    parameters.magnSigma2.value = 2.0;
    parameters.gp_sigma2.value = 1e-4;
    parameters.sigma2.value = 1e-4;
    atmd::AtomicDimer source;
    setUpProblemFromCon(geometry.c_str(), nullptr, nullptr, source, parameters);
    auto& atoms = source.atoms_config;
    ASSERT_EQ(atoms.type.size(), 3);
    // Carbon and one hydrogen are reactive; the other hydrogen is a
    // spectator. The unused carbon label is part of the pair-table layout.
    atoms.type << 2, 3, 1;
    const std::unordered_map<std::string, gpr::Index_t> names = {
        {"Z6", 0}, {"Z1", 1}, {"Z6*", 2}, {"Z1*", 3}};
    gpr::io::initializeAtomsConfiguration(atoms.positions, parameters, names,
                                          atoms);
    auto* source_gp = source.getGPRModel();
    source_gp->initialize(parameters, atoms);
    source_gp->getSexpAtCovarianceFunction().getLengthScaleRef() << 0.2, 0.4,
        0.8;
    ASSERT_GT(source_gp->getLikGaussian().getSigma2(), 0.0);
    {
        std::ofstream kernel(file.directory / "kernel.txt");
        gpr::io::writeSeedKernel(kernel, *source_gp, atoms);
    }

    atmd::AtomicDimer destination;
    setUpProblemFromCon(geometry.c_str(), nullptr, nullptr, destination,
                        parameters, nullptr, nullptr, file.directory.c_str());
    ASSERT_TRUE(destination.atoms_config.type.isApprox(atoms.type, 0));
    ASSERT_TRUE(destination.atoms_config.pairtype.isApprox(atoms.pairtype, 0));
    ASSERT_EQ(destination.atoms_config.n_pt, 3u);
    ASSERT_TRUE(
        applySeedKernel(file.directory.c_str(), destination, true, true));
    EXPECT_TRUE(
        destination.getGPRModel()
            ->getSexpAtCovarianceFunction()
            .getLengthScaleRef()
            .isApprox(
                source_gp->getSexpAtCovarianceFunction().getLengthScaleRef(),
                0.0));

    const auto explicit_types = (file.directory / "types.dat").string();
    std::ofstream(explicit_types) << "0 6 0\n1 1 1\n2 1 1\n";
    atmd::AtomicDimer overridden;
    setUpProblemFromCon(geometry.c_str(), nullptr, nullptr, overridden,
                        parameters, nullptr, nullptr, file.directory.c_str(),
                        explicit_types.c_str());
    EXPECT_EQ(overridden.atoms_config.type(0, 1),
              overridden.atoms_config.type(0, 2));
    EXPECT_FALSE(
        applySeedKernel(file.directory.c_str(), overridden, true, true));
}

TEST(GprdCliTest, InvalidSeedTypeRestorationLeavesTheAtomicDescriptorIntact)
{
    for (int mutation = 0; mutation < 7; ++mutation) {
        atmd::AtomicDimer source, destination;
        configureSeedKernelDimer(source);
        configureSeedKernelDimer(destination);
        const auto original =
            gpr::io::seedKernelAtomsIdentity(destination.atoms_config);
        auto& atoms = source.atoms_config;
        if (mutation == 0) atoms.atomicNrs(0, 0) = 7;
        if (mutation == 1) atoms.is_frozen(0, 0) = FROZEN_ATOM;
        if (mutation == 2) atoms.type(0, 0) = atoms.type(0, 1);
        if (mutation == 3) atoms.type(0, 0) = atoms.pairtype.rows();
        if (mutation == 4) atoms.atoms_froz_active.positions(0, 0) += 0.1;
        if (mutation == 5) {
            std::swap(atoms.pairtype(0, 1), atoms.pairtype(0, 2));
            std::swap(atoms.pairtype(1, 0), atoms.pairtype(2, 0));
        }
        std::ostringstream contents;
        gpr::io::writeSeedKernel(contents, *source.getGPRModel(), atoms);
        auto text = contents.str();
        if (mutation == 6) text.erase(text.size() - 5);
        std::istringstream input(text);
        gpr::InputParameters parameters;
        parameters.actdist_fro.value = 5.0;
        EXPECT_FALSE(gpr::io::readSeedKernelAtomTypes(
            input, destination.atoms_config, parameters))
            << mutation;
        EXPECT_EQ(gpr::io::seedKernelAtomsIdentity(destination.atoms_config),
                  original)
            << mutation;
    }
}

TEST(GprdCliTest, IncompatibleSeedKernelDoesNotPartiallyReplaceParameters)
{
    for (const char* invalid:
         {"lengthScale 2 0.2 0.3\n", "lengthScale 1 -0.2\n",
          "lengthScale 1 0.2\nidentity incompatible-mapping\n",
          "lengthScale 1\n"}) {
        atmd::AtomicDimer dimer;
        auto* gp = dimer.getGPRModel();
        auto& covariance = gp->getSexpAtCovarianceFunction();
        covariance.getLengthScaleRef() = gpr::FieldMatrixd::Constant(1, 1, 1.4);
        covariance.setMagnSigma2(2.0);
        gp->getConstantCovarianceFunction().setConstSigma2(0.3);
        dimer.atoms_config.n_pt = 1;
        SeedKernelFile file(std::string("magnSigma2 5\nconstSigma2 0.7\n") +
                            invalid);
        applySeedKernel(file.directory.c_str(), dimer);
        EXPECT_DOUBLE_EQ(covariance.getMagnSigma2(), 2.0) << invalid;
        EXPECT_DOUBLE_EQ(covariance.getLengthScaleRef()(0, 0), 1.4) << invalid;
        EXPECT_DOUBLE_EQ(gp->getConstantCovarianceFunction().getConstSigma2(),
                         0.3)
            << invalid;
    }
}

TEST(GprdCliTest, ClassicProfilesRetainAnExplicitMapOptimizer)
{
    for (const char* profile: {"chemgp", "gprd_zbl"}) {
        atmd::AtomicDimer dimer;
        auto* gp = dimer.getGPRModel();
        ASSERT_NE(gp, nullptr);
        gp->setModelProfile(parseModelProfile(profile));
        CliArgs cli;
        cli.model_profile = profile;
        cli.hyperparameter_mode = "map_lbfgs";
        applyHyperparameterMode(cli, dimer);
        EXPECT_EQ(gp->getModelProfile(), parseModelProfile(profile));
        EXPECT_EQ(gp->getHyperparameterObjectiveMode(),
                  gpr::HyperparameterObjectiveMode::NLML);
        EXPECT_EQ(gp->getHyperparameterOptimizationMode(),
                  gpr::HyperparameterOptimizationMode::MAP_LBFGS);
    }
}

TEST(GprdCliTest, RemovedInTreeTranslationIsAnError)
{
    std::array<char*, 5> accepted = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--dimer-rgmin-translation"),
        const_cast<char*>("true"),
    };
    EXPECT_NO_THROW(parseCli(accepted.size(), accepted.data()));
    std::array<char*, 5> removed = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--dimer-rgmin-translation"),
        const_cast<char*>("false"),
    };
    try {
        parseCli(removed.size(), removed.data());
        FAIL() << "--dimer-rgmin-translation false was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("removed"), std::string::npos)
            << error.what();
    }
}

TEST(GprdCliTest, ClassicProfilesRetainAnExplicitRgminOptimizer)
{
    for (const char* profile: {"chemgp", "gprd_zbl"}) {
        atmd::AtomicDimer dimer;
        auto* gp = dimer.getGPRModel();
        ASSERT_NE(gp, nullptr);
        gp->setModelProfile(parseModelProfile(profile));
        CliArgs cli;
        cli.model_profile = profile;
        cli.hyperparameter_mode = "rgmin:lbfgs";
        applyHyperparameterMode(cli, dimer);
        EXPECT_EQ(gp->getModelProfile(), parseModelProfile(profile));
        EXPECT_EQ(gp->getHyperparameterObjectiveMode(),
                  gpr::HyperparameterObjectiveMode::NLML);
        EXPECT_EQ(gp->getHyperparameterOptimizationMode(),
                  gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    }
}

TEST(GprdCliTest, ParserOwnsStringOptionValues)
{
    std::array<char*, 11> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--config"),
        const_cast<char*>("params.bin"),
        const_cast<char*>("--orient"),
        const_cast<char*>("direction.dat"),
        const_cast<char*>("--hyperparameter-mode"),
        const_cast<char*>("scg"),
        const_cast<char*>("--uncertainty-mode"),
        const_cast<char*>("map"),
    };

    CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_EQ(cli.pos_file, "pos.con");
    EXPECT_EQ(cli.config_file, "params.bin");
    EXPECT_EQ(cli.orient_file, "direction.dat");
    EXPECT_EQ(cli.hyperparameter_mode, "scg");
    EXPECT_EQ(cli.uncertainty_mode, "map");
    EXPECT_STREQ(cli.hyperparameter_mode.c_str(), "scg");
    EXPECT_STREQ(cli.uncertainty_mode.c_str(), "map");
}

TEST(GprdCliTest, SafeDefaultsMatchTheBandDriver)
{
    std::array<char*, 3> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
    };
    const auto cli = parseCli(argv.size(), argv.data());
    EXPECT_EQ(cli.potential, "lj");
    EXPECT_FALSE(cli.potential_set);
    EXPECT_FALSE(cli.gp_ls_seed_chemical_floor);
}

#ifdef USE_CAPNP
TEST(GprdCliTest, TomlOracleTableSelectsThePotentialAndFlagsWin)
{
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("gprd-oracle-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directory(directory);
    const auto config = (directory / "dimer.toml").string();
    std::ofstream(config)
        << "[oracle]\npotential = \"orca\"\n\n[oracle.plugin]\n"
           "plugin_name = \"orca\"\nlibrary_path = \"liborca_engine.so\"\n"
           "params_path = \"orca.params\"\n\n"
           "[oracle.parameters.morse]\nde = 0.7\n";
    std::array<char*, 5> argv = {
        const_cast<char*>("gprd"),         const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),      const_cast<char*>("--config"),
        const_cast<char*>(config.c_str()),
    };
    const auto cli = parseCli(argv.size(), argv.data());
    EXPECT_EQ(cli.potential, "orca");
    EXPECT_TRUE(cli.potential_set);
    EXPECT_EQ(cli.potential_library, "liborca_engine.so");
    EXPECT_EQ(cli.potential_params, "orca.params");
    EXPECT_EQ(cli.plugin_name, "orca");
    EXPECT_FALSE(cli.potential_parameters.empty());

    std::array<char*, 9> flags = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--config"),
        const_cast<char*>(config.c_str()),
        const_cast<char*>("--potential"),
        const_cast<char*>("lj"),
        const_cast<char*>("--potential-params"),
        const_cast<char*>("other.params"),
    };
    const auto overridden = parseCli(flags.size(), flags.data());
    EXPECT_EQ(overridden.potential, "lj");
    EXPECT_EQ(overridden.potential_params, "other.params");
    EXPECT_EQ(overridden.potential_library, "liborca_engine.so");
    std::filesystem::remove_all(directory);
}
#endif

TEST(GprdCliTest, BooleanOptionsShareOneStrictVocabulary)
{
    for (const char* value: {"true", "1", "yes", "on"}) {
        std::array<char*, 5> argv = {
            const_cast<char*>("gprd"),    const_cast<char*>("--pos"),
            const_cast<char*>("pos.con"), const_cast<char*>("--gp-nonperiodic"),
            const_cast<char*>(value),
        };
        EXPECT_TRUE(parseCli(argv.size(), argv.data()).gp_nonperiodic);
    }
    for (const char* value: {"false", "0", "no", "off"}) {
        std::array<char*, 5> argv = {
            const_cast<char*>("gprd"),    const_cast<char*>("--pos"),
            const_cast<char*>("pos.con"), const_cast<char*>("--gp-nonperiodic"),
            const_cast<char*>(value),
        };
        EXPECT_FALSE(parseCli(argv.size(), argv.data()).gp_nonperiodic);
    }
    std::array<char*, 5> invalid = {
        const_cast<char*>("gprd"),    const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"), const_cast<char*>("--gp-nonperiodic"),
        const_cast<char*>("perhaps"),
    };
    EXPECT_THROW(parseCli(invalid.size(), invalid.data()),
                 std::invalid_argument);
}

TEST(GprdCliTest, UnknownGpEnumsNameTheirFlags)
{
    try {
        (void)parseModelProfile("typo");
        FAIL() << "unknown model profile was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("--gp-model-profile"),
                  std::string::npos);
    }
    atmd::AtomicDimer dimer;
    configureSeedKernelDimer(dimer);
    CliArgs cli;
    cli.hyperparameter_mode = "typo";
    try {
        applyHyperparameterMode(cli, dimer);
        FAIL() << "unknown hyperparameter mode was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("--hyperparameter-mode"),
                  std::string::npos);
    }
    cli.hyperparameter_mode.clear();
    cli.uncertainty_mode = "typo";
    try {
        applyGpCliOptions(cli, dimer);
        FAIL() << "unknown uncertainty mode was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("--uncertainty-mode"),
                  std::string::npos);
    }
}

TEST(GprdCliTest, AcceptsIndependentCartesianValidationMeasurements)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(([&] {
                    std::array<char*, 7> argv = {
                        const_cast<char*>("gprd"),
                        const_cast<char*>("--pos"),
                        const_cast<char*>("pos.con"),
                        const_cast<char*>("--oracle-stencil"),
                        const_cast<char*>("measurements.json"),
                        const_cast<char*>("--oracle-stencil-step"),
                        const_cast<char*>("0.0125"),
                    };
                    parseCli(static_cast<int>(argv.size()), argv.data());
                    std::exit(0);
                }()),
                ::testing::ExitedWithCode(0), "");
}

TEST(GprdCliTest, RejectsInvalidCartesianValidationDisplacements)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    for (const char* step: {"0", "-0.01", "nan", "inf"}) {
        SCOPED_TRACE(step);
        EXPECT_EXIT(([&] {
                        std::array<char*, 5> argv = {
                            const_cast<char*>("gprd"),
                            const_cast<char*>("--oracle-stencil"),
                            const_cast<char*>("measurements.json"),
                            const_cast<char*>("--oracle-stencil-step"),
                            const_cast<char*>(step),
                        };
                        try {
                            parseCli(static_cast<int>(argv.size()),
                                     argv.data());
                        } catch (const std::invalid_argument& error) {
                            std::cerr << error.what();
                            std::exit(42);
                        }
                        std::exit(0);
                    }()),
                    ::testing::ExitedWithCode(42), "finite and positive");
    }
}

TEST(GprdCliTest, NumericOptionsRequireACompleteNumber)
{
    auto parsed = [](const char* flag, const char* value) {
        std::array<char*, 5> argv = {
            const_cast<char*>("gprd"),    const_cast<char*>("--pos"),
            const_cast<char*>("pos.con"), const_cast<char*>(flag),
            const_cast<char*>(value),
        };
        return parseCli(static_cast<int>(argv.size()), argv.data());
    };

    EXPECT_DOUBLE_EQ(parsed("--gp-pair-cutoff", "5.0").gp_pair_cutoff, 5.0);
    EXPECT_DOUBLE_EQ(parsed("--gp-pair-cutoff", "0").gp_pair_cutoff, 0.0);
    EXPECT_DOUBLE_EQ(parsed("--converged-force", "0.05").converged_force, 0.05);
    EXPECT_DOUBLE_EQ(parsed("--gp-robust-nu", "0").robust_nu, 0.0);
    EXPECT_DOUBLE_EQ(parsed("--gp-robust-nu", "4").robust_nu, 4.0);
    EXPECT_DOUBLE_EQ(
        parsed("--oracle-stencil-step", "0.0125").oracle_stencil_step, 0.0125);
    EXPECT_DOUBLE_EQ(parsed("--dimer-index-frequency-resolution", "0")
                         .dimer_index_frequency_resolution,
                     0.0);
    EXPECT_DOUBLE_EQ(
        parsed("--mlflow-timeout-seconds", "1e-3").mlflow_timeout_seconds,
        1e-3);
    EXPECT_EQ(parsed("--rff-features", "16").rff_features, 16);
    EXPECT_EQ(parsed("--rff-features", "auto").rff_features, -1);
    try {
        (void)parsed("--rff-features", "-1");
        FAIL() << "a negative feature count was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("non-negative"),
                  std::string::npos);
    }
    try {
        (void)parsed("--dimer-index-frequency-resolution", "-1");
        FAIL() << "a negative wavenumber was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("nonnegative"),
                  std::string::npos);
    }

    const std::pair<const char*, const char*> rejected[] = {
        {"--gp-pair-cutoff", "5.0angstrom"},
        {"--converged-force", "0.05eV/A"},
        {"--oracle-stencil-step", "0.0125A"},
        {"--gp-robust-nu", "4nu"},
        {"--dimer-index-frequency-resolution", "10cm-1"},
        {"--mlflow-timeout-seconds", "30s"},
        {"--rff-features", "16features"},
    };
    for (const auto& [flag, bad]: rejected) {
        SCOPED_TRACE(std::string(flag) + " " + bad);
        try {
            (void)parsed(flag, bad);
            FAIL() << "trailing text was accepted";
        } catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string(error.what()).find(bad), std::string::npos);
        }
    }
}

TEST(GprdCliTest, MaxOuterIterationsRequiresACompletePositiveInteger)
{
    std::array<char*, 5> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--max-outer-iterations"),
        const_cast<char*>("2"),
    };
    EXPECT_EQ(parseCli(argv.size(), argv.data()).max_outer_iterations, 2);
    for (const char* invalid: {"0", "2iterations", "2147483648"}) {
        SCOPED_TRACE(invalid);
        argv.back() = const_cast<char*>(invalid);
        EXPECT_THROW(parseCli(argv.size(), argv.data()), std::invalid_argument);
    }
}

TEST(GprdCliTest, PairCutoffOptionsReachTheDimerAndItsGp)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--gp-pair-cutoff"),
        const_cast<char*>("5.0"),
        const_cast<char*>("--gp-pair-cutoff-width"),
        const_cast<char*>("0.8"),
    };
    auto selected = parseCli(argv.size(), argv.data());
    atmd::AtomicDimer dimer;
    configureSeedKernelDimer(dimer);
    applyGpCliOptions(selected, dimer);
    EXPECT_DOUBLE_EQ(dimer.atoms_config.pair_cutoff, 5.0);
    EXPECT_DOUBLE_EQ(dimer.atoms_config.pair_cutoff_width, 0.8);
    EXPECT_DOUBLE_EQ(dimer.getGPRModel()->getAtomsConfig().pair_cutoff, 5.0);
    EXPECT_DOUBLE_EQ(dimer.getGPRModel()->getAtomsConfig().pair_cutoff_width,
                     0.8);
    selected.gp_pair_cutoff_width = 6.0;
    EXPECT_THROW(applyGpCliOptions(selected, dimer), std::invalid_argument);
    const auto defaults = parseCli(3, argv.data());
    EXPECT_DOUBLE_EQ(defaults.gp_pair_cutoff, 0.0);
    EXPECT_DOUBLE_EQ(defaults.gp_pair_cutoff_width, 0.0);
}

TEST(GprdCliTest, MetricKernelIsSelectable)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--gp-metric-kernel"),
        const_cast<char*>("morse"),
        const_cast<char*>("--gp-metric-kernel-only"),
        const_cast<char*>("true"),
    };
    const auto selected = parseCli(argv.size(), argv.data());
    EXPECT_EQ(selected.gp_metric_kernel, "morse");
    EXPECT_TRUE(selected.gp_metric_kernel_only);
    const auto defaults = parseCli(3, argv.data());
    EXPECT_EQ(defaults.gp_metric_kernel, "off");
    EXPECT_FALSE(defaults.gp_metric_kernel_only);
}

TEST(GprdCliTest, EnvironmentResidualOptionReachesTheGp)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--gp-environment-residuals"),
        const_cast<char*>("true"),
        const_cast<char*>("--gp-environment-residual-descriptor"),
        const_cast<char*>("ace"),
    };
    const auto defaults = parseCli(3, argv.data());
    EXPECT_FALSE(defaults.gp_environment_residuals);
    EXPECT_EQ(defaults.gp_environment_residual_descriptor, "soap");
    const auto selected = parseCli(argv.size(), argv.data());
    EXPECT_TRUE(selected.gp_environment_residuals);
    EXPECT_EQ(selected.gp_environment_residual_descriptor, "ace");
    atmd::AtomicDimer dimer;
    configureSeedKernelDimer(dimer);
    auto soap_selected = selected;
    soap_selected.gp_environment_residual_descriptor = "soap";
#if defined(GPR_USE_FEATOMIC) || defined(GPR_HAS_RGDESC)
    applyGpCliOptions(soap_selected, dimer);
    EXPECT_TRUE(dimer.getGPRModel()->environmentResidualsEnabled());
    EXPECT_TRUE(dimer.getGPRModel()->activePosteriorRefitsEnabled());
    EXPECT_EQ(
        dimer.getGPRModel()->environmentResidualDescriptor(),
        gpr::GaussianProcessRegression::EnvironmentResidualDescriptor::Soap);
#else
    EXPECT_THROW(applyGpCliOptions(soap_selected, dimer),
                 std::invalid_argument);
#endif
#if defined(GPR_HAS_RGDESC)
    applyGpCliOptions(selected, dimer);
    EXPECT_TRUE(dimer.getGPRModel()->environmentResidualsEnabled());
    EXPECT_TRUE(dimer.getGPRModel()->activePosteriorRefitsEnabled());
    EXPECT_EQ(
        dimer.getGPRModel()->environmentResidualDescriptor(),
        gpr::GaussianProcessRegression::EnvironmentResidualDescriptor::Ace);
#else
    EXPECT_THROW(applyGpCliOptions(selected, dimer), std::invalid_argument);
#endif
    auto invalid = selected;
    invalid.gp_environment_residual_descriptor = "unknown";
    EXPECT_THROW(applyGpCliOptions(invalid, dimer), std::invalid_argument);
}

TEST(GprdCliTest, AtomicEnvironmentOptionReachesTheGp)
{
    std::array<char*, 5> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--gp-atomic-environments"),
        const_cast<char*>("true"),
    };
    EXPECT_FALSE(parseCli(3, argv.data()).gp_atomic_environments);
    const auto selected = parseCli(argv.size(), argv.data());
    EXPECT_TRUE(selected.gp_atomic_environments);
    atmd::AtomicDimer dimer;
    configureSeedKernelDimer(dimer);
#if defined(GPR_USE_FEATOMIC) || defined(GPR_HAS_RGDESC)
    applyGpCliOptions(selected, dimer);
    EXPECT_TRUE(dimer.getGPRModel()->atomicEnvironmentModelEnabled());
#else
    EXPECT_THROW(applyGpCliOptions(selected, dimer), std::invalid_argument);
#endif
    argv.back() = const_cast<char*>("false");
    EXPECT_FALSE(parseCli(argv.size(), argv.data()).gp_atomic_environments);
}

TEST(GprdCliTest, NwchemCliOptionsAreParsed)
{
    std::array<char*, 17> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--potential"),
        const_cast<char*>("nwchem"),
        const_cast<char*>("--nwchem-basis"),
        const_cast<char*>("sto-3g"),
        const_cast<char*>("--nwchem-theory"),
        const_cast<char*>("dft"),
        const_cast<char*>("--nwchem-dft-xc"),
        const_cast<char*>("b3lyp"),
        const_cast<char*>("--nwchem-charge"),
        const_cast<char*>("0"),
        const_cast<char*>("--nwchem-multiplicity"),
        const_cast<char*>("2"),
        const_cast<char*>("--gp-hssvd-dual-lapack-rrr"),
        const_cast<char*>("true"),
    };

    CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_TRUE(cli.potential_set);
    EXPECT_EQ(cli.potential, "nwchem");
    EXPECT_EQ(cli.nwchem_basis, "sto-3g");
    EXPECT_EQ(cli.nwchem_theory, "dft");
    EXPECT_EQ(cli.nwchem_dft_xc, "b3lyp");
    EXPECT_EQ(cli.nwchem_charge, 0);
    EXPECT_EQ(cli.nwchem_multiplicity, 2);
    EXPECT_TRUE(cli.hssvd_dual_lapack_rrr);

    applyNwchemSafeGpDefaults(cli);
    EXPECT_FALSE(cli.hssvd_dual_lapack_rrr);
}

TEST(GprdCliTest, NwchemDftRecipePromotesXcIntoScfTypeAndEmitsInputBlock)
{
    CliArgs cli;
    cli.nwchem_theory = "dft";
    cli.nwchem_scf_type = "uhf";  // wrong for DFT XC; XC must win
    cli.nwchem_dft_xc = "b3lyp";
    cli.nwchem_multiplicity = 2;
    cli.nwchem_dft_energy_convergence = 1e-6;

    const NwchemNormalizedRecipe recipe = normalizeNwchemRecipe(cli);

    EXPECT_EQ(recipe.theory, "dft");
    EXPECT_EQ(recipe.scf_type, "b3lyp");
    EXPECT_EQ(recipe.xc, "b3lyp");
    ASSERT_FALSE(recipe.dft_input_block.empty());
    EXPECT_NE(recipe.dft_input_block.find("xc b3lyp"), std::string::npos);
    EXPECT_NE(recipe.dft_input_block.find("iterations 200"), std::string::npos);
    EXPECT_NE(recipe.dft_input_block.find("odft"), std::string::npos);
    EXPECT_NE(recipe.dft_input_block.find("convergence energy"),
              std::string::npos);
}

TEST(GprdCliTest, NwchemScfTheoryWithXcPromotesToDft)
{
    CliArgs cli;
    cli.nwchem_theory = "scf";
    cli.nwchem_scf_type = "rhf";
    cli.nwchem_dft_xc = "blyp";
    cli.nwchem_multiplicity = 1;

    const NwchemNormalizedRecipe recipe = normalizeNwchemRecipe(cli);

    EXPECT_EQ(recipe.theory, "dft");
    EXPECT_EQ(recipe.scf_type, "blyp");
    EXPECT_EQ(recipe.xc, "blyp");
    EXPECT_EQ(recipe.dft_input_block.find("odft"), std::string::npos);
}

TEST(GprdCliTest, PotentialWithoutPosReturnsError)
{
    // argv[argc] must be a null pointer: MPI_Init walks the vector on MPI
    // builds and a missing terminator reads past the array.
    std::array<char*, 4> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--potential"),
        const_cast<char*>("lj"),
        nullptr,
    };

    EXPECT_EQ(
        gprd_main_for_test(static_cast<int>(argv.size()) - 1, argv.data()), 1);
}

TEST(GprdCliTest, GpDimerTraceDefaultsOffAndParsesAutoAndDir)
{
    std::array<char*, 3> argv_default = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
    };
    CliArgs defaults =
        parseCli(static_cast<int>(argv_default.size()), argv_default.data());
    EXPECT_EQ(defaults.gp_dimer_trace, "off");
    EXPECT_EQ(defaults.gp_observation_archive, "auto");

    std::array<char*, 5> argv_auto = {
        const_cast<char*>("gprd"),        const_cast<char*>("--pos"),
        const_cast<char*>("run/pos.con"), const_cast<char*>("--gp-dimer-trace"),
        const_cast<char*>("auto"),
    };
    CliArgs auto_cli =
        parseCli(static_cast<int>(argv_auto.size()), argv_auto.data());
    EXPECT_EQ(auto_cli.gp_dimer_trace, "auto");

    std::array<char*, 5> argv_dir = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--gp-dimer-trace"),
        const_cast<char*>("/tmp/dimer-trace-dir"),
    };
    CliArgs dir_cli =
        parseCli(static_cast<int>(argv_dir.size()), argv_dir.data());
    EXPECT_EQ(dir_cli.gp_dimer_trace, "/tmp/dimer-trace-dir");
}

TEST(GprdCliTest, NwchemClosedShellHfHasNoDftBlock)
{
    CliArgs cli;
    cli.nwchem_theory = "scf";
    cli.nwchem_scf_type = "rhf";
    cli.nwchem_multiplicity = 1;

    const NwchemNormalizedRecipe recipe = normalizeNwchemRecipe(cli);

    EXPECT_EQ(recipe.theory, "scf");
    EXPECT_EQ(recipe.scf_type, "rhf");
    EXPECT_TRUE(recipe.dft_input_block.empty());
}

TEST(GprdCliTest, MolecularBoundaryIsSelectableIndependentlyOfTheInputCell)
{
    std::array<char*, 5> argv = {
        const_cast<char*>("gprd"),    const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"), const_cast<char*>("--gp-nonperiodic"),
        const_cast<char*>("true"),
    };
    EXPECT_TRUE(parseCli(argv.size(), argv.data()).gp_nonperiodic);
    EXPECT_FALSE(parseCli(3, argv.data()).gp_nonperiodic);
}

TEST(GprdCliTest, AutoConvergenceForceNormKeepsTheSearchNorm)
{
    Eigen::RowVectorXd positions;
    Eigen::RowVectorXd gradient(6);
    gradient << 3.0, 4.0, 0.0, 1.0, 0.0, 0.0;
    const auto measured = [&](const atmd::AtomicDimer& dimer) {
        return dimer.convergenceForceNorm(positions, gradient);
    };
    const double linf =
        gpr::forceNorm(gradient, ConvergenceNormType::LINF_NORM);
    const double per_atom =
        gpr::forceNorm(gradient, ConvergenceNormType::MAX_FORCE_ON_ATOM);
    const double l2 = gpr::forceNorm(gradient, ConvergenceNormType::L2_NORM);

    std::array<char*, 5> named = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--convergence-force-norm"),
        const_cast<char*>("auto"),
    };
    const auto cli = parseCli(static_cast<int>(named.size()), named.data());
    EXPECT_EQ(cli.convergence_force_norm, "auto");
    atmd::AtomicDimer dimer;
    dimer.setConvergenceForceNorm(
        static_cast<int>(ConvergenceNormType::LINF_NORM));
    applyDimerCliOptions(cli, dimer);
    EXPECT_DOUBLE_EQ(measured(dimer), linf);

    std::array<char*, 3> omitted = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
    };
    const auto defaults =
        parseCli(static_cast<int>(omitted.size()), omitted.data());
    EXPECT_EQ(defaults.convergence_force_norm, "auto");
    dimer.setConvergenceForceNorm(
        static_cast<int>(ConvergenceNormType::MAX_FORCE_ON_ATOM));
    applyDimerCliOptions(defaults, dimer);
    EXPECT_DOUBLE_EQ(measured(dimer), per_atom);

    named[4] = const_cast<char*>("l2");
    applyDimerCliOptions(parseCli(static_cast<int>(named.size()), named.data()),
                         dimer);
    EXPECT_DOUBLE_EQ(measured(dimer), l2);
    named[4] = const_cast<char*>("linf");
    applyDimerCliOptions(parseCli(static_cast<int>(named.size()), named.data()),
                         dimer);
    EXPECT_DOUBLE_EQ(measured(dimer), linf);
    named[4] = const_cast<char*>("max_force_on_atom");
    applyDimerCliOptions(parseCli(static_cast<int>(named.size()), named.data()),
                         dimer);
    EXPECT_DOUBLE_EQ(measured(dimer), per_atom);

    named[4] = const_cast<char*>("not-a-norm");
    const auto bad = parseCli(static_cast<int>(named.size()), named.data());
    EXPECT_EXIT(applyDimerCliOptions(bad, dimer), ::testing::ExitedWithCode(2),
                "unknown convergence force norm");
}

TEST(GprdCliTest, KappaDimerSwitchingLengthIsSelectable)
{
    std::array<char*, 5> argv = {
        const_cast<char*>("gprd"),    const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"), const_cast<char*>("--dimer-kappa-beta"),
        const_cast<char*>("5.0"),
    };
    EXPECT_DOUBLE_EQ(parseCli(argv.size(), argv.data()).dimer_kappa_beta, 5.0);
    EXPECT_DOUBLE_EQ(parseCli(3, argv.data()).dimer_kappa_beta, 0.0);
}

#ifdef GPR_LINALG_SCALAPACK
TEST(GprdCliTest, NativeEntryPreservesBorrowedMpi)
{
    gpr::linalg::DistributedState::instance().initialize();
    std::array<char*, 4> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--potential"),
        const_cast<char*>("lj"),
        nullptr,
    };
    ASSERT_EQ(gprd_main_for_test(argv.size() - 1, argv.data()), 1);
    int finalized = 0;
    ASSERT_EQ(MPI_Finalized(&finalized), MPI_SUCCESS);
    ASSERT_EQ(finalized, 0);
    int size = 0;
    ASSERT_EQ(MPI_Comm_size(MPI_COMM_WORLD, &size), MPI_SUCCESS);
    EXPECT_GE(size, 1);
}
#endif

TEST(GprdCliTest, ExplicitCholeskyAvoidsTheFullKernelEigensolve)
{
    for (const char* profile: {"extended", "gprd_zbl"}) {
        SCOPED_TRACE(profile);
        atmd::AtomicDimer dimer;
        configureSeedKernelDimer(dimer);
        std::array<const char*, 9> arguments = {
            "gprd",    "--pos",
            "pos.con", "--gp-hssvd",
            "false",   "--gp-model-profile",
            profile,   "--hyperparameter-mode",
            "scg"};
        std::vector<char*> argv;
        for (const char* argument: arguments)
            argv.push_back(const_cast<char*>(argument));
        const auto cli = parseCli(argv.size(), argv.data());
        applyGpCliOptions(cli, dimer);
        auto* gp = dimer.getGPRModel();
        EXPECT_FALSE(gp->getHssvdBackend());
        gpr::Observation training;
        training.R = dimer.atoms_config.atoms_mov.positions;
        training.E = gpr::FieldMatrixd::Constant(1, 1, -1.0);
        training.G = gpr::FieldMatrixd::Zero(1, training.R.cols());
        gp->resetHssvdFactorizationCountersForTesting();
        gp->updateModelWithFullData(training);
        EXPECT_EQ(gp->hssvdFullFactorizationsForTesting(), 0u);
        EXPECT_FALSE(gp->hasReusableHssvdPosterior());
    }
}

TEST(GprdCliTest, FactorizationAndRotationCannotDisableMeasuredIndexRecovery)
{
    for (const bool spectral: {false, true}) {
        for (const int analytic_rotation: {-1, 0, 1}) {
            SCOPED_TRACE(::testing::Message()
                         << "spectral=" << spectral
                         << " analytic_rotation=" << analytic_rotation);
            atmd::AtomicDimer dimer;
            configureSeedKernelDimer(dimer);
            CliArgs cli;
            cli.use_hssvd = spectral;
            cli.dimer_hssvd_analytic_curvature = analytic_rotation;
            applyGpCliOptions(cli, dimer);
            applyDimerCliOptions(cli, dimer);
            EXPECT_TRUE(dimer.measuredIndexRecoveryEnabled());
            EXPECT_EQ(dimer.getGPRModel()->getHssvdBackend(), spectral);
        }
    }
}

TEST(GprdCliTest, CompleteStencilOwnsTerminalIndexRecovery)
{
    atmd::AtomicDimer dimer;
    configureSeedKernelDimer(dimer);
    CliArgs cli;
    const auto stencil =
        std::filesystem::temp_directory_path() / "gprd-oracle-stencil.json";
    std::filesystem::remove(stencil);
    cli.oracle_stencil_output = stencil.string();
    applyDimerCliOptions(cli, dimer);
    EXPECT_TRUE(cli.dimer_index_recovery);
    EXPECT_FALSE(dimer.measuredIndexRecoveryEnabled());

    cli.oracle_stencil_output.clear();
    applyDimerCliOptions(cli, dimer);
    EXPECT_TRUE(dimer.measuredIndexRecoveryEnabled());

    cli.dimer_index_recovery = false;
    applyDimerCliOptions(cli, dimer);
    EXPECT_FALSE(dimer.measuredIndexRecoveryEnabled());
}

TEST(GprdCliTest, BoundsTheDimerTrainingSetByDefault)
{
    atmd::AtomicDimer dimer;
    // A library or embedded dimer is unbounded; gprd bounds its own.
    EXPECT_EQ(dimer.maxObservations(), 0);
    CliArgs cli;
    applyDimerCliOptions(cli, dimer);
    EXPECT_EQ(dimer.maxObservations(), 128);

    std::array<char*, 5> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--gp-max-observations"),
        const_cast<char*>("0"),
    };
    const CliArgs unbounded =
        parseCli(static_cast<int>(argv.size()), argv.data());
    applyDimerCliOptions(unbounded, dimer);
    EXPECT_EQ(dimer.maxObservations(), 0);
}

TEST(GprdCliTest, ExplicitlyDisablesOptionalIndexMeasurements)
{
    std::array<char*, 5> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--dimer-index-recovery"),
        const_cast<char*>("false"),
    };
    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());
    atmd::AtomicDimer dimer;
    configureSeedKernelDimer(dimer);
    applyDimerCliOptions(cli, dimer);
    EXPECT_FALSE(dimer.measuredIndexRecoveryEnabled());
    EXPECT_TRUE(cli.oracle_stencil_output.empty());
}

TEST(GprdCliTest, DefaultCholeskyConditionsCloseAtomTrainingRows)
{
    atmd::AtomicDimer dimer;
    configureSeedKernelDimer(dimer);
    CliArgs cli;
    cli.use_hssvd = false;
    applyGpCliOptions(cli, dimer);
    auto* gp = dimer.getGPRModel();
    EXPECT_TRUE(gp->getPrincipledNugget());
    gp->getLikGaussian().setSigma2(1e-4);

    gpr::Observation training;
    training.R.resize(2, 6);
    training.R << 0.0, 0.0, 0.0, 2e-5, 2e-5, 0.0, 0.0, 0.0, 0.0, 2.1e-5, 2e-5,
        0.0;
    training.E = gpr::FieldMatrixd::Constant(2, 1, -1.0);
    training.G = gpr::FieldMatrixd::Zero(2, 6);
    training.G.row(0) << 1.0, 1.0, 0.0, -1.0, -1.0, 0.0;
    training.G.row(1) = training.G.row(0);
    gp->updateModelWithFullData(training);
    ASSERT_TRUE(gp->isDecomposedSuccessfully());
    gpr::Observation query;
    query.R = training.R.row(0);
    gp->calculatePotentialDispatched(query);
    ASSERT_TRUE(query.E.allFinite());
    ASSERT_TRUE(query.G.allFinite());
}

TEST(GprdCliTest, ExplicitKernelRegularizationControlsReachTheModel)
{
    for (const char* enabled: {"true", "false"}) {
        SCOPED_TRACE(enabled);
        std::array<const char*, 7> arguments = {
            "gprd",  "--pos",       "pos.con", "--principled-nugget",
            enabled, "--kappa-max", "512"};
        std::vector<char*> argv;
        for (const char* argument: arguments)
            argv.push_back(const_cast<char*>(argument));
        atmd::AtomicDimer dimer;
        configureSeedKernelDimer(dimer);
        applyGpCliOptions(parseCli(argv.size(), argv.data()), dimer);
        EXPECT_EQ(dimer.getGPRModel()->getPrincipledNugget(),
                  std::string(enabled) == "true");
        EXPECT_DOUBLE_EQ(dimer.getGPRModel()->getKappaMax(), 512.0);
    }
}

TEST(GprdCliTest, ClassicProfileKeepsExplicitLocalWindows)
{
    std::vector<const char*> flags = {
        "gprd", "--pos", "pos.con", "--gp-model-profile", "gprd_zbl",
        "--gp-hssvd-local-active-set-size", "7",
        "--gp-hssvd-local-posterior-active-set-size", "128"};
    std::vector<char*> argv;
    for (auto flag: flags)
        argv.push_back(const_cast<char*>(flag));
    atmd::AtomicDimer dimer;
    configureSeedKernelDimer(dimer);
    applyGpCliOptions(parseCli(static_cast<int>(argv.size()), argv.data()),
                      dimer);
    const auto* gp = dimer.getGPRModel();
    ASSERT_NE(gp, nullptr);
    EXPECT_EQ(gp->getModelProfile(), gpr::GPModelProfile::GPRD_ZBL);
    EXPECT_EQ(gp->getHssvdLocalActiveSetSize(), 7);
    EXPECT_EQ(gp->getHssvdLocalPosteriorActiveSetSize(), 128);
}

// The published default arm is MAP, which is what an omitted
// --uncertainty-mode leaves in place. A positive --rff-features count is
// part of that request. Classic profiles still clear a fixed count; they
// keep automatic selection.
TEST(GprdCliTest, FixedRffCountReachesTheDefaultMapModel)
{
    const auto apply = [](atmd::AtomicDimer& dimer,
                          std::initializer_list<const char*> extra) {
        std::vector<const char*> arguments = {"gprd", "--pos", "pos.con"};
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        std::vector<char*> argv;
        argv.reserve(arguments.size());
        for (const char* argument: arguments)
            argv.push_back(const_cast<char*>(argument));
        configureSeedKernelDimer(dimer);
        applyGpCliOptions(parseCli(argv.size(), argv.data()), dimer);
    };

    {
        atmd::AtomicDimer dimer;
        apply(dimer, {"--rff-features", "64"});
        const auto* gp = dimer.getGPRModel();
        EXPECT_EQ(gp->getUncertaintyMode(), gpr::UncertaintyMode::MAP);
        EXPECT_EQ(gp->getRFFFeaturesRequested(), 64);
        EXPECT_FALSE(gp->rffFeatureSelectionAuto());
    }
    {
        atmd::AtomicDimer dimer;
        apply(dimer, {"--uncertainty-mode", "map", "--rff-features", "64"});
        const auto* gp = dimer.getGPRModel();
        EXPECT_EQ(gp->getRFFFeaturesRequested(), 64);
        EXPECT_FALSE(gp->rffFeatureSelectionAuto());
    }
    {
        atmd::AtomicDimer dimer;
        apply(dimer,
              {"--gp-model-profile", "gprd_zbl", "--rff-features", "64"});
        const auto* gp = dimer.getGPRModel();
        EXPECT_EQ(gp->getRFFFeaturesRequested(), 0);
        EXPECT_FALSE(gp->rffFeatureSelectionAuto());
    }
    {
        atmd::AtomicDimer dimer;
        apply(dimer,
              {"--gp-model-profile", "chemgp", "--rff-features", "auto"});
        const auto* gp = dimer.getGPRModel();
        EXPECT_TRUE(gp->rffFeatureSelectionAuto());
        EXPECT_EQ(gp->getRFFFeaturesRequested(), 0);
    }
    {
        atmd::AtomicDimer dimer;
        apply(dimer, {"--rff-features", "auto"});
        EXPECT_TRUE(dimer.getGPRModel()->rffFeatureSelectionAuto());
        EXPECT_EQ(dimer.getGPRModel()->getRFFFeaturesRequested(), 0);
    }
}

TEST(GprdCliTest,
     ExplicitObjectiveSelectsItsRequiredFactorizationAfterTheProfile)
{
    atmd::AtomicDimer dimer;
    configureSeedKernelDimer(dimer);
    CliArgs cli;
    cli.model_profile = "gprd_zbl";
    cli.hyperparameter_mode = "scg";
    cli.hyperparameter_objective = "loo";
    cli.use_hssvd = false;
    applyGpCliOptions(cli, dimer);
    const auto* gp = dimer.getGPRModel();
    EXPECT_EQ(gp->getHyperparameterObjectiveMode(),
              gpr::HyperparameterObjectiveMode::LOO);
    EXPECT_TRUE(gp->getHssvdBackend());
}

// An exception that escapes the driver (here the refusal of parallel kernel
// blocks next to threaded dense algebra) ends the process with its message
// and exit status 1. Without the handler std::terminate aborts with SIGABRT.
TEST(GprdCliTest, EscapingExceptionExitsWithItsMessage)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    // argv ends in a null pointer, as the C runtime passes it; MPI_Init
    // reads up to it.
    std::array<char*, 6> argv = {
        const_cast<char*>("gprd"), const_cast<char*>("--kernel-threads"),
        const_cast<char*>("2"),    const_cast<char*>("--linalg-threads"),
        const_cast<char*>("2"),    nullptr,
    };
    EXPECT_EXIT(
        std::exit(
            gprd_main_for_test(static_cast<int>(argv.size()) - 1, argv.data())),
        ::testing::ExitedWithCode(1),
        "gprd: error: parallel kernel blocks require --linalg-threads 1");
}

namespace {

/// One gprd search of three atoms, with the driver output and the force
/// calls the wrapped potential counted itself.
struct EscapeSurfaceRun {
    std::string text;
    long actual = 0;
    long provider = 0;
    bool stencil_ok = true;
};

/// The energy of the first `n` atoms at `R`; their forces go to `F`.
using SearchSurface = std::function<double(long n, const double* R, double* F)>;

EscapeSurfaceRun runSearch(const gpr::AtomsConfiguration& atoms,
                           const gpr::Coord& orient,
                           const SearchSurface& surface,
                           const std::function<void(CliArgs&)>& configure,
                           const char* trace,
                           pot::PotentialWrapper::HvpFn hvp = nullptr)
{
    pot::resetOracleEvaluations();
    long actual = 0;
    pot::PotentialWrapper potential([&](long n, const double* R, const int*,
                                        double* F, double* U, double*,
                                        const double*) {
        ++actual;
        const double energy = surface(n, R, F);
        if (U) *U = energy;
    });
    if (hvp) {
        potential.setHvp([&actual, hvp = std::move(hvp)](
                             long n, const double* R, const int* Z,
                             const double* dir, double* hv,
                             const double* box) {
            ++actual;
            hvp(n, R, Z, dir, hv, box);
        });
    }

    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.method_rot.value = "LBFGS_alg";
    params.method_trans.value = "LBFGS_alg";
    params.param_trans.value[0] = 0.1;
    params.param_trans.value[1] = 0.1;
    params.T_dimer.value = 1e-6;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
    params.initrot_nogp.value = 0;
    params.num_iter_initrot.value = 1;
    params.num_iter_rot_gp.value = 1;
    params.divisor_T_dimer_gp.value = 10;
    params.disp_max.value = 0.05;
    params.ratio_at_limit.value = 0.666666666666667;
    params.num_bigiter.value = 1;
    params.num_iter.value = 1;
    params.islarge_num_iter.value = 1;
    params.eval_image1.value = 0;
    params.load_file.value = "none";
    params.save_file.value = "none";
    params.debug_level.value = 0;
    params.report_level.value = 0;
    params.gp_sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-6;
    params.sigma2.value = 1e-8;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 2;
    params.tolerance_func.value = 1e-4;
    params.tolerance_sol.value = 1e-4;
    params.lambda_limit.value = 1e20;
    params.lambda.value = 10.0;
    params.check_derivative.value = "false";
    params.i_dist.value = 0;
    params.i_run.value = 0;
    params.dist_sp.value[0] = 0.02;
    params.actdist_fro.value = -1;
    params.es_threshold.value = 1.2;
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    params.rot_opt.value = "lbfgs";
    params.use_prune.value = false;
    params.cell_dimensions.value[0] = 20.0;
    params.cell_dimensions.value[4] = 20.0;
    params.cell_dimensions.value[8] = 20.0;
    params.rotation_removal_projection_threshold.value =
        std::numeric_limits<double>::infinity();

    gpr::Observation init_obs;
    init_obs.clear();
    gpr::Observation init_mid;
    init_mid.R = atoms.atoms_mov.positions;

    CliArgs cli;
    cli.oracle_stencil_step = 1e-3;
    cli.dimer_index_recovery = false;
    cli.weak_mode_continuations = 0;
    configure(cli);
    params.gp_nonperiodic.value = cli.gp_nonperiodic;

    atmd::AtomicDimer dimer;
    dimer.setHdf5TracePath(trace);
    dimer.initialize(params, init_obs, init_mid, orient, atoms);
    // A stencil file that the test names goes into a directory of this run.
    const gpr_test::TemporaryDirectory directory("gprd-search");
    if (!cli.oracle_stencil_output.empty())
        cli.oracle_stencil_output =
            (directory.path() / cli.oracle_stencil_output).string();
    std::array<double, 9> cell = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    EscapeSurfaceRun run;
    std::stringstream captured;
    std::streambuf* previous = std::cout.rdbuf(captured.rdbuf());
    executeDimerSearch(dimer, potential, cli, cell, run.stencil_ok);
    std::cout.rdbuf(previous);
    run.text = captured.str();
    run.actual = actual;
    run.provider = pot::oracleEvaluations();
    return run;
}

/// A search on a three-atom surface whose start is a higher-order
/// stationary point.
EscapeSurfaceRun runEscapeSurface(
    const std::function<void(CliArgs&)>& configure, const char* trace,
    bool first_order = false)
{
    const double bond = 1.0;
    const auto surface = [&](long, const double* R, double* F) {
        for (int i = 0; i < 9; ++i)
            F[i] = 0.0;
        double energy = 0.0;
        const double stiffness[3] = {-2.0, first_order ? 1.0 : -1.0, 8.0};
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (int pair = 0; pair < 3; ++pair) {
            const int a = pairs[pair][0];
            const int b = pairs[pair][1];
            const double dx = R[3 * b] - R[3 * a];
            const double dy = R[3 * b + 1] - R[3 * a + 1];
            const double dz = R[3 * b + 2] - R[3 * a + 2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double safe = r > 1e-12 ? r : 1e-12;
            const double dr = safe - bond;
            const double quartic = dr * dr * dr * dr;
            energy += 0.5 * stiffness[pair] * dr * dr + 400.0 * quartic;
            const double slope =
                (stiffness[pair] * dr + 1600.0 * dr * dr * dr) / safe;
            F[3 * a] += slope * dx;
            F[3 * a + 1] += slope * dy;
            F[3 * a + 2] += slope * dz;
            F[3 * b] -= slope * dx;
            F[3 * b + 1] -= slope * dy;
            F[3 * b + 2] -= slope * dz;
        }
        return energy;
    };

    gpr::AtomsConfiguration atoms;
    constexpr gpr::Index_t n_atoms = 3;
    atoms.positions.resize(1, 9);
    atoms.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.8660254037844386,
        0.0;
    atoms.is_frozen.resize(1, n_atoms);
    atoms.is_frozen.setConstant(MOVING_ATOM);
    atoms.id.resize(1, n_atoms);
    atoms.id << 0, 1, 2;
    atoms.atomicNrs.resize(1, n_atoms);
    atoms.atomicNrs.setConstant(1);
    atoms.type.resize(1, n_atoms);
    atoms.type.setZero();
    atoms.atomic_masses = Eigen::Vector3d::Ones();
    atoms.atoms_mov.resize(n_atoms);
    atoms.atoms_mov.type.resize(1, n_atoms);
    atoms.atoms_mov.type.setZero();
    for (gpr::Index_t i = 0; i < n_atoms; ++i)
        gpr::coord::set(atoms.atoms_mov.positions, 0, i,
                        gpr::coord::at(atoms.positions, i));
    atoms.pairtype.resize(1, 1);
    atoms.pairtype(0, 0) = 0;
    atoms.n_pt = 1;
    gpr::Coord orient = gpr::Coord::Zero(1, 9);
    orient(0, 0) = 1.0;
    // Only the three molecular bond lengths enter this surface. The
    // enclosing box supplies no restoring torque.
    return runSearch(
        atoms, orient, surface,
        [&](CliArgs& cli) {
            cli.gp_nonperiodic = true;
            configure(cli);
        },
        trace);
}

/// The count printed on one "Oracle calls (LABEL): N" line, or -1.
long printedOracleCalls(const std::string& text, const std::string& label)
{
    std::smatch match;
    const std::regex line("Oracle calls \\(" + label + "\\): (\\d+)");
    return std::regex_search(text, match, line) ? std::stol(match[1].str())
                                                : -1;
}

}  // namespace

TEST(GprdCliTest, DriverTotalMatchesTheProviderAcrossEscapes)
{
    const auto run = runEscapeSurface(
        [](CliArgs& cli) { cli.oracle_stencil_output = "stencil.json"; },
        "gpridge_escape_driver_count_test_out.h5");
    ASSERT_NE(run.text.find("min-mode escape"), std::string::npos) << run.text;
    EXPECT_EQ(printedOracleCalls(run.text, "driver total"), run.actual);
    EXPECT_EQ(run.provider, run.actual);
}

// Develop kept stencil calls in a counter declared inside the escape loop.
// A min-mode escape continued that loop and the stencil evaluations were
// absent from the printed counts. Every force call of the wrapping
// potential has to appear on one of two lines: the search that reached the
// reported midpoint, and the stencil that certified it.
TEST(GprdCliTest, EscapePathCountsEveryForceCall)
{
    const auto run = runEscapeSurface(
        [](CliArgs& cli) { cli.oracle_stencil_output = "stencil.json"; },
        "gpridge_escape_oracle_count_test_out.h5");
    ASSERT_NE(run.text.find("min-mode escape"), std::string::npos) << run.text;
    const long search = printedOracleCalls(run.text, "dimer total");
    ASSERT_GE(search, 0) << run.text;
    const long printed_certificate =
        printedOracleCalls(run.text, "certificate");
    const long certificate = printed_certificate < 0 ? 0 : printed_certificate;
    EXPECT_EQ(search + certificate, run.actual);
    EXPECT_EQ(run.provider, run.actual);
    // The certificate line is one central stencil of the nine coordinates,
    // with or without its centre. A stencil that refused a midpoint and the
    // escape it caused are search cost and stay on the search line.
    EXPECT_LE(certificate, 2 * 9 + 1);
}

// A search that did not ask for the certificate keeps the dimer's own
// stencil at the force stop: no soft-mode walk, no escape, and no published
// stencil. On this surface the stop has two negative modes, so that stencil
// refuses it. The requested certificate leaves along the extra mode; the
// search after that escape stops without a certified saddle.
TEST(GprdCliTest, UnrequestedCertificateRefusesAnUncertifiedForceStop)
{
    const auto plain = runEscapeSurface(
        [](CliArgs& cli) {
            EXPECT_FALSE(cli.force_stop_certificate);
            EXPECT_TRUE(cli.oracle_stencil_output.empty());
        },
        "gpridge_escape_plain_test_out.h5");
    EXPECT_EQ(plain.text.find("Force tolerance stop"), std::string::npos)
        << plain.text;
    EXPECT_EQ(plain.text.find("min-mode escape"), std::string::npos);
    EXPECT_EQ(plain.text.find("Cartesian validation stencil"),
              std::string::npos);
    EXPECT_NE(plain.text.find("Converged: no"), std::string::npos)
        << plain.text;
    EXPECT_EQ(printedOracleCalls(plain.text, "certificate"), -1);
    EXPECT_EQ(printedOracleCalls(plain.text, "dimer total"), plain.actual);
    EXPECT_EQ(plain.provider, plain.actual);

    const auto asked = runEscapeSurface(
        [](CliArgs& cli) {
            cli.force_stop_certificate = true;
            // An empty path publishes oracle-stencil.json in the process
            // working directory, which for this test is the source root.
            cli.oracle_stencil_output = "stencil.json";
        },
        "gpridge_escape_flag_test_out.h5");
    EXPECT_NE(asked.text.find("Force tolerance stop"), std::string::npos)
        << asked.text;
    EXPECT_NE(asked.text.find("min-mode escape"), std::string::npos);
    EXPECT_NE(asked.text.find("Converged: no"), std::string::npos)
        << asked.text;
}

TEST(GprdCliTest, AcceptedStencilIsPublishedOnlyByItsMeasurement)
{
    const auto run = runEscapeSurface(
        [](CliArgs& cli) { cli.oracle_stencil_output = "stencil.json"; },
        "gpridge_single_stencil_publication_test_out.h5", true);
    const auto accepted = run.text.rfind(
        "Force tolerance stop: one Cartesian stencil first_order=1 "
        "higher_order=0.");
    ASSERT_NE(accepted, std::string::npos) << run.text;
    EXPECT_NE(run.text.find("Cartesian validation stencil:"),
              std::string::npos);
    EXPECT_EQ(run.text.find("Cartesian validation stencil:", accepted),
              std::string::npos)
        << run.text;
    EXPECT_TRUE(run.stencil_ok);
    EXPECT_EQ(printedOracleCalls(run.text, "dimer total") +
                  printedOracleCalls(run.text, "certificate"),
              run.actual);
}

namespace {

/// Three atoms in a row along x, the last one frozen.
gpr::AtomsConfiguration rowWithAFrozenEnd()
{
    gpr::AtomsConfiguration atoms;
    atoms.positions.resize(1, 9);
    atoms.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    atoms.id.resize(1, 3);
    atoms.id << 0, 1, 2;
    atoms.atomicNrs.resize(1, 3);
    atoms.atomicNrs << 6, 1, 8;
    atoms.type.resize(1, 3);
    atoms.type << 0, 1, 2;
    atoms.is_frozen.resize(1, 3);
    atoms.is_frozen << MOVING_ATOM, MOVING_ATOM, FROZEN_ATOM;
    atoms.atomic_masses = Eigen::Vector3d::Ones();
    atoms.atoms_mov.positions = atoms.positions.leftCols(6);
    atoms.atoms_mov.type = atoms.type.leftCols(2);
    atoms.atoms_froz_active.positions = atoms.positions.rightCols(3);
    atoms.atoms_froz_active.type = atoms.type.rightCols(1);
    atoms.pairtype.resize(3, 3);
    atoms.pairtype << EMPTY, 0, 1, 0, EMPTY, 2, 1, 2, EMPTY;
    atoms.n_pt = 3;
    return atoms;
}

/// One spring per coordinate about the start of the search. The quartic term
/// puts a minimum on both sides of a negative curvature.
SearchSurface springsAtTheStart(const gpr::AtomsConfiguration& atoms,
                                const std::array<double, 9>& curvature,
                                double quartic)
{
    return [start = atoms.positions, curvature, quartic](
               long n, const double* R, double* F) {
        double energy = 0.0;
        for (long i = 0; i < 3 * n; ++i) {
            const double stiffness = curvature[static_cast<std::size_t>(i)];
            const double away = R[i] - start(0, i);
            const double cubed = away * away * away;
            energy += 0.5 * stiffness * away * away + quartic * cubed * away;
            F[i] = -stiffness * away - 4.0 * quartic * cubed;
        }
        return energy;
    };
}

}  // namespace

// The frozen atom of the row sits on a maximum of the surface and the two
// moving atoms at a saddle of index one. The curvature of the frozen atom and
// the rigid motions it holds are no part of that index, whether the stencil
// displaces the frozen atom or not.
TEST(GprdCliTest, CertificateReadsTheMovingAtomsOfAFrozenGeometry)
{
    const auto atoms = rowWithAFrozenEnd();
    gpr::Coord orient = gpr::Coord::Zero(1, 6);
    orient(0, 0) = 1.0;
    const auto surface = springsAtTheStart(
        atoms, {-1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 0.5, -20.0, 1.0}, 0.0);
    for (const char* stencil: {"full", "vibrational", "lanczos"}) {
        SCOPED_TRACE(stencil);
        const auto run = runSearch(
            atoms, orient, surface,
            [&](CliArgs& cli) {
                cli.force_stop_certificate = true;
                cli.vibrational_stencil = stencil;
                cli.oracle_stencil_output = "stencil.json";
            },
            "gpridge_frozen_geometry_certificate_test_out.h5");
        EXPECT_NE(run.text.find("Cartesian saddle certificate: first_order=1 "
                                "higher_order=0"),
                  std::string::npos)
            << run.text;
        EXPECT_TRUE(run.stencil_ok) << run.text;
    }
}

TEST(GprdCliTest, StandaloneForceStopLanczosWithoutOracleStencilFlag)
{
    constexpr int kAtoms = 10;
    constexpr int kDof = 3 * kAtoms;
    gpr::AtomsConfiguration atoms;
    atoms.positions = Eigen::MatrixXd::Zero(1, kDof);
    atoms.id.resize(1, kAtoms);
    atoms.atomicNrs.resize(1, kAtoms);
    atoms.type.resize(1, kAtoms);
    atoms.is_frozen.resize(1, kAtoms);
    atoms.atomic_masses = Eigen::VectorXd::Ones(kAtoms);
    for (int i = 0; i < kAtoms; ++i) {
        atoms.positions(0, 3 * i) = 1.4 * i;
        atoms.positions(0, 3 * i + 1) = 0.25 * (i % 3);
        atoms.positions(0, 3 * i + 2) = 0.15 * (i % 2);
        atoms.id(0, i) = i;
        atoms.atomicNrs(0, i) = 6;
        atoms.type(0, i) = 0;
        atoms.is_frozen(0, i) = MOVING_ATOM;
    }
    atoms.atoms_mov.positions = atoms.positions;
    atoms.atoms_mov.type = atoms.type;

    const Eigen::VectorXd center = atoms.positions.row(0).transpose();
    const Eigen::MatrixXd basis =
        gpr::optim::vibrationalComplement(center, atoms.atomic_masses);
    ASSERT_EQ(basis.cols(), kDof - 6);
    Eigen::VectorXd diag_vib(basis.cols());
    diag_vib(0) = -1.5;
    for (Eigen::Index i = 1; i < basis.cols(); ++i)
        diag_vib(i) = 2.0 + 0.2 * static_cast<double>(i);
    const Eigen::MatrixXd H = basis * diag_vib.asDiagonal() * basis.transpose();
    gpr::Coord orient(1, kDof);
    orient.row(0) = basis.col(0).normalized().transpose();

    const SearchSurface surface = [&](long n, const double* R, double* F) {
        const Eigen::Map<const Eigen::VectorXd> pos(R, 3 * n);
        Eigen::Map<Eigen::VectorXd> force(F, 3 * n);
        const Eigen::VectorXd dx = pos - center;
        const Eigen::VectorXd g = H * dx;
        force = -g;
        return 0.5 * dx.dot(g);
    };

    const gpr_test::TemporaryDirectory tmp("gprd-lanczos");
    const std::filesystem::path pos_path = tmp.path() / "pos.con";
    const std::filesystem::path stencil_path =
        tmp.path() / "oracle-stencil.json";

    const auto run = runSearch(
        atoms, orient, surface,
        [&](CliArgs& cli) {
            cli.pos_file = pos_path.string();
            cli.force_stop_certificate = true;
            cli.gp_nonperiodic = true;
            cli.vibrational_stencil = "lanczos";
            cli.oracle_stencil_output.clear();
        },
        "gpridge_gprd_lanczos_standalone_test_out.h5");

    EXPECT_TRUE(run.stencil_ok) << run.text;
    EXPECT_NE(run.text.find("Cartesian saddle certificate: first_order=1 "
                            "higher_order=0"),
              std::string::npos)
        << run.text;
    const long cert_calls = printedOracleCalls(run.text, "certificate");
    ASSERT_GT(cert_calls, 0) << run.text;
    // Matrix-free Lanczos must use strictly fewer calls than the 2*(3N-6)
    // vibrational finite-difference fallback.
    EXPECT_LT(cert_calls, 2 * (kDof - 6)) << run.text;
    EXPECT_EQ(printedOracleCalls(run.text, "dimer total") + cert_calls,
              run.actual)
        << run.text;
    ASSERT_TRUE(std::filesystem::exists(stencil_path));
    std::ifstream in(stencil_path);
    const std::string json((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    EXPECT_NE(json.find("\"complete\":true"), std::string::npos) << json;
    EXPECT_NE(json.find("\"first_order\":true"), std::string::npos) << json;
    EXPECT_NE(json.find("\"higher_order\":false"), std::string::npos) << json;
    EXPECT_NE(json.find("\"index\":\"first_order\""), std::string::npos)
        << json;
    EXPECT_NE(json.find("\"oracle_calls\":" + std::to_string(cert_calls)),
              std::string::npos)
        << json;
}

TEST(GprdCliTest, StandaloneForceStopLanczosUsesAnalyticHvpWhenAvailable)
{
    constexpr int kAtoms = 10;
    constexpr int kDof = 3 * kAtoms;
    gpr::AtomsConfiguration atoms;
    atoms.positions = Eigen::MatrixXd::Zero(1, kDof);
    atoms.id.resize(1, kAtoms);
    atoms.atomicNrs.resize(1, kAtoms);
    atoms.type.resize(1, kAtoms);
    atoms.is_frozen.resize(1, kAtoms);
    atoms.atomic_masses = Eigen::VectorXd::Ones(kAtoms);
    for (int i = 0; i < kAtoms; ++i) {
        atoms.positions(0, 3 * i) = 1.4 * i;
        atoms.positions(0, 3 * i + 1) = 0.25 * (i % 3);
        atoms.positions(0, 3 * i + 2) = 0.15 * (i % 2);
        atoms.id(0, i) = i;
        atoms.atomicNrs(0, i) = 6;
        atoms.type(0, i) = 0;
        atoms.is_frozen(0, i) = MOVING_ATOM;
    }
    atoms.atoms_mov.positions = atoms.positions;
    atoms.atoms_mov.type = atoms.type;

    const Eigen::VectorXd center = atoms.positions.row(0).transpose();
    const Eigen::MatrixXd basis =
        gpr::optim::vibrationalComplement(center, atoms.atomic_masses);
    ASSERT_EQ(basis.cols(), kDof - 6);
    Eigen::VectorXd diag_vib(basis.cols());
    diag_vib(0) = -1.5;
    for (Eigen::Index i = 1; i < basis.cols(); ++i)
        diag_vib(i) = 2.0 + 0.2 * static_cast<double>(i);
    const Eigen::MatrixXd H = basis * diag_vib.asDiagonal() * basis.transpose();
    gpr::Coord orient(1, kDof);
    orient.row(0) = basis.col(0).normalized().transpose();

    const SearchSurface surface = [&](long n, const double* R, double* F) {
        const Eigen::Map<const Eigen::VectorXd> pos(R, 3 * n);
        Eigen::Map<Eigen::VectorXd> force(F, 3 * n);
        const Eigen::VectorXd dx = pos - center;
        const Eigen::VectorXd g = H * dx;
        force = -g;
        return 0.5 * dx.dot(g);
    };
    long hvp_calls = 0;
    const pot::PotentialWrapper::HvpFn hvp =
        [&](long n, const double*, const int*, const double* dir,
            double* hv_out, const double*) {
            ++hvp_calls;
            const Eigen::Map<const Eigen::VectorXd> v(dir, 3 * n);
            Eigen::Map<Eigen::VectorXd>(hv_out, 3 * n) = H * v;
        };

    const gpr_test::TemporaryDirectory tmp("gprd-lanczos-hvp");
    const std::filesystem::path pos_path = tmp.path() / "pos.con";

    const auto run = runSearch(
        atoms, orient, surface,
        [&](CliArgs& cli) {
            cli.pos_file = pos_path.string();
            cli.force_stop_certificate = true;
            cli.gp_nonperiodic = true;
            cli.vibrational_stencil = "lanczos";
            cli.oracle_stencil_output.clear();
        },
        "gpridge_gprd_lanczos_hvp_test_out.h5", hvp);

    EXPECT_TRUE(run.stencil_ok) << run.text;
    EXPECT_NE(run.text.find("Cartesian saddle certificate: first_order=1 "
                            "higher_order=0"),
              std::string::npos)
        << run.text;
    const long cert_calls = printedOracleCalls(run.text, "certificate");
    ASSERT_GT(cert_calls, 0) << run.text;
    EXPECT_GE(hvp_calls, cert_calls);
    EXPECT_LT(cert_calls, 2 * (kDof - 6)) << run.text;
    EXPECT_EQ(printedOracleCalls(run.text, "dimer total") + cert_calls,
              run.actual)
        << run.text;
    EXPECT_EQ(run.provider, static_cast<std::size_t>(run.actual)) << run.text;
}

// The two moving atoms of the row rest on a point with two negative modes.
// The stencil measures the frame of every atom and the search moves two of
// them: it leaves that point, as it does without a frozen atom, and ends on a
// saddle of index one.
TEST(GprdCliTest, HigherOrderPointBesideAFrozenAtomIsLeft)
{
    const auto atoms = rowWithAFrozenEnd();
    gpr::Coord orient = gpr::Coord::Zero(1, 6);
    orient(0, 0) = 1.0;
    const auto surface = springsAtTheStart(
        atoms, {-2.0, -1.0, 8.0, 8.0, 8.0, 8.0, 1.0, 1.0, 1.0}, 400.0);
    for (const char* stencil: {"full", "vibrational", "lanczos"}) {
        SCOPED_TRACE(stencil);
        const auto run = runSearch(
            atoms, orient, surface,
            [&](CliArgs& cli) {
                cli.force_stop_certificate = true;
                cli.vibrational_stencil = stencil;
                cli.oracle_stencil_output = "stencil.json";
            },
            "gpridge_frozen_higher_order_test_out.h5");
        EXPECT_NE(run.text.find("refining along the soft modes"),
                  std::string::npos)
            << run.text;
        EXPECT_NE(run.text.find("min-mode escape"), std::string::npos)
            << run.text;
        EXPECT_TRUE(run.stencil_ok) << run.text;
        EXPECT_NE(run.text.find("Converged: yes"), std::string::npos)
            << run.text;
        const std::string verdict = "Cartesian saddle certificate: ";
        const auto last = run.text.rfind(verdict);
        ASSERT_NE(last, std::string::npos) << run.text;
        EXPECT_EQ(run.text.rfind(verdict + "first_order=1 higher_order=0"),
                  last)
            << run.text;
        const long search = printedOracleCalls(run.text, "dimer total");
        const long certificate =
            std::max(0L, printedOracleCalls(run.text, "certificate"));
        EXPECT_EQ(search + certificate, run.actual) << run.text;
        EXPECT_EQ(run.provider, run.actual);
    }
}

namespace {

long printedSecantCount(const std::string& text, const std::string& label)
{
    std::smatch match;
    const std::regex line(label + ": (\\d+)");
    return std::regex_search(text, match, line) ? std::stol(match[1].str())
                                                : -1;
}

std::string midpointBlock(const std::string& text)
{
    const auto begin = text.find("Final midpoint coordinates");
    const auto end = text.find("End of final midpoint coordinates");
    if (begin == std::string::npos || end == std::string::npos) return {};
    return text.substr(begin, end - begin);
}

EscapeSurfaceRun runQuadraticDimer(
    const std::function<void(CliArgs&)>& configure, const char* trace)
{
    pot::resetOracleEvaluations();
    const Eigen::VectorXd curvature =
        (Eigen::VectorXd(9) << 2.0, 3.0, 4.0, -1.5, 5.0, 6.0, 7.0, 8.0, 9.0)
            .finished();
    pot::PotentialWrapper potential([&](long, const double* R, const int*,
                                        double* F, double* U, double*,
                                        const double*) {
        double energy = 0.0;
        for (int i = 0; i < 9; ++i) {
            energy += 0.5 * curvature(i) * R[i] * R[i];
            F[i] = -curvature(i) * R[i];
        }
        if (U) *U = energy;
    });

    gpr::InputParameters params;
    params.dimer_sep.value = 0.2;
    params.method_rot.value = "LBFGS_alg";
    params.method_trans.value = "LBFGS_alg";
    params.param_trans.value[0] = 0.1;
    params.param_trans.value[1] = 0.1;
    params.T_dimer.value = 1e-8;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
    params.initrot_nogp.value = 0;
    params.num_iter_initrot.value = 1;
    params.num_iter_rot_gp.value = 1;
    params.divisor_T_dimer_gp.value = 10;
    params.disp_max.value = 0.05;
    params.ratio_at_limit.value = 0.666666666666667;
    params.num_bigiter.value = 3;
    params.num_iter.value = 2;
    params.islarge_num_iter.value = 2;
    params.eval_image1.value = 0;
    params.load_file.value = "none";
    params.save_file.value = "none";
    params.debug_level.value = 0;
    params.report_level.value = 0;
    params.gp_sigma2.value = 0.1;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 0.1;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 8;
    params.tolerance_func.value = 1e-4;
    params.tolerance_sol.value = 1e-4;
    params.lambda_limit.value = 1e20;
    params.lambda.value = 10.0;
    params.check_derivative.value = "false";
    params.i_dist.value = 0;
    params.i_run.value = 0;
    params.dist_sp.value[0] = 0.02;
    params.actdist_fro.value = -1;
    params.es_threshold.value = 1.2;
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    params.rot_opt.value = "lbfgs";
    params.use_prune.value = false;
    params.cell_dimensions.value[0] = 20.0;
    params.cell_dimensions.value[4] = 20.0;
    params.cell_dimensions.value[8] = 20.0;
    params.rotation_removal_projection_threshold.value =
        std::numeric_limits<double>::infinity();

    gpr::AtomsConfiguration atoms;
    constexpr gpr::Index_t n_atoms = 3;
    atoms.positions.resize(1, 9);
    atoms.positions << 0.2, 0.0, 0.1, 1.1, 0.05, 0.0, 0.55, 0.9, 0.02;
    atoms.is_frozen.resize(1, n_atoms);
    atoms.is_frozen.setConstant(MOVING_ATOM);
    atoms.id.resize(1, n_atoms);
    atoms.id << 0, 1, 2;
    atoms.atomicNrs.resize(1, n_atoms);
    atoms.atomicNrs.setConstant(1);
    atoms.type.resize(1, n_atoms);
    atoms.type.setZero();
    atoms.atomic_masses = Eigen::Vector3d::Ones();
    atoms.atoms_mov.resize(n_atoms);
    atoms.atoms_mov.type.resize(1, n_atoms);
    atoms.atoms_mov.type.setZero();
    for (gpr::Index_t i = 0; i < n_atoms; ++i)
        gpr::coord::set(atoms.atoms_mov.positions, 0, i,
                        gpr::coord::at(atoms.positions, i));
    atoms.pairtype.resize(1, 1);
    atoms.pairtype(0, 0) = 0;
    atoms.n_pt = 1;

    gpr::Observation init_obs;
    init_obs.clear();
    gpr::Observation init_mid;
    init_mid.R = atoms.positions;
    gpr::Coord orient = gpr::Coord::Zero(1, 9);
    orient(0, 0) = 1.0;

    atmd::AtomicDimer dimer;
    dimer.setHdf5TracePath(trace);
    dimer.initialize(params, init_obs, init_mid, orient, atoms);

    CliArgs cli;
    cli.oracle_stencil_step = 1e-3;
    cli.dimer_index_recovery = false;
    cli.weak_mode_continuations = 0;
    cli.force_stop_certificate = false;
    configure(cli);
    std::array<double, 9> cell = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    EscapeSurfaceRun run;
    std::stringstream captured;
    std::streambuf* previous = std::cout.rdbuf(captured.rdbuf());
    executeDimerSearch(dimer, potential, cli, cell, run.stencil_ok);
    std::cout.rdbuf(previous);
    run.text = captured.str();
    run.provider = pot::oracleEvaluations();
    return run;
}

}  // namespace

TEST(GprdCliTest, SecantFlagsAreAcceptedOnTheCommandLine)
{
    std::array<char*, 16> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--secant-hessian-method"),
        const_cast<char*>("bofill"),
        const_cast<char*>("--secant-hessian-consistency"),
        const_cast<char*>("true"),
        const_cast<char*>("--secant-quadratic-mean"),
        const_cast<char*>("true"),
        const_cast<char*>("--secant-seed-curvature"),
        const_cast<char*>("true"),
        const_cast<char*>("--secant-consistency-tolerance"),
        const_cast<char*>("1e-6"),
        const_cast<char*>("--secant-fd-step"),
        const_cast<char*>("0.001"),
        const_cast<char*>("--potential"),
        const_cast<char*>("lj"),
        nullptr,
    };
    const CliArgs parsed =
        parseCli(static_cast<int>(argv.size()) - 1, argv.data());
    EXPECT_EQ(parsed.secant_hessian_method, "bofill");
    EXPECT_TRUE(parsed.secant_hessian_consistency);
    EXPECT_TRUE(parsed.secant_quadratic_mean);
    EXPECT_TRUE(parsed.secant_seed_curvature);
    EXPECT_DOUBLE_EQ(parsed.secant_consistency_tolerance, 1e-6);
    EXPECT_DOUBLE_EQ(parsed.secant_fd_step, 0.001);

    std::array<char*, 2> invalid = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--not-a-gprd-option"),
    };
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT((void)parseCli(invalid.size(), invalid.data()),
                ::testing::ExitedWithCode(1), "unrecognized option");
}

TEST(GprdCliTest, BfgsCurvatureSeedIsRefusedForSaddleSearches)
{
    atmd::AtomicDimer dimer;
    gpr::optim::SecantHessianConfig config;
    config.method = gpr::optim::SecantHessianMethod::BFGS;
    config.seed_curvature = true;
    EXPECT_THROW(dimer.setSecantHessianConfig(config), std::invalid_argument);
}

TEST(GprdCliTest, SecantCurvatureChangesTheQuadraticSearchAndCountsIt)
{
    const auto off =
        runQuadraticDimer([](CliArgs&) {}, "gpridge_secant_off_test_out.h5");
    const auto on = runQuadraticDimer(
        [](CliArgs& cli) {
            cli.secant_hessian_method = "bofill";
            cli.secant_hessian_consistency = true;
            cli.secant_quadratic_mean = true;
            cli.secant_seed_curvature = true;
            cli.secant_consistency_tolerance = 1e-6;
            cli.secant_fd_step = 1e-3;
        },
        "gpridge_secant_on_test_out.h5");
    ASSERT_NE(off.text.find("Secant pairs accepted: 0"), std::string::npos)
        << off.text;
    EXPECT_EQ(printedSecantCount(off.text, "Secant pairs rejected"), 0);
    EXPECT_EQ(printedSecantCount(off.text, "Secant HVP calls"), 0);
    EXPECT_EQ(
        printedSecantCount(off.text, "Secant Hessian-consistency rejections"),
        0);
    EXPECT_EQ(printedSecantCount(off.text, "Secant quadratic-mean uses"), 0);
    ASSERT_FALSE(midpointBlock(off.text).empty()) << off.text;
    ASSERT_GT(printedSecantCount(on.text, "Secant pairs accepted"), 0)
        << on.text;
    EXPECT_EQ(printedSecantCount(on.text, "Secant pairs rejected"), 0)
        << on.text;
    // Rgmin's posterior disagrees with the secant, so the search rejects
    // at least one pair and purchases a finite-difference HVP.
    EXPECT_GT(printedSecantCount(on.text, "Secant HVP calls"), 0) << on.text;
    EXPECT_GT(
        printedSecantCount(on.text, "Secant Hessian-consistency rejections"), 0)
        << on.text;
    EXPECT_GT(printedSecantCount(on.text, "Secant quadratic-mean uses"), 0)
        << on.text;
    EXPECT_NE(midpointBlock(on.text), midpointBlock(off.text)) << on.text;
}

namespace {

double oracleEnergy(const Eigen::VectorXd& x)
{
    return 0.5 * x.squaredNorm() + 4.0;
}

gpr::InputParameters shortDimerParameters()
{
    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.method_rot.value = "LBFGS_alg";
    params.method_trans.value = "LBFGS_alg";
    params.param_trans.value[0] = 0.1;
    params.param_trans.value[1] = 0.1;
    params.T_dimer.value = 1e6;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
    params.initrot_nogp.value = 1;
    params.num_iter_initrot.value = 0;
    params.num_iter_rot_gp.value = 0;
    params.divisor_T_dimer_gp.value = 10;
    params.disp_max.value = 0.5;
    params.ratio_at_limit.value = 0.666666666666667;
    params.num_bigiter.value = 1;
    params.num_iter.value = 1;
    params.max_iter.value = 2;
    params.gp_sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-6;
    params.sigma2.value = 1e-8;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.tolerance_func.value = 1e-4;
    params.tolerance_sol.value = 1e-4;
    params.lambda_limit.value = 1e20;
    params.lambda.value = 10.0;
    params.check_derivative.value = "false";
    params.use_prune.value = false;
    return params;
}

pot::PotentialWrapper recordingOracle(std::vector<Eigen::VectorXd>& positions,
                                      std::vector<double>& energies)
{
    return pot::PotentialWrapper(pot::PotentialWrapper::ForceFn(
        [&](long n, const double* r, const int*, double* forces, double* energy,
            double*, const double*) {
            Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(r, 3 * n);
            const double value = oracleEnergy(x);
            positions.push_back(x);
            energies.push_back(value);
            *energy = value;
            Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -x;
        }));
}

double matchedOracleEnergy(const Eigen::VectorXd& row,
                           const std::vector<Eigen::VectorXd>& positions,
                           const std::vector<double>& energies)
{
    for (std::size_t i = 0; i < positions.size(); ++i) {
        if (positions[i].size() == row.size() &&
            (positions[i] - row).norm() <= 1e-8)
            return energies[i];
    }
    return std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

// A dimer run stores energies relative to its first oracle call. The
// gp-state.npz gprd writes, and the gprn/gprd loaders, must carry the
// absolute oracle energy instead.
TEST(GprdCliTest, SavedDimerEnergiesReloadAsAbsoluteOracleEnergies)
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    gpr::linalg::DistributedState::instance().initialize();
#endif
    atmd::AtomicDimer dimer;
    gpr::InputParameters params = shortDimerParameters();

    gpr::AtomsConfiguration config;
    config.positions.resize(1, 6);
    config.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
    config.is_frozen.resize(1, 2);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.id.resize(1, 2);
    config.id << 0, 1;
    config.type.resize(1, 2);
    config.type.setZero();
    config.atomicNrs.resize(1, 2);
    config.atomicNrs.setConstant(1);
    config.pairtype.resize(1, 1);
    config.pairtype(0, 0) = 0;
    config.n_pt = 1;
    config.atoms_mov.resize(2);
    config.atoms_mov.type.resize(1, 2);
    config.atoms_mov.type.setZero();
    gpr::coord::set(config.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(config.atoms_mov.positions, 0, 1, {0.0, 0.0, 3.5});

    gpr::Observation init_obs;
    gpr::Observation init_mid;
    init_mid.R = config.positions;
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();
    dimer.initialize(params, init_obs, init_mid, orient, config);
    ASSERT_NE(dimer.getGPRModel(), nullptr);

    std::vector<Eigen::VectorXd> calls;
    std::vector<double> call_energies;
    auto potential = recordingOracle(calls, call_energies);
    dimer.execute(potential);
    ASSERT_FALSE(calls.empty());
    ASSERT_GT(std::abs(call_energies.front()), 1.0);

    const auto directory =
        std::filesystem::path(::testing::TempDir()) / "gprd-absolute-energy";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    dimer_seed = {};
    dimer_seed.state_dir = directory.string();
    reportDimerSearch(dimer, false);
    const auto saved = directory / "gp-state.npz";
    ASSERT_TRUE(std::filesystem::is_regular_file(saved));

    const auto loaded = gpr::io::loadTrainedGpState(saved.string());
    ASSERT_GT(loaded.observations.R.rows(), 0);
    for (Eigen::Index row = 0; row < loaded.observations.R.rows(); ++row) {
        const double fresh = matchedOracleEnergy(
            loaded.observations.R.row(row).transpose(), calls, call_energies);
        ASSERT_TRUE(std::isfinite(fresh)) << "row " << row;
        EXPECT_NEAR(loaded.observations.E(row, 0), fresh, 1e-8)
            << "row " << row;
    }

    gpr::neb::ActiveLearningSession session;
    const int prior = gpr::io::seedSession(session, loaded, true);
    EXPECT_EQ(prior, static_cast<int>(loaded.observations.R.rows()));
    ASSERT_EQ(session.training_obs.E.rows(), loaded.observations.E.rows());
    for (Eigen::Index row = 0; row < loaded.observations.E.rows(); ++row)
        EXPECT_NEAR(session.training_obs.E(row, 0),
                    loaded.observations.E(row, 0), 0.0);

    const auto geometry = directory / "pos.con";
    std::ofstream(geometry)
        << "Absolute energy reload\n0\n30 30 30\n90 90 90\n0 0\n"
           "0 0 0\n2\n1 1\n12.011 1.008\nC\n"
           "Coordinates of Component 1\n0 0 0 0 0\nH\n"
           "Coordinates of Component 2\n1.3 0 0 0 1\n";
    atmd::AtomicDimer reloaded;
    gpr::InputParameters reload_parameters = shortDimerParameters();
    dimer_seed = {};
    setUpProblemFromCon(geometry.c_str(), nullptr, nullptr, reloaded,
                        reload_parameters, nullptr, nullptr, nullptr, nullptr,
                        false, false, nullptr, -1, false, saved.c_str());
    EXPECT_TRUE(dimer_seed.seeded);
    EXPECT_EQ(dimer_seed.prior, static_cast<int>(loaded.observations.R.rows()));
    ASSERT_EQ(reloaded.getEnergyForAllObservationPointsRef().rows(),
              loaded.observations.E.rows());
    for (Eigen::Index row = 0; row < loaded.observations.E.rows(); ++row) {
        EXPECT_NEAR(reloaded.getEnergyForAllObservationPointsRef()(row, 0),
                    loaded.observations.E(row, 0), 0.0);
    }
}

// The dimer fits after subtracting its energy zero, then gprd writes the
// absolute oracle energies. The saved output mean has to move by that same
// constant: a reload keeps the imported kernel and standardizes those
// absolute rows with the mean in the file. Leaving the relative-frame mean
// centres an absolute energy on the wrong origin.
TEST(GprdCliTest, SavedDimerOutputMeanUsesTheAbsoluteEnergyFrame)
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    gpr::linalg::DistributedState::instance().initialize();
#endif
    atmd::AtomicDimer dimer;
    gpr::InputParameters params = shortDimerParameters();

    gpr::AtomsConfiguration config;
    config.positions.resize(1, 6);
    config.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
    config.is_frozen.resize(1, 2);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.id.resize(1, 2);
    config.id << 0, 1;
    config.type.resize(1, 2);
    config.type.setZero();
    config.atomicNrs.resize(1, 2);
    config.atomicNrs.setConstant(1);
    config.pairtype.resize(1, 1);
    config.pairtype(0, 0) = 0;
    config.n_pt = 1;
    config.atoms_mov.resize(2);
    config.atoms_mov.type.resize(1, 2);
    config.atoms_mov.type.setZero();
    gpr::coord::set(config.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(config.atoms_mov.positions, 0, 1, {0.0, 0.0, 3.5});

    gpr::Observation init_obs;
    gpr::Observation init_mid;
    init_mid.R = config.positions;
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();
    dimer.initialize(params, init_obs, init_mid, orient, config);
    ASSERT_NE(dimer.getGPRModel(), nullptr);

    std::vector<Eigen::VectorXd> calls;
    std::vector<double> call_energies;
    auto potential = recordingOracle(calls, call_energies);
    dimer.execute(potential);
    ASSERT_FALSE(calls.empty());
    const auto energy_zero = dimer.getEnergyZeroLevel();
    ASSERT_EQ(energy_zero.size(), 1);
    const double zero = energy_zero(0, 0);
    ASSERT_GT(std::abs(zero), 1.0);
    const double relative_mean = dimer.getGPRModel()->outputMean();

    const auto directory = std::filesystem::path(::testing::TempDir()) /
                           "gprd-absolute-output-mean";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    dimer_seed = {};
    dimer_seed.state_dir = directory.string();
    reportDimerSearch(dimer, false);
    const auto saved = directory / "gp-state.npz";
    ASSERT_TRUE(std::filesystem::is_regular_file(saved));

    const auto loaded = gpr::io::loadTrainedGpState(saved.string());
    EXPECT_NEAR(loaded.output_mean, relative_mean + zero, 1e-8)
        << "relative mean " << relative_mean << " energy zero " << zero;
    const auto marker = loaded.kernel_text.find("outputTransform ");
    ASSERT_NE(marker, std::string::npos) << loaded.kernel_text;
    std::istringstream transform(loaded.kernel_text.substr(marker));
    std::string key;
    double text_mean = 0.0;
    double text_scale = 1.0;
    int frozen = 0;
    ASSERT_TRUE(transform >> key >> text_mean >> text_scale >> frozen);
    EXPECT_EQ(key, "outputTransform");
    EXPECT_NEAR(text_mean, relative_mean + zero, 1e-8);
    EXPECT_DOUBLE_EQ(dimer.getGPRModel()->outputMean(), relative_mean);
}

// Writing the checkpoint used to shift the live output transform and then
// put the old numbers back. That clears the posterior, so a model that
// predicted a finite energy before the report predicts NaN afterwards
// while outputMean() looks restored. The snapshot records the absolute
// mean; the model that is still running must predict the same energy
// and forces, bit for bit.
TEST(GprdCliTest, ReportDimerSearchLeavesTheLivePredictionUnchanged)
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    gpr::linalg::DistributedState::instance().initialize();
#endif
    atmd::AtomicDimer dimer;
    gpr::InputParameters params = shortDimerParameters();

    gpr::AtomsConfiguration config;
    config.positions.resize(1, 6);
    config.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
    config.is_frozen.resize(1, 2);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.id.resize(1, 2);
    config.id << 0, 1;
    config.type.resize(1, 2);
    config.type.setZero();
    config.atomicNrs.resize(1, 2);
    config.atomicNrs.setConstant(1);
    config.pairtype.resize(1, 1);
    config.pairtype(0, 0) = 0;
    config.n_pt = 1;
    config.atoms_mov.resize(2);
    config.atoms_mov.type.resize(1, 2);
    config.atoms_mov.type.setZero();
    gpr::coord::set(config.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(config.atoms_mov.positions, 0, 1, {0.0, 0.0, 3.5});

    gpr::Observation init_obs;
    gpr::Observation init_mid;
    init_mid.R = config.positions;
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();
    dimer.initialize(params, init_obs, init_mid, orient, config);
    auto* model = dimer.getGPRModel();
    ASSERT_NE(model, nullptr);

    std::vector<Eigen::VectorXd> calls;
    std::vector<double> call_energies;
    auto potential = recordingOracle(calls, call_energies);
    dimer.execute(potential);
    ASSERT_FALSE(calls.empty());
    const auto energy_zero = dimer.getEnergyZeroLevel();
    ASSERT_EQ(energy_zero.size(), 1);
    ASSERT_GT(std::abs(energy_zero(0, 0)), 1.0);

    gpr::Observation training;
    training.R = dimer.getMidPointCoordForAllObservationPointsRef();
    training.E = dimer.getEnergyForAllObservationPointsRef();
    training.G = dimer.getGradientForAllObservationPointsRef();
    ASSERT_GT(training.R.rows(), 0);
    if (!model->isDecomposedSuccessfully()) {
        model->getSexpAtCovarianceFunction().setMagnSigma2(1.0);
        model->updateModelWithFullData(training);
    }
    ASSERT_TRUE(model->isDecomposedSuccessfully());

    gpr::Observation query;
    query.R = training.R.topRows(1);
    model->calculatePotentialDispatched(query);
    ASSERT_GT(query.E.size(), 0);
    ASSERT_GT(query.G.size(), 0);
    ASSERT_TRUE(query.E.allFinite()) << query.E;
    ASSERT_TRUE(query.G.allFinite()) << query.G;
    const gpr::FieldMatrixd energy = query.E;
    const gpr::Coord forces = query.G;
    const double relative_mean = model->outputMean();

    const auto directory =
        std::filesystem::path(::testing::TempDir()) / "gprd-live-prediction";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    dimer_seed = {};
    dimer_seed.state_dir = directory.string();
    reportDimerSearch(dimer, false);

    gpr::Observation again;
    again.R = query.R;
    model->calculatePotentialDispatched(again);
    ASSERT_EQ(again.E.rows(), energy.rows());
    ASSERT_EQ(again.E.cols(), energy.cols());
    ASSERT_EQ(again.G.rows(), forces.rows());
    ASSERT_EQ(again.G.cols(), forces.cols());
    ASSERT_TRUE(again.E.allFinite()) << again.E;
    ASSERT_TRUE(again.G.allFinite()) << again.G;
    EXPECT_EQ(
        std::memcmp(again.E.data(), energy.data(),
                    static_cast<std::size_t>(energy.size()) * sizeof(double)),
        0);
    EXPECT_EQ(
        std::memcmp(again.G.data(), forces.data(),
                    static_cast<std::size_t>(forces.size()) * sizeof(double)),
        0);
    EXPECT_EQ(model->outputMean(), relative_mean);

    const auto loaded =
        gpr::io::loadTrainedGpState((directory / "gp-state.npz").string());
    EXPECT_NEAR(loaded.output_mean, relative_mean + energy_zero(0, 0), 1e-8);
}

#ifdef USE_CAPNP
TEST(GprdCliTest, TomlGpInitSeedsTheDimer)
{
    const auto directory =
        std::filesystem::path(::testing::TempDir()) / "gprd-toml-gp-init";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto state = directory / "gp-state.npz";
    const auto geometry = directory / "pos.con";
    const auto config = directory / "dimer.toml";
    std::ofstream(geometry) << "Toml gp_init\n0\n30 30 30\n90 90 90\n0 0\n"
                               "0 0 0\n2\n1 1\n12.011 1.008\nC\n"
                               "Coordinates of Component 1\n0 0 0 0 0\nH\n"
                               "Coordinates of Component 2\n1.3 0 0 0 1\n";

    gpr::AtomsConfiguration atoms;
    atoms.positions.resize(1, 6);
    atoms.positions << 0.0, 0.0, 0.0, 1.3, 0.0, 0.0;
    atoms.atomicNrs = gpr::FieldMatrixi::Ones(1, 2);
    atoms.type = gpr::FieldMatrixIdx::Zero(1, 2);
    atoms.is_frozen = gpr::FieldMatrixU8::Zero(1, 2);
    atoms.atoms_mov.positions = atoms.positions;
    atoms.atoms_mov.type = atoms.type;
    atoms.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    atoms.n_pt = 1;
    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 2.0;
    parameters.constSigma2.value = 0.3;
    parameters.sigma2.value = 0.1;
    parameters.gp_sigma2.value = 0.1;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, atoms);
    model.getSexpAtCovarianceFunction().setMagnSigma2(2.0);
    model.getLikGaussian().setSigma2(0.1);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.4);
    model.markHyperparametersFitted();
    gpr::Observation rows;
    rows.R.resize(1, 6);
    rows.R << 0.0, 0.0, 0.0, 1.3, 0.0, 0.0;
    rows.E.resize(1, 1);
    rows.E << -2.5;
    rows.G.resize(1, 6);
    rows.G.setConstant(0.01);
    gpr::io::saveTrainedGpState(state.string(), model, rows, atoms);
    std::ofstream(config)
        << "[oracle]\npotential = \"lj\"\n\n[run]\ngp_init = \""
        << state.string() << "\"\n";

    const std::string config_string = config.string();
    const std::string geometry_string = geometry.string();
    std::array<char*, 5> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>(geometry_string.c_str()),
        const_cast<char*>("--config"),
        const_cast<char*>(config_string.c_str()),
    };
    const auto cli = parseCli(static_cast<int>(argv.size()), argv.data());
    EXPECT_EQ(cli.gp_init, state.string());

    atmd::AtomicDimer dimer;
    gpr::InputParameters dimer_parameters = shortDimerParameters();
    dimer_seed = {};
    setUpProblemFromCon(geometry_string.c_str(), nullptr, nullptr, dimer,
                        dimer_parameters, nullptr, nullptr, nullptr, nullptr,
                        false, false, nullptr, -1, false,
                        cli.gp_init.empty() ? nullptr : cli.gp_init.c_str());
    EXPECT_TRUE(dimer_seed.seeded) << cli.gp_init;
    EXPECT_EQ(dimer_seed.prior, 1) << cli.gp_init;
    ASSERT_EQ(dimer.getEnergyForAllObservationPointsRef().rows(), 1);
    EXPECT_DOUBLE_EQ(dimer.getEnergyForAllObservationPointsRef()(0, 0), -2.5);
}

TEST(GprdCliTest, NonFiniteGpStateRowIsRefused)
{
    const auto directory =
        std::filesystem::path(::testing::TempDir()) / "gprd-nonfinite-seed";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto state = directory / "gp-state.npz";
    const auto geometry = directory / "pos.con";
    std::ofstream(geometry) << "Non-finite seed\n0\n30 30 30\n90 90 90\n0 0\n"
                               "0 0 0\n2\n1 1\n12.011 1.008\nC\n"
                               "Coordinates of Component 1\n0 0 0 0 0\nH\n"
                               "Coordinates of Component 2\n1.3 0 0 0 1\n";

    gpr::AtomsConfiguration atoms;
    atoms.positions.resize(1, 6);
    atoms.positions << 0.0, 0.0, 0.0, 1.3, 0.0, 0.0;
    atoms.atomicNrs = gpr::FieldMatrixi::Ones(1, 2);
    atoms.type = gpr::FieldMatrixIdx::Zero(1, 2);
    atoms.is_frozen = gpr::FieldMatrixU8::Zero(1, 2);
    atoms.atoms_mov.positions = atoms.positions;
    atoms.atoms_mov.type = atoms.type;
    atoms.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    atoms.n_pt = 1;
    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 2.0;
    parameters.constSigma2.value = 0.3;
    parameters.sigma2.value = 0.1;
    parameters.gp_sigma2.value = 0.1;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, atoms);
    model.getSexpAtCovarianceFunction().setMagnSigma2(2.0);
    model.getLikGaussian().setSigma2(0.1);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.4);
    model.markHyperparametersFitted();
    gpr::Observation rows;
    rows.R.resize(1, 6);
    rows.R << 0.0, 0.0, 0.0, 1.3, 0.0, 0.0;
    rows.E.resize(1, 1);
    rows.E << std::numeric_limits<double>::quiet_NaN();
    rows.G.resize(1, 6);
    rows.G.setConstant(0.01);
    gpr::io::saveTrainedGpState(state.string(), model, rows, atoms);

    atmd::AtomicDimer dimer;
    gpr::InputParameters dimer_parameters = shortDimerParameters();
    dimer_seed = {};
    bool refused = false;
    try {
        setUpProblemFromCon(geometry.string().c_str(), nullptr, nullptr, dimer,
                            dimer_parameters, nullptr, nullptr, nullptr,
                            nullptr, false, false, nullptr, -1, false,
                            state.string().c_str());
    } catch (const std::runtime_error& error) {
        refused =
            std::string(error.what()).find("non-finite") != std::string::npos;
    }
    EXPECT_TRUE(refused);
    EXPECT_FALSE(dimer_seed.seeded);
}
#endif  // USE_CAPNP

// A frozen atom between two moving atoms. gprd packs the search to the
// moving coordinates. A gp-state table that already holds every atom is
// sliced the same way; a moving-width table is unchanged; any other width
// is still refused.
TEST(GprdCliTest, FullFrameDimerSeedSlicesToMovingColumns)
{
    const auto directory =
        std::filesystem::path(::testing::TempDir()) / "gprd-full-frame-seed";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto geometry = directory / "pos.con";
    std::ofstream(geometry)
        << "Full frame seed\n0\n30 30 30\n90 90 90\n0 0\n"
           "0 0 0\n3\n1 1 1\n1.008 12.011 1.008\nH\n"
           "Coordinates of Component 1\n1.0 2.0 3.0 0 0\nC\n"
           "Coordinates of Component 2\n9.0 9.0 9.0 1 1\nH\n"
           "Coordinates of Component 3\n4.0 5.0 6.0 0 2\n";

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
    gpr::InputParameters model_parameters;
    model_parameters.magnSigma2.value = 2.0;
    model_parameters.constSigma2.value = 0.3;
    model_parameters.sigma2.value = 0.1;
    model_parameters.gp_sigma2.value = 0.1;
    gpr::GaussianProcessRegression model;
    model.initialize(model_parameters, atoms);
    model.getSexpAtCovarianceFunction().setMagnSigma2(2.0);
    model.getLikGaussian().setSigma2(0.1);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.4);
    model.markHyperparametersFitted();

    const auto save = [&](const gpr::Observation& rows, const char* name) {
        const auto path = directory / name;
        gpr::io::saveTrainedGpState(path.string(), model, rows, atoms);
        return path;
    };
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    gpr::Observation full;
    full.R.resize(2, 9);
    full.G.resize(2, 9);
    full.E.resize(2, 1);
    full.R.row(0) << 1.0, 2.0, 3.0, nan, nan, nan, 4.0, 5.0, 6.0;
    full.G.row(0) << 0.1, 0.2, 0.3, nan, nan, nan, 0.4, 0.5, 0.6;
    full.E(0, 0) = -1.5;
    full.R.row(1) << 7.0, 8.0, 9.0, 0.0, 0.0, 0.0, 10.0, 11.0, 12.0;
    full.G.row(1) << -0.1, -0.2, -0.3, 1.0, 1.0, 1.0, -0.4, -0.5, -0.6;
    full.E(1, 0) = 2.25;
    const auto full_path = save(full, "full.npz");

    const auto load = [&](const std::filesystem::path& state,
                          atmd::AtomicDimer& dimer) {
        gpr::InputParameters parameters = shortDimerParameters();
        dimer_seed = {};
        setUpProblemFromCon(geometry.string().c_str(), nullptr, nullptr, dimer,
                            parameters, nullptr, nullptr, nullptr, nullptr,
                            false, false, nullptr, -1, false,
                            state.string().c_str());
    };

    atmd::AtomicDimer dimer;
    try {
        load(full_path, dimer);
    } catch (const std::exception& error) {
        FAIL() << error.what();
    }
    ASSERT_EQ(dimer.atoms_config.is_frozen.size(), 3);
    EXPECT_EQ(dimer.atoms_config.is_frozen(0, 0), MOVING_ATOM);
    EXPECT_EQ(dimer.atoms_config.is_frozen(0, 1), FROZEN_ATOM);
    EXPECT_EQ(dimer.atoms_config.is_frozen(0, 2), MOVING_ATOM);
    EXPECT_TRUE(dimer_seed.seeded);
    EXPECT_EQ(dimer_seed.prior, 2);
    const auto& positions = dimer.getMidPointCoordForAllObservationPointsRef();
    const auto& gradients = dimer.getGradientForAllObservationPointsRef();
    const auto& energies = dimer.getEnergyForAllObservationPointsRef();
    ASSERT_EQ(positions.rows(), 2);
    ASSERT_EQ(positions.cols(), 6);
    ASSERT_EQ(gradients.cols(), 6);
    const double expect_r0[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const double expect_g0[] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    const double expect_r1[] = {7.0, 8.0, 9.0, 10.0, 11.0, 12.0};
    const double expect_g1[] = {-0.1, -0.2, -0.3, -0.4, -0.5, -0.6};
    for (int column = 0; column < 6; ++column) {
        EXPECT_DOUBLE_EQ(positions(0, column), expect_r0[column]);
        EXPECT_DOUBLE_EQ(gradients(0, column), expect_g0[column]);
        EXPECT_DOUBLE_EQ(positions(1, column), expect_r1[column]);
        EXPECT_DOUBLE_EQ(gradients(1, column), expect_g1[column]);
    }
    EXPECT_DOUBLE_EQ(energies(0, 0), -1.5);
    EXPECT_DOUBLE_EQ(energies(1, 0), 2.25);

    gpr::Observation packed;
    packed.R.resize(1, 6);
    packed.E.resize(1, 1);
    packed.G.resize(1, 6);
    packed.R << 11.0, 12.0, 13.0, 14.0, 15.0, 16.0;
    packed.G << 0.01, 0.02, 0.03, 0.04, 0.05, 0.06;
    packed.E(0, 0) = 3.5;
    atmd::AtomicDimer kept;
    ASSERT_NO_THROW(load(save(packed, "packed.npz"), kept));
    const auto& kept_positions =
        kept.getMidPointCoordForAllObservationPointsRef();
    ASSERT_EQ(kept_positions.cols(), 6);
    EXPECT_DOUBLE_EQ(kept_positions(0, 0), 11.0);
    EXPECT_DOUBLE_EQ(kept_positions(0, 5), 16.0);

    auto refuses = [&](const gpr::Observation& rows, const char* name,
                       const char* expected) {
        atmd::AtomicDimer other;
        bool refused = false;
        try {
            load(save(rows, name), other);
        } catch (const std::runtime_error& error) {
            refused =
                std::string(error.what()).find(expected) != std::string::npos;
        }
        EXPECT_TRUE(refused) << expected;
        EXPECT_FALSE(dimer_seed.seeded);
    };

    gpr::Observation wrong_width;
    wrong_width.R.resize(1, 4);
    wrong_width.E.resize(1, 1);
    wrong_width.G.resize(1, 4);
    wrong_width.R.setZero();
    wrong_width.G.setZero();
    wrong_width.E.setZero();
    refuses(wrong_width, "wrong.npz", "coordinates do not match");

    gpr::Observation moving_nan;
    moving_nan.R.resize(1, 9);
    moving_nan.E.resize(1, 1);
    moving_nan.G.resize(1, 9);
    moving_nan.R.setZero();
    moving_nan.G.setZero();
    moving_nan.E.setZero();
    moving_nan.R(0, 0) = nan;
    refuses(moving_nan, "moving-nan.npz", "non-finite");
}

TEST(GprdCliTest, NoCiteFlagIsParsedAndSuppressesCitations)
{
    std::array<char*, 4> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--no-cite"),
    };
    const auto default_cli = parseCli(3, argv.data());
    EXPECT_FALSE(default_cli.no_cite);

    const auto silent_cli = parseCli(4, argv.data());
    EXPECT_TRUE(silent_cli.no_cite);

    gpr::cite::please_cite(gpr::cite::CiteKey::GprDimer);
    std::ostringstream suppressed;
    gpr::cite::emit_citations(suppressed, {}, silent_cli.no_cite);
    EXPECT_TRUE(suppressed.str().empty());

    if (!gpr::cite::Registry::is_suppressed(false)) {
        std::ostringstream emitted;
        gpr::cite::emit_citations(emitted, {}, default_cli.no_cite);
        EXPECT_NE(emitted.str().find("--no-cite"), std::string::npos);
        EXPECT_NE(emitted.str().find("GPRIDGE_NO_CITE=1"), std::string::npos);
    }
}

namespace {

struct NamedRgminMethod {
    const char* name;
    rgmin_method_t method;
};

constexpr NamedRgminMethod kAdmittedRgminMethods[] = {
    {"lbfgs", RGMIN_LBFGS},
    {"bfgs", RGMIN_BFGS},
    {"sr1", RGMIN_SR1},
    {"sr2", RGMIN_SR2},
    {"steepest", RGMIN_STEEPEST},
    {"adam", RGMIN_ADAM},
    {"bb", RGMIN_BB},
    {"fire", RGMIN_FIRE},
    {"fire2", RGMIN_FIRE2},
    {"dogleg", RGMIN_DOGLEG},
    {"polak_ribiere", RGMIN_POLAK_RIBIERE},
    {"fletcher_reeves", RGMIN_FLETCHER_REEVES},
    {"hestenes_stiefel", RGMIN_HESTENES_STIEFEL},
    {"dai_yuan", RGMIN_DAI_YUAN},
    {"conjugate_descent", RGMIN_CONJUGATE_DESCENT},
    {"hager_zhang", RGMIN_HAGER_ZHANG},
    {"liu_storey", RGMIN_LIU_STOREY},
    {"fr_pr", RGMIN_FR_PR},
};

void expectAdmittedRgminMethod(std::string_view name, rgmin_method_t expected)
{
    const rgmin_method_t sentinel =
        expected == RGMIN_LBFGS ? RGMIN_BFGS : RGMIN_LBFGS;
    rgmin_method_t out = sentinel;
    EXPECT_TRUE(rgminMethodFromArg(name, out)) << std::string(name);
    EXPECT_EQ(out, expected) << std::string(name);
}

void expectRefusedRgminMethod(std::string_view name)
{
    rgmin_method_t out = RGMIN_FIRE2;
    EXPECT_FALSE(rgminMethodFromArg(name, out)) << std::string(name);
    EXPECT_EQ(out, RGMIN_FIRE2) << std::string(name);
}

}  // namespace

TEST(GprdCliTest, RgminMethodAdmitsEachKnownSpelling)
{
    static_assert(std::size(kAdmittedRgminMethods) == 18);
    for (const auto& entry: kAdmittedRgminMethods)
        expectAdmittedRgminMethod(entry.name, entry.method);
}

TEST(GprdCliTest, RgminMethodAcceptsAliasesAndFolding)
{
    const NamedRgminMethod aliases[] = {
        {"sd", RGMIN_STEEPEST},         {"steepest_descent", RGMIN_STEEPEST},
        {"cg", RGMIN_POLAK_RIBIERE},    {"pr", RGMIN_POLAK_RIBIERE},
        {"fr", RGMIN_FLETCHER_REEVES},  {"hs", RGMIN_HESTENES_STIEFEL},
        {"dy", RGMIN_DAI_YUAN},         {"cd", RGMIN_CONJUGATE_DESCENT},
        {"hz", RGMIN_HAGER_ZHANG},      {"ls", RGMIN_LIU_STOREY},
        {"barzilai_borwein", RGMIN_BB},
    };
    for (const auto& entry: aliases)
        expectAdmittedRgminMethod(entry.name, entry.method);
    for (const auto& entry: kAdmittedRgminMethods) {
        std::string upper = entry.name;
        std::string hyphen = entry.name;
        std::string spaced = entry.name;
        for (char& ch: upper) {
            ch =
                static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        }
        for (char& ch: hyphen) {
            if (ch == '_') ch = '-';
        }
        for (char& ch: spaced) {
            if (ch == '_') ch = ' ';
        }
        expectAdmittedRgminMethod(upper, entry.method);
        expectAdmittedRgminMethod(hyphen, entry.method);
        expectAdmittedRgminMethod(spaced, entry.method);
    }
}

TEST(GprdCliTest, RgminMethodRefusesPsoNewtonRfoAndUnknown)
{
    for (const char* name:
         {"pso", "PSO", "newton", "rfo", "Newton", "RFO", "not-a-method", ""}) {
        expectRefusedRgminMethod(name);
    }
    expectRefusedRgminMethod("pr-plus");
    atmd::AtomicDimer dimer;
    auto* gp = dimer.getGPRModel();
    ASSERT_NE(gp, nullptr);
    gp->setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::SCG);
    CliArgs cli;
    cli.hyperparameter_mode = "rgmin:pso";
    try {
        applyHyperparameterMode(cli, dimer);
        FAIL() << "pso was accepted";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()),
                  "unknown rgmin method in --hyperparameter-mode: pso");
    }
    EXPECT_EQ(gp->getHyperparameterOptimizationMode(),
              gpr::HyperparameterOptimizationMode::SCG);
    cli.hyperparameter_mode = "rgmin:newton";
    EXPECT_THROW(applyHyperparameterMode(cli, dimer), std::runtime_error);
    cli.hyperparameter_mode = std::string("rgmin:lbfgs\0x", 13);
    EXPECT_THROW(applyHyperparameterMode(cli, dimer), std::runtime_error);
    cli.hyperparameter_mode = "RGMIN:lbfgs";
    EXPECT_THROW(applyHyperparameterMode(cli, dimer), std::invalid_argument);
    EXPECT_EQ(gp->getHyperparameterOptimizationMode(),
              gpr::HyperparameterOptimizationMode::SCG);
    cli.hyperparameter_mode = "rgmin:sd";
    applyHyperparameterMode(cli, dimer);
    EXPECT_EQ(gp->getHyperparameterOptimizationMode(),
              gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    cli.hyperparameter_mode = "scg";
    applyHyperparameterMode(cli, dimer);
    EXPECT_EQ(gp->getHyperparameterOptimizationMode(),
              gpr::HyperparameterOptimizationMode::SCG);
}

TEST(GprdCliTest, RgminMethodHonorsViewLengthAndRefusesNul)
{
    const char raw[] = {'l', 'b', 'f', 'g', 's', 'X', 'X'};
    expectAdmittedRgminMethod(std::string_view(raw, 5), RGMIN_LBFGS);
    const char embedded[] = {'l', 'b', 'f', 'g', 's', '\0', 'x'};
    expectRefusedRgminMethod(std::string_view(embedded, 7));
    std::string text("lbfgs");
    text.push_back('\0');
    text.push_back('x');
    expectRefusedRgminMethod(text);
}

namespace {

struct PresetAtom {
    const char* symbol;
    double mass;
    int frozen;
};

std::filesystem::path writePresetGeometry(const std::filesystem::path& dir,
                                          const std::vector<PresetAtom>& atoms)
{
    const auto path = dir / "pos.con";
    std::ofstream out(path);
    out << "otgpd preset geometry\n0\n30 30 30\n90 90 90\n0 0\n0 0 0\n"
        << atoms.size() << '\n';
    for (std::size_t i = 0; i < atoms.size(); ++i) {
        if (i) out << ' ';
        out << '1';
    }
    out << '\n';
    for (std::size_t i = 0; i < atoms.size(); ++i) {
        if (i) out << ' ';
        out << atoms[i].mass;
    }
    out << '\n';
    for (std::size_t i = 0; i < atoms.size(); ++i) {
        out << atoms[i].symbol << "\nCoordinates of Component " << (i + 1)
            << '\n'
            << (0.4 * static_cast<double>(i)) << " 0 0 " << atoms[i].frozen
            << ' ' << (i + 1) << '\n';
    }
    return path;
}

CliArgs parsePresetArgs(const std::vector<std::string>& flags)
{
    std::vector<std::string> storage;
    storage.reserve(flags.size() + 1);
    storage.emplace_back("gprd");
    storage.insert(storage.end(), flags.begin(), flags.end());
    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (auto& word: storage)
        argv.push_back(word.data());
    return parseCli(static_cast<int>(argv.size()), argv.data());
}

void loadPreset(const std::filesystem::path& geometry, CliArgs& cli,
                gpr::InputParameters& parameters, atmd::AtomicDimer& dimer)
{
    gpr::CanonicalDimerDefaultOptions defaults =
        gpr::gprdUnflaggedDimerOptions();
    defaults.report_level = cli.report_level;
    defaults.actdist_fro = cli.actdist_fro;
    defaults.evict_frozen = cli.evict_frozen ? 1 : 0;
    defaults.nn_frozen = cli.nn_frozen;
    defaults.nn_auto = cli.nn_auto ? 1 : 0;
    gpr::applyGprdDimerDefaults(parameters, defaults);
    if (cli.preset == "otgpd") applyOtgpdParameters(parameters);
    setUpProblemFromCon(
        geometry.c_str(), nullptr, nullptr, dimer, parameters, nullptr, nullptr,
        nullptr, nullptr, false, false,
        cli.curvature_mode.empty() ? nullptr : cli.curvature_mode.c_str(),
        cli.report_level_provided ? cli.report_level : -1, false, nullptr,
        cli.max_outer_iterations, cli.preset == "otgpd");
    applyGpCliOptions(cli, dimer);
    applyDimerCliOptions(cli, dimer);
}

void expectCampaignValues(const CliArgs& cli,
                          const gpr::InputParameters& parameters,
                          atmd::AtomicDimer& dimer, double prior_nu)
{
    EXPECT_EQ(cli.preset, "otgpd");
    EXPECT_EQ(cli.model_profile, "gprd_zbl");
    EXPECT_FALSE(cli.use_hssvd);
    EXPECT_EQ(cli.gp_max_observations, 0);
    EXPECT_FALSE(cli.dimer_index_recovery);
    EXPECT_FALSE(cli.principled_nugget);
    EXPECT_FALSE(cli.ls_prior);
    EXPECT_FALSE(cli.subset_failure_escalation);
    EXPECT_TRUE(dimer.otgpdSearch());
    EXPECT_TRUE(cli.hyperparameter_mode.empty());

    EXPECT_DOUBLE_EQ(parameters.dimer_sep.value, 0.01);
    EXPECT_EQ(parameters.method_rot.value, "LBFGS_alg");
    EXPECT_EQ(parameters.method_trans.value, "LBFGS_alg");
    EXPECT_DOUBLE_EQ(parameters.param_trans.value[0], 0.1);
    EXPECT_DOUBLE_EQ(parameters.param_trans.value[1], 0.05);
    EXPECT_DOUBLE_EQ(parameters.rotation_removal_projection_threshold.value,
                     50000.0);
    EXPECT_DOUBLE_EQ(parameters.actdist_fro.value, 30.3);
    EXPECT_DOUBLE_EQ(parameters.T_dimer.value, 0.01);
    EXPECT_EQ(parameters.convergence_force_norm.value, 0);
    EXPECT_DOUBLE_EQ(parameters.T_anglerot_init.value, 0.0873);
    EXPECT_EQ(parameters.num_iter_initrot.value, 6);
    EXPECT_DOUBLE_EQ(parameters.T_anglerot_gp.value, 0.1);
    EXPECT_EQ(parameters.num_iter_rot_gp.value, 10);
    EXPECT_EQ(parameters.divisor_T_dimer_gp.value, 10);
    EXPECT_DOUBLE_EQ(parameters.disp_max.value, 0.5);
    EXPECT_DOUBLE_EQ(parameters.ratio_at_limit.value, 2.0 / 3.0);
    EXPECT_EQ(parameters.num_bigiter.value, 300);
    EXPECT_EQ(parameters.num_iter.value, 200);
    EXPECT_EQ(parameters.islarge_num_iter.value, 1);
    EXPECT_EQ(parameters.eval_image1.value, 0);
    EXPECT_EQ(parameters.initrot_nogp.value, 0);
    EXPECT_FALSE(parameters.use_prune.value);
    EXPECT_DOUBLE_EQ(parameters.gp_sigma2.value, 1e-7);
    EXPECT_DOUBLE_EQ(parameters.sigma2.value, 1e-5);
    EXPECT_DOUBLE_EQ(parameters.jitter_sigma2.value, 0.0);
    EXPECT_DOUBLE_EQ(parameters.prior_mu.value, 0.0);
    EXPECT_DOUBLE_EQ(parameters.prior_nu.value, prior_nu);
    EXPECT_DOUBLE_EQ(parameters.prior_s2.value, 1.0);
    EXPECT_EQ(parameters.optimization_alg.value, "SCG_opt");
    EXPECT_EQ(parameters.max_iter.value, 400);
    EXPECT_DOUBLE_EQ(parameters.tolerance_func.value, 1e-2);
    EXPECT_DOUBLE_EQ(parameters.tolerance_sol.value, 1e-2);
    EXPECT_DOUBLE_EQ(parameters.lambda.value, 100.0);
    EXPECT_DOUBLE_EQ(parameters.lambda_limit.value, 1e16);
    EXPECT_EQ(parameters.es_dist_metric.value, DistanceMetricType::EMD);
    EXPECT_DOUBLE_EQ(parameters.es_threshold.value, 0.4);
    EXPECT_TRUE(parameters.es_use_adaptive_threshold.value);
    EXPECT_DOUBLE_EQ(parameters.es_t_min.value, 0.15);
    EXPECT_DOUBLE_EQ(parameters.es_delta_explore.value, 0.35);
    EXPECT_EQ(parameters.es_half_life.value, 50);
    EXPECT_DOUBLE_EQ(parameters.es_adaptive_A.value, 1.3);
    EXPECT_DOUBLE_EQ(parameters.es_adaptive_floor.value, 0.25);
    EXPECT_EQ(parameters.fps_metric.value, DistanceMetricType::EMD);
    EXPECT_EQ(parameters.fps_history.value, 10);

    EXPECT_DOUBLE_EQ(dimer.getConvergenceForce(), 0.01);
    EXPECT_FALSE(dimer.getEvaluateImage1EachPhase());
    EXPECT_EQ(dimer.maxObservations(), 0);
    EXPECT_FALSE(dimer.measuredIndexRecoveryEnabled());
    auto* gp = dimer.getGPRModel();
    ASSERT_NE(gp, nullptr);
    EXPECT_EQ(gp->getModelProfile(), gpr::GPModelProfile::GPRD_ZBL);
    EXPECT_FALSE(gp->getHssvdBackend());
    EXPECT_EQ(gp->getHyperparameterOptimizationMode(),
              gpr::HyperparameterOptimizationMode::SCG);
    EXPECT_EQ(gp->getHyperparameterObjectiveMode(),
              gpr::HyperparameterObjectiveMode::NLML);
    EXPECT_FALSE(gp->activePosteriorRefitsEnabled());
    EXPECT_DOUBLE_EQ(gp->getSigma2(), 1e-7);
    EXPECT_DOUBLE_EQ(gp->getLikGaussian().getSigma2(), 1e-5);
    EXPECT_DOUBLE_EQ(
        gp->getSexpAtCovarianceFunction().getPriorParametersSqrtt().getNu(),
        prior_nu);
    EXPECT_EQ(gp->getOptimizationSubsetHistory(), 10);
    EXPECT_FALSE(gp->getPrincipledNugget());
    EXPECT_FALSE(gp->subsetFailureEscalation());
    EXPECT_FALSE(gp->getUseLsPrior());
    EXPECT_TRUE(gp->otgpdFit());
    EXPECT_FALSE(gp->getFitStepStop());
    EXPECT_FALSE(gp->getObjectiveStationaritySkipAuto());
    EXPECT_DOUBLE_EQ(gp->getLengthscaleFloor(), 0.0);
}

std::string presetError(const std::vector<std::string>& flags)
{
    try {
        parsePresetArgs(flags);
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return {};
}

}  // namespace

TEST(GprdCliTest, OtgpdPresetInstallsTheCampaign)
{
    gpr_test::TemporaryDirectory dir("otgpd-campaign");
    const auto geometry = writePresetGeometry(dir.path(), {{"H", 1.008, 0}});
    auto cli =
        parsePresetArgs({"--preset", "otgpd", "--pos", geometry.string()});
    gpr::InputParameters parameters;
    atmd::AtomicDimer dimer;
    loadPreset(geometry, cli, parameters, dimer);
    expectCampaignValues(cli, parameters, dimer, 28.0);
}

TEST(GprdCliTest, OtgpdPresetPriorNuCountsMovingElements)
{
    gpr_test::TemporaryDirectory dir("otgpd-nu");
    auto expect_nu = [&](const std::vector<PresetAtom>& atoms, double nu) {
        const auto geometry = writePresetGeometry(dir.path(), atoms);
        auto cli =
            parsePresetArgs({"--preset", "otgpd", "--pos", geometry.string()});
        gpr::InputParameters parameters;
        atmd::AtomicDimer dimer;
        loadPreset(geometry, cli, parameters, dimer);
        EXPECT_DOUBLE_EQ(parameters.prior_nu.value, nu);
        auto* gp = dimer.getGPRModel();
        ASSERT_NE(gp, nullptr);
        EXPECT_DOUBLE_EQ(
            gp->getSexpAtCovarianceFunction().getPriorParametersSqrtt().getNu(),
            nu);
    };
    expect_nu({{"H", 1.008, 0}}, 28.0);
    expect_nu({{"H", 1.008, 0}, {"Cu", 63.546, 1}, {"O", 15.999, 0}}, 28.0);
    expect_nu({{"H", 1.008, 0},
               {"He", 4.003, 0},
               {"Li", 6.941, 0},
               {"Be", 9.012, 0},
               {"Cu", 63.546, 1}},
              28.0);
    expect_nu({{"H", 1.008, 0},
               {"He", 4.003, 0},
               {"Li", 6.941, 0},
               {"Be", 9.012, 0},
               {"B", 10.81, 0}},
              32.0);
    expect_nu({{"H", 1.008, 0},
               {"He", 4.003, 0},
               {"Li", 6.941, 0},
               {"Be", 9.012, 0},
               {"B", 10.81, 0},
               {"Cu", 63.546, 1}},
              32.0);
}

TEST(GprdCliTest, OtgpdPresetExplicitFlagsWinInEitherOrder)
{
    gpr_test::TemporaryDirectory dir("otgpd-order");
    const auto geometry = writePresetGeometry(dir.path(), {{"Ne", 20.180, 0}});
    const std::vector<std::string> flags = {
        "--gp-hssvd",
        "false",
        "--gp-model-profile",
        "gprd_zbl",
        "--principled-nugget",
        "false",
        "--converged-force",
        "0.2",
        "--max-outer-iterations",
        "25",
        "--actdist-fro",
        "12.5",
        "--report-level",
        "0",
        "--convergence-force-norm",
        "linf",
        "--hyperparameter-mode",
        "scg",
        "--curvature-mode",
        "exact",
        "--profile-energy-split",
        "true",
        "--profile-gradient-split",
        "false",
        "--gp-pair-cutoff",
        "0",
        "--gp-seed-noise",
        "destination",
        "--secant-seed-curvature",
        "false",
        "--dimer-hssvd-analytic-curvature",
        "false",
        "--dimer-imspe-soft-threshold",
        "0",
    };
    std::vector<std::string> preset_first = {"--preset", "otgpd", "--pos",
                                             geometry.string()};
    preset_first.insert(preset_first.end(), flags.begin(), flags.end());
    std::vector<std::string> preset_last = {"--pos", geometry.string()};
    preset_last.insert(preset_last.end(), flags.begin(), flags.end());
    preset_last.push_back("--preset");
    preset_last.push_back("otgpd");

    for (const auto& order: {preset_first, preset_last}) {
        auto cli = parsePresetArgs(order);
        gpr::InputParameters parameters;
        atmd::AtomicDimer dimer;
        loadPreset(geometry, cli, parameters, dimer);

        EXPECT_EQ(cli.report_level, 0);
        EXPECT_TRUE(cli.report_level_provided);
        EXPECT_DOUBLE_EQ(parameters.actdist_fro.value, 12.5);
        EXPECT_EQ(parameters.num_bigiter.value, 25);
        const Eigen::RowVector3d gradient(3.0, 4.0, 0.0);
        EXPECT_DOUBLE_EQ(
            dimer.convergenceForceNorm(Eigen::RowVectorXd(), gradient), 4.0);
        EXPECT_EQ(parameters.report_level.value, 0);
        EXPECT_DOUBLE_EQ(parameters.gp_sigma2.value, 1e-7);
        EXPECT_DOUBLE_EQ(parameters.prior_nu.value, 28.0);
        EXPECT_DOUBLE_EQ(dimer.getConvergenceForce(), 0.2);
        auto* gp = dimer.getGPRModel();
        ASSERT_NE(gp, nullptr);
        EXPECT_TRUE(gp->otgpdFit());
        EXPECT_FALSE(gp->getFitStepStop());
        EXPECT_FALSE(gp->getObjectiveStationaritySkipAuto());
        EXPECT_EQ(gp->getHyperparameterOptimizationMode(),
                  gpr::HyperparameterOptimizationMode::SCG);
        EXPECT_EQ(parameters.curvature_mode.value, "exact");
        EXPECT_TRUE(cli.profile_energy_split);
        EXPECT_FALSE(cli.profile_gradient_split);
        EXPECT_TRUE(gp->getProfileEnergySplit());
        EXPECT_FALSE(gp->getProfileGradientSplit());
        EXPECT_DOUBLE_EQ(cli.gp_pair_cutoff, 0.0);
    }
}

TEST(GprdCliTest, OtgpdPresetRejectsFlagsThatChangeTheMethod)
{
    const std::vector<std::vector<std::string>> conflicts = {
        {"--gp-hssvd", "true"},
        {"--gp-model-profile", "extended"},
        {"--gp-max-observations", "128"},
        {"--dimer-index-recovery", "true"},
        {"--principled-nugget", "true"},
        {"--ls-prior", "true"},
        {"--gp-subset-failure-escalation", "true"},
        {"--gp-model-profile", "nope"},
        {"--hyperparameter-mode", "rgmin:lbfgs"},
        {"--hyperparameter-objective", "loo"},
        {"--hyperparameter-objective", "local-loo"},
        {"--uncertainty-mode", "laplace"},
        {"--curvature-mode", "finite_difference"},
        {"--gp-environment-types", "types.txt"},
        {"--gp-pair-cutoff", "2"},
        {"--secant-seed-curvature", "true"},
        {"--secant-hessian-consistency", "true"},
        {"--dimer-imspe-soft-threshold", "0.2"},
        {"--dimer-pre-oracle-emd-near-skip", "true"},
        {"--dimer-hssvd-analytic-curvature", "true"},
        {"--gp-seed-noise", "archive"},
        {"--gp-fit-warm-start"},
        {"--theta-shift-skip-auto", "true"},
        {"--gp-zbl-prior-mean", "true"},
        {"--gp-ff-prior-mean", "true"},
        {"--gp-init", "saved.gpr"},
        {"--restart", "saved.gpr"},
        {"--gp-seed-archive", "seeds"},
        {"--variance-accept-tau", "0.1"},
        {"--eval-image1-each-phase", "true"},
        {"--gp-map-warm-start", "true"},
        {"--gp-map-warm-start"},
        {"--gp-metric-kernel-only", "true"},
        {"--gp-ls-seed-chemical-floor", "true"},
        {"--gp-prior-mean-statistic", "max"},
        {"--gp-output-scale-floor", "true"},
        {"--dimer-project-rotations", "false"},
        {"--dimer-energy-floor", "1.5"},
    };
    for (const auto& conflict: conflicts) {
        for (const bool preset_first: {true, false}) {
            std::vector<std::string> flags;
            if (preset_first) {
                flags = {"--preset", "otgpd", "--pos", "pos.con"};
                flags.insert(flags.end(), conflict.begin(), conflict.end());
            } else {
                flags = {"--pos", "pos.con"};
                flags.insert(flags.end(), conflict.begin(), conflict.end());
                flags.push_back("--preset");
                flags.push_back("otgpd");
            }
            const auto error = presetError(flags);
            EXPECT_NE(error.find(conflict[0]), std::string::npos)
                << conflict[0];
            EXPECT_NE(error.find("--preset"), std::string::npos) << conflict[0];
        }
    }
}

TEST(GprdCliTest, ClassicProfileKeepsItsFitStopsWithoutThePreset)
{
    gpr_test::TemporaryDirectory dir("otgpd-classic");
    const auto geometry = writePresetGeometry(dir.path(), {{"H", 1.008, 0}});
    auto cli = parsePresetArgs(
        {"--pos", geometry.string(), "--gp-model-profile", "gprd_zbl"});
    gpr::InputParameters parameters;
    atmd::AtomicDimer dimer;
    loadPreset(geometry, cli, parameters, dimer);
    auto* gp = dimer.getGPRModel();
    ASSERT_NE(gp, nullptr);
    EXPECT_FALSE(gp->otgpdFit());
    EXPECT_TRUE(gp->getFitStepStop());
    EXPECT_TRUE(gp->getObjectiveStationaritySkipAuto());
    EXPECT_GT(gp->getLengthscaleFloor(), 0.0);
}

TEST(GprdCliTest, OtgpdPresetAcceptsFlagsThatMatchTheMethod)
{
    const std::vector<std::vector<std::string>> matching = {
        {"--gp-hssvd", "false"},
        {"--gp-model-profile", "gprd_zbl"},
        {"--gp-max-observations", "0"},
        {"--dimer-index-recovery", "false"},
        {"--principled-nugget", "false"},
        {"--ls-prior", "false"},
        {"--gp-subset-failure-escalation", "false"},
        {"--hyperparameter-mode", "scg"},
        {"--hyperparameter-objective", "nlml"},
        {"--uncertainty-mode", "map"},
        {"--gp-metric-kernel", "off"},
        {"--eval-image1-each-phase", "false"},
        {"--gp-map-warm-start", "false"},
        {"--gp-metric-kernel-only", "false"},
        {"--gp-ls-seed-chemical-floor", "false"},
        {"--gp-prior-mean-statistic", "mean"},
        {"--gp-output-scale-floor", "false"},
        {"--dimer-project-rotations", "true"},
    };
    for (const auto& match: matching) {
        for (const bool preset_first: {true, false}) {
            std::vector<std::string> flags;
            if (preset_first) {
                flags = {"--preset", "otgpd", "--pos", "pos.con"};
                flags.insert(flags.end(), match.begin(), match.end());
            } else {
                flags = {"--pos", "pos.con"};
                flags.insert(flags.end(), match.begin(), match.end());
                flags.push_back("--preset");
                flags.push_back("otgpd");
            }
            EXPECT_TRUE(presetError(flags).empty()) << match[0];
        }
    }
}

TEST(GprdCliTest, OtgpdPresetRejectsOtherValuesAndAMissingGeometry)
{
    const auto other = presetError({"--preset", "other", "--pos", "pos.con"});
    EXPECT_NE(other.find("--preset"), std::string::npos);
    EXPECT_NE(other.find("other"), std::string::npos);

    const auto folded = presetError({"--preset", "OTGPD", "--pos", "pos.con"});
    EXPECT_NE(folded.find("--preset"), std::string::npos);

    const auto missing = presetError({"--preset", "otgpd"});
    EXPECT_NE(missing.find("--preset"), std::string::npos);
    EXPECT_NE(missing.find("--pos"), std::string::npos);

    const auto with_config = presetError(
        {"--preset", "otgpd", "--config", "params.toml", "--pos", "pos.con"});
    EXPECT_NE(with_config.find("--preset"), std::string::npos);
    EXPECT_NE(with_config.find("--config"), std::string::npos);

    const auto config_first = presetError(
        {"--config", "params.toml", "--preset", "otgpd", "--pos", "pos.con"});
    EXPECT_NE(config_first.find("--preset"), std::string::npos);
    EXPECT_NE(config_first.find("--config"), std::string::npos);
}

TEST(GprdCliTest, OtgpdPresetLeavesAnUnflaggedRunAlone)
{
    gpr_test::TemporaryDirectory dir("otgpd-plain");
    const auto geometry =
        writePresetGeometry(dir.path(), {{"H", 1.008, 0}, {"O", 15.999, 0}});
    auto cli = parsePresetArgs({"--pos", geometry.string()});
    gpr::InputParameters parameters;
    atmd::AtomicDimer dimer;
    loadPreset(geometry, cli, parameters, dimer);

    EXPECT_TRUE(cli.preset.empty());
    EXPECT_FALSE(dimer.otgpdSearch());
    EXPECT_FALSE(dimer.getGPRModel()->otgpdFit());
    EXPECT_EQ(cli.model_profile, "extended");
    EXPECT_TRUE(cli.use_hssvd);
    EXPECT_EQ(cli.gp_max_observations, 128);
    EXPECT_TRUE(cli.dimer_index_recovery);
    EXPECT_TRUE(cli.principled_nugget);
    EXPECT_TRUE(cli.ls_prior);
    EXPECT_TRUE(cli.subset_failure_escalation);
    EXPECT_DOUBLE_EQ(parameters.T_dimer.value, 0.1);
    EXPECT_DOUBLE_EQ(parameters.actdist_fro.value, 30.3);
    EXPECT_DOUBLE_EQ(parameters.gp_sigma2.value, 1e-4);
    EXPECT_DOUBLE_EQ(parameters.sigma2.value, 1e-4);
    EXPECT_DOUBLE_EQ(parameters.jitter_sigma2.value, 1e-4);
    EXPECT_DOUBLE_EQ(parameters.prior_nu.value, 20.0);
    EXPECT_DOUBLE_EQ(parameters.T_anglerot_gp.value, 0.01);
    EXPECT_EQ(parameters.num_iter_rot_gp.value, 0);
    EXPECT_EQ(parameters.islarge_num_iter.value, 2);
    EXPECT_DOUBLE_EQ(parameters.tolerance_func.value, 1e-3);
    EXPECT_DOUBLE_EQ(parameters.tolerance_sol.value, 1e-3);
    EXPECT_DOUBLE_EQ(parameters.es_threshold.value, 1.2);
    EXPECT_FALSE(parameters.es_use_adaptive_threshold.value);
    EXPECT_EQ(parameters.num_bigiter.value, 300);
    EXPECT_EQ(parameters.fps_history.value, 10);
    EXPECT_DOUBLE_EQ(dimer.getConvergenceForce(), 0.1);
    EXPECT_TRUE(dimer.getEvaluateImage1EachPhase());
    EXPECT_EQ(dimer.maxObservations(), 128);
    EXPECT_TRUE(dimer.measuredIndexRecoveryEnabled());
    auto* gp = dimer.getGPRModel();
    ASSERT_NE(gp, nullptr);
    EXPECT_EQ(gp->getModelProfile(), gpr::GPModelProfile::EXTENDED);
    EXPECT_TRUE(gp->getHssvdBackend());
    EXPECT_DOUBLE_EQ(
        gp->getSexpAtCovarianceFunction().getPriorParametersSqrtt().getNu(),
        20.0);
    EXPECT_TRUE(gp->getPrincipledNugget());
    EXPECT_TRUE(gp->subsetFailureEscalation());
}

TEST(GprdCliTest, RecordsInternalCoordinatesAndTheResidualDescriptor)
{
    std::array<char*, 6> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--gp-environment-residual-descriptor"),
        const_cast<char*>("ace"),
        const_cast<char*>("--use-sella-internal"),
    };
    const auto cli = parseCli(argv.size(), argv.data());
    const auto lines = cliArgLines(cli);
    EXPECT_EQ(std::count(lines.begin(), lines.end(), "use_sella_internal=true"),
              1);
    EXPECT_EQ(std::count(lines.begin(), lines.end(),
                         "gp_environment_residual_descriptor=ace"),
              1);
}

TEST(GprdCliTest, UseSellaInternalFlagIsParsedAndApplied)
{
    std::array<char*, 3> default_argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
    };
    const auto default_cli = parseCli(default_argv.size(), default_argv.data());
    EXPECT_FALSE(default_cli.use_sella_internal);
    EXPECT_FALSE(default_cli.use_sella_internal_set);

    atmd::AtomicDimer preserved;
    configureSeedKernelDimer(preserved);
    preserved.setUseSellaInternal(true);
    applyDimerCliOptions(default_cli, preserved);
    EXPECT_TRUE(preserved.useSellaInternal());

    std::array<char*, 4> bare_argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--use-sella-internal"),
    };
    const auto bare_cli = parseCli(bare_argv.size(), bare_argv.data());
    EXPECT_TRUE(bare_cli.use_sella_internal);
    EXPECT_TRUE(bare_cli.use_sella_internal_set);

    atmd::AtomicDimer enabled;
    configureSeedKernelDimer(enabled);
    applyDimerCliOptions(bare_cli, enabled);
    EXPECT_TRUE(enabled.useSellaInternal());

    std::array<char*, 5> false_argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--use-sella-internal"),
        const_cast<char*>("false"),
    };
    const auto false_cli = parseCli(false_argv.size(), false_argv.data());
    EXPECT_FALSE(false_cli.use_sella_internal);
    EXPECT_TRUE(false_cli.use_sella_internal_set);

    applyDimerCliOptions(false_cli, enabled);
    EXPECT_FALSE(enabled.useSellaInternal());
}
