#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/auxiliary/Distance.h"
#include "gpr/auxiliary/Gradient.h"
#include "gpr/auxiliary/PairCutoff.h"
#include "gpr/covariance_functions/KernelOperator.h"
#include "gpr/covariance_functions/SexpatCF.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/gp/PairLocalKernel.h"
#include "gpr/observation_models/LikGaussian.h"
#ifdef GPR_LINALG_SCALAPACK
#include "gpr/linalg/DistributedState.h"
#endif

namespace {

constexpr double kLattice = 5.431;

void silicon(int cells, gpr::AtomsConfiguration& conf, gpr::Coord& reactant,
             gpr::Coord& shifted)
{
    const double basis[8][3] = {{0, 0, 0},          {0, 0.5, 0.5},
                                {0.5, 0, 0.5},      {0.5, 0.5, 0},
                                {0.25, 0.25, 0.25}, {0.25, 0.75, 0.75},
                                {0.75, 0.25, 0.75}, {0.75, 0.75, 0.25}};
    std::vector<std::array<double, 3>> sites;
    for (int i = 0; i < cells; ++i) {
        for (int j = 0; j < cells; ++j) {
            for (int k = 0; k < cells; ++k) {
                for (const auto& b: basis) {
                    sites.push_back({(i + b[0]) * kLattice,
                                     (j + b[1]) * kLattice,
                                     (k + b[2]) * kLattice});
                }
            }
        }
    }
    const std::array<double, 3> vacancy = sites.front();
    const std::array<double, 3> hopper = {0.25 * kLattice, 0.25 * kLattice,
                                          0.25 * kLattice};
    const double box = cells * kLattice;
    auto wrap = [&](double v) {
        double image = v - box * std::nearbyint(v / box);
        return image;
    };
    const double hop[3] = {wrap(vacancy[0] - hopper[0]),
                           wrap(vacancy[1] - hopper[1]),
                           wrap(vacancy[2] - hopper[2])};
    std::vector<std::array<double, 3>> frozen;
    for (const auto& site: sites) {
        if (site[0] == vacancy[0] && site[1] == vacancy[1] &&
            site[2] == vacancy[2])
            continue;
        if (site[0] == hopper[0] && site[1] == hopper[1] &&
            site[2] == hopper[2])
            continue;
        frozen.push_back(site);
    }
    conf = gpr::AtomsConfiguration{};
    conf.n_pt = 1;
    conf.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    conf.atoms_mov.type = gpr::FieldMatrixIdx::Zero(1, 1);
    conf.atoms_froz_active.type =
        gpr::FieldMatrixIdx::Zero(1, static_cast<Eigen::Index>(frozen.size()));
    conf.atoms_froz_active.positions.resize(
        1, static_cast<Eigen::Index>(3 * frozen.size()));
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(frozen.size());
         ++i) {
        conf.atoms_froz_active.positions(0, 3 * i) =
            frozen[static_cast<std::size_t>(i)][0];
        conf.atoms_froz_active.positions(0, 3 * i + 1) =
            frozen[static_cast<std::size_t>(i)][1];
        conf.atoms_froz_active.positions(0, 3 * i + 2) =
            frozen[static_cast<std::size_t>(i)][2];
    }
    for (double& entry: conf.cell)
        entry = 0.0;
    conf.cell[0] = conf.cell[4] = conf.cell[8] = box;
    reactant.resize(1, 3);
    shifted.resize(1, 3);
    for (int a = 0; a < 3; ++a) {
        reactant(0, a) = hopper[a];
        shifted(0, a) = hopper[a] + hop[a] / 6.0;
    }
    conf.atoms_mov.positions = reactant;
}

double relative(double left, double right)
{
    return std::abs(left - right) / std::max(std::abs(right), 1.0e-30);
}

// Higham (2002) Lemma 3.1: a sum of n rounded terms is bounded by
// gamma_n = n*u/(1-n*u), with u machine epsilon.
// Each frozen atom writes one 3x3 rank-1 update. The feature list then
// factors that tensor (3 eigenvalues and 9 eigenvector entries) and the
// quadratic form adds 3 multiply-adds. The same count covers a Cartesian
// derivative of that form.
double assemblyTolerance(double left, double right, Eigen::Index frozen)
{
    const double unit = std::numeric_limits<double>::epsilon();
    const double operations = static_cast<double>(frozen) * 9.0 + 15.0;
    const double gamma = operations * unit / (1.0 - operations * unit);
    const double scale = std::max(std::abs(left), std::abs(right));
    return gamma * std::max(1.0, scale);
}

double worstRatio(const gpr::FieldMatrixd& left, const gpr::FieldMatrixd& right,
                  Eigen::Index frozen)
{
    double worst = 0.0;
    for (Eigen::Index n = 0; n < left.rows(); ++n) {
        for (Eigen::Index m = 0; m < left.cols(); ++m) {
            const double bound = assemblyTolerance(left(n, m), right(n, m),
                                                   frozen);
            worst = std::max(worst, std::abs(left(n, m) - right(n, m)) / bound);
        }
    }
    return worst;
}

void featureListDerivatives(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& conf, const gpr::FieldMatrixd& lengths,
    double far_radius, const gpr::FieldMatrixIdx& dims,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& fields)
{
    const Eigen::Index coordinates = 3 * conf.atoms_mov.type.size();
    const auto left =
        gpr::radialPairFeatures(x1.leftCols(coordinates), conf, far_radius);
    const auto right =
        gpr::radialPairFeatures(x2.leftCols(coordinates), conf, far_radius);
    gpr::FieldMatrixd d1 = gpr::FieldMatrixd::Zero(x1.rows(), x2.rows());
    gpr::FieldMatrixd d2 = gpr::FieldMatrixd::Zero(x1.rows(), x2.rows());
    gpr::FieldMatrixd d12 = gpr::FieldMatrixd::Zero(x1.rows(), x2.rows());
    fields.D1.clear();
    fields.D2.clear();
    fields.D12.clear();
    for (Eigen::Index dim = 0; dim < dims.size(); ++dim) {
        const Eigen::Index coordinate = dims.data()[dim] - 1;
        for (Eigen::Index i = 0; i < x1.rows(); ++i) {
            for (Eigen::Index j = 0; j < x2.rows(); ++j) {
                gpr::forEachCutoffPair(
                    left[static_cast<std::size_t>(i)],
                    right[static_cast<std::size_t>(j)],
                    [&](const gpr::CutoffPairFeature* a,
                        const gpr::CutoffPairFeature* b) {
                        const Eigen::Index type = a ? a->type : b->type;
                        if (lengths.size() != 1 && type >= lengths.size())
                            return;
                        const double length =
                            lengths.data()[lengths.size() == 1 ? 0 : type];
                        const double inverse = 1.0 / (length * length);
                        const double delta =
                            (a ? a->value : 0.0) - (b ? b->value : 0.0);
                        const double da = a ? a->derivative(coordinate) : 0.0;
                        const double db = b ? b->derivative(coordinate) : 0.0;
                        d1(i, j) += 4.0 * inverse * delta * da;
                        d2(i, j) += -4.0 * inverse * delta * db;
                        d12(i, j) += -4.0 * inverse * da * db;
                    });
            }
        }
        fields.D1.push_back(d1);
        fields.D2.push_back(d2);
        fields.D12.push_back(d12);
    }
}

class FarFieldRegression : public gpr::GaussianProcessRegression {
public:
    using GaussianProcessRegression::backend;
    using GaussianProcessRegression::decomposeCovarianceMatrix;
};

void configureModel(gpr::GaussianProcessRegression& model,
                    const gpr::AtomsConfiguration& configuration,
                    double far_radius)
{
    gpr::InputParameters parameters;
    model.initialize(parameters, configuration);
    model.setHssvdBackend(false);
    model.setPrincipledNugget(false);
    model.setScalapackBlockSize(2);
    model.setScalapackNprow(1);
    model.getLikGaussian().setSigma2(0.01);
    model.getConstantCovarianceFunction().setConstSigma2(0.0);
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    model.setParameters(setup);
    auto& kernel = model.getSexpAtCovarianceFunction();
    kernel.setConfInfo(configuration);
    kernel.setLengthScale(0.3);
    kernel.setMagnSigma2(1.0);
    kernel.setFarFieldRadius(far_radius);
}

struct StreamedGeometryEnvironment {
    bool present = std::getenv("GPR_GEOM_FORCE_STREAM") != nullptr;
    std::string saved = present ? std::getenv("GPR_GEOM_FORCE_STREAM") : "";

    StreamedGeometryEnvironment()
    {
        setenv("GPR_GEOM_FORCE_STREAM", "1", 1);
    }
    ~StreamedGeometryEnvironment()
    {
        if (present)
            setenv("GPR_GEOM_FORCE_STREAM", saved.c_str(), 1);
        else
            unsetenv("GPR_GEOM_FORCE_STREAM");
    }
};

}  // namespace

TEST(FarFieldKernel, CovarianceIsIndependentOfBatchOrderAndPartition)
{
    gpr::AtomsConfiguration conf;
    gpr::Coord reference, shifted;
    silicon(3, conf, reference, shifted);
    gpr::Coord queries(4, 3);
    for (Eigen::Index i = 0; i < queries.rows(); ++i)
        queries.row(i) = reference.row(0) +
                         static_cast<double>(i) * (shifted - reference).row(0);
    gpr::SexpatCF kernel;
    kernel.setConfInfo(conf);
    kernel.setLengthScale(0.3);
    kernel.setMagnSigma2(1.0);
    kernel.setFarFieldRadius(6.0);
    gpr::FieldMatrixd full;
    gpr::Coord right = queries;
    kernel.calculateCovarianceMatrix(queries, right, full);
    EXPECT_LT((full - full.transpose()).cwiseAbs().maxCoeff(), 1e-14);
    for (Eigen::Index i = 0; i < queries.rows(); ++i) {
        gpr::Coord one = queries.row(i);
        right = queries;
        gpr::FieldMatrixd block;
        kernel.calculateCovarianceMatrix(one, right, block);
        EXPECT_LT((block.row(0) - full.row(i)).cwiseAbs().maxCoeff(), 1e-14);
    }
    const Eigen::MatrixXd dense = full;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(dense);
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    EXPECT_GE(spectrum.eigenvalues().minCoeff(), -1e-13);
    gpr::Coord reversed = queries.colwise().reverse().eval();
    right = queries;
    gpr::FieldMatrixd permuted;
    kernel.calculateCovarianceMatrix(reversed, right, permuted);
    EXPECT_LT(
        (permuted.colwise().reverse().eval() - full).cwiseAbs().maxCoeff(),
        1e-14);
}

TEST(FarFieldKernel, FixedReferenceDerivativesMatchTheDistance)
{
    gpr::AtomsConfiguration conf{};
    conf.n_pt = 1;
    conf.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    conf.atoms_mov.type = gpr::FieldMatrixIdx::Zero(1, 1);
    conf.atoms_mov.positions = gpr::Coord::Zero(1, 3);
    conf.atoms_froz_active.type = gpr::FieldMatrixIdx::Zero(1, 1);
    conf.atoms_froz_active.positions = gpr::Coord::Zero(1, 3);
    conf.atoms_froz_active.positions(0, 0) = 10.0;
    gpr::Coord x = conf.atoms_mov.positions, y = x;
    y(0, 0) = 1.0;
    const gpr::FieldMatrixd lengths = gpr::FieldMatrixd::Ones(1, 1);
    const gpr::FieldMatrixIdx dims = gpr::FieldMatrixIdx::Ones(1, 1);
    aux::Distance distance;
    aux::Gradient gradient;
    distance.setFarFieldRadius(5.0);
    gradient.setFarFieldRadius(5.0);
    const auto value = [&](const gpr::Coord& a, const gpr::Coord& b) {
        gpr::FieldMatrixd out;
        distance.dist_at(a, b, conf, lengths, out, false);
        return out(0, 0);
    };
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> fields, per_type;
    gradient.calculateDerivativesSameDim(x, y, conf, lengths, dims,
                                         D1 | D2 | D12, fields, per_type);
    const double h = 1e-4;
    gpr::Coord xp = x, xm = x, yp = y, ym = y;
    xp(0, 0) += h;
    xm(0, 0) -= h;
    yp(0, 0) += h;
    ym(0, 0) -= h;
    EXPECT_NEAR(fields.D1.at(0)(0, 0), (value(xp, y) - value(xm, y)) / (2 * h),
                1e-12);
    EXPECT_NEAR(fields.D2.at(0)(0, 0), (value(x, yp) - value(x, ym)) / (2 * h),
                1e-12);
    EXPECT_NEAR(
        fields.D12.at(0)(0, 0),
        (value(xp, yp) - value(xp, ym) - value(xm, yp) + value(xm, ym)) /
            (4 * h * h),
        1e-10);
}

TEST(FarFieldKernel, ZeroRadiusMatchesTheExactKernel)
{
    gpr::AtomsConfiguration conf;
    gpr::Coord reactant, shifted;
    silicon(2, conf, reactant, shifted);
    gpr::FieldMatrixd length(1, 1);
    length(0, 0) = 1.0;

    aux::Distance plain;
    aux::Distance named;
    named.setFarFieldRadius(0.0);
    gpr::FieldMatrixd plain_sq, named_sq;
    plain.dist_at(reactant, shifted, conf, length, plain_sq, false);
    named.dist_at(reactant, shifted, conf, length, named_sq, false);
    ASSERT_EQ(plain_sq.size(), named_sq.size());
    for (Eigen::Index n = 0; n < plain_sq.size(); ++n)
        EXPECT_EQ(plain_sq.data()[n], named_sq.data()[n]);

    gpr::SexpatCF kernel;
    kernel.setConfInfo(conf);
    kernel.setLengthScale(1.0);
    kernel.setMagnSigma2(1.0);
    gpr::Coord copy = shifted;
    gpr::FieldMatrixd plain_cov, named_cov;
    kernel.calculateCovarianceMatrix(reactant, copy, plain_cov);
    kernel.setFarFieldRadius(0.0);
    copy = shifted;
    kernel.calculateCovarianceMatrix(reactant, copy, named_cov);
    ASSERT_EQ(plain_cov.size(), named_cov.size());
    for (Eigen::Index n = 0; n < plain_cov.size(); ++n)
        EXPECT_EQ(plain_cov.data()[n], named_cov.data()[n]);
}

TEST(FarFieldKernel, DipoleMatchesTheExactDistanceAndGradient)
{
    gpr::AtomsConfiguration conf;
    gpr::Coord reactant, shifted;
    silicon(4, conf, reactant, shifted);
    gpr::FieldMatrixd length(1, 1);
    length(0, 0) = 1.0;

    aux::Distance exact;
    aux::Distance far;
    far.setFarFieldRadius(6.0);
    gpr::FieldMatrixd exact_sq, far_sq;
    exact.dist_at(reactant, shifted, conf, length, exact_sq, false);
    far.dist_at(reactant, shifted, conf, length, far_sq, false);
    const double distance_error = relative(far_sq(0, 0), exact_sq(0, 0));
    std::cout << "farfield_distance atoms="
              << conf.atoms_froz_active.type.size()
              << " exact=" << exact_sq(0, 0) << " far=" << far_sq(0, 0)
              << " rel=" << distance_error << std::endl;
    EXPECT_LT(distance_error, 1.0e-3);

    gpr::SexpatCF kernel;
    kernel.setConfInfo(conf);
    kernel.setLengthScale(1.0);
    kernel.setMagnSigma2(1.0);
    gpr::Coord shifted_copy = shifted;
    gpr::FieldMatrixd exact_cov, far_cov;
    kernel.calculateCovarianceMatrix(reactant, shifted_copy, exact_cov);
    kernel.setFarFieldRadius(6.0);
    shifted_copy = shifted;
    kernel.calculateCovarianceMatrix(reactant, shifted_copy, far_cov);
    const double covariance_error = relative(far_cov(0, 0), exact_cov(0, 0));
    std::cout << "farfield_covariance rel=" << covariance_error << std::endl;
    EXPECT_LT(covariance_error, 1.0e-3);

    gpr::FieldMatrixIdx dims(1, 1);
    dims(0, 0) = 1;
    std::vector<gpr::FieldMatrixd> exact_block, far_block;
    kernel.setFarFieldRadius(0.0);
    shifted_copy = shifted;
    kernel.ginput4(reactant, shifted_copy, dims, exact_block);
    kernel.setFarFieldRadius(6.0);
    shifted_copy = shifted;
    kernel.ginput4(reactant, shifted_copy, dims, far_block);
    ASSERT_EQ(exact_block.size(), 1u);
    ASSERT_EQ(far_block.size(), 1u);
    const double gradient_error =
        relative(far_block[0](0, 0), exact_block[0](0, 0));
    std::cout << "farfield_gradient exact=" << exact_block[0](0, 0)
              << " far=" << far_block[0](0, 0) << " rel=" << gradient_error
              << std::endl;

    const double step = 1.0e-6;
    gpr::Coord bumped = reactant;
    bumped(0, 0) += step;
    gpr::FieldMatrixd bumped_sq;
    far.dist_at(bumped, shifted, conf, length, bumped_sq, false);
    const double slope = (bumped_sq(0, 0) - far_sq(0, 0)) / step;
    const double from_slope = -0.5 * std::exp(-0.5 * far_sq(0, 0)) * slope;
    const double slope_error = relative(far_block[0](0, 0), from_slope);
    std::cout << "farfield_fd ginput=" << far_block[0](0, 0)
              << " from_distance=" << from_slope << " rel=" << slope_error
              << std::endl;
    EXPECT_LT(slope_error, 2.0e-3);
    EXPECT_LT(gradient_error, 3.0e-2);
}

TEST(FarFieldKernel, FeatureListMatchesVectorizedDistancesAndGradients)
{
    gpr::AtomsConfiguration conf;
    gpr::Coord reactant, shifted;
    silicon(3, conf, reactant, shifted);
    gpr::FieldMatrixd length(1, 1);
    length(0, 0) = 1.0;
    constexpr double kRadius = 6.0;
    gpr::Coord left(4, 3), right(4, 3);
    for (Eigen::Index row = 0; row < left.rows(); ++row) {
        const double scale = 0.05 * static_cast<double>(row + 1);
        for (int axis = 0; axis < 3; ++axis) {
            left(row, axis) = reactant(0, axis);
            right(row, axis) =
                reactant(0, axis) + scale * (shifted(0, axis) - reactant(0, axis));
        }
    }
    gpr::FieldMatrixd listed = gpr::FieldMatrixd::Zero(left.rows(), right.rows());
    for (const auto& part: gpr::radialPairSquaredDistances(left, right, conf,
                                                           length, kRadius))
        listed += part;
    aux::Distance distance;
    distance.setFarFieldRadius(kRadius);
    gpr::FieldMatrixd vectorized;
    distance.dist_at(left, right, conf, length, vectorized, false);
    ASSERT_EQ(listed.rows(), vectorized.rows());
    ASSERT_EQ(listed.cols(), vectorized.cols());
    const Eigen::Index frozen = conf.atoms_froz_active.type.size();
    const double distance_ratio = worstRatio(listed, vectorized, frozen);

    gpr::FieldMatrixIdx dims(1, 3);
    dims.data()[0] = 1;
    dims.data()[1] = 2;
    dims.data()[2] = 3;
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> from_features, from_vector;
    featureListDerivatives(left, right, conf, length, kRadius, dims,
                           from_features);
    aux::Gradient gradient;
    gradient.setFarFieldRadius(kRadius);
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>> per_type;
    gradient.calculateDerivativesSameDim(left, right, conf, length, dims,
                                         D1 | D2 | D12, from_vector, per_type);
    ASSERT_EQ(from_features.D1.size(), from_vector.D1.size());
    ASSERT_EQ(from_features.D2.size(), from_vector.D2.size());
    ASSERT_EQ(from_features.D12.size(), from_vector.D12.size());
    double gradient_ratio = 0.0;
    for (std::size_t dim = 0; dim < from_features.D1.size(); ++dim) {
        gradient_ratio = std::max(
            gradient_ratio, worstRatio(from_features.D1[dim], from_vector.D1[dim],
                                       frozen));
        gradient_ratio = std::max(
            gradient_ratio, worstRatio(from_features.D2[dim], from_vector.D2[dim],
                                       frozen));
        gradient_ratio = std::max(
            gradient_ratio,
            worstRatio(from_features.D12[dim], from_vector.D12[dim], frozen));
    }
    std::cout << "farfield_path atoms=" << frozen + 1
              << " distance_ratio=" << distance_ratio
              << " gradient_ratio=" << gradient_ratio << std::endl;
    EXPECT_LE(distance_ratio, 1.0);
    EXPECT_LE(gradient_ratio, 1.0);
}

TEST(FarFieldKernel, SupercellCost)
{
    gpr::FieldMatrixd length(1, 1);
    length(0, 0) = 1.0;
    // An odd count makes the type-7 median the middle sorted sample.
    constexpr int kSamples = 7;
    for (int cells: {3, 6, 8}) {
        gpr::AtomsConfiguration conf;
        gpr::Coord reactant, shifted;
        silicon(cells, conf, reactant, shifted);
        gpr::Coord left(8, 3), right(8, 3);
        for (Eigen::Index row = 0; row < 8; ++row) {
            const double scale = 0.05 * static_cast<double>(row);
            for (int a = 0; a < 3; ++a) {
                left(row, a) = reactant(0, a);
                right(row, a) =
                    reactant(0, a) + scale * (shifted(0, a) - reactant(0, a));
            }
        }
        aux::Distance exact, far;
        far.setFarFieldRadius(6.0);
        gpr::FieldMatrixd exact_sq, far_sq;
        std::array<double, kSamples> exact_samples{};
        std::array<double, kSamples> far_samples{};
        for (int sample = 0; sample < kSamples; ++sample) {
            const auto start_exact = std::chrono::steady_clock::now();
            for (int repeat = 0; repeat < 5; ++repeat)
                exact.dist_at(left, right, conf, length, exact_sq, false);
            exact_samples[static_cast<std::size_t>(sample)] =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start_exact)
                    .count();
            const auto start_far = std::chrono::steady_clock::now();
            for (int repeat = 0; repeat < 5; ++repeat)
                far.dist_at(left, right, conf, length, far_sq, false);
            far_samples[static_cast<std::size_t>(sample)] =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start_far)
                    .count();
        }
        std::sort(exact_samples.begin(), exact_samples.end());
        std::sort(far_samples.begin(), far_samples.end());
        const double exact_median = exact_samples[kSamples / 2];
        const double far_median = far_samples[kSamples / 2];
        double worst = 0.0;
        for (Eigen::Index n = 0; n < exact_sq.rows(); ++n)
            for (Eigen::Index m = 0; m < exact_sq.cols(); ++m)
                worst = std::max(worst, relative(far_sq(n, m), exact_sq(n, m)));
        std::cout << "farfield_bench atoms="
                  << conf.atoms_froz_active.type.size() + 1
                  << " exact_median_s=" << exact_median
                  << " far_median_s=" << far_median << " worst_rel=" << worst
                  << std::endl;
        EXPECT_LT(worst, 1.0e-2);
        EXPECT_LT(far_median, exact_median);
    }
}

TEST(FarFieldKernel, AllObservationOperatorsUseTheSameFeatureMap)
{
    gpr::AtomsConfiguration conf{};
    conf.n_pt = 3;
    conf.pairtype.resize(2, 2);
    conf.pairtype << 0, 1, 1, 2;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type << 0, 1;
    conf.atoms_mov.positions.resize(1, 6);
    conf.atoms_mov.positions << 0.3, -0.2, 0.1, 1.1, 0.9, 0.4;
    conf.atoms_froz_active.type.resize(1, 3);
    conf.atoms_froz_active.type << 0, 1, 1;
    conf.atoms_froz_active.positions.resize(1, 9);
    conf.atoms_froz_active.positions << 2., 3., 1., 9., 2., -3., 6., 11., 4.;
    gpr::SexpatCF primitive;
    primitive.setConfInfo(conf);
    primitive.setMagnSigma2(1.3);
    auto& lengths = primitive.getLengthScaleRef();
    lengths.resize(1, 3);
    lengths << 0.6, 0.8, 1.2;
    primitive.setFarFieldRadius(5.0);
    gpr::Coord training(3, 6), query(2, 6);
    for (Eigen::Index i = 0; i < training.rows(); ++i)
        for (Eigen::Index d = 0; d < training.cols(); ++d)
            training(i, d) = conf.atoms_mov.positions(0, d) +
                             0.03 * std::sin(double(3 * i + d));
    for (Eigen::Index i = 0; i < query.rows(); ++i)
        for (Eigen::Index d = 0; d < query.cols(); ++d)
            query(i, d) = conf.atoms_mov.positions(0, d) +
                          0.04 * std::cos(double(2 * i + d));
    const gpr::Sexpat kernel(primitive);
    const auto cross =
        kernel.jointEnergyGradientCrossCovariance(query, training);
    for (Eigen::Index a = -1; a < 6; ++a)
        for (Eigen::Index b = -1; b < 6; ++b) {
            const auto block = kernel.covarianceBlock(query, training, a, b);
            EXPECT_LT((block - cross.block((a + 1) * 2, (b + 1) * 3, 2, 3))
                          .cwiseAbs()
                          .maxCoeff(),
                      2e-13)
                << a << ',' << b;
        }
    const auto full = kernel.jointEnergyGradientCovariance(training);
    EXPECT_LT((full - full.transpose()).norm(), 1e-13);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(full);
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    EXPECT_GE(spectrum.eigenvalues().minCoeff(), -1e-13 * full.norm());
    gpr::pairlocal::Geometry geometry;
    ASSERT_TRUE(gpr::pairlocal::buildGeometry(conf, training, geometry, 5.0));
    const auto parameters = gpr::pairlocal::weightsFromLogParameters(
        primitive.combineParameters(), conf.n_pt);
    ASSERT_TRUE(parameters.valid);
    gpr::pairlocal::TileEvaluator local(geometry, parameters);
    const auto tiles = kernel.prepareJointCovarianceTiles(training);
    for (Eigen::Index i = 0; i < 3; ++i)
        for (Eigen::Index j = 0; j < 3; ++j) {
            const auto tile = tiles(i, j);
            local.prepare(i, j);
            Eigen::MatrixXd local_tile;
            local.tile(0, local_tile);
            EXPECT_LT((local_tile - tile).norm(), 2e-13);
            for (Eigen::Index a = 0; a < 7; ++a)
                for (Eigen::Index b = 0; b < 7; ++b)
                    EXPECT_EQ(tile(a, b), full(a * 3 + i, b * 3 + j));
        }
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(21, -0.7, 0.9);
    const Eigen::VectorXd expected = cross * weights;
    EXPECT_LT(
        (kernel.applyJointCrossCovariance(query, training, weights) - expected)
            .norm(),
        2e-13);
    const auto fitted = kernel.prepareMean(training, weights);
    ASSERT_TRUE(fitted);
    EXPECT_LT((fitted(query) - expected).norm(), 2e-13);

    const Eigen::VectorXd point = query.row(0).transpose();
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(6, -0.4, 0.6);
    Eigen::VectorXd action;
    ASSERT_TRUE(
        kernel.meanHessianVector(training, weights, point, direction, action));
    const double step = 1e-5;
    gpr::Coord plus(1, 6), minus(1, 6);
    plus.row(0) = (point + step * direction).transpose();
    minus.row(0) = (point - step * direction).transpose();
    const Eigen::VectorXd fd =
        (fitted(plus).tail(6) - fitted(minus).tail(6)) / (2 * step);
    EXPECT_LT((action - fd).norm(), 2e-8);

    Eigen::VectorXd quadratic = Eigen::VectorXd::Zero(4);
    kernel.trainingGradientAlphaK(training, weights.head(3), weights,
                                  quadratic);
    EXPECT_NEAR(quadratic(0), weights.dot(full * weights), 2e-12);
    for (Eigen::Index type = 0; type < 3; ++type) {
        auto upper = primitive, lower = primitive;
        upper.getLengthScaleRef()(0, type) *= std::exp(step);
        lower.getLengthScaleRef()(0, type) *= std::exp(-step);
        const auto upper_matrix =
            gpr::Sexpat(upper).jointEnergyGradientCovariance(training);
        const auto lower_matrix =
            gpr::Sexpat(lower).jointEnergyGradientCovariance(training);
        const double derivative =
            weights.dot((upper_matrix - lower_matrix) * weights) / (2 * step);
        EXPECT_NEAR(quadratic(type + 1), derivative, 2e-8);
    }
}

TEST(FarFieldKernel, FixedChartIsInvariantToIndependentLatticeTranslations)
{
    gpr::AtomsConfiguration conf;
    gpr::Coord reference, shifted;
    silicon(3, conf, reference, shifted);
    gpr::SexpatCF primitive;
    primitive.setConfInfo(conf);
    primitive.setLengthScale(0.3);
    primitive.setMagnSigma2(1.0);
    primitive.setFarFieldRadius(6.0);
    gpr::Coord queries(3, 3);
    queries.row(0) = reference;
    queries.row(1) = shifted;
    queries.row(2) = reference + 0.4 * (shifted - reference);
    const auto covariance =
        gpr::Sexpat(primitive).jointEnergyGradientCovariance(queries);
    queries(0, 0) += conf.cell[0];
    queries(1, 1) -= 2 * conf.cell[4];
    queries(2, 2) += conf.cell[8];
    const auto translated =
        gpr::Sexpat(primitive).jointEnergyGradientCovariance(queries);
    EXPECT_LT((translated - covariance).norm(), 2e-12);
}

TEST(FarFieldKernel, FixedReferenceAndExclusiveCutoffAreRequired)
{
    gpr::AtomsConfiguration conf;
    gpr::Coord reference, shifted;
    silicon(2, conf, reference, shifted);
    conf.atoms_mov.positions.resize(0, 0);
    EXPECT_THROW(gpr::radialPairFeatures(reference, conf, 6.0),
                 std::invalid_argument);
    conf.atoms_mov.positions = reference;
    conf.pair_cutoff = 6.0;
    EXPECT_THROW(gpr::radialPairFeatures(reference, conf, 6.0),
                 std::invalid_argument);
}

TEST(FarFieldKernel, StreamedTrainingGeometryMatchesTheObservationKernel)
{
    gpr::AtomsConfiguration configuration;
    gpr::Coord reference, shifted;
    silicon(2, configuration, reference, shifted);
    gpr::Coord positions(3, 3);
    positions.row(0) = reference;
    positions.row(1) = shifted;
    positions.row(2) = 2.0 * shifted - reference;
    gpr::EigenMatrix complete;
    Eigen::VectorXd complete_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, complete, complete_indices);
    StreamedGeometryEnvironment environment;
    for (bool pair_local: {false, true}) {
        SCOPED_TRACE(pair_local);
        for (bool partial: {false, true}) {
            SCOPED_TRACE(partial);
            gpr::GaussianProcessRegression model;
            configureModel(model, configuration, 2.0);
            model.setPairLocalTiles(pair_local);
            const auto& kernel = model.getSexpAtCovarianceFunction();
            Eigen::MatrixXd expected =
                gpr::Sexpat(kernel).jointEnergyGradientCovariance(positions);
            expected.diagonal() +=
                model.getLikGaussian().evaluateTrainingVariance(complete);
            const Eigen::Index count = partial ? 6 : complete.rows();
            const gpr::EigenMatrix rows = complete.topRows(count);
            const Eigen::VectorXd indices = complete_indices.head(count);
            gpr::TrainingKernelGeometry geometry;
            ASSERT_TRUE(
                model.prepareTrainingKernelGeometry(rows, indices, geometry));
            ASSERT_TRUE(geometry.streamed);
            gpr::EigenMatrix actual;
            ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
                geometry, rows, indices, actual, true, false));
            EXPECT_LT((actual - expected.topLeftCorner(count, count)).norm(),
                      2e-12 * (1.0 + expected.norm()));
        }
    }
}

TEST(FarFieldKernel, FitGeometryTracksTheRadiusAndExpansionReference)
{
    gpr::AtomsConfiguration configuration;
    gpr::Coord reference, shifted;
    silicon(2, configuration, reference, shifted);
    gpr::Coord positions(2, 3);
    positions.row(0) = reference;
    positions.row(1) = shifted;
    gpr::EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, rows, indices);
    gpr::GaussianProcessRegression model;
    configureModel(model, configuration, 0.0);
    auto& kernel = model.getSexpAtCovarianceFunction();
    ASSERT_NE(model.fitGeometryFor(rows, indices), nullptr);
    std::size_t builds = model.fitGeometryBuildsForTesting();
    configuration.atoms_mov.positions(0, 0) += 0.1;
    kernel.setConfInfo(configuration);
    ASSERT_NE(model.fitGeometryFor(rows, indices), nullptr);
    EXPECT_EQ(model.fitGeometryBuildsForTesting(), builds);
    for (double radius: {2.0, 4.0, 0.0, 2.0}) {
        SCOPED_TRACE(radius);
        kernel.setFarFieldRadius(radius);
        const auto* geometry = model.fitGeometryFor(rows, indices);
        ASSERT_NE(geometry, nullptr);
        EXPECT_EQ(model.fitGeometryBuildsForTesting(), ++builds);
        gpr::EigenMatrix actual;
        ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
            *geometry, rows, indices, actual, true, false));
        Eigen::MatrixXd expected =
            gpr::Sexpat(kernel).jointEnergyGradientCovariance(positions);
        expected.diagonal() +=
            model.getLikGaussian().evaluateTrainingVariance(rows);
        EXPECT_LT((actual - expected).norm(), 2e-12 * (1.0 + expected.norm()));
        EXPECT_EQ(model.fitGeometryFor(rows, indices), geometry);
        EXPECT_EQ(model.fitGeometryBuildsForTesting(), builds);
    }
    configuration.atoms_mov.positions(0, 0) += 0.4;
    kernel.setConfInfo(configuration);
    const auto* geometry = model.fitGeometryFor(rows, indices);
    ASSERT_NE(geometry, nullptr);
    EXPECT_EQ(model.fitGeometryBuildsForTesting(), builds + 1);
    gpr::EigenMatrix actual;
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        *geometry, rows, indices, actual, true, false));
    Eigen::MatrixXd expected =
        gpr::Sexpat(kernel).jointEnergyGradientCovariance(positions);
    expected.diagonal() +=
        model.getLikGaussian().evaluateTrainingVariance(rows);
    EXPECT_LT((actual - expected).norm(), 2e-12 * (1.0 + expected.norm()));
}

TEST(FarFieldKernel, ChangedRadiusOrReferenceRebuildsTheTrainingFactor)
{
    for (bool reference_change: {false, true}) {
        SCOPED_TRACE(reference_change);
        gpr::AtomsConfiguration configuration;
        gpr::Coord reference, shifted;
        silicon(2, configuration, reference, shifted);
        gpr::Coord positions(3, 3);
        positions.row(0) = reference;
        positions.row(1) = shifted;
        positions.row(2) = 2.0 * shifted - reference;
        FarFieldRegression model;
        configureModel(model, configuration, reference_change ? 2.0 : 0.0);
        gpr::EigenMatrix prefix;
        Eigen::VectorXd prefix_indices;
        aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
            positions.topRows(2), prefix, prefix_indices);
        ASSERT_TRUE(model.decomposeCovarianceMatrix(prefix, prefix_indices));
        ASSERT_TRUE(model.trainingFactorAppendable(3));
        const auto serial_appends =
            model.incrementalCholeskyUpdatesForTesting();
        const auto distributed_appends =
            model.distributedFactorAppendsForTesting();
        auto& kernel = model.getSexpAtCovarianceFunction();
        if (reference_change) {
            configuration.atoms_mov.positions(0, 0) += 0.4;
            kernel.setConfInfo(configuration);
        } else {
            kernel.setFarFieldRadius(2.0);
        }
        EXPECT_FALSE(model.trainingFactorAppendable(3));
        gpr::EigenMatrix rows;
        Eigen::VectorXd indices;
        aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
            positions, rows, indices);
        ASSERT_TRUE(model.decomposeCovarianceMatrix(rows, indices));
        EXPECT_EQ(model.incrementalCholeskyUpdatesForTesting(), serial_appends);
        EXPECT_EQ(model.distributedFactorAppendsForTesting(),
                  distributed_appends);
    }
}

TEST(FarFieldKernel, DistributedSubsetDistancesUseTheExpansionFeatures)
{
    gpr::AtomsConfiguration configuration;
    gpr::Coord reference, shifted;
    silicon(2, configuration, reference, shifted);
    gpr::Coord positions(4, 3);
    for (Eigen::Index i = 0; i < positions.rows(); ++i)
        positions.row(i) = reference + double(i) * (shifted - reference);
    FarFieldRegression model;
    configureModel(model, configuration, 2.0);
    model.setPairLocalTiles(false);
    gpr::EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, rows, indices);
    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(
        model.prepareTrainingKernelGeometry(rows, indices, geometry, true));
    gpr::EigenMatrix actual;
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        geometry, rows, indices, actual, true, false));
    const auto& kernel = model.getSexpAtCovarianceFunction();
    Eigen::MatrixXd expected =
        gpr::Sexpat(kernel).jointEnergyGradientCovariance(positions);
    expected.diagonal() +=
        model.getLikGaussian().evaluateTrainingVariance(rows);
    EXPECT_LT((actual - expected).norm(), 2e-12 * (1.0 + expected.norm()));
#ifdef GPR_LINALG_SCALAPACK
    ASSERT_TRUE(geometry.has_per_rank_subset);
    auto& distributed = model.backend().distributed();
    const auto check_subset =
        [&](const gpr::TrainingKernelGeometrySubset& subset, int row_rank,
            int row_count, int col_rank, int col_count) {
            ASSERT_EQ(subset.shared_distance_neg_per_pt.size(), 1u);
            aux::Distance distance;
            distance.setFarFieldRadius(kernel.farFieldRadius());
            gpr::FieldMatrixd squared;
            distance.dist_at(positions, positions, configuration,
                             gpr::FieldMatrixd::Ones(1, 1), squared, false);
            const auto& stored = subset.shared_distance_neg_per_pt.front();
            Eigen::Index local_i = 0;
            for (Eigen::Index i = row_rank; i < positions.rows();
                 i += row_count) {
                Eigen::Index local_j = 0;
                for (Eigen::Index j = col_rank; j < positions.rows();
                     j += col_count)
                    EXPECT_NEAR(stored(local_i, local_j++), squared(i, j),
                                2e-13);
                ++local_i;
            }
        };
    check_subset(geometry.rows_cols, distributed.myrow(), distributed.nprow(),
                 distributed.mycol(), distributed.npcol());
    check_subset(geometry.cols_rows, distributed.mycol(), distributed.npcol(),
                 distributed.myrow(), distributed.nprow());
#endif
}
